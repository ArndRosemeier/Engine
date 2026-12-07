//! A planned town as Engine meshes: its buildings and fixtures cut into
//! cells, one mesh per material per cell, each textured with the material's
//! texgen layer and tinted per vertex, a near and a far version as a LOD set.

use rayon::prelude::*;

use super::building::{building_mesh, BuildingMat, BuildingMesh, BUILDING_MAT_COUNT};
use super::fixtures::fixture_mesh;
use super::town::TownPlan;
use crate::color::Color;
use crate::error::EngineResult;
use crate::lod::{LodId, LodLevel};
use crate::mesh::Mesh;
use crate::place::Place;
use crate::texgen::{layer, FacadeLayer, Layer, MedievalLayer, RoofLayer};
use crate::world::World;

/// The texgen layer a building material is drawn with.
pub fn material_layer(mat: BuildingMat) -> Layer {
    match mat {
        BuildingMat::Plaster => FacadeLayer::Plaster.into(),
        BuildingMat::Rubble => MedievalLayer::Rubble.into(),
        BuildingMat::Ashlar => FacadeLayer::Limestone.into(),
        BuildingMat::Oak => MedievalLayer::Oak.into(),
        BuildingMat::Thatch => MedievalLayer::Thatch.into(),
        BuildingMat::Tile => RoofLayer::ClayTile.into(),
        BuildingMat::Slate => RoofLayer::Slate.into(),
        BuildingMat::Shingle => MedievalLayer::Shingle.into(),
        BuildingMat::Glass => MedievalLayer::Leaded.into(),
    }
}

/// One cell of a town in one material: near and far meshes, positions
/// relative to `origin`.
#[derive(Clone, Debug)]
pub struct TownPiece {
    /// Where the piece's meshes are placed (world metres).
    pub origin: [f64; 3],
    /// Its material.
    pub mat: BuildingMat,
    /// Every frame, beam and shutter.
    pub near: BuildingMesh,
    /// The same shapes without the small things.
    pub far: BuildingMesh,
}

/// The town's buildings and fixtures cut into square cells `cell` metres
/// across (each building in the cell of its middle), split by material.
pub fn town_pieces(
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    cell: f64,
) -> Vec<TownPiece> {
    let key = |x: f64, z: f64| ((x / cell).floor() as i64, (z / cell).floor() as i64);
    let mut cells: Vec<(i64, i64)> = plan
        .buildings
        .iter()
        .map(|b| key(b.cx, b.cz))
        .chain(plan.fixtures.iter().map(|f| key(f.x, f.z)))
        .collect();
    cells.sort_unstable();
    cells.dedup();
    let per_cell: Vec<Vec<TownPiece>> = cells
        .par_iter()
        .map(|&(i, j)| {
            let origin = [(i as f64 + 0.5) * cell, 0.0, (j as f64 + 0.5) * cell];
            let mut near = BuildingMesh::default();
            let mut far = BuildingMesh::default();
            for b in plan.buildings.iter().filter(|b| key(b.cx, b.cz) == (i, j)) {
                near.append(&building_mesh(b, origin, true));
                far.append(&building_mesh(b, origin, false));
            }
            let take = |x: f64, z: f64| key(x, z) == (i, j);
            near.append(&fixture_mesh(&plan.fixtures, height, origin, true, &take));
            far.append(&fixture_mesh(&plan.fixtures, height, origin, false, &take));
            let (near, far) = (split_by_mat(&near), split_by_mat(&far));
            near.into_iter()
                .zip(far)
                .enumerate()
                .filter(|(_, (n, f))| !n.index.is_empty() || !f.index.is_empty())
                .map(|(k, (near, far))| TownPiece {
                    origin,
                    mat: BuildingMat::ALL[k],
                    near,
                    far,
                })
                .collect()
        })
        .collect();
    per_cell.into_iter().flatten().collect()
}

/// One mesh per material, in [`BuildingMat::ALL`] order.
pub fn split_by_mat(m: &BuildingMesh) -> Vec<BuildingMesh> {
    let mut out: Vec<BuildingMesh> = (0..BUILDING_MAT_COUNT)
        .map(|_| BuildingMesh::default())
        .collect();
    // (A vertex belongs to one material: every triangle's corners share theirs.)
    let mut remap = vec![u32::MAX; m.position.len()];
    for tri in m.index.chunks_exact(3) {
        let k = m.mat[tri[0] as usize] as usize;
        let o = &mut out[k];
        for &v in tri {
            let v = v as usize;
            if remap[v] == u32::MAX {
                remap[v] = o.position.len() as u32;
                o.position.push(m.position[v]);
                o.normal.push(m.normal[v]);
                o.uv.push(m.uv[v]);
                o.mat.push(m.mat[v]);
                o.tint.push(m.tint[v]);
            }
            o.index.push(remap[v]);
        }
    }
    out
}

/// A tint lifted onto the oak layer's own colour (the layer is already dark
/// oak: the timbers' tints would take it near black).
fn oak_tint(c: [u8; 3]) -> [u8; 3] {
    c.map(|v| (255.0 * (v as f64 / 150.0).min(1.0).sqrt()).round() as u8)
}

/// An Engine mesh of one material's triangles, textured with its layer
/// through its uvs (metres over the layer's tile) and tinted per vertex.
pub fn engine_mesh(m: &BuildingMesh, mat: BuildingMat) -> EngineResult<Mesh> {
    let tex = layer(material_layer(mat));
    let tile = tex.tile_metres;
    let mut mesh = Mesh::new();
    let mut ids = Vec::with_capacity(m.position.len());
    for i in 0..m.position.len() {
        let id = mesh.add_point(m.position[i])?;
        mesh.set_point_normal(id, m.normal[i])?;
        mesh.set_point_uv(id, [m.uv[i][0] / tile, m.uv[i][1] / tile])?;
        let t = if mat == BuildingMat::Oak {
            oak_tint(m.tint[i])
        } else {
            m.tint[i]
        };
        mesh.set_point_color(id, Color::rgb(t[0], t[1], t[2]))?;
        ids.push(id);
    }
    for t in m.index.chunks_exact(3) {
        mesh.add_triangle(ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize])?;
    }
    tex.apply_uv(&mut mesh)?;
    Ok(mesh)
}

/// How far (m) a town's near meshes are drawn before the far ones take over,
/// and how far the far ones reach.
pub const TOWN_NEAR: f32 = 140.0;
/// How far the far meshes reach (m).
pub const TOWN_FAR: f32 = 3000.0;

/// Spawns a planned town's buildings and fixtures: one LOD set per cell and
/// material. Returns the sets.
pub fn spawn_town(
    world: &mut World,
    plan: &TownPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
) -> EngineResult<Vec<LodId>> {
    let pieces = town_pieces(plan, height, 48.0);
    let meshes: Vec<(Mesh, Mesh, [f64; 3])> = pieces
        .par_iter()
        .map(|p| {
            Ok((
                engine_mesh(&p.near, p.mat)?,
                engine_mesh(&p.far, p.mat)?,
                p.origin,
            ))
        })
        .collect::<EngineResult<_>>()?;
    let mut ids = Vec::with_capacity(meshes.len());
    for (near, far, o) in meshes {
        let id = world.spawn_lod(vec![
            LodLevel::new(near, TOWN_NEAR),
            LodLevel::new(far, TOWN_FAR),
        ])?;
        world.set_lod_places(id, &[Place::new(o[0] as f32, o[1] as f32, o[2] as f32)])?;
        ids.push(id);
    }
    Ok(ids)
}
