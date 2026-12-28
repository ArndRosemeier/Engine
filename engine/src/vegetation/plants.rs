//! Broad-leaved jungle plants: meshes grown beforehand by an outside plant
//! generator (`engine/assets/plants/README.md`), which wear one row of the
//! vegetation atlas in colours of their own and sway, shade and let the sun
//! through like every other leaf.

use super::grow::{Part, VegVertex};
use super::{atlas, textured_mesh_with, TreeModel};
use crate::error::{EngineError, EngineResult};
use glam::Vec3;
use std::io::Read;
use std::sync::OnceLock;

/// How many differ of each kind.
const VARIANTS: u32 = 3;
const LEVELS: u32 = 3;
/// Waxy leaves: they catch the sky.
const LEAF_ROUGHNESS: f32 = 0.55;
const TRANSLUCENCY: f32 = 0.7;

/// The kinds of [`jungle_plant_model`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JunglePlant {
    /// A banana: a stout stalk under torn leaves, with its fruit, 4.2 m.
    Banana,
    /// Great dark leaves full of holes, arching to the ground, 1.7 m.
    Monstera,
    /// A few upright leaves as long as an arm, 2.8 m.
    ElephantEar,
    /// Tall paddle leaves with hanging chains of pink bracts, 3.3 m.
    HangingHeliconia,
    /// Red claws standing among leaves, 1.7 m.
    ClawHeliconia,
    /// Canes with red torches on stems of their own, 2.3 m.
    TorchGinger,
    /// A knee-high rosette round a scarlet star, 0.5 m.
    Bromeliad,
    /// Velvet leaves with pale veins close to the ground, 0.8 m.
    Philodendron,
}

impl JunglePlant {
    /// In the order of `PLANTS` in `tools/plants/grow.mjs`.
    pub const ALL: [JunglePlant; 8] = [
        JunglePlant::Banana,
        JunglePlant::Monstera,
        JunglePlant::ElephantEar,
        JunglePlant::HangingHeliconia,
        JunglePlant::ClawHeliconia,
        JunglePlant::TorchGinger,
        JunglePlant::Bromeliad,
        JunglePlant::Philodendron,
    ];
}

/// A plant of the jungle's floor, 0.5 to 4 m high: three detail levels,
/// swaying in the wind, with light through its leaves. Its `trunk_radius` is
/// its stalk's: only the banana's stops anybody. Three variants of each kind.
/// They are small and stand by the thousand: end them well before a tree
/// ([`TreeModel::lod_levels_at`], 14, 40 and 90 m for those under 2 m).
pub fn jungle_plant_model(kind: JunglePlant, variant: u32) -> EngineResult<TreeModel> {
    let grown = read(kind as u32, variant % VARIANTS)?;
    let mesh = |leaves: &Part| {
        textured_mesh_with(
            &Part::default(),
            leaves,
            atlas::PLANT_SKIN + grown.skin,
            TRANSLUCENCY,
            None,
            LEAF_ROUGHNESS,
        )
    };
    let [near, mid, far] = &grown.levels;
    Ok(TreeModel {
        near: mesh(near)?,
        mid: mesh(mid)?,
        far: mesh(far)?,
        height: grown.height,
        trunk_radius: grown.stalk,
        crown_radius: grown.reach,
    })
}

struct Grown {
    skin: u32,
    height: f32,
    reach: f32,
    stalk: f32,
    levels: [Part; 3],
}

/// The built-in file, unpacked once.
fn file() -> EngineResult<&'static [u8]> {
    static FILE: OnceLock<Result<Vec<u8>, String>> = OnceLock::new();
    FILE.get_or_init(|| {
        let mut out = Vec::new();
        flate2::read::ZlibDecoder::new(&include_bytes!("../../assets/plants/jungle.bin")[..])
            .read_to_end(&mut out)
            .map_err(|e| e.to_string())?;
        Ok(out)
    })
    .as_deref()
    .map_err(|e| damaged(e))
}

fn damaged(why: &str) -> EngineError {
    EngineError::InvalidValue(format!("the built-in jungle plants cannot be read: {why}"))
}

/// Walks the file from its start.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> EngineResult<&'a [u8]> {
        let (head, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| damaged("it ends early"))?;
        self.0 = rest;
        Ok(head)
    }
    fn u32(&mut self) -> EngineResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> EngineResult<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn vec3(&mut self) -> EngineResult<Vec3> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
    /// `n` rows of `W` numbers 0 to 1, stored as planes of one or two bytes.
    fn planes<const W: usize>(&mut self, n: usize, bytes: usize) -> EngineResult<Vec<[f32; W]>> {
        let b = self.take(n * W * bytes)?;
        Ok((0..n)
            .map(|i| {
                std::array::from_fn(|k| {
                    let at = |y: usize| b[(k * bytes + y) * n + i] as f32;
                    match bytes {
                        1 => at(0) / 255.0,
                        _ => (at(0) + at(1) * 256.0) / 65535.0,
                    }
                })
            })
            .collect())
    }
    /// One level: how `level` and `planes` in `tools/plants/grow.mjs` write it.
    fn part(&mut self, skin: u32) -> EngineResult<Part> {
        let (n, tris) = (self.u32()? as usize, self.u32()? as usize);
        let (lo, size) = (self.vec3()?, self.vec3()?);
        let places = self.planes::<3>(n, 2)?;
        let normals = self.planes::<3>(n, 1)?;
        let colors = self.planes::<3>(n, 1)?;
        let uvs = self.planes::<2>(n, 2)?;
        let live = self.planes::<3>(n, 1)?;
        let corners = self.planes::<1>(tris * 3, 2)?;
        let cell = atlas::PLANT_SKIN + skin;
        let verts = (0..n)
            .map(|i| VegVertex {
                p: lo + Vec3::from(places[i]) * size,
                n: (Vec3::from(normals[i]) * 2.0 - 1.0).normalize_or(Vec3::Y),
                uv: [
                    ((cell % 4) as f32 + uvs[i][0]) / 4.0,
                    ((cell / 4) as f32 + uvs[i][1]) / atlas::LEAF_ROWS as f32,
                ],
                wind: live[i][0],
                tint: live[i][1],
                occ: live[i][2],
                color: colors[i].map(|c| c * c),
                autumn: [0.0; 3],
                kind: 0.0,
                deciduous: 0.0,
            })
            .collect();
        let corner = |i: usize| (corners[i][0] * 65535.0).round() as u32;
        let tris = (0..tris).map(|t| [corner(t * 3), corner(t * 3 + 1), corner(t * 3 + 2)]);
        Ok(Part {
            verts,
            tris: tris.collect(),
        })
    }
}

fn read(kind: u32, variant: u32) -> EngineResult<Grown> {
    let mut r = Reader(file()?);
    if [r.u32()?, r.u32()?, r.u32()?] != [JunglePlant::ALL.len() as u32, VARIANTS, LEVELS] {
        return Err(damaged("other plants than the program knows"));
    }
    for _ in 0..kind * VARIANTS + variant {
        r.take(16)?;
        for _ in 0..LEVELS {
            let (n, tris) = (r.u32()? as usize, r.u32()? as usize);
            r.take(24 + n * (6 + 3 + 3 + 4 + 3) + tris * 6)?;
        }
    }
    let skin = r.u32()?;
    Ok(Grown {
        skin,
        height: r.f32()?,
        reach: r.f32()?,
        stalk: r.f32()?,
        levels: [r.part(skin)?, r.part(skin)?, r.part(skin)?],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn every_jungle_plant_grows_from_the_ground_in_three_lighter_levels() {
        for kind in JunglePlant::ALL {
            for variant in 0..VARIANTS {
                let m = jungle_plant_model(kind, variant).unwrap();
                let tris = [&m.near, &m.mid, &m.far].map(|m| m.triangle_count());
                assert!(
                    tris[0] > 2 * tris[1] && tris[1] > tris[2],
                    "{kind:?}: {tris:?}"
                );
                assert!(tris[2] < 1500, "{kind:?} is heavy from afar: {tris:?}");
                for mesh in [&m.near, &m.mid, &m.far] {
                    let (lo, hi) = mesh.bounds().unwrap();
                    assert!(lo.y.abs() < 0.12 * m.height, "{kind:?} stands at {}", lo.y);
                    assert!(hi.y > 0.8 * m.height, "{kind:?}: a level lost its top");
                }
                assert!((0.4..5.5).contains(&m.height), "{kind:?}: {} m", m.height);
                assert_eq!(
                    m.trunk_radius > 0.1,
                    kind == JunglePlant::Banana,
                    "{kind:?}"
                );
            }
        }
    }
}
