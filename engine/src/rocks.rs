//! Procedural rocks, ported from AssetGenerator's rocks package: boulders,
//! blocks, slabs and spires.
//!
//! Blocks, slabs and spires are broken rock: cut from planes, with flat
//! faces, sharp chipped edges and beds that stand out of their sides
//! (`rocks/broken.rs`). A boulder is the worn exception, an icosphere pressed
//! to its shape and split by a few planes, roughened by noise. A rock's foot is
//! flat at `y = 0`, its middle at the origin, so it sits on the ground where it
//! is placed. Rocks are about 2 m across; scale them with the instance transform.
//!
//! The same `(shape, seed)` gives the same rock at every detail, so
//! [`rock_model`] returns three LOD meshes for
//! [`crate::world::World::spawn_lod`]. Rocks are textured with a
//! [`crate::texgen`] layer (weathered rock, or banded strata for slabs and
//! spires) projected triplanar, so the texture follows the rock however it is
//! placed. Vertex colours darken the cut corners and the foot, and vary the
//! tint a little from rock to rock.
//!
//! ```no_run
//! use engine::rocks::{rock_model, RockShape};
//! # fn demo(world: &mut engine::World) -> engine::EngineResult<()> {
//! let rock = rock_model(RockShape::Boulder, 7)?;
//! world.spawn_lod(rock.lod_levels())?;
//! # Ok(()) }
//! ```

mod broken;

use glam::Vec3;

use crate::color::Color;
use crate::error::EngineResult;
use crate::lod::LodLevel;
use crate::mesh::{Mesh, SurfaceMaterial};
use crate::texgen::{natural_layer, NaturalLayer};
use crate::vegetation::rng::{noise3, Rng};

/// The four kinds of rock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RockShape {
    /// Rounded, lumpy, a few broad faces.
    Boulder,
    /// Boxy and many-faced, as broken off a cliff.
    Block,
    /// Flat and wide, split along level strata.
    Slab,
    /// Tall and narrow, upright faces.
    Spire,
}

impl RockShape {
    pub const ALL: [RockShape; 4] = [Self::Boulder, Self::Block, Self::Slab, Self::Spire];

    pub fn name(self) -> &'static str {
        match self {
            Self::Boulder => "boulder",
            Self::Block => "block",
            Self::Slab => "slab",
            Self::Spire => "spire",
        }
    }

    /// The texture a rock of this shape wears by default.
    pub fn default_texture(self) -> NaturalLayer {
        match self {
            Self::Boulder | Self::Block => NaturalLayer::RockFace,
            Self::Slab | Self::Spire => NaturalLayer::CliffStrata,
        }
    }
}

/// How a boulder is worn.
const WORN: Rule = Rule {
    size: [1.05, 0.8, 0.9],
    cuts: (3, 5),
    keep: (0.7, 0.88),
    rough: 0.07,
    buried: 0.25,
    exponent: 2.6,
};

struct Rule {
    /// Half sizes before the cuts (m).
    size: [f32; 3],
    /// How many planes cut it.
    cuts: (u32, u32),
    /// Share of the radius each cut leaves standing (lower cuts deeper).
    keep: (f32, f32),
    /// Noise roughness (share of the size).
    rough: f32,
    /// Share of the height below the ground.
    buried: f32,
    /// Norm exponent: 2 round, 4 a rounded box.
    exponent: f32,
}

/// One rock mesh with its size.
#[derive(Clone, Debug)]
pub struct RockMesh {
    pub mesh: Mesh,
    /// Farthest any point near the ground lies from the middle (m): what a walker goes round.
    pub foot: f32,
    /// Top above the ground (m).
    pub height: f32,
    /// Bounding sphere radius round `(0, height / 2, 0)`.
    pub radius: f32,
}

/// A rock at three detail levels.
#[derive(Clone, Debug)]
pub struct RockModel {
    /// 1280 triangles, broken rock about 1500.
    pub near: Mesh,
    /// 320 triangles, broken rock about 500.
    pub mid: Mesh,
    /// 80 triangles, broken rock about 50, without its small chips.
    pub far: Mesh,
    pub foot: f32,
    pub height: f32,
    pub radius: f32,
}

impl RockModel {
    /// What stops a walker at this rock placed at `place` (its scale,
    /// stretch and yaw count): a round post for a rock about as wide as
    /// long, a box for a slab, a little inside the rock's outline so nobody
    /// bumps into air, with a flat top one can stand on (see
    /// [`crate::solids`]).
    pub fn solid(&self, place: &crate::place::Place) -> crate::solids::Solid {
        rock_solid(self.foot, self.height, place)
    }

    /// The rock's true shape for whoever has a body
    /// ([`Tile::add_hull`](crate::stream::Tile::add_hull)): sunk in the
    /// ground, it is met where it shows. Make it once per rock.
    pub fn hull(&self) -> EngineResult<crate::solids::hull::SolidHull> {
        crate::solids::hull::SolidHull::new(&self.mid.build())
    }

    /// LOD levels for [`crate::world::World::spawn_lod`] at the rock's
    /// natural 2 m size: 25 m, 70 m, 400 m (multiply by `scale` when the rock
    /// is placed larger or smaller).
    pub fn lod_levels(&self) -> Vec<LodLevel> {
        self.lod_levels_scaled(1.0)
    }

    /// LOD levels for a rock placed at `scale` times its natural size.
    pub fn lod_levels_scaled(&self, scale: f32) -> Vec<LodLevel> {
        let k = scale.max(0.05);
        vec![
            LodLevel::new(self.near.clone(), 25.0 * k),
            LodLevel::new(self.mid.clone(), 70.0 * k),
            LodLevel::new(self.far.clone(), 400.0 * k),
        ]
    }
}

/// The rock of `shape` and `seed` at three detail levels, in its
/// [`RockShape::default_texture`].
pub fn rock_model(shape: RockShape, seed: u32) -> EngineResult<RockModel> {
    rock_model_with(shape, seed, Some(shape.default_texture()))
}

/// The rock of `shape` and `seed` in `texture` (`None`: plain grey stone).
pub fn rock_model_with(
    shape: RockShape,
    seed: u32,
    texture: Option<NaturalLayer>,
) -> EngineResult<RockModel> {
    let near = rock_mesh(shape, seed, 2, texture)?;
    let mid = rock_mesh(shape, seed, 1, texture)?;
    let far = rock_mesh(shape, seed, 0, texture)?;
    Ok(RockModel {
        near: near.mesh,
        mid: mid.mesh,
        far: far.mesh,
        foot: near.foot,
        height: near.height,
        radius: near.radius,
    })
}

/// The rock of `shape` and `seed` at `detail` (0..=4; a boulder has 80, 320,
/// 1280, 5120, 20480 triangles, broken rock about as many), in `texture`
/// (`None`: plain grey stone).
pub fn rock_mesh(
    shape: RockShape,
    seed: u32,
    detail: u32,
    texture: Option<NaturalLayer>,
) -> EngineResult<RockMesh> {
    let g = generate(shape, seed, detail.min(4));
    // A texture carries the stone's colour; plain rocks get a grey.
    let base = if texture.is_some() { 1.0 } else { 0.235 };
    let mut mesh = Mesh::new();
    let mut ids = Vec::with_capacity(g.pos.len());
    for i in 0..g.pos.len() {
        let id = mesh.add_point(g.pos[i])?;
        mesh.set_point_normal(id, g.normals[i])?;
        let k = base * g.ao[i];
        mesh.set_point_color(
            id,
            Color {
                r: g.tint[0] * k,
                g: g.tint[1] * k,
                b: g.tint[2] * k,
                a: 1.0,
            },
        )?;
        ids.push(id);
    }
    for t in &g.tris {
        mesh.add_triangle(ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize])?;
    }
    let mut material = SurfaceMaterial::STONE.with_seed(17.0 + (seed % 997) as f32);
    if shape == RockShape::Boulder {
        material.strata_strength = 0.1;
    }
    mesh.set_surface_material(material);
    if let Some(layer) = texture {
        let layer = natural_layer(layer);
        // A little finer than the layer's own tile, to suit a 2 m rock.
        layer.apply_scaled(&mut mesh, layer.tile_metres * 0.6)?;
    }
    Ok(RockMesh {
        mesh,
        foot: g.foot,
        height: g.height,
        radius: g.radius,
    })
}

struct Generated {
    pos: Vec<Vec3>,
    normals: Vec<Vec3>,
    ao: Vec<f32>,
    tris: Vec<[u32; 3]>,
    tint: [f32; 3],
    foot: f32,
    height: f32,
    radius: f32,
}

fn fbm3(seed: u32, p: Vec3, octaves: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut f) = (0.0, 1.0, 0.0, 1.0);
    for o in 0..octaves {
        let off = Vec3::new(17.31, -9.17, 5.71) * o as f32;
        sum += amp * noise3(seed.wrapping_add(o), p * f + off);
        norm += amp;
        amp *= 0.5;
        f *= 2.0;
    }
    sum / norm
}

fn generate(shape: RockShape, seed: u32, detail: u32) -> Generated {
    let mut rng = Rng::from(&["rock", shape.name()], seed);
    let nseed = (rng.float() * 4_294_967_000.0) as u32;
    if shape == RockShape::Boulder {
        return worn(rng, nseed, detail);
    }
    let tint = tint(&mut rng);
    let broken::Broken { pos, normals, tris } = broken::broken(shape, &mut rng, nseed, detail);
    let cut_depth = vec![0.0; pos.len()];
    finished(pos, normals, tris, &cut_depth, tint)
}

/// A tint per rock: a little warmer or cooler, lighter or darker.
fn tint(rng: &mut Rng) -> [f32; 3] {
    let warm = rng.range(-1.0, 1.0);
    let light = rng.range(0.85, 1.15);
    [
        (1.06 + 0.08 * warm) * light,
        light,
        (0.92 - 0.08 * warm) * light,
    ]
}

/// A boulder, worn round.
fn worn(mut rng: Rng, nseed: u32, detail: u32) -> Generated {
    let rule = WORN;
    let (verts, tris) = icosphere(detail);
    let s = Vec3::new(
        rule.size[0] * rng.range(0.85, 1.15),
        rule.size[1] * rng.range(0.85, 1.15),
        rule.size[2] * rng.range(0.85, 1.15),
    );
    // Cutting planes: unit normal and the share of the radius left standing.
    let mut cuts = Vec::new();
    for _ in 0..rng.int(rule.cuts.0, rule.cuts.1) {
        let (nx, mut ny, nz) = (
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        // The foot is never cut (the ground does that).
        if ny < -0.5 {
            ny = -ny;
        }
        let n = Vec3::new(nx, ny, nz).try_normalize().unwrap_or(Vec3::Y);
        cuts.push((n, rng.range(rule.keep.0, rule.keep.1)));
    }
    let tint = tint(&mut rng);

    let m = rule.exponent;
    let mut pos = Vec::with_capacity(verts.len());
    let mut cut_depth = vec![0.0f32; verts.len()];
    for (i, d) in verts.iter().enumerate() {
        // Noise on the unit sphere, so every detail samples the same field.
        let lump = 1.0
            + rule.rough
                * (fbm3(nseed, *d * 1.7, 3) * 2.0
                    + fbm3(nseed ^ 0x5bd1, *d * 5.3 + Vec3::X * 7.0, 2) * 0.6);
        // Onto a rounded box (the unit sphere of the norm), then to size.
        let k = (d.x.abs().powf(m) + d.y.abs().powf(m) + d.z.abs().powf(m)).powf(-1.0 / m);
        let mut p = *d * k * s * lump;
        for (n, keep) in &cuts {
            let reach = (*n * s).length() * keep;
            let over = p.dot(*n) - reach;
            if over > 0.0 {
                // Not quite flat: a little of the lump stays on the face.
                p -= *n * (over * 0.92);
                cut_depth[i] = cut_depth[i].max(over);
            }
        }
        pos.push(p);
    }
    // The foot: press everything below the ground line flat, then lift the
    // rock so it sits at y = 0.
    let (lo, hi) = pos.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
        (lo.min(p.y), hi.max(p.y))
    });
    let ground = lo + (hi - lo) * rule.buried;
    for p in &mut pos {
        p.y = p.y.max(ground - (ground - p.y) * 0.1) - ground;
    }
    let normals = vertex_normals(&pos, &tris);
    finished(pos, normals, tris, &cut_depth, tint)
}

/// How far a rock reaches from its middle within a step of the ground:
/// its points there, and where its edges leave that height (a coarse rock
/// has no points near it).
fn foot(pos: &[Vec3], tris: &[[u32; 3]]) -> f32 {
    const STEP_M: f32 = 0.3;
    let reach = |p: Vec3| Vec3::new(p.x, 0.0, p.z).length();
    let mut foot = 0.0f32;
    for t in tris {
        let [a, b, c] = t.map(|i| pos[i as usize]);
        for (a, b) in [(a, b), (b, c), (c, a)] {
            if a.y < STEP_M {
                foot = foot.max(reach(a));
            }
            if (a.y < STEP_M) != (b.y < STEP_M) {
                foot = foot.max(reach(a.lerp(b, (STEP_M - a.y) / (b.y - a.y))));
            }
        }
    }
    foot
}

/// A rock's measures and the dark of its foot and its corners.
fn finished(
    pos: Vec<Vec3>,
    normals: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    cut_depth: &[f32],
    tint: [f32; 3],
) -> Generated {
    let height = pos.iter().fold(0.0f32, |h, p| h.max(p.y));
    let foot = foot(&pos, &tris);
    let centre = Vec3::new(0.0, height * 0.5, 0.0);
    let radius = pos
        .iter()
        .fold(0.0f32, |r, p| r.max((*p - centre).length()));
    // Occlusion: darker toward the foot and in the cut corners.
    let ao = pos
        .iter()
        .zip(&normals)
        .zip(cut_depth)
        .map(|((p, n), cut)| {
            let up = (p.y / (height * 0.5).max(0.3)).clamp(0.0, 1.0);
            ((0.5 + 0.5 * up) * (1.0 - 0.25 * (cut * 1.5).min(1.0)) * (0.85 + 0.15 * n.y.max(0.0)))
                .clamp(0.25, 1.0)
        })
        .collect();
    Generated {
        pos,
        normals,
        ao,
        tris,
        tint,
        foot,
        height,
        radius,
    }
}

/// A unit icosphere subdivided `levels` times.
fn icosphere(levels: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let t = (1.0 + 5f32.sqrt()) / 2.0;
    let mut verts: Vec<Vec3> = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ]
    .iter()
    .map(|v| Vec3::from_array(*v).normalize())
    .collect();
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..levels {
        let mut mid = crate::fast_map::HashMap::default();
        let mut midpoint = |a: u32, b: u32, verts: &mut Vec<Vec3>| {
            let key = (a.min(b), a.max(b));
            *mid.entry(key).or_insert_with(|| {
                verts.push((verts[a as usize] + verts[b as usize]).normalize());
                verts.len() as u32 - 1
            })
        };
        let mut next = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let ab = midpoint(a, b, &mut verts);
            let bc = midpoint(b, c, &mut verts);
            let ca = midpoint(c, a, &mut verts);
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }
    (verts, faces)
}

/// Smooth normals: each vertex the area-weighted sum of its triangles' normals.
fn vertex_normals(pos: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut out = vec![Vec3::ZERO; pos.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| pos[i as usize]);
        let n = (b - a).cross(c - a);
        for i in t {
            out[*i as usize] += n;
        }
    }
    out.iter()
        .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
        .collect()
}

/// The solid of a rock with `foot` and `height` (see [`RockModel`]) at `place`.
pub fn rock_solid(foot: f32, height: f32, place: &crate::place::Place) -> crate::solids::Solid {
    use crate::solids::Solid;
    let (wx, wz) = (
        foot * place.scale * place.stretch.x.abs(),
        foot * place.scale * place.stretch.z.abs(),
    );
    // Rounded shoulders: the solid is lower and narrower than the outline.
    let tall = height * place.scale * place.stretch.y.abs() * 0.8;
    let below = 0.5;
    let p = place.position;
    if (wx - wz).abs() <= 0.25 * wx.max(wz) {
        Solid::post(p - Vec3::Y * below, (wx + wz) * 0.5 * 0.8, tall + below)
    } else {
        Solid::cuboid(
            p + Vec3::Y * (tall - below) * 0.5,
            Vec3::new(wx * 0.7, (tall + below) * 0.5, wz * 0.7),
            place.yaw_degrees,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shape_sits_on_its_foot_with_outward_normals() {
        for shape in RockShape::ALL {
            for seed in [1, 2] {
                let g = generate(shape, seed, 1);
                let lowest = g.pos.iter().fold(f32::MAX, |m, p| m.min(p.y));
                assert!(lowest > -0.2 && lowest <= 0.0, "{shape:?} lowest {lowest}");
                let centre = Vec3::new(0.0, g.height * 0.5, 0.0);
                let outward = g
                    .pos
                    .iter()
                    .zip(&g.normals)
                    .filter(|(p, n)| (**p - centre).dot(**n) > 0.0)
                    .count();
                assert!(
                    outward as f32 > 0.9 * g.pos.len() as f32,
                    "{shape:?} normals"
                );
                assert!(g.foot > 0.3 && g.foot < 1.6, "{shape:?} foot {}", g.foot);
            }
        }
    }

    /// Broken rock is flat faces with sharp edges between them, never a
    /// moulded lump: nearly all of its skin looks the way its triangles do,
    /// and neighbouring faces stand at an angle.
    #[test]
    #[ignore = "full"]
    fn broken_rock_is_flat_faced_and_a_boulder_is_not() {
        let askew = |shape: RockShape, seed: u32| {
            let g = generate(shape, seed, 2);
            let (mut out, mut all) = (0.0, 0.0);
            for t in &g.tris {
                let [a, b, c] = t.map(|i| g.pos[i as usize]);
                let n = (b - a).cross(c - a);
                let flat = n.normalize_or_zero();
                let turned = t.iter().any(|&i| g.normals[i as usize].dot(flat) < 0.95);
                all += n.length();
                out += if turned { n.length() } else { 0.0 };
            }
            out / all
        };
        for seed in 0..4 {
            for shape in [RockShape::Block, RockShape::Slab, RockShape::Spire] {
                let share = askew(shape, seed);
                assert!(
                    share < 0.08,
                    "{shape:?} {seed}: {share} of it is shaded round"
                );
            }
        }
        assert!(askew(RockShape::Boulder, 1) > 0.08);
    }

    /// Every edge of a broken stone has two triangles, at every detail: the
    /// faces divide the edges they share alike.
    #[test]
    #[ignore = "full"]
    fn broken_rock_is_closed() {
        let spot = |p: Vec3| (p * 2.0e3).round().to_array().map(|v| v as i32);
        for (shape, detail) in [
            (RockShape::Block, 0),
            (RockShape::Slab, 1),
            (RockShape::Spire, 2),
        ] {
            let g = generate(shape, 5, detail);
            let mut open = crate::fast_map::HashMap::<_, i32>::default();
            for t in &g.tris {
                let p = t.map(|i| spot(g.pos[i as usize]));
                for (a, b) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
                    if a != b {
                        *open.entry((a.min(b), a.max(b))).or_default() +=
                            if a < b { 1 } else { -1 };
                    }
                }
            }
            let left = open.values().filter(|n| **n != 0).count();
            assert!(
                left * 50 < open.len(),
                "{shape:?}: {left} of {} edges open",
                open.len()
            );
        }
    }

    #[test]
    fn shapes_have_their_proportions() {
        for seed in 0..6 {
            let spire = generate(RockShape::Spire, seed, 0);
            assert!(spire.height > 1.4 * spire.foot);
            let slab = generate(RockShape::Slab, seed, 0);
            assert!(slab.height < slab.foot);
        }
    }

    #[test]
    #[ignore = "full"]
    fn same_seed_is_the_same_rock_at_every_detail() {
        for shape in RockShape::ALL {
            // Four times the triangles a step; broken rock starts whole.
            let first = u32::from(shape == RockShape::Boulder);
            let (a, b) = (generate(shape, 9, first), generate(shape, 9, 3));
            assert!((a.height - b.height).abs() < 0.12, "{shape:?} height");
            assert!((a.foot - b.foot).abs() < 0.15, "{shape:?} foot");
            assert!(b.tris.len() >= a.tris.len() * 16, "{shape:?} detail");
        }
        let m = rock_model(RockShape::Block, 4).expect("rock");
        assert!(m.near.face_count() > m.mid.face_count());
        assert!(m.mid.face_count() > m.far.face_count());
        assert!(crate::lod::LodSet::validate_levels(&m.lod_levels()).is_ok());
    }
}
