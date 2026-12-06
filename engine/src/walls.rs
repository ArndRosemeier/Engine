//! Dry-stone walls: field and road walls of stacked stones, built stone by
//! stone, with a coping of stones set on edge along the top.
//!
//! A wall section is a dark core (what shows in the joints) faced on both
//! sides with courses of rounded, slightly tilted stones that stand a few
//! centimetres proud of it, closed at both ends, and topped with upright
//! coping stones leaning one way. The faces slope in as the wall rises (the
//! batter of a real dry-stone wall), and the lower courses are bigger.
//!
//! The section runs along x, centred on the origin, its foot at `y = 0`
//! and its faces towards ±z. [`drystone_wall`] returns it at three details
//! for [`crate::world::World::spawn_lod`]: every stone rounded near by,
//! every stone a box at middle distance, and a plain sloped block far away.
//! Generate a few seeds and heights once and place them with
//! `set_lod_places`; stretching a section along x by a little is fine.
//!
//! ```no_run
//! use engine::prelude::*;
//! # fn demo(world: &mut World) -> EngineResult<()> {
//! let wall = drystone_wall(&WallSpec::default(), 3)?;
//! let id = world.spawn_lod(wall.lod_levels())?;
//! let places: Vec<Place> = (0..8).map(|i| Place::new(i as f32 * 2.5, 0.0, 0.0)).collect();
//! world.set_lod_places(id, &places)?;
//! # Ok(()) }
//! ```

use glam::{Mat3, Vec3};

use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::lod::LodLevel;
use crate::mesh::{Mesh, PointId, SurfaceMaterial};
use crate::texgen::{natural_layer, NaturalLayer};
use crate::vegetation::rng::{noise3, Rng};

/// The shape of one wall section (metres).
#[derive(Clone, Debug, PartialEq)]
pub struct WallSpec {
    /// Length along x.
    pub length: f32,
    /// Height from the foot to the top of the coping.
    pub height: f32,
    /// Thickness at the foot.
    pub base_width: f32,
    /// Thickness under the coping.
    pub top_width: f32,
    /// Course heights, from the top courses to the foot ones.
    pub course: [f32; 2],
    /// Height of the upright coping stones; 0 for a flat top of laid stones.
    pub coping: f32,
    /// Colour the stones are multiplied by (sRGB, white keeps the texture's own).
    pub tint: Color,
    /// How much the stones differ in brightness and hue, 0 to 1.
    pub variation: f32,
}

impl Default for WallSpec {
    /// A field wall of limestone: 2.5 m long, 1.2 m high, 0.75 m thick at
    /// the foot, coped.
    fn default() -> Self {
        Self {
            length: 2.5,
            height: 1.2,
            base_width: 0.75,
            top_width: 0.48,
            course: [0.11, 0.24],
            coping: 0.28,
            tint: Color::WHITE,
            variation: 0.35,
        }
    }
}

impl WallSpec {
    /// The same wall at another height.
    pub fn height(mut self, h: f32) -> Self {
        self.height = h;
        self
    }

    /// The same wall at another length.
    pub fn length(mut self, l: f32) -> Self {
        self.length = l;
        self
    }

    fn validate(&self) -> EngineResult<()> {
        let ok = self.length.is_finite()
            && self.length >= 0.5
            && self.height.is_finite()
            && self.height >= 0.3
            && self.base_width >= 0.2
            && self.top_width >= 0.15
            && self.top_width <= self.base_width * 1.5
            && self.course[0] >= 0.05
            && self.course[1] >= self.course[0]
            && self.coping >= 0.0
            && self.coping < self.height * 0.6
            && (0.0..=1.0).contains(&self.variation);
        if ok {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(format!(
                "bad dry-stone wall spec: {self:?}"
            )))
        }
    }

    /// Thickness at height `y`.
    fn width_at(&self, y: f32) -> f32 {
        let top = (self.height - self.coping).max(0.01);
        let t = (y / top).clamp(0.0, 1.0);
        self.base_width + (self.top_width - self.base_width) * t
    }
}

/// A wall section at three details.
#[derive(Clone, Debug)]
pub struct WallModel {
    /// Every stone rounded (about 50 triangles a stone).
    pub near: Mesh,
    /// Every stone a box.
    pub mid: Mesh,
    /// The core and the coping as plain blocks.
    pub far: Mesh,
    /// How many stones the section is built of.
    pub stones: usize,
    pub spec: WallSpec,
}

impl WallModel {
    /// LOD levels for [`crate::world::World::spawn_lod`]: stones rounded to
    /// 30 m, boxes to 90 m, a block to 800 m.
    pub fn lod_levels(&self) -> Vec<LodLevel> {
        self.lod_levels_at(30.0, 90.0, 800.0)
    }

    pub fn lod_levels_at(&self, near_m: f32, mid_m: f32, far_m: f32) -> Vec<LodLevel> {
        vec![
            LodLevel::new(self.near.clone(), near_m),
            LodLevel::new(self.mid.clone(), mid_m),
            LodLevel::new(self.far.clone(), far_m),
        ]
    }

    /// Every level, for setting a look on all of them at once.
    pub fn levels_mut(&mut self) -> [&mut Mesh; 3] {
        [&mut self.near, &mut self.mid, &mut self.far]
    }
}

/// A dry-stone wall section of `spec` and `seed`, in Engine's limestone
/// texture. The same spec and seed give the same wall.
pub fn drystone_wall(spec: &WallSpec, seed: u32) -> EngineResult<WallModel> {
    drystone_wall_with(spec, seed, Some(NaturalLayer::Limestone))
}

/// The wall in `texture` (`None`: untextured; give the meshes your own
/// texture with `TextureLayer::apply_scaled`, about a 1.5 m tile).
pub fn drystone_wall_with(
    spec: &WallSpec,
    seed: u32,
    texture: Option<NaturalLayer>,
) -> EngineResult<WallModel> {
    spec.validate()?;
    let stones = lay_stones(spec, seed);
    let mut near = Mesh::new();
    let mut mid = Mesh::new();
    for s in &stones {
        add_stone(&mut near, s, 2, spec)?;
        add_stone(&mut mid, s, 1, spec)?;
    }
    add_core(&mut near, spec, 0.05)?;
    add_core(&mut mid, spec, 0.05)?;
    let mut far = Mesh::new();
    add_far(&mut far, spec)?;
    let material = SurfaceMaterial {
        strata_strength: 0.05,
        ..SurfaceMaterial::STONE.with_seed(23.0 + (seed % 991) as f32)
    };
    for m in [&mut near, &mut mid, &mut far] {
        m.set_surface_material(material);
        if let Some(layer) = texture {
            natural_layer(layer).apply_scaled(m, 1.5)?;
        }
    }
    Ok(WallModel {
        near,
        mid,
        far,
        stones: stones.len(),
        spec: spec.clone(),
    })
}

/// One stone: a rounded box at `center`, turned by `rot`, of half sizes `half`.
struct Stone {
    center: Vec3,
    half: Vec3,
    rot: Mat3,
    /// Linear colour multiplier.
    tint: [f32; 3],
    /// Per-stone lumpiness seed.
    seed: f32,
}

impl Stone {
    /// Where the cube point `c` (each axis -1..1) lands on this stone, in
    /// the stone's own frame: a squarish block with flat, slightly lumpy
    /// faces, its eight corners pushed about so no two stones are alike.
    fn local(&self, c: Vec3, round: bool) -> Vec3 {
        let e = 7.0f32;
        let q = if round {
            let r = (c.x.abs().powf(e) + c.y.abs().powf(e) + c.z.abs().powf(e)).powf(1.0 / e);
            c / r
        } else {
            c
        };
        // Trilinear blend of eight corner offsets (a share of the half size).
        let h = |i: u32| {
            let k = (self.seed * 1000.0) as u32 ^ i.wrapping_mul(0x9e37_79b9);
            let f = |s: u32| {
                crate::vegetation::rng::hash_to_float(crate::vegetation::rng::hash_u32(k ^ s)) * 2.0
                    - 1.0
            };
            Vec3::new(f(1), f(2) * 0.7, f(3) * 0.5)
        };
        let t = (q + Vec3::ONE) * 0.5;
        let mut off = Vec3::ZERO;
        for i in 0..8u32 {
            let w = |bit: u32, a: f32| if i & bit != 0 { a } else { 1.0 - a };
            off += h(i) * (w(1, t.x) * w(2, t.y) * w(4, t.z));
        }
        let bump = if round {
            noise3(self.seed as u32, q * 2.1) * 0.05
        } else {
            0.0
        };
        q * self.half * (1.0 + bump) + off * self.half * 0.22
    }
}

fn stone_tint(spec: &WallSpec, rng: &mut Rng) -> [f32; 3] {
    let v = spec.variation;
    let bright = 1.0 + rng.range(-0.45, 0.25) * v;
    // Some stones lean ochre, some cool grey.
    let warm = rng.range(-1.0, 1.0) * 0.12 * v;
    [
        spec.tint.r * bright * (1.0 + warm),
        spec.tint.g * bright * (1.0 + warm * 0.4),
        spec.tint.b * bright * (1.0 - warm),
    ]
}

fn tilt(rng: &mut Rng, deg: f32) -> Mat3 {
    let r = |rng: &mut Rng| rng.range(-deg, deg).to_radians();
    Mat3::from_rotation_y(r(rng)) * Mat3::from_rotation_x(r(rng)) * Mat3::from_rotation_z(r(rng))
}

/// Lay the courses on both faces and the ends, then the coping.
fn lay_stones(spec: &WallSpec, seed: u32) -> Vec<Stone> {
    let mut rng = Rng::from(&["drystone"], seed);
    let mut out = vec![];
    let half_l = spec.length * 0.5;
    let top = spec.height - spec.coping;
    let gap = 0.008;
    // Courses, bigger at the foot, the same on both faces.
    let mut courses = vec![];
    let mut y = 0.0;
    while y < top - 0.04 {
        let t = (y / top).clamp(0.0, 1.0);
        let big = spec.course[1] + (spec.course[0] - spec.course[1]) * t;
        let mut h = big * rng.range(0.6, 1.2);
        if top - (y + h) < spec.course[0] * 0.6 {
            h = top - y;
        }
        courses.push((y, h));
        y += h;
    }
    for side in [1.0f32, -1.0] {
        // Stones break joint: each course starts at a different offset.
        for (ci, &(y0, h)) in courses.iter().enumerate() {
            let yc = y0 + h * 0.5;
            let w = spec.width_at(yc);
            let mut x = -half_l - rng.range(0.0, 0.25);
            let mut k = 0;
            while x < half_l {
                let len = (h * rng.range(0.9, 2.3)).clamp(0.12, 0.55);
                let x1 = (x + len).min(half_l + 0.02);
                let x0 = x.max(-half_l - 0.02);
                if x1 - x0 > 0.06 {
                    // A through-stone now and then: across the whole wall,
                    // proud on both faces.
                    let through =
                        side > 0.0 && ci % 2 == 1 && ci + 1 < courses.len() && rng.chance(0.08);
                    let depth = if through {
                        w + 0.08
                    } else {
                        (w * rng.range(0.32, 0.48)).max(0.14)
                    };
                    let proud = rng.range(-0.005, 0.035);
                    let zc = if through {
                        0.0
                    } else {
                        side * (w * 0.5 + proud - depth * 0.5)
                    };
                    // Now and then two thin stones stacked in the course's place.
                    let split = !through && h > 0.12 && rng.chance(0.18);
                    let parts: &[(f32, f32)] = if split {
                        &[(0.0, 0.45), (0.45, 0.55)]
                    } else {
                        &[(0.0, 1.0)]
                    };
                    for &(from, share) in parts {
                        let ph = h * share;
                        let hh = (ph * 0.5 - gap) * rng.range(0.93, 1.02);
                        let len_k = if split { rng.range(0.6, 1.0) } else { 1.0 };
                        out.push(Stone {
                            center: Vec3::new(
                                (x0 + x1) * 0.5,
                                y0 + h * from + ph * 0.5 + rng.range(-0.01, 0.01),
                                zc,
                            ),
                            half: Vec3::new(((x1 - x0) * 0.5 - gap) * len_k, hh, depth * 0.5),
                            rot: tilt(&mut rng, 3.5),
                            tint: stone_tint(spec, &mut rng),
                            seed: rng.range(0.0, 100.0),
                        });
                    }
                }
                x += len;
                k += 1;
                if k > 64 {
                    break;
                }
            }
        }
    }
    // The ends: one or two stones across each course.
    for end in [-1.0f32, 1.0] {
        for &(y0, h) in &courses {
            let yc = y0 + h * 0.5;
            let w = spec.width_at(yc);
            let n = if w > 0.55 && rng.chance(0.6) { 2 } else { 1 };
            for i in 0..n {
                let part = w / n as f32;
                let zc = -w * 0.5 + part * (i as f32 + 0.5);
                let depth = rng.range(0.18, 0.3);
                out.push(Stone {
                    center: Vec3::new(
                        end * (half_l + rng.range(-0.01, 0.02) - depth * 0.5),
                        yc,
                        zc,
                    ),
                    half: Vec3::new(depth * 0.5, h * 0.5 - gap, part * 0.5 - gap),
                    rot: tilt(&mut rng, 3.0),
                    tint: stone_tint(spec, &mut rng),
                    seed: rng.range(0.0, 100.0),
                });
            }
        }
    }
    // Coping: stones on edge, leaning one way, packed tight; or a laid top.
    let wt = spec.top_width;
    if spec.coping > 0.0 {
        let lean = rng.sign() * rng.range(4.0, 12.0);
        let mut x = -half_l + rng.range(0.0, 0.05);
        let mut k = 0;
        while x < half_l {
            let thick = rng.range(0.055, 0.13);
            let tall = spec.coping * rng.range(0.75, 1.12);
            let across = wt * rng.range(1.0, 1.18);
            out.push(Stone {
                center: Vec3::new(x + thick * 0.5, top + tall * 0.45, rng.range(-0.03, 0.03)),
                half: Vec3::new(thick * 0.5, tall * 0.5, across * 0.5),
                rot: Mat3::from_rotation_z((lean + rng.range(-5.0, 5.0)).to_radians())
                    * tilt(&mut rng, 4.0),
                tint: stone_tint(spec, &mut rng),
                seed: rng.range(0.0, 100.0),
            });
            x += thick + rng.range(0.004, 0.025);
            k += 1;
            if k > 200 {
                break;
            }
        }
    } else {
        let mut x = -half_l;
        while x < half_l {
            let len = rng.range(0.3, 0.6).min(half_l - x + 0.02);
            out.push(Stone {
                center: Vec3::new(x + len * 0.5, top + 0.05, 0.0),
                half: Vec3::new(len * 0.5 - gap, 0.05, wt * 0.55),
                rot: tilt(&mut rng, 2.5),
                tint: stone_tint(spec, &mut rng),
                seed: rng.range(0.0, 100.0),
            });
            x += len;
        }
    }
    out
}

/// A stone: each face a `n` x `n` grid laid on [`Stone::local`]. `n` = 1
/// gives a plain (but still irregular) box.
fn add_stone(mesh: &mut Mesh, s: &Stone, n: u32, spec: &WallSpec) -> EngineResult<()> {
    // (normal, u, v) with u x v = normal, so the grid winds counter-clockwise from outside.
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (-Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, Vec3::Y, Vec3::X),
    ];
    let round = n > 1;
    let top = spec.height - spec.coping;
    let faced = s.center.z.abs() > 0.05;
    for (normal, u, v) in faces {
        // Faces turned into the core are never seen.
        let facing = s.rot * normal;
        if round && faced && -s.center.z.signum() * facing.z > 0.9 {
            continue;
        }
        let mut ids: Vec<PointId> = Vec::with_capacity(((n + 1) * (n + 1)) as usize);
        for j in 0..=n {
            for i in 0..=n {
                let a = i as f32 / n as f32 * 2.0 - 1.0;
                let b = j as f32 / n as f32 * 2.0 - 1.0;
                let c = normal + u * a + v * b;
                let p = s.local(c, round);
                let nrm = if round {
                    // Normal from the shape itself (central differences on the face).
                    let d = 0.04;
                    let du = s.local(c + u * d, round) - s.local(c - u * d, round);
                    let dv = s.local(c + v * d, round) - s.local(c - v * d, round);
                    du.cross(dv).normalize_or(normal)
                } else {
                    let p0 = s.local(normal - u - v, false);
                    let du = s.local(normal + u - v, false) - p0;
                    let dv = s.local(normal - u + v, false) - p0;
                    du.cross(dv).normalize_or(normal)
                };
                let world = s.center + s.rot * p;
                let wn = (s.rot * nrm).normalize();
                let id = mesh.add_point(world)?;
                mesh.set_point_normal(id, wn)?;
                // Dark where the stone turns down or into the joints, and near the foot.
                let down = (-wn.y).max(0.0);
                let into = if faced {
                    (-s.center.z.signum() * wn.z).max(0.0)
                } else {
                    0.0
                };
                let foot = (world.y / top.max(0.1) * 4.0).clamp(0.0, 1.0);
                let ao = (1.0 - 0.45 * down - 0.4 * into) * (0.8 + 0.2 * foot);
                mesh.set_point_color(
                    id,
                    Color {
                        r: s.tint[0] * ao,
                        g: s.tint[1] * ao,
                        b: s.tint[2] * ao,
                        a: 1.0,
                    },
                )?;
                ids.push(id);
            }
        }
        let w = (n + 1) as usize;
        for j in 0..n as usize {
            for i in 0..n as usize {
                let k = j * w + i;
                let (a, b, c, d) = (ids[k], ids[k + 1], ids[k + w + 1], ids[k + w]);
                mesh.add_triangle(a, b, c)?;
                mesh.add_triangle(a, c, d)?;
            }
        }
    }
    Ok(())
}

fn add_quad(mesh: &mut Mesh, p: [Vec3; 4], color: Color) -> EngineResult<()> {
    let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
    let mut ids = [None; 4];
    for (i, q) in p.iter().enumerate() {
        let id = mesh.add_point(*q)?;
        mesh.set_point_normal(id, n)?;
        mesh.set_point_color(id, color)?;
        ids[i] = Some(id);
    }
    let [a, b, c, d] = ids.map(|i| i.expect("set above"));
    mesh.add_triangle(a, b, c)?;
    mesh.add_triangle(a, c, d)
}

/// A sloped block from y0 to y1, `inset` inside the faces, open at the foot.
fn add_block(
    mesh: &mut Mesh,
    y0: f32,
    y1: f32,
    w0: f32,
    w1: f32,
    half_l: f32,
    color: Color,
) -> EngineResult<()> {
    let c = Vec3::new;
    let (a0, a1) = (w0 * 0.5, w1 * 0.5);
    // +z face, -z face, top, the two ends; all counter-clockwise from outside.
    add_quad(
        mesh,
        [
            c(-half_l, y0, a0),
            c(half_l, y0, a0),
            c(half_l, y1, a1),
            c(-half_l, y1, a1),
        ],
        color,
    )?;
    add_quad(
        mesh,
        [
            c(half_l, y0, -a0),
            c(-half_l, y0, -a0),
            c(-half_l, y1, -a1),
            c(half_l, y1, -a1),
        ],
        color,
    )?;
    add_quad(
        mesh,
        [
            c(-half_l, y1, a1),
            c(half_l, y1, a1),
            c(half_l, y1, -a1),
            c(-half_l, y1, -a1),
        ],
        color,
    )?;
    add_quad(
        mesh,
        [
            c(half_l, y0, a0),
            c(half_l, y0, -a0),
            c(half_l, y1, -a1),
            c(half_l, y1, a1),
        ],
        color,
    )?;
    add_quad(
        mesh,
        [
            c(-half_l, y0, -a0),
            c(-half_l, y0, a0),
            c(-half_l, y1, a1),
            c(-half_l, y1, -a1),
        ],
        color,
    )
}

/// The hearting behind the face stones: dark, so the joints read deep.
fn add_core(mesh: &mut Mesh, spec: &WallSpec, inset: f32) -> EngineResult<()> {
    let top = spec.height - spec.coping;
    let dark = Color {
        r: 0.16 * spec.tint.r,
        g: 0.15 * spec.tint.g,
        b: 0.14 * spec.tint.b,
        a: 1.0,
    };
    let half_l = spec.length * 0.5 - inset * 0.5;
    add_block(
        mesh,
        0.0,
        top + 0.02,
        spec.base_width - 2.0 * inset,
        spec.top_width - 2.0 * inset,
        half_l,
        dark,
    )
}

/// Far away: the wall as a sloped block and the coping as a lid, stone-grey.
fn add_far(mesh: &mut Mesh, spec: &WallSpec) -> EngineResult<()> {
    let top = spec.height - spec.coping;
    let body = Color {
        r: 0.4 * spec.tint.r,
        g: 0.39 * spec.tint.g,
        b: 0.36 * spec.tint.b,
        a: 1.0,
    };
    let half_l = spec.length * 0.5;
    add_block(
        mesh,
        0.0,
        top,
        spec.base_width,
        spec.top_width,
        half_l,
        body,
    )?;
    if spec.coping > 0.0 {
        let w = spec.top_width * 1.08;
        add_block(
            mesh,
            top,
            spec.height * 0.995 - spec.coping * 0.08,
            w,
            w * 0.9,
            half_l,
            body,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn wall_is_stones_and_same_for_same_seed() {
        let spec = WallSpec::default();
        let a = drystone_wall_with(&spec, 4, None).unwrap();
        let b = drystone_wall_with(&spec, 4, None).unwrap();
        assert!(a.stones > 60, "{} stones", a.stones);
        assert_eq!(a.near.face_count(), b.near.face_count());
        assert!(a.near.face_count() > a.mid.face_count());
        assert!(a.mid.face_count() > a.far.face_count());
        // Nothing pokes out of the wall's footprint by more than a hand.
        let (lo, hi) = a.near.bounds().unwrap();
        assert!(lo.y > -0.05 && hi.y < spec.height + 0.08, "{lo} {hi}");
        assert!(hi.z < spec.base_width * 0.5 + 0.12, "{hi}");
        assert!(WallSpec::default().height(0.1).validate().is_err());
    }
}
