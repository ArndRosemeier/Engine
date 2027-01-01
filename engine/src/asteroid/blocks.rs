//! The blocks and stones that lie on an asteroid: each a body of its own with
//! flat, broken sides, the same at every level of detail.

use super::shape::any_way;
use super::{Asteroid, Look};
use crate::error::EngineResult;
use crate::mesh::Mesh;
use crate::rng::{lowbias32, unit_of_u32, SplitMix64};
use glam::{IVec3, Quat, Vec3};

/// Forms a block can have.
const FORMS: usize = 14;

/// A block of radius about 1: points and triangles, from many to few.
#[derive(Clone, Debug)]
pub(super) struct Form {
    levels: [Flat; 3],
}

/// Triangles with their own normals, so edges stay sharp.
#[derive(Clone, Debug, Default)]
struct Flat {
    points: Vec<Vec3>,
    normals: Vec<Vec3>,
}

/// The planes that cut a block out of a ball.
fn cuts(rng: &mut SplitMix64) -> Vec<(Vec3, f32)> {
    // Three pairs of joints, not quite square, then broken corners.
    let turn = Quat::from_axis_angle(any_way(rng), rng.range(0.0, 3.0));
    let size = Vec3::new(
        rng.range(0.75, 1.0),
        rng.range(0.5, 0.8),
        rng.range(0.55, 0.95),
    );
    let mut all = Vec::new();
    for (axis, half) in [(Vec3::X, size.x), (Vec3::Y, size.y), (Vec3::Z, size.z)] {
        for side in [-1.0, 1.0] {
            let out = (turn * axis * side + any_way(rng) * 0.28).normalize();
            all.push((out, half * rng.range(0.7, 1.0)));
        }
    }
    for _ in 0..rng.int(5, 9) {
        all.push((any_way(rng), rng.range(0.62, 0.95)));
    }
    all
}

/// The ball's points pulled in to the cuts, on a cube's grid of `n` a side.
/// `rough` roughs up the faces; `worn`: edges are blunt and chipped, which a
/// grid fine enough to show it needs, or they come out as saws.
fn carve(cuts: &[(Vec3, f32)], n: usize, rough: f32, worn: bool, seed: u32) -> Flat {
    let point = |way: Vec3| {
        let way = way.normalize();
        let (mut far, mut next) = (1.15f32, 1.15f32);
        for (out, at) in cuts {
            let c = way.dot(*out);
            if c > 0.05 {
                let d = at / c;
                next = next.min(d.max(far));
                far = far.min(d);
            }
        }
        if worn {
            let edge = (-(next - far) / 0.035).exp();
            let q = (way * far).as_dvec3();
            let chip = crate::globe::noise::noise(q * 6.3, seed ^ 3)
                + crate::globe::noise::noise(q * 14.0, seed ^ 7) * 0.5;
            far -= edge * (0.016 + 0.022 * chip.max(0.0));
        }
        let p = way * far;
        let bumps = if rough > 0.0 {
            let q = p.as_dvec3();
            crate::globe::noise::noise(q * 2.3, seed) * 0.6
                + crate::globe::noise::noise(q * 5.1, seed ^ 5) * 0.3
                + crate::globe::noise::noise(q * 11.0, seed ^ 9) * 0.16
        } else {
            0.0
        };
        p * (1.0 + bumps * rough)
    };
    let mut flat = Flat::default();
    let mut triangle = |a: Vec3, b: Vec3, c: Vec3| {
        let out = (b - a).cross(c - a);
        if out.length_squared() < 1e-12 {
            return;
        }
        flat.points.extend([a, b, c]);
        flat.normals.extend([out.normalize(); 3]);
    };
    for face in 0..6 {
        let side = if face % 2 == 0 { 1.0 } else { -1.0 };
        let (w, u, v) = match face / 2 {
            0 => (Vec3::X, Vec3::Y, Vec3::Z),
            1 => (Vec3::Y, Vec3::Z, Vec3::X),
            _ => (Vec3::Z, Vec3::X, Vec3::Y),
        };
        let u = u * side;
        let at = |i: usize, j: usize| {
            let t = |i: usize| (i as f32 / n as f32 * 2.0 - 1.0) * 0.999;
            // Evenly over the ball.
            let (a, b) = (t(i), t(j));
            let warp = |x: f32| (x * std::f32::consts::FRAC_PI_4).tan();
            point(w * side + u * warp(a) + v * warp(b))
        };
        for i in 0..n {
            for j in 0..n {
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                // Fold along the crease that is really there.
                if (a - c).length_squared() < (b - d).length_squared() {
                    triangle(a, b, c);
                    triangle(a, c, d);
                } else {
                    triangle(a, b, d);
                    triangle(b, c, d);
                }
            }
        }
    }
    flat
}

/// The first of [`forms`] for a look from right beside it: its edges run
/// clean where the usual ones are saw-toothed by their few triangles.
pub(super) fn close_form(seed: u64) -> Form {
    let mut rng = SplitMix64::new(seed ^ 0xB10C);
    let cuts = cuts(&mut rng);
    let s = rng.next_u64() as u32;
    Form {
        levels: [
            carve(&cuts, 40, 0.05, true, s),
            Flat::default(),
            Flat::default(),
        ],
    }
}

pub(super) fn forms(seed: u64) -> Vec<Form> {
    (0..FORMS)
        .map(|i| {
            let mut rng = SplitMix64::new(seed ^ (i as u64) << 32 ^ 0xB10C);
            let cuts = cuts(&mut rng);
            let s = rng.next_u64() as u32;
            Form {
                levels: [
                    carve(&cuts, 10, 0.05, false, s),
                    carve(&cuts, 4, 0.03, false, s),
                    carve(&cuts, 2, 0.0, false, s),
                ],
            }
        })
        .collect()
}

/// A block where it lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Block {
    pub at: Vec3,
    pub turn: Quat,
    pub size: Vec3,
    pub form: usize,
    pub tone: f32,
}

/// Blocks of one size class: one cell in space holds one of them at most.
#[derive(Clone, Copy, Debug)]
pub(super) struct Class {
    pub cell: f32,
    /// Of the cells at the ground, those that hold one.
    pub share: f32,
    pub salt: u32,
}

impl Class {
    /// Radius of the largest of the class.
    pub fn largest(&self) -> f32 {
        self.cell * 0.34
    }

    /// The blocks that lie in the box from `min` to `max`. A block is in just
    /// one of any boxes that fill space.
    pub fn blocks(&self, a: &Asteroid, min: Vec3, max: Vec3, out: &mut Vec<Block>) {
        let cell = self.cell;
        let low = (min / cell - 0.8).floor().as_ivec3();
        let high = (max / cell + 0.8).ceil().as_ivec3();
        for x in low.x..high.x {
            for y in low.y..high.y {
                for z in low.z..high.z {
                    if let Some(b) = self.block(a, IVec3::new(x, y, z)) {
                        if b.at.cmpge(min).all() && b.at.cmplt(max).all() {
                            out.push(b);
                        }
                    }
                }
            }
        }
    }

    fn block(&self, a: &Asteroid, at: IVec3) -> Option<Block> {
        let [x, y, z] = at.to_array().map(|v| v as u32);
        let mut h = lowbias32(
            lowbias32(z ^ self.salt)
                ^ y.wrapping_mul(0x9E37_79B1)
                ^ x.wrapping_mul(0x85EB_CA77).rotate_left(13),
        );
        let mut roll = || {
            h = lowbias32(h.wrapping_add(0x9E37_79B9));
            unit_of_u32(h)
        };
        let chance = roll();
        if chance > self.share {
            return None;
        }
        let cell = self.cell;
        let middle = at.as_vec3() * cell + Vec3::new(roll(), roll(), roll()) * cell;
        let shape = &a.shape;
        // Far from the ground: no. (The smooth body tells it at once.)
        if shape.smooth(middle).abs() > cell + a.rough_m {
            return None;
        }
        let finest = cell * 0.25;
        let over = shape.ground(a, middle, finest).over;
        if over.abs() > cell * 0.5 {
            return None;
        }
        let ground = shape.ground(a, middle, finest);
        let dust = shape.dust(a, middle);
        // Fewer where dust lies deep, more round a new crater.
        if chance > self.share * (1.0 - 0.93 * dust + ground.fresh * 0.8) {
            return None;
        }
        let mut p = middle;
        let mut up = Vec3::Y;
        for _ in 0..3 {
            up = shape.out(a, p, finest * 0.5, finest);
            p -= up * shape.ground(a, p, finest).over;
        }
        let small = roll();
        let radius = self.largest() * (0.5 + 0.5 * small * small);
        let size = radius * Vec3::new(1.0, 0.7 + 0.35 * roll(), 0.8 + 0.3 * roll());
        let lean = Vec3::new(roll() - 0.5, roll() - 0.5, roll() - 0.5) * 1.1;
        let turn = Quat::from_rotation_arc(Vec3::Y, up)
            * Quat::from_rotation_y(roll() * std::f32::consts::TAU)
            * Quat::from_scaled_axis(lean);
        let sunk = 0.1 + 0.4 * roll();
        Some(Block {
            at: p + up * radius * (0.55 - sunk),
            turn,
            size,
            form: (roll() * FORMS as f32) as usize % FORMS,
            tone: roll(),
        })
    }
}

impl Block {
    /// Adds it to `mesh`, whose zero is at `zero`; `level` 0 is the finest.
    pub fn build(
        &self,
        forms: &[Form],
        level: usize,
        zero: Vec3,
        look: &Look,
        uv: [f32; 2],
        mesh: &mut Mesh,
    ) -> EngineResult<()> {
        let flat = &forms[self.form].levels[level.min(2)];
        let color = look.rock_color(self.tone);
        for (tri, n) in flat
            .points
            .chunks_exact(3)
            .zip(flat.normals.chunks_exact(3))
        {
            let mut ids = [crate::mesh::PointId::default(); 3];
            for ((id, p), n) in ids.iter_mut().zip(tri).zip(n) {
                *id = mesh.add_point(self.at - zero + self.turn * (*p * self.size))?;
                mesh.set_point_normal(*id, self.turn * (*n / self.size))?;
                mesh.set_point_color(*id, color)?;
                mesh.set_point_uv(*id, uv)?;
            }
            mesh.add_triangle(ids[0], ids[1], ids[2])?;
        }
        Ok(())
    }
}
