//! Ivy on old stone: vines that climb standing faces from the ground and
//! strands that hang from ledges, arches and parapets, in leaf sprigs of the
//! vegetation atlas (so they light, sway and cast shadows like the trees).
//!
//! Build one [`IvyGrowth`] per piece in the piece's own frame: add the faces
//! it climbs ([`IvyGrowth::climb`]) and the edges it hangs from
//! ([`IvyGrowth::hang`]), then [`IvyGrowth::build`] gives near and far
//! meshes for [`crate::world::World::spawn_lod`] at the piece's place.
//!
//! ```no_run
//! use engine::prelude::*;
//! # fn demo(world: &mut World) -> EngineResult<()> {
//! // A pier 2.2 m square and 9 m high, ivy up its front and from its top edge.
//! let mut ivy = IvyGrowth::new(Ivy::default(), 7);
//! ivy.climb(Vec3::new(0.0, 0.0, 1.1), Vec3::X, Vec3::Z, 2.2, 9.0);
//! ivy.hang(&[Vec3::new(-1.1, 9.0, 1.1), Vec3::new(1.1, 9.0, 1.1)], Vec3::Z);
//! let model = ivy.build()?;
//! world.spawn_lod(model.lod_levels())?;
//! # Ok(()) }
//! ```

use glam::Vec3;

use super::grow::{add_card, Part};
use super::rng::{noise2, Rng};
use super::{textured_mesh_with, Bloom};
use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::lod::LodLevel;
use crate::mesh::Mesh;

/// The atlas cell of the leaf sprigs: small five-lobed leaves in pairs,
/// worn in ivy's own dark green all year.
const IVY_CELL: u32 = 2;

/// How the ivy grows (metres).
#[derive(Clone, Debug, PartialEq)]
pub struct Ivy {
    /// Vines per metre of a climbed face's width.
    pub vines_per_m: f32,
    /// How high the vines climb, as a share of the face (each its own,
    /// up to this).
    pub reach: f32,
    /// Size of one leaf sprig.
    pub sprig: f32,
    /// Sprigs per metre of vine.
    pub density: f32,
    /// Longest hanging strand.
    pub hang: f32,
    /// Strands per metre of a hanging edge.
    pub strands_per_m: f32,
    /// The leaves' colour (sRGB).
    pub color: Color,
}

impl Default for Ivy {
    fn default() -> Self {
        Self {
            vines_per_m: 2.8,
            reach: 0.85,
            sprig: 0.36,
            density: 14.0,
            hang: 2.2,
            strands_per_m: 2.5,
            color: Color::rgb(174, 196, 134),
        }
    }
}

/// Ivy in leaf: the near sprigs and a sparser far level of bigger ones.
#[derive(Clone, Debug)]
pub struct IvyModel {
    pub near: Mesh,
    pub far: Mesh,
}

impl IvyModel {
    /// LOD levels: every sprig to 50 m, a third of them (grown to hold the
    /// leaf area) to 260 m; past that the ivy is gone.
    pub fn lod_levels(&self) -> Vec<LodLevel> {
        self.lod_levels_at(50.0, 260.0)
    }

    pub fn lod_levels_at(&self, near_m: f32, far_m: f32) -> Vec<LodLevel> {
        vec![
            LodLevel::new(self.near.clone(), near_m),
            LodLevel::new(self.far.clone(), far_m),
        ]
    }
}

/// Ivy being grown over one piece (see the module docs).
pub struct IvyGrowth {
    ivy: Ivy,
    rng: Rng,
    sprigs: Vec<Sprig>,
}

struct Sprig {
    base: Vec3,
    /// A climbing sprig's face: the middle of its foot, its horizontal
    /// direction and half its width, to keep grown cards on it.
    face: Option<(Vec3, Vec3, f32)>,
    axis: Vec3,
    out: Vec3,
    size: f32,
    wind: f32,
    tint: f32,
    occ: f32,
}

impl IvyGrowth {
    pub fn new(ivy: Ivy, seed: u32) -> Self {
        Self {
            ivy,
            rng: Rng::from(&["ivy"], seed),
            sprigs: vec![],
        }
    }

    /// Vines climbing a standing face from its foot: `foot` the middle of
    /// the face's bottom edge, `along` the face's horizontal direction,
    /// `out` its outward normal (both unit), `width` and `height` its size.
    pub fn climb(
        &mut self,
        foot: Vec3,
        along: Vec3,
        out: Vec3,
        width: f32,
        height: f32,
    ) -> &mut Self {
        let along = along.normalize_or(Vec3::X);
        let out = out.normalize_or(Vec3::Z);
        if !(width > 0.05 && height > 0.05) {
            return self;
        }
        let vines = (width * self.ivy.vines_per_m * self.rng.range(0.6, 1.2))
            .round()
            .max(1.0) as usize;
        for _ in 0..vines {
            let x0 = self.rng.range(-0.5, 0.5) * width;
            let top = height * self.ivy.reach * self.rng.range(0.35, 1.0);
            self.vine(foot, along, out, width, x0, 0.0, top, 0);
        }
        self
    }

    /// Strands hanging from an edge (a polyline: a parapet, a ledge, the
    /// crown of an arch), leaning out along `out`.
    pub fn hang(&mut self, edge: &[Vec3], out: Vec3) -> &mut Self {
        let out = out.normalize_or(Vec3::Z);
        for w in edge.windows(2) {
            let len = (w[1] - w[0]).length();
            let n = (len * self.ivy.strands_per_m * self.rng.range(0.5, 1.2)).round() as usize;
            for _ in 0..n {
                let at = w[0].lerp(w[1], self.rng.float());
                let long = self.ivy.hang * self.rng.range(0.25, 1.0);
                self.strand(at, out, long);
            }
        }
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn vine(
        &mut self,
        foot: Vec3,
        along: Vec3,
        out: Vec3,
        width: f32,
        x0: f32,
        y0: f32,
        top: f32,
        depth: u32,
    ) {
        let step = 1.0 / self.ivy.density.max(1.0);
        let seed = self.rng.int(0, 1 << 20);
        let (mut x, mut y) = (x0, y0);
        while y < top {
            // Wander sideways as it climbs; thin out near the top.
            // It turns back before the end of the face: vines that all run
            // into the corner climb it as one straight strip.
            let half = width * 0.5;
            let wander = noise2(seed, y * 0.9, x0) - 0.8 * (x / half).powi(3);
            x = (x + wander * step * 1.5).clamp(-half, half);
            y += step * self.rng.range(0.7, 1.2);
            let thin = 1.0 - 0.6 * (y / top.max(0.1)).powi(2);
            if self.rng.chance(thin) {
                // Ivy clings: the leaves lie on the stone, a hand's breadth
                // off it at most, or from the side they read as a strip
                // floating in front of the wall.
                let lift = self.rng.range(0.005, 0.02);
                let size = self.ivy.sprig * self.rng.range(0.7, 1.25);
                // Leaves spread round the stem into a mat, but stay on the
                // face: a card past the corner hangs in the air.
                let edge = (width * 0.5 - size * 0.5).max(0.0);
                let xs = (x + self.rng.range(-0.22, 0.22)).clamp(-edge, edge);
                let base = foot + along * xs + Vec3::Y * y + out * lift;
                // Sprigs point every way in the face, mostly up, barely out.
                let a = self.rng.range(-1.9, 1.9);
                let tilt = self.rng.range(0.04, 0.16);
                let axis =
                    (along * a.sin() + Vec3::Y * a.cos()).normalize() * (1.0 - tilt) + out * tilt;
                self.sprigs.push(Sprig {
                    base,
                    face: Some((foot, along, width * 0.5)),
                    axis: axis.normalize(),
                    out,
                    size,
                    wind: 0.05,
                    tint: self.rng.float(),
                    occ: self.rng.range(0.0, 0.3),
                });
            }
            // Now and then a side shoot.
            if depth < 2 && self.rng.chance(0.035) {
                let side_top = (y + (top - y) * self.rng.range(0.3, 0.8)).min(top);
                let side_x = x + self.rng.sign() * 0.25;
                self.vine(foot, along, out, width, side_x, y, side_top, depth + 1);
            }
        }
    }

    fn strand(&mut self, at: Vec3, out: Vec3, long: f32) {
        let step = 1.0 / self.ivy.density.max(1.0);
        let mut d = 0.0;
        let sway = self.rng.range(-0.15, 0.15);
        while d < long {
            d += step * self.rng.range(0.8, 1.3);
            let t = d / long.max(0.1);
            // Out over the edge first, then straight down.
            let base = at + out * (0.05 + 0.12 * t.min(0.3)) - Vec3::Y * d
                + Vec3::new(sway, 0.0, sway) * t;
            let side = out.cross(Vec3::Y).normalize_or(Vec3::X);
            let base = base + side * self.rng.range(-0.1, 0.1);
            let a = self.rng.range(-0.9, 0.9);
            let axis = (-Vec3::Y * a.cos() + side * a.sin()) * 0.7 + out * 0.3;
            self.sprigs.push(Sprig {
                base,
                face: None,
                axis: axis.normalize(),
                out,
                size: self.ivy.sprig * self.rng.range(0.6, 1.1) * (1.0 - 0.35 * t),
                wind: 0.15 + 0.6 * t,
                tint: self.rng.float(),
                occ: self.rng.range(0.0, 0.25),
            });
        }
    }

    /// The near and far meshes. Errors when nothing was grown.
    pub fn build(&self) -> EngineResult<IvyModel> {
        if self.sprigs.is_empty() {
            return Err(EngineError::InvalidValue(
                "ivy: nothing to grow on (no climb or hang)".into(),
            ));
        }
        // The leaf darkens it: ivy hangs in its own shade.
        let c = self.ivy.color;
        let bloom = Bloom {
            color: [c.r, c.g, c.b],
            share: 1.0,
        };
        let level = |keep: usize, grow: f32| -> EngineResult<Mesh> {
            let mut leaves = Part::default();
            for s in self.sprigs.iter().step_by(keep) {
                // Grown cards keep their tips on the face: a bigger card at
                // the same tilt would stand further off the stone.
                let axis = if grow > 1.0 {
                    let flat = s.axis - s.out * s.axis.dot(s.out);
                    (flat + s.out * (s.axis.dot(s.out) / grow)).normalize_or(s.axis)
                } else {
                    s.axis
                };
                let side = axis.cross(s.out).normalize_or(Vec3::X);
                let card_n = side.cross(axis).normalize_or(s.out);
                let size = s.size * grow;
                let mut base = s.base;
                if let Some((foot, along, half)) = s.face {
                    // The card's reach along the face either way of its base.
                    let (sa, aa) = (side.dot(along).abs() * size * 0.5, axis.dot(along) * size);
                    let (lo, hi) = (-half + sa - aa.min(0.0), half - sa - aa.max(0.0));
                    let x = (base - foot).dot(along);
                    let to = if lo <= hi {
                        x.clamp(lo, hi)
                    } else {
                        0.5 * (lo + hi)
                    };
                    base += along * (to - x);
                }
                add_card(
                    &mut leaves,
                    base,
                    axis,
                    side,
                    size,
                    size,
                    IVY_CELL,
                    s.out,
                    card_n,
                    s.wind,
                    s.tint,
                    s.occ,
                    false,
                );
            }
            // A little gloss: more, and an evening sky turns the wall silver.
            textured_mesh_with(&Part::default(), &leaves, IVY_CELL, 0.6, Some(bloom), 0.6)
        };
        Ok(IvyModel {
            near: level(1, 1.0)?,
            far: level(3, 1.6)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn ivy_climbs_its_face_and_hangs_below_its_edge() {
        let mut ivy = IvyGrowth::new(Ivy::default(), 3);
        ivy.climb(Vec3::new(0.0, 0.0, 1.1), Vec3::X, Vec3::Z, 2.2, 8.0);
        let m = ivy.build().unwrap();
        // On the face, not past its corners, and lying on the stone (a
        // card that stands off reads as a strip floating beside the wall).
        for mesh in [&m.near, &m.far] {
            let (lo, hi) = mesh.bounds().unwrap();
            assert!(
                lo.y > -0.5 && hi.y < 8.5 && lo.x > -1.11 && hi.x < 1.11,
                "{lo} {hi}"
            );
            assert!(lo.z > 1.09 && hi.z < 1.1 + 0.15, "{lo} {hi}");
        }
        assert!(
            m.near.face_count() > 3 * m.far.face_count() / 2,
            "{} {}",
            m.near.face_count(),
            m.far.face_count()
        );
        let mut hang = IvyGrowth::new(Ivy::default(), 3);
        hang.hang(
            &[Vec3::new(-2.0, 5.0, 0.0), Vec3::new(2.0, 5.0, 0.0)],
            Vec3::Z,
        );
        let (lo, hi) = hang.build().unwrap().near.bounds().unwrap();
        assert!(hi.y < 5.5 && lo.y > 5.0 - 2.2 - 0.5, "{lo} {hi}");
        assert!(IvyGrowth::new(Ivy::default(), 1).build().is_err());
    }

    #[test]
    #[ignore = "full"]
    fn climbing_vines_cover_their_face_and_not_one_corner() {
        let mut ivy = IvyGrowth::new(Ivy::default(), 3);
        for _ in 0..20 {
            ivy.climb(Vec3::ZERO, Vec3::X, Vec3::Z, 4.0, 7.0);
        }
        let share = |from: f32, to: f32| {
            let n = |s: &&Sprig| s.base.x >= from && s.base.x < to;
            ivy.sprigs.iter().filter(n).count() as f32 / ivy.sprigs.len() as f32
        };
        let [left, right] = [share(-2.0, -1.0), share(1.0, 2.0)];
        assert!(left > 0.12 && left < 0.38, "left quarter {left}");
        assert!(right > 0.12 && right < 0.38, "right quarter {right}");
    }
}
