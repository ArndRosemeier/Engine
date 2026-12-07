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
            color: Color::rgb(112, 148, 70),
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
            let wander = noise2(seed, y * 0.9, x0) - 0.5;
            x = (x + wander * step * 3.0).clamp(-width * 0.5, width * 0.5);
            y += step * self.rng.range(0.7, 1.2);
            let thin = 1.0 - 0.6 * (y / top.max(0.1)).powi(2);
            if self.rng.chance(thin) {
                let lift = self.rng.range(0.01, 0.06);
                // Leaves spread round the stem into a mat.
                let xs = (x + self.rng.range(-0.22, 0.22)).clamp(-width * 0.5, width * 0.5);
                let base = foot + along * xs + Vec3::Y * y + out * lift;
                // Sprigs point every way in the face, mostly up and out.
                let a = self.rng.range(-1.9, 1.9);
                let tilt = self.rng.range(0.15, 0.55);
                let axis =
                    (along * a.sin() + Vec3::Y * a.cos()).normalize() * (1.0 - tilt) + out * tilt;
                self.sprigs.push(Sprig {
                    base,
                    axis: axis.normalize(),
                    out,
                    size: self.ivy.sprig * self.rng.range(0.7, 1.25),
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
        let bloom = Bloom::new(self.ivy.color, 1.0);
        let level = |keep: usize, grow: f32| -> EngineResult<Mesh> {
            let mut leaves = Part::default();
            for s in self.sprigs.iter().step_by(keep) {
                let side = s.axis.cross(s.out).normalize_or(Vec3::X);
                let card_n = side.cross(s.axis).normalize_or(s.out);
                let size = s.size * grow;
                add_card(
                    &mut leaves,
                    s.base,
                    s.axis,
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
            // Ivy leaves are glossy: they catch the sky even in the shade.
            textured_mesh_with(&Part::default(), &leaves, IVY_CELL, 0.6, Some(bloom), 0.45)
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
        let (lo, hi) = m.near.bounds().unwrap();
        assert!(
            lo.y > -0.5 && hi.y < 8.5 && hi.x < 1.6 && lo.z > 0.9,
            "{lo} {hi}"
        );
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
}
