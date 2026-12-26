//! Liquid shapes: a body of water (or any clear liquid) made of balls and
//! tapered capsules that melt into one another.
//!
//! An [`FxVolume`](crate::FxVolume) is a medium you see into (fire, smoke,
//! mist); an [`FxLiquid`] has a skin. The GPU marches the view ray to where
//! the blobs, smoothly joined and rippled by a flowing noise, form a
//! surface, then shades it the way the lakes are shaded: the scene behind
//! bent through it, coloured by how far the light travelled inside
//! (Beer-Lambert), the sky and the sun mirrored on it by Fresnel, and foam
//! where the water churns. Move the blobs every frame and the body moves:
//! a water spirit rising out of its pool, a jet, a wave, an ooze.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World) -> EngineResult<()> {
//! let body = FxLiquid::water()
//!     .blob(LiquidBlob::ball((0.0, 0.3, 0.0), 0.6))
//!     .blob(LiquidBlob::capsule((0.0, 0.4, 0.0), (0.0, 1.6, 0.0), 0.35, 0.45));
//! let id = world.fx_liquids_mut().spawn(body)?;
//! // Every frame: move its blobs.
//! if let Some(l) = world.fx_liquids_mut().get_mut(id) {
//!     l.blobs[1].b = Vec3::new(0.2, 1.6, 0.0);
//! }
//! world.fx_liquids_mut().remove(id);
//! # Ok(()) }
//! ```
use crate::portal::SpaceId;
use crate::{Color, EngineError, EngineResult};
use glam::Vec3;

/// Most liquid bodies at once.
pub const MAX_FX_LIQUIDS: usize = 64;
/// Most blobs in one body.
pub const MAX_LIQUID_BLOBS: usize = 24;

/// One piece of a liquid body: a tapered capsule from `a` (radius `ra`) to
/// `b` (radius `rb`); a ball when `a` and `b` are the same point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidBlob {
    pub a: Vec3,
    pub b: Vec3,
    pub ra: f32,
    pub rb: f32,
}

impl LiquidBlob {
    pub fn ball(center: impl Into<Vec3>, radius: f32) -> Self {
        let c = center.into();
        Self {
            a: c,
            b: c,
            ra: radius,
            rb: radius,
        }
    }
    pub fn capsule(a: impl Into<Vec3>, b: impl Into<Vec3>, ra: f32, rb: f32) -> Self {
        Self {
            a: a.into(),
            b: b.into(),
            ra,
            rb,
        }
    }
    fn reach(&self) -> (Vec3, Vec3) {
        let lo = (self.a - Vec3::splat(self.ra)).min(self.b - Vec3::splat(self.rb));
        let hi = (self.a + Vec3::splat(self.ra)).max(self.b + Vec3::splat(self.rb));
        (lo, hi)
    }
}

/// A body of liquid: its blobs and how the liquid looks.
#[derive(Clone, Debug, PartialEq)]
pub struct FxLiquid {
    pub blobs: Vec<LiquidBlob>,
    /// How far blobs reach into each other as they join (metres): 0 hard
    /// seams, 0.3 one soft body.
    pub blend: f32,
    /// The liquid's own colour where light scatters inside it (sRGB: a
    /// green-blue for sea water, brown for a bog).
    pub color: Color,
    /// How fast each colour channel is absorbed per metre of liquid (red
    /// goes first in water). Bigger: murkier.
    pub absorption: Vec3,
    /// How much it bends what is behind it (0 none, 1 water).
    pub refraction: f32,
    /// Height of the ripples on its skin (metres).
    pub ripple: f32,
    /// Ripples across the body's width: 3 a few big swells, 12 fine chop.
    pub detail: f32,
    /// How the liquid streams over its skin (m/s): up a rising body, down
    /// a falling one.
    pub flow: Vec3,
    /// Width of the main eddies in metres. Zero keeps shape-relative noise.
    pub flow_scale_m: f32,
    /// White water: 0 none, 1 a body that churns all over.
    pub foam: f32,
    /// Light from inside (linear rgb, bloom from about 1): a glowing slime,
    /// magic water. Black: none.
    pub glow: Vec3,
    /// Fades the whole body (0 gone, 1 full).
    pub opacity: f32,
    pub seed: u32,
}

impl FxLiquid {
    /// Clear fresh water.
    pub fn water() -> Self {
        Self {
            blobs: Vec::new(),
            blend: 0.25,
            color: Color::rgb(40, 140, 150),
            absorption: Vec3::new(1.6, 0.42, 0.3),
            refraction: 1.0,
            ripple: 0.03,
            detail: 5.0,
            flow_scale_m: 0.0,
            flow: Vec3::Y * 0.6,
            foam: 0.35,
            glow: Vec3::ZERO,
            opacity: 1.0,
            seed: 1,
        }
    }

    pub fn blob(mut self, blob: LiquidBlob) -> Self {
        self.blobs.push(blob);
        self
    }
    pub fn blend(mut self, v: f32) -> Self {
        self.blend = v;
        self
    }
    pub fn color(mut self, c: Color) -> Self {
        self.color = c;
        self
    }
    pub fn absorption(mut self, v: impl Into<Vec3>) -> Self {
        self.absorption = v.into();
        self
    }
    pub fn refraction(mut self, v: f32) -> Self {
        self.refraction = v;
        self
    }
    pub fn ripple(mut self, height: f32, detail: f32) -> Self {
        self.ripple = height;
        self.detail = detail;
        self
    }
    pub fn flow(mut self, v: impl Into<Vec3>) -> Self {
        self.flow = v.into();
        self
    }
    pub fn foam(mut self, v: f32) -> Self {
        self.foam = v;
        self
    }
    pub fn glow(mut self, v: impl Into<Vec3>) -> Self {
        self.glow = v.into();
        self
    }
    pub fn opacity(mut self, v: f32) -> Self {
        self.opacity = v;
        self
    }
    /// Use flow-aligned texture with eddies of a fixed width in metres.
    /// The default (zero) sizes the texture relative to the shape.
    pub fn flow_scale_m(mut self, metres: f32) -> Self {
        self.flow_scale_m = metres;
        self
    }
    pub fn seed(mut self, v: u32) -> Self {
        self.seed = v;
        self
    }

    /// The box round every blob, grown by the ripples and the joins.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut it = self.blobs.iter().map(LiquidBlob::reach);
        let (mut lo, mut hi) = it.next()?;
        for (l, h) in it {
            lo = lo.min(l);
            hi = hi.max(h);
        }
        let grow = Vec3::splat(self.ripple * 1.5 + self.blend * 0.25 + 0.01);
        Some((lo - grow, hi + grow))
    }

    pub fn validate(&self) -> EngineResult<()> {
        if !self.flow_scale_m.is_finite() || self.flow_scale_m < 0.0 {
            return Err(EngineError::InvalidValue(
                "flow_scale_m must be finite and non-negative".into(),
            ));
        }
        let bad = |m: String| Err(EngineError::InvalidValue(format!("fx liquid: {m}")));
        if self.blobs.is_empty() || self.blobs.len() > MAX_LIQUID_BLOBS {
            return bad(format!(
                "needs 1 to {MAX_LIQUID_BLOBS} blobs, got {}",
                self.blobs.len()
            ));
        }
        for b in &self.blobs {
            if !(b.a.is_finite() && b.b.is_finite() && b.ra.is_finite() && b.rb.is_finite()) {
                return bad("every blob number must be finite".into());
            }
            if !(0.001..=50.0).contains(&b.ra) || !(0.001..=50.0).contains(&b.rb) {
                return bad(format!(
                    "blob radii must be 0.001 to 50 m, got {} and {}",
                    b.ra, b.rb
                ));
            }
        }
        let nums = [
            self.blend,
            self.refraction,
            self.ripple,
            self.detail,
            self.foam,
            self.opacity,
        ];
        if !nums.iter().all(|v| v.is_finite())
            || !self.absorption.is_finite()
            || !self.flow.is_finite()
            || !self.glow.is_finite()
        {
            return bad("every number must be finite".into());
        }
        if self.blend < 0.0 || self.ripple < 0.0 || self.detail <= 0.0 || self.refraction < 0.0 {
            return bad(format!(
                "blend, ripple and refraction must not be negative and detail above 0, got {}, {}, {}, {}",
                self.blend, self.ripple, self.refraction, self.detail
            ));
        }
        if self.absorption.min_element() < 0.0 || self.glow.min_element() < 0.0 {
            return bad("absorption and glow must not be negative".into());
        }
        if !(0.0..=1.0).contains(&self.foam) || !(0.0..=1.0).contains(&self.opacity) {
            return bad(format!(
                "foam and opacity must be 0 to 1, got {} and {}",
                self.foam, self.opacity
            ));
        }
        Ok(())
    }
}

/// A body made with [`FxLiquids::spawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FxLiquidId(u64);

/// The world's liquid bodies (`World::fx_liquids_mut`).
#[derive(Debug, Default)]
pub struct FxLiquids {
    items: Vec<(FxLiquidId, FxLiquid, SpaceId)>,
    next: u64,
}

impl FxLiquids {
    pub fn spawn(&mut self, liquid: FxLiquid) -> EngineResult<FxLiquidId> {
        self.spawn_in(SpaceId::DEFAULT, liquid)
    }

    /// [`Self::spawn`] in `space`: drawn only in views of that space (the
    /// outdoor space's views draw every other space's too, unless a
    /// [`crate::world::ScreenView`] shows it).
    pub fn spawn_in(&mut self, space: SpaceId, liquid: FxLiquid) -> EngineResult<FxLiquidId> {
        liquid.validate()?;
        if self.items.len() >= MAX_FX_LIQUIDS {
            return Err(EngineError::ResourceLimit(format!(
                "at most {MAX_FX_LIQUIDS} fx liquids at once: remove finished ones"
            )));
        }
        self.next += 1;
        let id = FxLiquidId(self.next);
        self.items.push((id, liquid, space));
        Ok(id)
    }

    /// Change a body in place. Values are checked when it is drawn: a bad
    /// one hides the body for that frame.
    pub fn get_mut(&mut self, id: FxLiquidId) -> Option<&mut FxLiquid> {
        self.items
            .iter_mut()
            .find(|(i, _, _)| *i == id)
            .map(|(_, v, _)| v)
    }

    pub fn get(&self, id: FxLiquidId) -> Option<&FxLiquid> {
        self.items
            .iter()
            .find(|(i, _, _)| *i == id)
            .map(|(_, v, _)| v)
    }

    pub fn remove(&mut self, id: FxLiquidId) -> bool {
        let before = self.items.len();
        self.items.retain(|(i, _, _)| *i != id);
        before != self.items.len()
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Every body that is valid and visible, for the renderer.
    /// Those in a space `show` accepts.
    pub(crate) fn visible(
        &self,
        show: impl Fn(SpaceId) -> bool,
    ) -> impl Iterator<Item = &FxLiquid> {
        self.items
            .iter()
            .filter(move |(_, _, s)| show(*s))
            .map(|(_, v, _)| v)
            .filter(|v| v.opacity > 0.0 && v.validate().is_ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liquids_spawn_change_and_go() {
        let mut fx = FxLiquids::default();
        let a = fx
            .spawn(FxLiquid::water().blob(LiquidBlob::ball((0.0, 1.0, 0.0), 0.5)))
            .unwrap();
        let (lo, hi) = fx.get(a).unwrap().bounds().unwrap();
        assert!(lo.y < 0.5 && hi.y > 1.5);
        // A broken value hides the body instead of reaching the GPU.
        fx.get_mut(a).unwrap().blobs[0].ra = f32::NAN;
        assert_eq!(fx.visible(|_| true).count(), 0);
        assert!(fx.remove(a));
        assert!(!fx.remove(a));
        assert!(fx.spawn(FxLiquid::water()).is_err(), "no blobs");
    }
}
