//! Volumetric effects: fire, smoke, mist and glow drawn as real volumes.
//!
//! A sprite is a flat picture of smoke; an [`FxVolume`] is a ball or a
//! capsule of medium that the GPU marches through every frame. Its detail
//! comes from a tiling 3D noise (billows, cells, fine grain and filaments)
//! that flows with the volume and folds over itself, so a fireball rolls,
//! smoke billows and darkens where it is thick, and shadow mist coils. Fire
//! is coloured by temperature (dark red crust, orange body, white-hot
//! core) and wraps itself in soot. A [`FxLook::Shimmer`] volume draws
//! nothing itself and bends what is behind it: heat haze over fire, the
//! air lens of a spell.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World) -> EngineResult<()> {
//! let core = world.fx_volumes_mut().spawn(FxVolume::fire((0.0, 1.5, 0.0), 0.45))?;
//! // Every frame: move it, grow it, fade it.
//! if let Some(v) = world.fx_volumes_mut().get_mut(core) {
//!     v.center = Vec3::new(1.0, 1.5, 0.0);
//! }
//! world.fx_volumes_mut().remove(core);
//! # Ok(()) }
//! ```
use crate::portal::SpaceId;
use crate::{Color, EngineError, EngineResult};
use glam::Vec3;

/// Most volumes at once. Spell effects use a handful each, a body made of fire
/// about forty.
pub const MAX_FX_VOLUMES: usize = 1024;

/// What the medium inside a volume is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, engine_shelf::Keep)]
pub enum FxLook {
    /// Burning gas: glows by temperature (hottest in the core), rolls and
    /// rises, with dark soot where it cools. `heat` is the core's glow.
    Fire,
    /// Smoke, dust or steam: lit by sun, sky and lamps, darker where thick.
    /// `color` is the smoke's own colour (soot is dark grey, steam white).
    Smoke,
    /// Light-eating mist (shadow magic): absorbs, scatters little, with
    /// thin glowing filaments of `color` inside at `heat`.
    Mist,
    /// Light itself as wisps and filaments (holy, arcane, lightning glow):
    /// adds `color` × `heat` where the noise is dense, nothing dark.
    Glow,
    /// Cold vapour: bright, soft, scattering, slowly sinking.
    Frost,
    /// Air that bends light (heat haze, a spell's lens): invisible,
    /// distorts the scene behind it by `heat` (0.5 a light shimmer, 2 a
    /// strong lens).
    Shimmer,
}

/// A ball, or a capsule when `half_length` > 0, of effect medium.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct FxVolume {
    pub look: FxLook,
    /// Centre in world space (metres).
    pub center: Vec3,
    /// Radius of the ball, or of the capsule around its axis.
    pub radius: f32,
    /// Capsule direction (any length; zero for a ball).
    pub axis: Vec3,
    /// Half the capsule's straight part along `axis` (0: a ball).
    pub half_length: f32,
    /// Tint: smoke colour, mist filament colour, glow colour. Fire uses it
    /// as a tint over its temperature colours (white leaves them as is).
    pub color: Color,
    /// How thick the medium is: 1 is a solid-looking cloud, 0.3 wisps.
    pub density: f32,
    /// Light the medium gives off (fire core, glow, mist filaments), in
    /// linear light like emission: bloom starts around 1. Shimmer: the
    /// strength of the bending.
    pub heat: f32,
    /// How the medium flows through the volume, in m/s (fire rises,
    /// frost sinks, a bolt's trail streams back).
    pub flow: Vec3,
    /// Width of the main eddies in metres. Zero keeps shape-relative noise.
    pub flow_scale_m: f32,
    /// How many billows across the volume's width (3 a few big rolls, 8
    /// fine curls). The same number looks the same at any size.
    pub detail: f32,
    /// How much the billows fold over themselves (0 calm, 1 wild).
    pub turbulence: f32,
    /// How ragged the edge is: 0 a soft round ball, 1 torn wisps.
    pub erosion: f32,
    /// Fades the whole volume (0 gone, 1 full): for fading in and out.
    pub opacity: f32,
    /// Varies the noise between volumes that look alike.
    pub seed: u32,
    /// A capsule's radius at the back end of its axis (the tail), as a
    /// share of `radius`: 1 even, 0.2 a flame tapering to a point, 2 smoke
    /// spreading as it trails. Fire also cools toward a thin tail.
    pub taper: f32,
}

impl FxVolume {
    fn base(look: FxLook, center: impl Into<Vec3>, radius: f32) -> Self {
        Self {
            look,
            center: center.into(),
            radius,
            axis: Vec3::Y,
            half_length: 0.0,
            color: Color::WHITE,
            density: 1.0,
            heat: 0.0,
            flow_scale_m: 0.0,
            flow: Vec3::ZERO,
            detail: 5.0,
            turbulence: 0.6,
            erosion: 0.5,
            opacity: 1.0,
            seed: 1,
            taper: 1.0,
        }
    }

    /// A ball of fire: white-hot core, orange body, rising and rolling.
    pub fn fire(center: impl Into<Vec3>, radius: f32) -> Self {
        Self {
            heat: 5.0,
            flow: Vec3::Y * 1.2,
            detail: 6.0,
            turbulence: 0.8,
            erosion: 0.55,
            ..Self::base(FxLook::Fire, center, radius)
        }
    }

    /// Billowing smoke of `color` (`rgb(40, 36, 34)` soot, `rgb(200, 200,
    /// 205)` steam).
    pub fn smoke(center: impl Into<Vec3>, radius: f32, color: Color) -> Self {
        Self {
            color,
            density: 0.8,
            flow: Vec3::Y * 0.5,
            detail: 4.0,
            turbulence: 0.5,
            erosion: 0.6,
            ..Self::base(FxLook::Smoke, center, radius)
        }
    }

    /// Light-eating mist with filaments of `color`.
    pub fn mist(center: impl Into<Vec3>, radius: f32, color: Color) -> Self {
        Self {
            color,
            density: 0.9,
            heat: 2.0,
            flow: Vec3::Y * 0.15,
            detail: 5.0,
            turbulence: 0.9,
            erosion: 0.7,
            ..Self::base(FxLook::Mist, center, radius)
        }
    }

    /// Wisps of light of `color`.
    pub fn glow(center: impl Into<Vec3>, radius: f32, color: Color) -> Self {
        Self {
            color,
            density: 0.6,
            heat: 3.0,
            flow: Vec3::Y * 0.4,
            detail: 6.0,
            turbulence: 0.7,
            erosion: 0.6,
            ..Self::base(FxLook::Glow, center, radius)
        }
    }

    /// Cold vapour pouring off ice.
    pub fn frost(center: impl Into<Vec3>, radius: f32) -> Self {
        Self {
            color: Color::rgb(225, 238, 255),
            density: 0.5,
            flow: Vec3::Y * -0.25,
            detail: 4.5,
            turbulence: 0.5,
            erosion: 0.7,
            ..Self::base(FxLook::Frost, center, radius)
        }
    }

    /// Heat haze or a lens of bent air.
    pub fn shimmer(center: impl Into<Vec3>, radius: f32, strength: f32) -> Self {
        Self {
            heat: strength,
            flow: Vec3::Y * 1.0,
            detail: 6.0,
            ..Self::base(FxLook::Shimmer, center, radius)
        }
    }

    /// Stretch into a capsule `length` long (end to end of the straight
    /// part) along `axis`, centred where it is.
    pub fn capsule(mut self, axis: impl Into<Vec3>, length: f32) -> Self {
        let a: Vec3 = axis.into();
        self.axis = a.normalize_or(Vec3::Y);
        self.half_length = (length * 0.5).max(0.0);
        self
    }
    /// The capsule's radius at the back end of its axis, as a share of
    /// `radius` (0 to 4): below 1 it tapers, above 1 it spreads.
    pub fn taper(mut self, v: f32) -> Self {
        self.taper = v;
        self
    }
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }
    pub fn density(mut self, v: f32) -> Self {
        self.density = v;
        self
    }
    pub fn heat(mut self, v: f32) -> Self {
        self.heat = v;
        self
    }
    pub fn flow(mut self, v: impl Into<Vec3>) -> Self {
        self.flow = v.into();
        self
    }
    pub fn detail(mut self, v: f32) -> Self {
        self.detail = v;
        self
    }
    pub fn turbulence(mut self, v: f32) -> Self {
        self.turbulence = v;
        self
    }
    pub fn erosion(mut self, v: f32) -> Self {
        self.erosion = v;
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

    /// The farthest the volume reaches from its centre.
    pub fn reach(&self) -> f32 {
        self.radius * self.taper.max(1.0) + self.half_length
    }

    pub fn validate(&self) -> EngineResult<()> {
        if !self.flow_scale_m.is_finite() || self.flow_scale_m < 0.0 {
            return Err(EngineError::InvalidValue(
                "flow_scale_m must be finite and non-negative".into(),
            ));
        }
        let finite = self.center.is_finite()
            && self.axis.is_finite()
            && self.flow.is_finite()
            && [
                self.radius,
                self.half_length,
                self.density,
                self.heat,
                self.detail,
                self.turbulence,
                self.erosion,
                self.opacity,
                self.taper,
            ]
            .iter()
            .all(|v| v.is_finite());
        if !finite {
            return Err(EngineError::InvalidValue(
                "fx volume: every number must be finite".into(),
            ));
        }
        if !(0.001..=500.0).contains(&self.radius) || self.half_length < 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "fx volume radius must be 0.001 to 500 m and length not negative, got {} and {}",
                self.radius, self.half_length
            )));
        }
        if self.density < 0.0 || self.heat < 0.0 || self.detail <= 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "fx volume density and heat must not be negative and detail above 0, got {}, {}, {}",
                self.density, self.heat, self.detail
            )));
        }
        if !(0.0..=4.0).contains(&self.taper) {
            return Err(EngineError::InvalidValue(format!(
                "fx volume taper must be 0 to 4, got {}",
                self.taper
            )));
        }
        if !(0.0..=1.0).contains(&self.opacity)
            || !(0.0..=1.0).contains(&self.erosion)
            || !(0.0..=2.0).contains(&self.turbulence)
        {
            return Err(EngineError::InvalidValue(format!(
                "fx volume opacity and erosion must be 0 to 1 and turbulence 0 to 2, got {}, {}, {}",
                self.opacity, self.erosion, self.turbulence
            )));
        }
        Ok(())
    }
}

/// A volume made with [`FxVolumes::spawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FxVolumeId(u64);

impl FxVolumeId {
    pub(crate) fn raw(self) -> u64 {
        self.0
    }
}

/// The world's volumetric effects (`World::fx_volumes_mut`).
#[derive(Debug, Default)]
pub struct FxVolumes {
    items: Vec<(FxVolumeId, FxVolume, SpaceId)>,
    next: u64,
}

impl FxVolumes {
    pub fn spawn(&mut self, volume: FxVolume) -> EngineResult<FxVolumeId> {
        self.spawn_in(SpaceId::DEFAULT, volume)
    }

    /// [`Self::spawn`] in `space`: drawn only in views of that space (the
    /// outdoor space's views draw every other space's too, unless a
    /// [`crate::world::ScreenView`] shows it).
    pub fn spawn_in(&mut self, space: SpaceId, volume: FxVolume) -> EngineResult<FxVolumeId> {
        volume.validate()?;
        if self.items.len() >= MAX_FX_VOLUMES {
            return Err(EngineError::ResourceLimit(format!(
                "at most {MAX_FX_VOLUMES} fx volumes at once: remove finished ones"
            )));
        }
        self.next += 1;
        let id = FxVolumeId(self.next);
        self.items.push((id, volume, space));
        Ok(id)
    }

    /// Replace a volume's settings (checked; an unknown id is an error).
    pub fn set(&mut self, id: FxVolumeId, volume: FxVolume) -> EngineResult<()> {
        volume.validate()?;
        match self.items.iter_mut().find(|(i, _, _)| *i == id) {
            Some((_, v, _)) => {
                *v = volume;
                Ok(())
            }
            None => Err(EngineError::InvalidValue(format!(
                "fx volume {id:?} does not exist (removed?)"
            ))),
        }
    }

    /// Change a volume in place. Values are checked when it is drawn:
    /// a bad one hides the volume for that frame.
    pub fn get_mut(&mut self, id: FxVolumeId) -> Option<&mut FxVolume> {
        self.items
            .iter_mut()
            .find(|(i, _, _)| *i == id)
            .map(|(_, v, _)| v)
    }

    pub fn get(&self, id: FxVolumeId) -> Option<&FxVolume> {
        self.items
            .iter()
            .find(|(i, _, _)| *i == id)
            .map(|(_, v, _)| v)
    }

    pub fn remove(&mut self, id: FxVolumeId) -> bool {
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

    /// Every volume that is valid and visible, for the renderer.
    /// Those in a space `show` accepts.
    pub(crate) fn visible(
        &self,
        show: impl Fn(SpaceId) -> bool,
    ) -> impl Iterator<Item = (FxVolumeId, &FxVolume)> {
        self.items
            .iter()
            .filter(move |(_, _, s)| show(*s))
            .map(|(i, v, _)| (*i, v))
            .filter(|(_, v)| v.opacity > 0.0 && v.validate().is_ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volumes_spawn_change_and_go() {
        let mut fx = FxVolumes::default();
        let a = fx.spawn(FxVolume::fire((0.0, 1.0, 0.0), 0.5)).unwrap();
        let b = fx
            .spawn(FxVolume::smoke(
                (0.0, 2.0, 0.0),
                1.0,
                Color::rgb(40, 40, 40),
            ))
            .unwrap();
        assert_ne!(a, b);
        fx.get_mut(a).unwrap().radius = 0.8;
        assert_eq!(fx.get(a).unwrap().radius, 0.8);
        // A broken value hides the volume instead of reaching the GPU.
        fx.get_mut(b).unwrap().radius = f32::NAN;
        assert_eq!(fx.visible(|_| true).count(), 1);
        assert!(fx.remove(a));
        assert!(!fx.remove(a));
        assert!(fx.set(a, FxVolume::fire(Vec3::ZERO, 1.0)).is_err());
        assert!(fx.spawn(FxVolume::fire(Vec3::ZERO, -1.0)).is_err());
    }
}
