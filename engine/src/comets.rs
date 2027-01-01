//! Comets: the glowing cloud round a small icy body and its two tails
//! ([`Comet`]), from a smudge among the stars to the haze over its ground.
//!
//! The body itself is an [`Asteroid::comet`](crate::asteroid::Asteroid::comet),
//! put where the comet is. This is what the sun makes of it: dust and gas
//! that stream off its day side in jets, a round cloud thousands of times as
//! wide as the body, a broad curved tail of dust in the sun's own colour and
//! a thin straight blue one of gas. All of it is light and hides nothing.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # use engine::glam::DVec3;
//! # fn f(world: &mut World) -> EngineResult<()> {
//! let at = DVec3::new(0.0, 2.0e9, -4.0e10); // metres, as far off as you like
//! let comet = world.comets_mut().spawn(Comet::great(at, Vec3::X, Vec3::Z))?;
//! // Each frame, when the world moves along with a ship:
//! if let Some(c) = world.comets_mut().get_mut(comet) {
//!     c.position = at;
//! }
//! # Ok(()) }
//! ```
use crate::effects::{Effect, Effects};
use crate::portal::SpaceId;
use crate::{Color, EngineError, EngineResult};
use glam::{DVec3, Vec3};

/// Most comets at once.
pub const MAX_COMETS: usize = 16;

/// What shines round a comet's body, and its tails.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Comet {
    /// The middle of its body in the world, metres.
    pub position: DVec3,
    /// The way from it to the sun: both tails stream from it.
    pub sun: Vec3,
    /// The way it flies on its orbit: the dust's tail bends back from it.
    pub motion: Vec3,
    /// The body's radius, metres. Jets start from there.
    pub body_m: f32,
    /// How far out the cloud round it is seen, metres (10,000 km and more).
    pub coma_m: f32,
    /// How long the dust's tail is, metres, and the gas's.
    pub dust_m: f32,
    pub gas_m: f32,
    /// The cloud's colour, the dust tail's and the gas tail's.
    pub glow: Color,
    pub dust: Color,
    pub gas: Color,
    /// Light from near the cloud's middle, in linear light like emission.
    /// The sun on white ground is about 3.
    pub brightness: f32,
    /// How strong the jets are, seen from near by (0 none, 1 plain).
    pub jets: f32,
    /// How far the body has turned, radians: the jets sweep round with it.
    pub spin: f32,
    /// Sets apart comets that look alike.
    pub seed: u32,
}

impl Comet {
    /// A great comet near its sun, with a body 4 km wide: a cloud 60,000 km
    /// out and tails of four and nine million km.
    pub fn great(position: DVec3, sun: impl Into<Vec3>, motion: impl Into<Vec3>) -> Self {
        Self {
            position,
            sun: sun.into(),
            motion: motion.into(),
            body_m: 2000.0,
            coma_m: 6.0e7,
            dust_m: 4.0e9,
            gas_m: 9.0e9,
            glow: Color::rgb(214, 236, 218),
            dust: Color::rgb(255, 232, 198),
            gas: Color::rgb(140, 186, 255),
            brightness: 1.0,
            jets: 1.0,
            spin: 0.0,
            seed: 1,
        }
    }

    /// As it would look this far from its sun, in astronomical units (the
    /// Earth's distance): beyond about 4 it is a bare dark body.
    pub fn at_distance(mut self, au: f32) -> Self {
        let warm = (1.0 / (au * au).max(0.04)).min(4.0);
        let awake = 1.0 - crate::ease::smoothstep(2.0, 4.0, au);
        self.brightness *= warm.sqrt() * awake;
        self.jets *= warm.min(1.5) * awake;
        for m in [&mut self.coma_m, &mut self.dust_m, &mut self.gas_m] {
            *m *= (warm.sqrt() * awake).max(0.05);
        }
        self
    }

    /// The sun's way away, the way the dust lags, and the way across both.
    pub(crate) fn frame(&self) -> [Vec3; 3] {
        let away = -self.sun.normalize_or(Vec3::X);
        let back = -self.motion;
        let lag = (back - away * back.dot(away)).normalize_or(away.any_orthonormal_vector());
        [away, lag, away.cross(lag)]
    }
}

/// Names a comet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CometId(u64);

impl Effect for Comet {
    type Id = CometId;
    type Base = SpaceId;
    const KIND: &'static str = "comets";
    const MOST: usize = MAX_COMETS;
    fn id(n: u64) -> CometId {
        CometId(n)
    }

    fn validate(&self) -> EngineResult<()> {
        let long = |v: f32| v.is_finite() && v > 0.0 && v < 1.0e15;
        let good = self.position.is_finite()
            && self.sun.is_finite()
            && self.sun.length_squared() > 0.0
            && self.motion.is_finite()
            && [self.body_m, self.coma_m, self.dust_m, self.gas_m]
                .into_iter()
                .all(long)
            && self.body_m < self.coma_m
            && self.brightness.is_finite()
            && self.brightness >= 0.0
            && self.jets.is_finite()
            && self.jets >= 0.0
            && self.spin.is_finite();
        good.then_some(()).ok_or_else(|| {
            EngineError::InvalidValue(
                "a comet needs a finite place, a way to its sun, lengths above 0 (its body \
                 smaller than its cloud), and brightness and jets of 0 or more"
                    .into(),
            )
        })
    }

    fn shows(&self) -> bool {
        self.brightness > 0.0
    }
}

/// The world's comets.
pub type Comets = Effects<Comet>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_comet_far_from_its_sun_goes_out() {
        let c = Comet::great(DVec3::ZERO, Vec3::X, Vec3::Z);
        assert!(c.validate().is_ok() && c.at_distance(0.7).validate().is_ok());
        assert!(c.at_distance(0.5).brightness > c.at_distance(1.0).brightness);
        assert!(!c.at_distance(5.0).shows());
        let [away, lag, _] = c.frame();
        assert!(away.dot(Vec3::X) < -0.99 && lag.dot(Vec3::Z) < -0.99);
        // Flying straight at the sun is no trouble.
        let [_, lag, n] = Comet {
            motion: Vec3::X,
            ..c
        }
        .frame();
        assert!(lag.is_normalized() && n.is_normalized());
    }
}
