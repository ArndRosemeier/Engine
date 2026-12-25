//! One shadow far too large for the shadow maps
//! ([`crate::world::World::set_land_shade`]): of a ring's walls and roof on
//! its own ground, of a mountain, of a city that hangs in the sky.
//!
//! The game works out how much of the sun reaches each place of a stretch of
//! land and hands it in as a picture. It falls on the ground and on all that
//! stands on it, on grass, water and the air, like the clouds' shadows.

use crate::error::{EngineError, EngineResult};
use glam::{Vec2, Vec3};
use std::sync::Arc;

/// How far the light may turn from where the shade was worked out for
/// before it is gone, as the sine of the angle: see [`LandShade::holds`].
const TURNED: (f32, f32) = (0.05, 0.2);

/// A shadow as a picture of the land. See the [module](self).
#[derive(Clone, Debug, PartialEq)]
pub struct LandShade {
    pub(crate) min: Vec2,
    pub(crate) max: Vec2,
    pub(crate) size: [u32; 2],
    pub(crate) toward: Vec3,
    pub(crate) floor_y: f32,
    pub(crate) light: Arc<[u8]>,
}

impl LandShade {
    /// `light` is how much of the sun reaches the land, 255 all of it and 0
    /// none: rows of `size[0]` places along x, `size[1]` rows along z, evenly
    /// over the land from `min` to `max` (x, z). Outside that nothing is
    /// shaded, so let it end in full light. `toward` points to the sun it was
    /// worked out for: when the light comes from elsewhere (the moon by
    /// night), the shade fades away.
    pub fn new(
        min: Vec2,
        max: Vec2,
        size: [u32; 2],
        toward: Vec3,
        light: Vec<u8>,
    ) -> EngineResult<Self> {
        let wide = max - min;
        if !(wide.x > 0.0 && wide.y > 0.0) || !wide.is_finite() || !min.is_finite() {
            return Err(EngineError::InvalidValue(
                "a land shade needs a finite stretch of land".into(),
            ));
        }
        if size.iter().any(|n| !(2..=4096).contains(n))
            || light.len() != size[0] as usize * size[1] as usize
        {
            return Err(EngineError::InvalidValue(
                "a land shade needs 2 to 4096 places each way and a number for each".into(),
            ));
        }
        let toward = toward.normalize_or_zero();
        if toward.y <= 0.0 {
            return Err(EngineError::InvalidValue(
                "a land shade needs a sun above the horizon".into(),
            ));
        }
        Ok(Self {
            min,
            max,
            size,
            toward,
            floor_y: 0.0,
            light: light.into(),
        })
    }

    /// The height of the land it was worked out for (0 unless set).
    pub fn floor(mut self, y: f32) -> Self {
        self.floor_y = y;
        self
    }

    /// How much of it is left when the light comes from there.
    pub(crate) fn holds(&self, toward: Vec3) -> f32 {
        if self.toward.dot(toward) <= 0.0 {
            return 0.0;
        }
        let turned = self.toward.cross(toward).length();
        1.0 - crate::rng::smoothstep(TURNED.0, TURNED.1, turned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shade_holds_for_its_own_sun_only() {
        let new = |size, toward, n| {
            LandShade::new(Vec2::ZERO, Vec2::splat(100.0), size, toward, vec![0; n])
        };
        let s = new([4, 2], Vec3::new(1.0, 1.0, 0.0), 8).unwrap();
        assert_eq!(s.holds(Vec3::new(1.0, 1.0, 0.0).normalize()), 1.0);
        assert_eq!(s.holds(Vec3::new(-1.0, 1.0, 0.0).normalize()), 0.0);
        assert_eq!(s.holds(-s.toward), 0.0);
        assert!(new([4, 2], Vec3::Y, 7).is_err(), "a number is missing");
        assert!(new([4, 2], Vec3::NEG_Y, 8).is_err(), "the sun is down");
    }
}
