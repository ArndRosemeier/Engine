//! Rings of bent space that run out from a place and bend what one sees
//! through them: the shock of something huge that appears or is gone, a
//! gravity wave, the blast of a weapon in a vacuum.
//!
//! [`crate::world::World::send_ripple`] starts one. It runs by itself, like a
//! clear ball of glass that grows, and is gone after its time. It bends the
//! sky and every solid thing behind it, and leaves what stands before it as
//! it is. What see-through things, smoke and light it passes are bent along.

use crate::error::{EngineError, EngineResult};
use glam::Vec3;

/// Most ripples at once; another one takes the place of the oldest.
pub const MAX_RIPPLES: usize = 8;

/// One of them, as it starts. See the [module](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ripple {
    pub at: Vec3,
    /// How wide it is at the start, metres.
    pub radius: f32,
    /// How fast it grows, metres a second.
    pub speed: f32,
    /// How thick its rim is, as a share of its radius.
    pub rim: f32,
    /// How far it turns light at its rim, degrees.
    pub bend_deg: f32,
    /// How long it lasts; it weakens all the way.
    pub seconds: f32,
    /// A light its rim has of its own, linear. Black for bent space alone.
    pub light: Vec3,
}

impl Ripple {
    /// One that starts `radius` wide and grows ten times that a second.
    pub fn new(at: impl Into<Vec3>, radius: f32) -> Self {
        Self {
            at: at.into(),
            radius,
            speed: radius * 10.0,
            rim: 0.12,
            bend_deg: 9.0,
            seconds: 2.5,
            light: Vec3::ZERO,
        }
    }

    pub fn speed(mut self, metres_a_second: f32) -> Self {
        self.speed = metres_a_second;
        self
    }

    pub fn rim(mut self, share: f32) -> Self {
        self.rim = share;
        self
    }

    pub fn bend_deg(mut self, degrees: f32) -> Self {
        self.bend_deg = degrees;
        self
    }

    pub fn seconds(mut self, seconds: f32) -> Self {
        self.seconds = seconds;
        self
    }

    pub fn light(mut self, light: impl Into<Vec3>) -> Self {
        self.light = light.into();
        self
    }

    fn validate(&self) -> EngineResult<()> {
        let within = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        let sound = self.at.is_finite()
            && within(self.radius, 0.0, 1e6)
            && within(self.speed, 0.0, 1e6)
            && within(self.rim, 0.01, 1.0)
            && within(self.bend_deg, 0.0, 45.0)
            && within(self.seconds, 0.01, 60.0)
            && self.light.is_finite()
            && self.light.min_element() >= 0.0;
        if sound {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(
                "a ripple needs a radius and a speed up to 1e6, a rim of 0.01..1, a bend of \
                 0..45 degrees, 0.01..60 seconds and a light from 0 up"
                    .into(),
            ))
        }
    }
}

/// Those that run now, as the shader takes them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RipplesRaw {
    /// Place and radius; rim (m) and bend (radians); light.
    pub rows: [[[f32; 4]; 3]; MAX_RIPPLES],
    pub count: usize,
}

/// The world's ripples, and how old each is.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ripples(Vec<(Ripple, f32)>);

impl Ripples {
    pub fn send(&mut self, ripple: Ripple) -> EngineResult<()> {
        ripple.validate()?;
        if self.0.len() >= MAX_RIPPLES {
            self.0.remove(0);
        }
        self.0.push((ripple, 0.0));
        Ok(())
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn tick(&mut self, dt: f32) {
        for (_, age) in &mut self.0 {
            *age += dt;
        }
        self.0.retain(|(r, age)| *age < r.seconds);
    }

    pub fn raw(&self) -> RipplesRaw {
        let mut raw = RipplesRaw::default();
        for (row, (r, age)) in raw.rows.iter_mut().zip(&self.0) {
            let radius = r.radius + r.speed * age;
            let left = 1.0 - age / r.seconds;
            *row = [
                r.at.extend(radius).into(),
                [
                    (radius * r.rim).max(1e-3),
                    r.bend_deg.to_radians() * left * left,
                    0.0,
                    0.0,
                ],
                (r.light * left * left).extend(0.0).into(),
            ];
            raw.count += 1;
        }
        raw
    }
}

impl crate::world::World {
    /// Let a ring of bent space run out from a place (README "Bent space and
    /// shaken senses"). It is gone by itself.
    ///
    /// # Errors
    /// When one of its numbers is out of range.
    pub fn send_ripple(&mut self, ripple: Ripple) -> EngineResult<()> {
        self.ripples.send(ripple)
    }

    /// Take all of them away, for a cut to another place.
    pub fn clear_ripples(&mut self) {
        self.ripples.clear();
    }

    pub(crate) fn ripples_raw(&self) -> RipplesRaw {
        self.ripples.raw()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ripple_grows_weakens_and_goes() {
        let mut all = Ripples::default();
        all.send(Ripple::new(Vec3::X, 2.0).speed(10.0).seconds(1.0))
            .unwrap();
        let first = all.raw();
        all.tick(0.5);
        let then = all.raw();
        assert_eq!(then.rows[0][0], [1.0, 0.0, 0.0, 7.0]);
        assert!(then.rows[0][1][1] < first.rows[0][1][1] * 0.5);
        all.tick(0.6);
        assert_eq!(all.raw().count, 0);
        assert!(all.send(Ripple::new(Vec3::NAN, 1.0)).is_err());
        for _ in 0..20 {
            all.send(Ripple::new(Vec3::ZERO, 1.0)).unwrap();
        }
        assert_eq!(all.raw().count, MAX_RIPPLES);
    }
}
