//! Where a [`LivingGlobe`](super::LivingGlobe) has clouds: belts of weather,
//! fronts drawn out by the wind, and storms that wind it up.

use super::noise::{fbm, noise_d};
use crate::ease::smoothstep;
use crate::rng::SplitMix64;
use glam::{DQuat, DVec3};

/// Air that turns round a low.
#[derive(Clone, Copy, Debug)]
struct Storm {
    middle: DVec3,
    /// How wide, as a share of the radius.
    wide: f64,
    /// Turns from its rim to its eye.
    turns: f64,
    /// How deep a low it is, 0 to 1.
    low: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct Weather {
    seed: u32,
    storms: Vec<Storm>,
}

impl Weather {
    pub fn new(seed: u32) -> Self {
        let mut dice = SplitMix64::new(u64::from(seed) ^ 0x57_0e_a7);
        let mut roll = move || (dice.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let storms = (0..34)
            .map(|i| {
                // Most in the belts of the west winds, a few small and tight
                // ones in the warm seas.
                let warm = i % 11 == 0;
                let side = if roll() < 0.5 { -1.0 } else { 1.0 };
                let lat = side
                    * if warm {
                        0.17 + 0.2 * roll()
                    } else {
                        0.62 + 0.5 * roll()
                    };
                let (s, c) = (roll() * std::f64::consts::TAU).sin_cos();
                Storm {
                    middle: DVec3::new(c * lat.cos(), lat.sin(), s * lat.cos()),
                    wide: if warm {
                        0.07 + 0.05 * roll()
                    } else {
                        0.14 + 0.16 * roll()
                    },
                    // Against the clock north of the equator, with it south.
                    turns: side * if warm { 1.1 } else { 0.45 + 0.35 * roll() },
                    low: if warm {
                        0.9
                    } else {
                        0.35 + 0.5 * roll() as f32
                    },
                }
            })
            .collect();
        Self { seed, storms }
    }

    /// How much of the sky over `direction` is cloud, 0 to 1. `radius` only
    /// says what `finest_m` is a share of.
    pub fn cover(&self, direction: DVec3, radius: f64, finest_m: f32) -> f32 {
        let finest = (f64::from(finest_m) / radius) as f32;
        let (mut p, mut wet) = (direction, 0.0);
        for s in &self.storms {
            let far = (direction - s.middle).length() / s.wide;
            if far >= 1.0 {
                continue;
            }
            let near = 1.0 - far;
            p = DQuat::from_axis_angle(s.middle, -s.turns * std::f64::consts::TAU * near * near)
                * p;
            let near = near as f32;
            // Thick round the middle, clear in the eye and at the rim.
            wet += s.low * smoothstep(0.0, 0.55, near) * (1.0 - 0.9 * smoothstep(0.95, 1.0, near));
        }
        let of = |salt, wave, octaves, gain, at: DVec3| {
            fbm(
                at,
                self.seed.wrapping_add(salt),
                wave,
                octaves,
                gain,
                finest,
            )
        };
        // Winds blow along the parallels and draw the clouds out.
        let bend = |salt| f64::from(noise_d(p * 2.4, self.seed.wrapping_add(salt)).0) * 0.16;
        let w = p * DVec3::new(1.0, 1.9, 1.0) + DVec3::new(bend(1), bend(2), bend(3));
        let wide = of(11, 0.55, 5, 0.52, w);
        let fine = of(12, 0.085, 8, 0.64, w + DVec3::splat(f64::from(wide) * 0.03));
        // Wet at the equator and in the west winds, dry between them.
        let lat = direction.y.clamp(-1.0, 1.0).asin() as f32;
        let belt = 0.11 * (6.0 * lat).cos() + 0.05 * smoothstep(0.5, 1.0, lat.abs());
        let all = 0.43 + belt + wide * 0.52 + fine * 0.46 + wet * 0.30;
        smoothstep(0.40, 0.90, all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn some_of_the_sky_is_clear_and_some_is_not() {
        let w = Weather::new(5);
        let (mut clear, mut thick, n) = (0, 0, 400);
        for i in 0..n {
            let y = 1.0 - 2.0 * (f64::from(i) + 0.5) / f64::from(n);
            let (s, c) = (f64::from(i) * 2.399_963).sin_cos();
            let r = (1.0 - y * y).sqrt();
            let cover = w.cover(DVec3::new(r * c, y, r * s), 6.4e6, 20_000.0);
            assert!((0.0..=1.0).contains(&cover));
            clear += i32::from(cover < 0.1);
            thick += i32::from(cover > 0.6);
        }
        assert!(clear > n / 8 && thick > n / 10, "{clear} {thick}");
    }
}
