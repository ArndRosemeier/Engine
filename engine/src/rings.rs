//! What a planet's rings are made of, from the inside out: how much ice
//! there is at each radius and how bright it is. One table for the picture
//! (`space_sky.wgsl`) and for the chunks one flies between.

use crate::rng::{smoothstep, SplitMix64};
use crate::space_sky::{Planet, PlanetRings};
use glam::{DQuat, DVec3};
use std::sync::{Arc, Mutex};

/// Entries of a table, inner edge to outer edge.
pub(crate) const STEPS: usize = 4096;
/// Half the rings' thickness, metres.
pub(crate) const HALF_M: f64 = 40.0;

/// How much light the rings stop at each step, straight through, 0..1 before
/// their `density`; and how bright their ice is, 1 the brightest.
#[derive(Debug)]
pub(crate) struct Profile(pub Vec<[f32; 2]>);

/// Smooth noise along a line, -1..1.
struct Line(Vec<f32>);

impl Line {
    fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        Self((0..1024).map(|_| rng.range(-1.0, 1.0)).collect())
    }
    fn at(&self, x: f32) -> f32 {
        let (i, f) = (x.floor(), x - x.floor());
        let v = |k: f32| self.0[(i + k).rem_euclid(1024.0) as usize];
        v(0.0) + (v(1.0) - v(0.0)) * smoothstep(0.0, 1.0, f)
    }
    fn fbm(&self, x: f32, octaves: u32, gain: f32) -> f32 {
        let (mut amp, mut freq, mut sum) = (1.0, 1.0, 0.0);
        for i in 0..octaves {
            sum += amp * self.at(x * freq + 91.7 * i as f32);
            amp *= gain;
            freq *= 2.17;
        }
        sum
    }
}

impl Profile {
    /// Like the rings of Saturn in kind, other in every seed: a thin inner
    /// part, a dense bright one, a lane a moon has swept, an outer part with
    /// waves, narrow gaps, and a sharp outer edge.
    fn new(seed: u32) -> Self {
        let mut rng = SplitMix64::new(u64::from(seed) ^ 0x7269_6e67);
        let line = Line::new(rng.next_u64());
        let (dense, lane) = (rng.range(0.16, 0.34), rng.range(0.56, 0.72));
        let wide = rng.range(0.025, 0.06);
        let gaps: Vec<(f32, f32)> = (0..7)
            .map(|i| {
                let from = if i < 4 { lane + wide } else { dense };
                let wide = rng.range(0.0008, 0.0045);
                (rng.range(from, 0.985), wide)
            })
            .collect();
        // Waves that a moon stirs up run outwards and grow shorter.
        let waves: Vec<(f32, f32)> = (0..6)
            .map(|_| (rng.range(lane + wide, 0.95), rng.range(0.4, 1.0)))
            .collect();
        let steps = (0..STEPS).map(|i| {
            let t = (i as f32 + 0.5) / STEPS as f32;
            let coarse = line.fbm(t * 9.0, 4, 0.6);
            let fine = line.fbm(t * 70.0 + 300.0, 5, 0.82);
            // The thin part: faint, with brighter plateaus.
            let thin = 0.13 + 0.16 * smoothstep(0.1, 0.35, coarse) + 0.05 * fine;
            let thick = 0.90 + 0.10 * coarse + 0.15 * fine;
            let outer = 0.62 + 0.08 * coarse + 0.055 * fine;
            let inside = smoothstep(dense - 0.02, dense + 0.012, t + 0.01 * coarse);
            let mut v = thin + (thick - thin) * inside;
            let beyond = smoothstep(lane - 0.003, lane + 0.003, t);
            let past = smoothstep(lane + wide - 0.004, lane + wide + 0.004, t);
            let swept = 0.09 + 0.10 * smoothstep(0.2, 0.7, line.fbm(t * 160.0, 3, 0.6));
            v += (swept - v) * beyond;
            v += (outer - v) * past;
            for &(at, strong) in &waves {
                let out = t - at;
                if out > 0.0 && out < 0.03 {
                    let wave = (out * out * 2.6e5 + out * 900.0).sin();
                    v += 0.22 * strong * wave * (1.0 - out / 0.03) * past;
                }
            }
            for &(at, half) in &gaps {
                v *= smoothstep(half * 0.7, half, (t - at).abs());
            }
            v *= smoothstep(0.0, 0.03, t) * smoothstep(1.0, 0.998, t);
            // Dense parts grind their ice clean; thin ones are dusty.
            let clean = 0.50 + 0.30 * inside - 0.13 * beyond + 0.10 * coarse + 0.13 * fine;
            [v.clamp(0.0, 1.0), clean.clamp(0.2, 1.0)]
        });
        Self(steps.collect())
    }

    /// The table of `seed`, made once.
    pub fn of(seed: u32) -> Arc<Self> {
        static MADE: Mutex<Vec<(u32, Arc<Profile>)>> = Mutex::new(Vec::new());
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, p)) = made.iter().find(|m| m.0 == seed) {
            return p.clone();
        }
        // (A sky has 8 planets at most.)
        if made.len() >= 16 {
            made.remove(0);
        }
        let new = Arc::new(Self::new(seed));
        made.push((seed, new.clone()));
        new
    }

    /// How much light they stop a share `t` of the way out.
    pub fn stops(&self, t: f32) -> f32 {
        if !(0.0..1.0).contains(&t) {
            return 0.0;
        }
        let x = (t * STEPS as f32 - 0.5).max(0.0);
        let i = x as usize;
        let (a, b) = (self.0[i][0], self.0[(i + 1).min(STEPS - 1)][0]);
        a + (b - a) * (x - i as f32)
    }
}

impl PlanetRings {
    /// How much light the rings of a planet with the face `seed` stop
    /// `radii` from its middle, straight through them: 0 in a gap or beyond
    /// their edges, up to `density`.
    pub fn stops(&self, seed: u32, radii: f32) -> f32 {
        let t = (radii - self.inner) / (self.outer - self.inner).max(1e-4);
        Profile::of(seed).stops(t) * self.density
    }
}

impl PlanetRings {
    /// How much of the light from `to` the rings of `planet` keep from `eye`.
    pub(crate) fn hides(&self, planet: &Planet, eye: DVec3, to: DVec3) -> f32 {
        let pole = planet.turn.as_dquat() * DVec3::Y;
        let at = eye - planet.at;
        let (high, slope) = (at.dot(pole), to.dot(pole));
        // How much of the layer lies on the way.
        let share = if high * slope < 0.0 {
            (high.abs() / HALF_M * 0.5 + 0.5).min(1.0)
        } else {
            (0.5 - high.abs() / HALF_M * 0.5).max(0.0)
        };
        if share <= 0.0 {
            return 0.0;
        }
        let slope = if slope.abs() < 1e-4 { 1e-4 } else { slope };
        let t = (-high / slope).max(0.0);
        let radii = (at + to * t).length() / planet.radius_m;
        let through = 1.0 - self.stops(planet.face.seed, radii as f32).min(0.995);
        1.0 - through.powf((share / slope.abs().max(0.05)) as f32)
    }

    /// The axes of the rings as their chunks have gone round: along the
    /// plane, up from it, along the plane.
    pub(crate) fn axes(&self, planet: &Planet) -> DQuat {
        let round = DQuat::from_rotation_y(self.turned_deg.to_radians());
        (planet.turn.as_dquat() * round).normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Color;
    use crate::space_sky::PlanetFace;

    #[test]
    fn rings_have_edges_a_dense_part_and_gaps() {
        let rings = PlanetRings::new(1.5, 2.5, Color::rgb(200, 190, 170));
        for seed in [1, 9, 77] {
            let all: Vec<f32> = (0..2000)
                .map(|i| rings.stops(seed, 1.4 + i as f32 * 0.0006))
                .collect();
            assert!(all[0] == 0.0 && all[1999] == 0.0);
            let many = |f: &dyn Fn(f32) -> bool| all.iter().filter(|&&v| f(v)).count();
            assert!(many(&|v| v > 0.75) > 200, "a dense part");
            assert!(many(&|v| v > 0.0 && v < 0.25) > 60, "thin parts");
        }
    }

    #[test]
    fn rings_shade_what_lies_behind_them() {
        let rings = PlanetRings::new(1.5, 2.5, Color::rgb(200, 190, 170));
        let p = Planet::new(DVec3::ZERO, 6.0e7, PlanetFace::gas(9)).rings(rings);
        let sun = DVec3::new(0.0, 1.0, 0.2).normalize();
        let dense = (150..250)
            .map(|i| f64::from(i) / 100.0)
            .find(|&r| rings.stops(9, r as f32) > 0.8)
            .expect("a dense part");
        let over = |high: f64| rings.hides(&p, DVec3::new(dense * 6.0e7, high, 0.0), sun);
        assert_eq!(over(500.0), 0.0);
        assert!(over(-500.0) > 0.75);
        // In the layer itself, as much as lies above.
        assert!(over(0.0) > 0.3 && over(0.0) < over(-500.0));
    }
}
