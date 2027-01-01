//! What a planet's rings are made of, from the inside out: how much ice
//! there is at each radius and how bright it is. One table for the picture
//! (`space_sky.wgsl`) and for the chunks one flies between.

use crate::asteroid::{Asteroid, Look};
use crate::color::Color;
use crate::custom_material::CustomMaterial;
use crate::drift::{DriftField, DriftModel, DriftRule};
use crate::error::EngineResult;
use crate::rng::{mix64, smoothstep, SplitMix64};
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
        // How much of the layer lies on the way. The chunks nearby cast their
        // own shadows, so in the layer itself it counts for less.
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
        let all = 1.0 - through.powf((1.0 / slope.abs().max(0.05)) as f32);
        all * (share * share) as f32
    }

    /// The light sunlit rings of `planet` throw at `eye`: from the side of
    /// their pole and from the other, as shares of the sunlight on them.
    pub(crate) fn shine(&self, planet: &Planet, eye: DVec3, to_sun: DVec3) -> [f32; 2] {
        let pole = planet.turn.as_dquat() * DVec3::Y;
        let at = eye - planet.at;
        let high = at.dot(pole);
        let radii = (at - pole * high).length() / planet.radius_m;
        // They fill half the sky near them, less and less from farther up.
        let wide = f64::from(self.outer - self.inner) * planet.radius_m;
        let near = (1.0 - high.abs() / (wide * 0.5)).max(0.0).powi(2) as f32;
        let stops = self.stops(planet.face.seed, radii as f32);
        // The side the sun is on is bright, light also comes through.
        let sunny = to_sun.dot(pole).abs() as f32;
        let same = high * to_sun.dot(pole) > 0.0;
        let plate = stops
            * sunny
            * if same {
                0.45
            } else {
                0.4 * (1.0 - 0.8 * stops)
            };
        let inside = (1.0 - high.abs() / HALF_M).max(0.0) as f32;
        let all_round = stops * 0.10;
        let of = |side: bool| {
            let plate = if side { plate * near } else { 0.0 };
            plate + (all_round - plate) * inside
        };
        [of(high < 0.0), of(high >= 0.0)]
    }

    /// The chunks of ice the rings of `planet` are made of, to fly between
    /// them: blocks of half a metre up to boulders of 12 m, as thick as the
    /// picture of the rings is there and gone in its gaps, and dark where the
    /// planet's shadow lies. `to_sun` is the way to the sun. Takes a moment:
    /// make it on a loading thread, and add it when one comes near.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # use engine::glam::DVec3;
    /// # fn f(world: &mut World, planet: &Planet, sun: DVec3) -> EngineResult<()> {
    /// let Some(rings) = planet.rings else { return Ok(()) };
    /// let ice = world.add_drift(rings.ice(planet, sun)?)?;
    /// // Every frame:
    /// world.place_drift(ice, planet.at, rings.axes(planet))?;
    /// # Ok(()) }
    /// ```
    pub fn ice(&self, planet: &Planet, to_sun: DVec3) -> EngineResult<DriftField> {
        let seed = mix64(u64::from(planet.face.seed) ^ 0x1CE);
        let plain = Asteroid::ice(0, 10.0).colors();
        // Ice in the colour of these rings, paler than their dust.
        let hue = |c: Color| {
            let pale = self.color.r.max(self.color.g).max(self.color.b).max(1e-3);
            let by = |own: f32, v: f32| v * (0.1 + 0.9 * own / pale);
            Color {
                r: by(self.color.r, c.r),
                g: by(self.color.g, c.g),
                b: by(self.color.b, c.b),
                a: 1.0,
            }
        };
        let look = Look {
            dust: hue(plain.dust),
            rock: hue(plain.rock),
            fresh: hue(plain.fresh),
            metal: 0.0,
        };
        let blocks = (0..8)
            .map(|k| DriftModel::block(mix64(seed ^ k), look))
            .collect::<EngineResult<_>>()?;
        let rule = Ice {
            rings: *self,
            profile: Profile::of(planet.face.seed),
            radius_m: planet.radius_m,
            to_sun: self.axes(planet).inverse() * to_sun.normalize_or(DVec3::Y),
        };
        Ok(DriftField::new(seed, rule, blocks, Vec::new())
            .sizes(0.5, 12.0)
            .per_km3(ICE_PER_KM3)
            .steep(2.9)
            .land_from(f32::INFINITY)
            .material(Self::ice_material())
            .before_light(true)
            .tumble(0.6)
            .at_most(ICE_SEEN))
    }

    fn ice_material() -> CustomMaterial {
        let stone = include_str!("asteroid/ground.wgsl");
        let stone = stone.replace("fn material(", "fn stone_material(");
        CustomMaterial::new("ring ice", stone + include_str!("rings/ice.wgsl"))
    }

    /// The axes of the rings as their chunks have gone round: along the
    /// plane, up from it, along the plane.
    pub fn axes(&self, planet: &Planet) -> DQuat {
        let round = DQuat::from_rotation_y(self.turned_deg.to_radians());
        (planet.turn.as_dquat() * round).normalize()
    }
}

/// Chunks in a cubic kilometre of the densest ring.
const ICE_PER_KM3: f32 = 1.6e6;
/// Chunks seen at a time.
const ICE_SEEN: usize = 500_000;

/// Where the chunks of a planet's rings are, in metres from its middle, y up
/// from their plane.
struct Ice {
    rings: PlanetRings,
    profile: Arc<Profile>,
    radius_m: f64,
    to_sun: DVec3,
}

impl Ice {
    /// How much light is stopped straight through the rings over there.
    fn stops(&self, at: DVec3) -> f32 {
        let (lo, hi) = (self.rings.inner, self.rings.outer);
        let t = ((at.x.hypot(at.z) / self.radius_m) as f32 - lo) / (hi - lo).max(1e-4);
        self.profile.stops(t) * self.rings.density
    }
}

impl DriftRule for Ice {
    fn amount(&self, at: DVec3) -> f32 {
        // Most of it close to the middle of the layer.
        let up = (at.y.abs() / HALF_M) as f32;
        if up >= 1.0 {
            return 0.0;
        }
        let stops = self.stops(at).min(0.98);
        (-(1.0 - stops).ln() / 2.5).min(1.0) * (1.0 - up * up)
    }

    fn holds(&self, min: DVec3, max: DVec3) -> bool {
        min.y < HALF_M && max.y > -HALF_M
    }

    fn sunlight(&self, at: DVec3) -> f32 {
        let at = DVec3::new(at.x, at.y.clamp(-HALF_M, HALF_M), at.z);
        // The planet's shadow, with a soft edge.
        let back = at.dot(self.to_sun);
        let aside = (at - self.to_sun * back).length() / self.radius_m;
        let free = match back < 0.0 {
            true => smoothstep(0.997, 1.003, aside as f32),
            false => 1.0,
        };
        // Less gets to the far side of a dense ring. (How much does at the
        // eye is in the scene's own light already.)
        let down = (0.5 - at.y * self.to_sun.y.signum() / HALF_M * 0.5) as f32;
        free * (1.0 - 0.4 * down * self.stops(at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn chunks_of_ice_fill_the_dense_rings_and_leave_the_gaps() {
        let rings = PlanetRings::new(1.5, 2.5, Color::rgb(200, 190, 170));
        let rule = Ice {
            rings,
            profile: Profile::of(9),
            radius_m: 6.0e7,
            to_sun: DVec3::new(0.0, 0.6, 0.8),
        };
        let at = |r: f64, up: f64| DVec3::new(r * 6.0e7, up, 0.0);
        assert_eq!(rule.amount(at(1.4, 0.0)) + rule.amount(at(2.6, 0.0)), 0.0);
        let dense = (150..250)
            .map(|i| f64::from(i) / 100.0)
            .find(|&r| rings.stops(9, r as f32) > 0.8)
            .expect("a dense part");
        assert!(rule.amount(at(dense, 0.0)) > 0.5);
        assert_eq!(rule.amount(at(dense, 50.0)), 0.0);
        assert!(rule.holds(at(dense, 20.0), at(dense, 90.0)));
        assert!(!rule.holds(at(dense, 41.0), at(dense, 90.0)));
        // Brighter on the side of the sun, dark behind the planet.
        assert!(rule.sunlight(at(dense, 39.0)) > rule.sunlight(at(dense, -39.0)) + 0.15);
        let low = Ice {
            to_sun: DVec3::new(-1.0, 0.1, 0.0).normalize(),
            ..rule
        };
        assert_eq!(low.sunlight(at(dense, 0.0)), 0.0);
    }

    // Over budget: 20 to 45 ms; a shader that does not build stops every game
    // that draws with it.
    #[test]
    fn the_ice_material_compiles() {
        PlanetRings::ice_material().check().unwrap();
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
        assert!(over(0.0) > 0.1 && over(0.0) < over(-500.0));
    }
}
