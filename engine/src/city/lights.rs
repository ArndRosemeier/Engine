//! What a city's lamps look like from above, on the planet's own ground: from
//! the street's own light, which [`super::look`] draws, out to a spot seen
//! from orbit.
use super::plan::{CityGround, CityPlan};
use crate::rng::smoothstep;
use glam::{Vec2, Vec3};

/// Texels up to this wide ask the plan itself, metres.
pub(super) const PLAN_M: f32 = 30.0;

impl CityPlan {
    /// The light of the city's lamps at a place of its plan, linear: the mean
    /// over a spot `finest_m` metres wide, so that it does not flicker from
    /// far away. For [`crate::globe::GlobeGenerator::lights`] of a planet on
    /// which a game stands a city itself; [`super::SettledGlobe`] does it for
    /// its own. From near by it leaves out what the city keeps out of.
    pub fn lights(&self, p: Vec2, finest_m: f32) -> Vec3 {
        let wide = smoothstep(800.0, 2500.0, finest_m);
        let own = match wide < 1.0 && self.kept_out(p) {
            true => wide,
            false => 1.0,
        };
        self.glow(p, finest_m, || self.ground(p)) * own
    }

    /// [`Self::lights`] of a city that may be no more than a sketch yet:
    /// `ground` says what lies there, asked only from near by.
    pub(super) fn glow(&self, p: Vec2, finest: f32, ground: impl Fn() -> CityGround) -> Vec3 {
        // The glow goes on past the last houses.
        let share = self.built(p, finest, 1.15, 0.38);
        if share < 1e-4 {
            return Vec3::ZERO;
        }
        let core_m = self.spec().core_m;
        let core = (-p.length_squared() / (core_m * core_m * 2.0)).exp();
        let fine = 1.0 - smoothstep(60.0, 260.0, finest);
        let mut street = 1.0;
        if finest < 800.0 {
            // Quarters that sleep, parks, and busy ones.
            street += self.patchy(p + Vec2::splat(3000.0), 380.0) * 1.6;
            street = street.max(0.15);
        }
        if fine > 0.0 {
            let lit = if finest < PLAN_M {
                match ground() {
                    CityGround::Lane | CityGround::Street => 2.6,
                    CityGround::Paved => 0.9,
                    CityGround::Green => 0.35,
                    _ => 0.0,
                }
            } else {
                // Its main streets, and quarters that sleep.
                let u = self.straighten(p);
                let line = |v: f32| {
                    let off = (v / 420.0 - (v / 420.0).round()).abs() * 420.0;
                    (-(off / (20.0 + finest * 0.6)).powi(2)).exp()
                };
                0.4 + 2.2 * line(u.x).max(line(u.y))
            };
            street *= 1.0 + (lit - 1.0) * fine;
        }
        let warm = Vec3::new(1.0, 0.66, 0.34).lerp(Vec3::new(1.0, 0.86, 0.68), core);
        // Seen from near enough to tell streets apart, it is as bright as
        // the city's own streets (`street.wgsl`), which it joins.
        let warm = warm.lerp(Vec3::new(1.0, 0.58, 0.27), fine);
        let bright = (0.3 + 0.9 * core) * (1.0 - fine) + 0.16 * fine;
        warm * bright * street * share
    }

    /// How densely it is built at a place, seen in spots `finest` wide.
    /// `bright`: 1 spreads it evenly over a wide spot, less keeps a small
    /// town's lamps in sight from far away, as eyes do.
    pub(super) fn built(&self, p: Vec2, finest: f32, reach: f32, bright: f32) -> f32 {
        let r = self.spec().radius_m * reach;
        let wide = r * r + finest * finest;
        let far = p.length_squared() / wide;
        let small = r * r / wide;
        // A disc with a soft rim from near by, a spot from far away.
        let ragged = match finest < 1500.0 {
            true => self.patchy(p, 900.0) * 0.55,
            false => 0.0,
        };
        let disc = 1.0 - smoothstep(0.45, 1.15, far.sqrt() + ragged);
        let spot = (-far * 1.4).exp();
        small.powf(bright) * (disc + (spot - disc) * smoothstep(0.15, 0.8, 1.0 - small))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::city::CitySpec;

    #[test]
    fn a_city_shines_from_far_and_leaves_out_what_it_keeps_out_of() {
        let out = [
            (-900.0, -900.0),
            (900.0, -900.0),
            (900.0, -200.0),
            (-900.0, -200.0),
        ];
        let plan = CityPlan::sketch(CitySpec {
            radius_m: 800.0,
            keep_out: vec![out.map(Vec2::from).to_vec()],
            ..CitySpec::default()
        });
        let (port, town) = (Vec2::new(0.0, -400.0), Vec2::new(0.0, 400.0));
        assert!(plan.lights(port, 300.0) == Vec3::ZERO && plan.lights(town, 300.0).x > 0.02);
        let (near, far) = (
            plan.lights(Vec2::ZERO, 3000.0).x,
            plan.lights(Vec2::ZERO, 60_000.0).x,
        );
        assert!(
            plan.lights(port, 3000.0).x > 0.02 && far > 0.01 && far < near,
            "{near} {far}"
        );
    }
}
