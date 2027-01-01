//! Giants of gas ([`crate::space_sky::PlanetFace::gas`]) seen from near and
//! from within: their winds and storms ([`flow`]), and how high and how light
//! it is among their clouds.
//!
//! A giant has no ground. Its radius is where the tops of the highest wide
//! clouds lie; towers stand up to 85 km over that, a deck of pale clouds goes
//! down to 22 km under it, clear golden air lies below and a brown deck from
//! 52 to 92 km down. From [`DEEP_M`] on all is dark.

pub(crate) mod flow;

use crate::space_sky::{Planet, SkySun};
use glam::{DVec3, Vec3};

/// How far below its radius a giant's last daylight ends, metres.
pub const DEEP_M: f64 = 150.0e3;
/// How high its tallest clouds stand, metres.
pub const TOWERS_M: f64 = 85.0e3;
/// The speed of the strongest winds, metres a second.
const WIND: f64 = 150.0;
/// The clouds are drawn as volume from this height down, and nothing else
/// from the second one.
const NEAR_KM: (f64, f64) = (900.0, 300.0);
/// How wide a giant looks (its radius over its distance) when its gas begins
/// to flow, and when nothing else is drawn.
const SEEN: (f64, f64) = (0.03, 0.05);

/// How many turns of the wind `planet`'s clouds have made.
pub(crate) fn turns(planet: &Planet) -> f64 {
    planet.weather_s * WIND / planet.radius_m
}

/// How much of a giant's flow an eye at `eye` is shown, 0 to 1.
pub(crate) fn flows(planet: &Planet, eye: DVec3) -> f32 {
    if !planet.face.gas {
        return 0.0;
    }
    let wide = planet.radius_m / (planet.at - eye).length().max(1.0);
    ((wide - SEEN.0) / (SEEN.1 - SEEN.0)).clamp(0.0, 1.0) as f32
}

/// How high `eye` is over a planet's radius, metres.
pub(crate) fn height(planet: &Planet, eye: DVec3) -> f64 {
    (eye - planet.at).length() - planet.radius_m
}

/// How much of the clouds is drawn as volume for an eye `height_m` up.
pub(crate) fn volume(height_m: f64) -> f32 {
    ((NEAR_KM.0 - height_m / 1000.0) / (NEAR_KM.0 - NEAR_KM.1)).clamp(0.0, 1.0) as f32
}

/// The light among a giant's clouds: what is left of the sun, and the glow
/// from all round. `None` above them and for planets with a ground.
pub(crate) fn light_within(planet: &Planet, sun: &SkySun, eye: DVec3) -> Option<(f32, Vec3)> {
    let high = height(planet, eye);
    if !planet.face.gas || high > TOWERS_M {
        return None;
    }
    let up = (eye - planet.at).normalize_or(DVec3::Y).as_vec3();
    let mu = up.dot(sun.toward.normalize_or(Vec3::Y));
    let day = crate::rng::smoothstep(-0.10, 0.10, mu);
    let km = (high / 1000.0) as f32;
    // As the shader has it (gas_dive.wgsl): clear air, and the pale deck.
    let air = (-km / 34.0).clamp(-4.0, 5.0).exp() * 34.0 / 700.0 / (mu + 0.06).max(0.06);
    let deck = crate::rng::smoothstep(20.0, -25.0, km) * 1.3;
    let low = crate::rng::smoothstep(-50.0, -90.0, km) * 4.0;
    let left = day * (-(air * 0.6 + deck + low)).exp();
    let [pale, brown, _] = planet.face.colors.map(|c| c.to_vec3());
    let gold = pale * 0.45 + brown * 0.55;
    let deep = ((km - 10.0).min(0.0) / 46.0).exp();
    let inside = crate::rng::smoothstep(85.0, 0.0, km);
    let glow = gold * sun.color * (sun.light * day * deep * inside * (0.25 + 0.45 * mu.max(0.0)));
    Some((left, glow))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space_sky::PlanetFace;

    #[test]
    fn it_gets_darker_all_the_way_down() {
        let giant = Planet::new(DVec3::ZERO, 7.0e7, PlanetFace::gas(1));
        let sun = SkySun::new(Vec3::Y, 5800.0);
        let at = |km: f64| light_within(&giant, &sun, DVec3::Y * (7.0e7 + km * 1000.0));
        assert!(at(90.0).is_none());
        let lights: Vec<f32> = [40.0, 0.0, -35.0, -75.0, -140.0]
            .map(|km| at(km).unwrap().0)
            .to_vec();
        assert!(lights.windows(2).all(|w| w[0] > w[1]), "{lights:?}");
        assert!(lights[0] > 0.9 && lights[4] < 0.01, "{lights:?}");
        // No sun on the night side, and none of this on a world of rock.
        let (left, glow) = light_within(&giant, &sun, DVec3::NEG_Y * 7.0e7).unwrap();
        assert_eq!((left, glow), (0.0, Vec3::ZERO));
        let rock = Planet {
            face: PlanetFace::barren(1),
            ..giant
        };
        assert!(light_within(&rock, &sun, DVec3::Y * 7.0e7).is_none());
    }
}
