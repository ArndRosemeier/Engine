//! Where the world stands in a solar system.
//!
//! The world itself stays small: `f32` metres round its middle, where
//! physics, ground and the picture are exact. A [`SpaceAnchor`] says where in
//! a [`StarSystem`] that middle is and how the world is turned there. All that
//! comes from the system (the sky's planets and suns, a station, another
//! ship) is worked out in `f64` seen from the anchor, and only then rounded.
//!
//! * **In space** the anchor goes with the ship ([`SpaceAnchor::near`]), so
//!   the ship stands at the world's middle and the system goes by.
//! * **On the ground** it is fixed to the planet with +Y up
//!   ([`SpaceAnchor::on_ground`]): grass, water, physics and people are as on
//!   any land.
//!
//! What a game placed itself stays where it is in the world when the anchor
//! is changed: place it again, by [`SpaceAnchor::place`] or
//! [`SpaceAnchor::to_new`].

use crate::place::Place;
use crate::space_sky::{Planet, PlanetRings, SkySun, SpaceSky, MAX_PLANETS, MAX_SUNS};
use crate::star_system::{BodyKey, SpaceBody, SpaceFrame, SpaceMotion, StarSystem};
use glam::{DMat3, DQuat, DVec3, Vec3};

/// Where the world's middle is, and how the world is turned. See the
/// [module](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpaceAnchor {
    pub frame: SpaceFrame,
    /// The world's zero in the frame, metres.
    pub at: DVec3,
    /// The world's axes in the frame's.
    pub turn: DQuat,
}

impl SpaceAnchor {
    /// At a place, the world's axes those of the frame.
    pub fn new(frame: SpaceFrame, at: DVec3) -> Self {
        Self {
            frame,
            at,
            turn: DQuat::IDENTITY,
        }
    }

    /// Fixed to a body's ground: `toward` is a direction in the body's own
    /// axes, `height_m` counts from its radius. World +Y is up; with a
    /// heading of 0, +Z is north (+X then west), and a heading turns +Z
    /// towards +X as a yaw does.
    pub fn on_ground(
        system: &StarSystem,
        body: BodyKey,
        toward: DVec3,
        height_m: f64,
        heading_deg: f64,
    ) -> Self {
        let up = toward.normalize_or(DVec3::Y);
        // At a pole every way is the same: take one.
        let north = (DVec3::Y - up * up.y)
            .try_normalize()
            .filter(|_| up.y.abs() < 1.0 - 1e-12)
            .unwrap_or(DVec3::X);
        let turn = DQuat::from_mat3(&DMat3::from_cols(up.cross(north), up, north));
        Self {
            frame: SpaceFrame::Fixed(body),
            at: up * (system.body(body).radius_m + height_m),
            turn: (turn * DQuat::from_rotation_y(heading_deg.to_radians())).normalize(),
        }
    }

    /// Go with a thing out in space: once it is more than `slack_m` from the
    /// world's middle or in another frame, the middle moves to it. The
    /// world's axes keep their way among the stars. Says whether it moved.
    pub fn near(
        &mut self,
        system: &StarSystem,
        motion: SpaceMotion,
        frame: SpaceFrame,
        slack_m: f64,
        t: f64,
    ) -> bool {
        if self.frame == frame && self.at.distance(motion.at) <= slack_m {
            return false;
        }
        let axes = SpaceMotion {
            turn: self.turn,
            ..SpaceMotion::at(self.at)
        };
        self.turn = system.convert(axes, self.frame, frame, t).turn;
        self.frame = frame;
        self.at = motion.at;
        true
    }

    /// The same place, turned the same way, told in another frame. In
    /// [`SpaceFrame::System`] it may be taken over into another star's system,
    /// whose bodies are others: give it a new `at` there, and the world keeps
    /// its way among the stars.
    pub fn in_frame(&self, system: &StarSystem, frame: SpaceFrame, t: f64) -> Self {
        let axes = SpaceMotion {
            turn: self.turn,
            ..SpaceMotion::at(self.at)
        };
        let m = system.convert(axes, self.frame, frame, t);
        Self {
            frame,
            at: m.at,
            turn: m.turn,
        }
    }

    /// What is told in a frame as it is in the world, still in `f64`: where,
    /// how fast and how turned.
    pub fn to_world(
        &self,
        system: &StarSystem,
        motion: SpaceMotion,
        frame: SpaceFrame,
        t: f64,
    ) -> SpaceMotion {
        let m = system.convert(motion, frame, self.frame, t);
        let back = self.turn.inverse();
        SpaceMotion {
            at: back * (m.at - self.at),
            velocity: back * m.velocity,
            turn: (back * m.turn).normalize(),
        }
    }

    /// What is told in the world as it is in a frame.
    pub fn to_frame(
        &self,
        system: &StarSystem,
        motion: SpaceMotion,
        frame: SpaceFrame,
        t: f64,
    ) -> SpaceMotion {
        let here = SpaceMotion {
            at: self.at + self.turn * motion.at,
            velocity: self.turn * motion.velocity,
            turn: (self.turn * motion.turn).normalize(),
        };
        system.convert(here, self.frame, frame, t)
    }

    /// The [`Place`] in the world of a thing told in a frame.
    pub fn place(
        &self,
        system: &StarSystem,
        motion: SpaceMotion,
        frame: SpaceFrame,
        t: f64,
    ) -> Place {
        let m = self.to_world(system, motion, frame, t);
        let at = m.at.as_vec3();
        Place::new(at.x, at.y, at.z).with_rotation(m.turn.as_quat())
    }

    /// The way from this anchor's world into another's: a point `p` of this
    /// one is `shift + turn * p` there.
    pub fn to_new(&self, system: &StarSystem, new: &Self, t: f64) -> (DVec3, DQuat) {
        let zero = self.to_frame(system, SpaceMotion::at(DVec3::ZERO), new.frame, t);
        let there = new.to_world(system, zero, new.frame, t);
        (there.at, there.turn)
    }

    /// The sky of this place and time: `stars` (a sky with its stars and
    /// glow) with the system's suns and planets where they are, seen by an
    /// eye at `eye` in the world. Set it every frame.
    ///
    /// A sky holds 8 planets and 4 suns: those that look largest are taken.
    /// The stars stay put while the world turns with a planet.
    pub fn sky(&self, system: &StarSystem, stars: &SpaceSky, eye: Vec3, t: f64) -> SpaceSky {
        // How the system's axes stand in the world.
        let turn = (system.turn(self.frame, t) * self.turn).inverse();
        let middle = |key| {
            let zero = SpaceMotion::at(DVec3::ZERO);
            self.to_world(system, zero, SpaceFrame::Around(key), t).at
        };
        let far = |at: DVec3| (at - eye.as_dvec3()).length().max(1.0);
        let mut planets: Vec<(f64, Planet)> = Vec::new();
        let mut suns: Vec<(f64, SkySun)> = Vec::new();
        for (key, b) in system.bodies() {
            let at = middle(key);
            let wide = b.radius_m / far(at);
            if let Some(look) = b.planet.clone() {
                let (pole, spin) = system.pole_and_spin(key, t);
                // The chunks of its rings go round as those in their middle do.
                let rings = look.rings.map(|r| {
                    let out = f64::from(r.inner + r.outer) * 0.5 * b.radius_m;
                    let turned = t * (b.gm() / out.powi(3)).sqrt().to_degrees();
                    PlanetRings {
                        turned_deg: r.turned_deg + turned.rem_euclid(360.0),
                        ..r
                    }
                });
                let planet = Planet {
                    at,
                    rings,
                    radius_m: b.radius_m,
                    turn: (turn * pole).as_quat().normalize(),
                    weather_s: look.weather_s + t,
                    spin_deg: crate::angle::wrap_rad(spin).to_degrees() as f32,
                    ..look
                };
                planets.push((wide, planet));
            }
            if let Some(look) = b.sun {
                suns.push((wide, sun_at(look, b, at - eye.as_dvec3())));
            }
        }
        planets.sort_by(|a, b| b.0.total_cmp(&a.0));
        suns.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut sky = stars.clone();
        sky.turn = (turn * stars.turn.as_dquat()).as_quat().normalize();
        sky.planets = planets.into_iter().take(MAX_PLANETS).map(|p| p.1).collect();
        sky.suns = suns.into_iter().take(MAX_SUNS).map(|s| s.1).collect();
        sky
    }
}

/// A sun's look as it stands `to` from the eye.
fn sun_at(look: SkySun, body: &SpaceBody, to: DVec3) -> SkySun {
    let far = to.length().max(body.radius_m);
    SkySun {
        toward: to.as_vec3().normalize_or(Vec3::Y),
        radius_deg: ((body.radius_m / far).asin().to_degrees() as f32).clamp(0.001, 45.0),
        ..look
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space_sky::PlanetFace;
    use crate::star_system::tests::small_system;

    #[test]
    fn on_the_ground_y_is_up_and_z_is_north() {
        let (s, [_, home, ..]) = small_system();
        let up = DVec3::new(1.0, 1.0, 0.0);
        let a = SpaceAnchor::on_ground(&s, home, up, 30.0, 0.0);
        let on = SpaceFrame::Fixed(home);
        let world = |at| a.to_world(&s, SpaceMotion::at(at), on, 9.0e8).at;
        assert!(world(a.at).length() < 1e-6);
        assert!((world(a.at * 1.001).normalize() - DVec3::Y).length() < 1e-6);
        let north = world(a.at + DVec3::Y * 10.0);
        assert!(north.z > 0.0 && north.x.abs() < 1e-6, "{north}");
        // A quarter turn to the left, as a yaw of 90 looks along +X.
        let turned = SpaceAnchor::on_ground(&s, home, up, 30.0, 90.0);
        let ahead = turned.turn * DVec3::Z;
        assert!((ahead - a.turn * DVec3::X).length() < 1e-9);
        for pole in [DVec3::Y, DVec3::NEG_Y] {
            let a = SpaceAnchor::on_ground(&s, home, pole, 0.0, 0.0);
            assert!((a.turn * DVec3::Y - pole).length() < 1e-9);
        }
    }

    #[test]
    fn a_station_in_a_far_orbit_keeps_its_millimetres() {
        let (s, [.., far]) = small_system();
        let (still, t) = (SpaceFrame::Around(far), 7.7e8);
        let ship = SpaceMotion::at(DVec3::new(9.0e7, 1.0e6, -3.0e7));
        let mut a = SpaceAnchor::new(SpaceFrame::System, DVec3::ZERO);
        assert!(a.near(&s, ship, still, 100.0, t));
        assert!(!a.near(&s, ship, still, 100.0, t));
        let station = SpaceMotion::at(ship.at + DVec3::new(12.345, 0.0, 400.0));
        let p = a.place(&s, station, still, t).to_matrix().w_axis.truncate();
        assert!((p - Vec3::new(12.345, 0.0, 400.0)).length() < 1e-4, "{p}");
    }

    #[test]
    fn a_new_anchor_keeps_what_one_sees() {
        let (s, [_, home, ..]) = small_system();
        let t = 1.0e6;
        let old = SpaceAnchor::on_ground(&s, home, DVec3::new(0.3, 0.5, 0.8), 2000.0, 30.0);
        let new = SpaceAnchor::new(SpaceFrame::Around(home), DVec3::new(3.0e6, 5.0e6, 2.0e6));
        let (shift, turn) = old.to_new(&s, &new, t);
        let p = SpaceMotion::at(DVec3::new(50.0, 20.0, -400.0));
        let same = old.to_frame(&s, p, SpaceFrame::System, t);
        let there = new.to_world(&s, same, SpaceFrame::System, t).at;
        assert!((shift + turn * p.at - there).length() < 1e-3);
    }

    #[test]
    fn the_sky_shows_the_system_from_here() {
        let (mut s, [sun, home, moon, _]) = small_system();
        for key in [home, moon] {
            let look = Planet::new(DVec3::ZERO, 1.0, PlanetFace::barren(1));
            s.body_mut(key).planet = Some(look);
        }
        s.body_mut(sun).sun = Some(SkySun::new(Vec3::Y, 5800.0));
        let t = 2.0e6;
        let a = SpaceAnchor::on_ground(&s, moon, DVec3::X, 2.0, 0.0);
        let sky = a.sky(&s, &SpaceSky::default(), Vec3::ZERO, t);
        assert!(sky.validate().is_ok());
        // The ground below comes first, and the world it goes round overhead.
        assert!((sky.planets[0].at.y + 1.7e6 + 2.0).abs() < 1e-3);
        assert!(sky.planets[1].at.normalize().y > 0.98);
        assert!((sky.suns[0].radius_deg - 0.27).abs() < 0.05);
        let way = a.to_world(&s, SpaceMotion::at(DVec3::ZERO), SpaceFrame::Around(sun), t);
        assert!(sky.suns[0].toward.dot(way.at.normalize().as_vec3()) > 0.999_999);
    }
}
