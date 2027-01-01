//! Where everything in a solar system is, to the millimetre: suns, planets
//! and moons on their orbits, how they turn, and the frames in which a place
//! near one of them is told.
//!
//! An `f32` holds metres only near the world's middle, and a planet is a
//! hundred million kilometres away. So a game with a whole solar system keeps
//! its places here, in `f64` metres and seconds, and brings what is near the
//! player into the world by a [`crate::space_anchor::SpaceAnchor`].
//!
//! ```
//! use engine::prelude::*;
//! use engine::star_system::AU;
//!
//! let mut system = StarSystem::new();
//! let sun = system.add(SpaceBody::star("Sun", 7.0e8, 274.0))?;
//! let home = system.add(
//!     SpaceBody::rock("Home", 6.4e6, 9.8)
//!         .orbits(sun, Orbit::circle(AU))
//!         .day(86_400.0)
//!         .tilt_deg(23.0, 0.0),
//! )?;
//! let moon = system.add(SpaceBody::rock("Moon", 1.7e6, 1.6).orbits(home, Orbit::circle(3.8e8)).locked())?;
//!
//! // Ten metres over the moon's equator, lying still on it, told as seen
//! // from the middle of the home world an hour into the game.
//! let here = SpaceMotion::at(DVec3::X * (1.7e6 + 10.0));
//! let seen = system.convert(here, SpaceFrame::Fixed(moon), SpaceFrame::Around(home), 3600.0);
//! assert!((seen.at.length() - 3.8e8).abs() < 1.8e6);
//! # Ok::<(), EngineError>(())
//! ```
//!
//! **Frames.** [`SpaceFrame::System`] has its zero where the suns have theirs
//! and never turns; [`SpaceFrame::Around`] goes with a body and never turns;
//! [`SpaceFrame::Fixed`] goes and turns with it, so what stands on the ground
//! stands still in it. +Y is north in all of them.
//!
//! **What pulls.** One body at a time, the one in whose reach a thing is
//! ([`StarSystem::ruler`]). Bodies run on their orbits whatever happens, so
//! the system is the same at any time one asks for, and time may be skipped.

use crate::error::{EngineError, EngineResult};
use crate::space_sky::{Planet, SkySun};
use glam::{DQuat, DVec3};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

/// The way from our Earth to our Sun, metres.
pub const AU: f64 = 1.495_978_707e11;
/// The speed of light, metres a second.
pub const LIGHT_SPEED: f64 = 299_792_458.0;

/// A body of a [`StarSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BodyKey(u32);

/// The height of a body's ground, in metres over its radius, in a direction
/// of length 1 told in the body's own axes ([`SpaceFrame::Fixed`]). Where
/// there is sea, the sea's surface.
pub type GroundHeight = Arc<dyn Fn(DVec3) -> f64 + Send + Sync>;

/// What a body is made of: what one meets when one comes down on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceBodyKind {
    /// Ground one can land on.
    Rock,
    /// A giant of gas: a ship can go down into it as far as daylight does
    /// ([`crate::gas_giant::DEEP_M`]).
    Gas,
    /// Nobody gets near it.
    Star,
}

/// A way round another body, by Kepler's laws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    /// Half the long axis, metres; the radius of a circle.
    pub semi_major_m: f64,
    /// 0 is a circle, below 1.
    pub eccentricity: f64,
    /// How far its plane leans, degrees. Above 90 it runs backwards.
    pub inclination_deg: f64,
    /// Where it rises through the plane, degrees round from +X towards -Z.
    pub node_deg: f64,
    /// Where it is closest, degrees on from the node.
    pub periapsis_deg: f64,
    /// How far along it is at time 0, degrees of mean anomaly.
    pub start_deg: f64,
    /// Seconds for one round. `None`: what the parent's pull asks for.
    pub period_s: Option<f64>,
    /// Its plane is told against the parent's equator, not the system's.
    pub over_equator: bool,
}

impl Orbit {
    pub fn circle(radius_m: f64) -> Self {
        Self {
            semi_major_m: radius_m,
            eccentricity: 0.0,
            inclination_deg: 0.0,
            node_deg: 0.0,
            periapsis_deg: 0.0,
            start_deg: 0.0,
            period_s: None,
            over_equator: false,
        }
    }

    /// Longer than wide: 0 a circle, 0.9 a comet's.
    pub fn eccentricity(mut self, e: f64) -> Self {
        self.eccentricity = e;
        self
    }

    /// Lean its plane by `inclination` about the line at `node`, degrees.
    pub fn leaning(mut self, inclination_deg: f64, node_deg: f64) -> Self {
        self.inclination_deg = inclination_deg;
        self.node_deg = node_deg;
        self
    }

    /// Where the near end lies, degrees on from the node.
    pub fn periapsis_deg(mut self, degrees: f64) -> Self {
        self.periapsis_deg = degrees;
        self
    }

    /// How far along at time 0, degrees.
    pub fn start_deg(mut self, degrees: f64) -> Self {
        self.start_deg = degrees;
        self
    }

    /// Seconds for one round, where it should not follow from the pull.
    pub fn period_s(mut self, seconds: f64) -> Self {
        self.period_s = Some(seconds);
        self
    }

    /// Its plane is told against the parent's equator: rings and close moons.
    pub fn over_equator(mut self) -> Self {
        self.over_equator = true;
        self
    }

    /// Its plane: +X to the near end, +Y the pole it runs round.
    fn plane(&self) -> DQuat {
        DQuat::from_rotation_y(self.node_deg.to_radians())
            * DQuat::from_rotation_x(self.inclination_deg.to_radians())
            * DQuat::from_rotation_y(self.periapsis_deg.to_radians())
    }
}

/// How a body turns about its pole.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Spin {
    /// Radians a second, and where it stands at time 0.
    Free { rate: f64, start: f64 },
    /// Always the same face to what it goes round.
    Locked,
}

/// A sun, a planet or a moon.
#[derive(Clone)]
pub struct SpaceBody {
    pub name: String,
    pub kind: SpaceBodyKind,
    pub radius_m: f64,
    /// The pull at `radius_m`, metres a second squared.
    pub gravity_mps2: f64,
    /// How high its air can be felt by a ship, metres; 0 for none.
    pub air_top_m: f64,
    /// How it is drawn from afar. Its place, size and turn are filled in by
    /// [`crate::space_anchor::SpaceAnchor::sky`].
    pub planet: Option<Planet>,
    /// How it shines, if it does; direction and width are filled in likewise.
    pub sun: Option<SkySun>,
    ground: Option<GroundHeight>,
    parent: Option<BodyKey>,
    orbit: Orbit,
    /// +Y of the turned frame is the north pole.
    pole: DQuat,
    spin: Spin,
    /// Filled in by [`StarSystem::add`].
    plane: DQuat,
    period_s: f64,
    reach_m: f64,
}

impl std::fmt::Debug for SpaceBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpaceBody")
            .field("name", &self.name)
            .field("kind", &self.kind)
            .field("radius_m", &self.radius_m)
            .field("parent", &self.parent)
            .finish_non_exhaustive()
    }
}

impl SpaceBody {
    fn new(name: impl Into<String>, kind: SpaceBodyKind, radius_m: f64, gravity_mps2: f64) -> Self {
        Self {
            name: name.into(),
            kind,
            radius_m,
            gravity_mps2,
            air_top_m: 0.0,
            planet: None,
            sun: None,
            ground: None,
            parent: None,
            orbit: Orbit::circle(0.0),
            pole: DQuat::IDENTITY,
            spin: Spin::Free {
                rate: 0.0,
                start: 0.0,
            },
            plane: DQuat::IDENTITY,
            period_s: f64::INFINITY,
            reach_m: f64::INFINITY,
        }
    }

    /// A world with ground: its radius (sea level) and the pull there.
    pub fn rock(name: impl Into<String>, radius_m: f64, gravity_mps2: f64) -> Self {
        Self::new(name, SpaceBodyKind::Rock, radius_m, gravity_mps2)
    }

    /// A giant of gas, its radius at the cloud tops.
    pub fn gas(name: impl Into<String>, radius_m: f64, gravity_mps2: f64) -> Self {
        Self::new(name, SpaceBodyKind::Gas, radius_m, gravity_mps2)
    }

    pub fn star(name: impl Into<String>, radius_m: f64, gravity_mps2: f64) -> Self {
        Self::new(name, SpaceBodyKind::Star, radius_m, gravity_mps2)
    }

    /// What it goes round. Without this it stands at the system's zero.
    pub fn orbits(mut self, parent: BodyKey, orbit: Orbit) -> Self {
        self.parent = Some(parent);
        self.orbit = orbit;
        self
    }

    /// Seconds for one turn against the stars; below 0 it turns backwards.
    pub fn day(mut self, seconds: f64) -> Self {
        let start = match self.spin {
            Spin::Free { start, .. } => start,
            Spin::Locked => 0.0,
        };
        let rate = TAU / seconds;
        self.spin = Spin::Free { rate, start };
        self
    }

    /// How far it has turned at time 0, degrees.
    pub fn day_start_deg(mut self, degrees: f64) -> Self {
        if let Spin::Free { start, .. } = &mut self.spin {
            *start = degrees.to_radians();
        }
        self
    }

    /// Its pole leans this far from the system's north, towards a direction
    /// told in degrees round from +X towards -Z.
    pub fn tilt_deg(mut self, tilt: f64, towards: f64) -> Self {
        let about = DQuat::from_rotation_y(towards.to_radians()) * DVec3::NEG_Z;
        self.pole = DQuat::from_axis_angle(about, tilt.to_radians());
        self
    }

    /// Always the same face (its own +X) to what it goes round, as most
    /// moons. Its pole is then its orbit's.
    pub fn locked(mut self) -> Self {
        self.spin = Spin::Locked;
        self
    }

    /// How high its air can be felt by a ship, metres.
    pub fn air_top(mut self, metres: f64) -> Self {
        self.air_top_m = metres;
        self
    }

    /// How it is drawn from afar: `Planet::new(DVec3::ZERO, 1.0, face)` with
    /// its air and rings. Place, size and turn are filled in.
    pub fn planet(mut self, look: Planet) -> Self {
        self.planet = Some(look);
        self
    }

    /// How it shines. Direction and width are filled in.
    pub fn sun(mut self, look: SkySun) -> Self {
        self.sun = Some(look);
        self
    }

    /// Its ground, for altitude and landing: the same function the land is
    /// made from. Without one it is a smooth ball.
    pub fn ground(mut self, height: GroundHeight) -> Self {
        self.ground = Some(height);
        self
    }

    pub fn parent(&self) -> Option<BodyKey> {
        self.parent
    }

    /// Its pull times the square of the distance, m³/s².
    pub fn gm(&self) -> f64 {
        self.gravity_mps2 * self.radius_m * self.radius_m
    }

    /// How far its pull rules, metres from its middle.
    pub fn reach_m(&self) -> f64 {
        self.reach_m
    }

    /// Seconds for one round of its orbit.
    pub fn period_s(&self) -> f64 {
        self.period_s
    }

    /// From its middle to what stops a ship in a direction (of any length) of
    /// its own axes: ground, sea, the dark under a giant's clouds, or too near
    /// a sun.
    pub fn floor_m(&self, toward: DVec3) -> f64 {
        match self.kind {
            SpaceBodyKind::Star => self.radius_m * 1.4,
            SpaceBodyKind::Gas => self.radius_m - crate::gas_giant::DEEP_M.min(self.radius_m * 0.1),
            SpaceBodyKind::Rock => {
                let up = toward.normalize_or(DVec3::Y);
                self.radius_m + self.ground.as_ref().map_or(0.0, |height| height(up))
            }
        }
    }
}

/// Where a place is told from. See the [module](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpaceFrame {
    System,
    Around(BodyKey),
    Fixed(BodyKey),
}

impl SpaceFrame {
    /// The body it goes with.
    pub fn body(self) -> Option<BodyKey> {
        match self {
            Self::System => None,
            Self::Around(body) | Self::Fixed(body) => Some(body),
        }
    }
}

/// Where a thing is in a [`SpaceFrame`], how fast it goes there, and how it is
/// turned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpaceMotion {
    pub at: DVec3,
    pub velocity: DVec3,
    pub turn: DQuat,
}

impl SpaceMotion {
    /// At rest and upright.
    pub fn at(at: DVec3) -> Self {
        Self {
            at,
            velocity: DVec3::ZERO,
            turn: DQuat::IDENTITY,
        }
    }
}

/// How a frame's axes stand and turn in the system's.
#[derive(Clone, Copy)]
struct Axes {
    turn: DQuat,
    /// Radians a second about this direction, the system's axes.
    spin: DVec3,
}

/// The bodies of one solar system. See the [module](self).
#[derive(Clone, Debug, Default)]
pub struct StarSystem {
    bodies: Vec<SpaceBody>,
}

impl StarSystem {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a body; what it goes round comes first.
    pub fn add(&mut self, mut body: SpaceBody) -> EngineResult<BodyKey> {
        let bad = |why: &str| Err(EngineError::InvalidValue(format!("{}: {why}", body.name)));
        let above = |v: f64| v.is_finite() && v > 0.0;
        if !above(body.radius_m) || !above(body.gravity_mps2) {
            return bad("a body has a radius and a pull above 0");
        }
        if !(body.air_top_m.is_finite() && body.air_top_m >= 0.0) || !body.pole.is_normalized() {
            return bad("the top of its air is 0 or more, and its tilt a number");
        }
        if let Spin::Free { rate, start } = body.spin {
            if !rate.is_finite() || !start.is_finite() {
                return bad("a day is not 0 seconds long");
            }
        }
        match body.parent {
            Some(parent) => {
                let Some(around) = self.bodies.get(parent.0 as usize) else {
                    return bad("it goes round a body this system does not have");
                };
                let o = body.orbit;
                let angles = [o.inclination_deg, o.node_deg, o.periapsis_deg, o.start_deg];
                if !above(o.semi_major_m)
                    || !(0.0..1.0).contains(&o.eccentricity)
                    || angles.iter().any(|a| !a.is_finite())
                    || o.period_s.is_some_and(|p| !above(p))
                {
                    return bad(
                        "an orbit has a size and a period above 0 and an eccentricity in 0..1",
                    );
                }
                let pull = (o.semi_major_m.powi(3) / around.gm()).sqrt() * TAU;
                body.period_s = o.period_s.unwrap_or(pull);
                body.plane = if o.over_equator {
                    around.pole * o.plane()
                } else {
                    o.plane()
                };
                let share = (body.gm() / around.gm()).powf(0.4);
                body.reach_m = (o.semi_major_m * share).max(body.radius_m * 1.5);
                if body.spin == Spin::Locked {
                    body.pole = body.plane;
                }
            }
            None if body.spin == Spin::Locked => {
                return bad("it shows its face to what it goes round, and goes round nothing");
            }
            None => {}
        }
        self.bodies.push(body);
        Ok(BodyKey(self.bodies.len() as u32 - 1))
    }

    /// A body. A key of another system may name another body, or stop here.
    pub fn body(&self, key: BodyKey) -> &SpaceBody {
        &self.bodies[key.0 as usize]
    }

    /// Change a body's look, air or ground while the game runs. Its orbit
    /// stays what it was.
    pub fn body_mut(&mut self, key: BodyKey) -> &mut SpaceBody {
        &mut self.bodies[key.0 as usize]
    }

    pub fn bodies(&self) -> impl Iterator<Item = (BodyKey, &SpaceBody)> {
        (0..).map(BodyKey).zip(&self.bodies)
    }

    /// The first body of this name.
    pub fn named(&self, name: &str) -> Option<BodyKey> {
        self.bodies().find(|(_, b)| b.name == name).map(|(k, _)| k)
    }

    /// Place and velocity of a body seen from what it goes round.
    fn step_up(&self, key: BodyKey, t: f64) -> (DVec3, DVec3) {
        let b = self.body(key);
        if b.parent.is_none() {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        let (a, e) = (b.orbit.semi_major_m, b.orbit.eccentricity);
        let rate = TAU / b.period_s;
        let mean = mean_anomaly(b, t);
        let ecc = eccentric_anomaly(mean, e);
        let (s, c) = ecc.sin_cos();
        let wide = (1.0 - e * e).sqrt();
        let quick = a * rate / (1.0 - e * c);
        // Seen from north one goes round against the clock: +X, then -Z.
        let at = DVec3::new(a * (c - e), 0.0, -a * wide * s);
        let velocity = DVec3::new(-s, 0.0, -wide * c) * quick;
        (b.plane * at, b.plane * velocity)
    }

    /// Place and velocity of `of` seen from `from` (`None`: the system's
    /// zero), in the system's axes. Both ways are added up only to where they
    /// meet, so a moon keeps its millimetres however far its sun is.
    fn apart(&self, of: Option<BodyKey>, from: Option<BodyKey>, t: f64) -> (DVec3, DVec3) {
        let (mut a, mut b) = (of, from);
        let (mut at, mut velocity) = (DVec3::ZERO, DVec3::ZERO);
        while a != b {
            // A body comes after what it goes round, so the later one steps up.
            if a > b {
                let key = a.expect("the later of two is a body");
                let (p, v) = self.step_up(key, t);
                (at, velocity) = (at + p, velocity + v);
                a = self.body(key).parent;
            } else {
                let key = b.expect("the later of two is a body");
                let (p, v) = self.step_up(key, t);
                (at, velocity) = (at - p, velocity - v);
                b = self.body(key).parent;
            }
        }
        (at, velocity)
    }

    /// A body's middle, seen from the system's zero, metres.
    pub fn place(&self, body: BodyKey, t: f64) -> DVec3 {
        self.apart(Some(body), None, t).0
    }

    /// From one body's middle to another's, metres, in the system's axes.
    pub fn between(&self, from: BodyKey, to: BodyKey, t: f64) -> DVec3 {
        self.apart(Some(to), Some(from), t).0
    }

    /// How its north pole stands, and how far it has turned about it
    /// (radians). Together they are the axes of [`SpaceFrame::Fixed`].
    pub fn pole_and_spin(&self, body: BodyKey, t: f64) -> (DQuat, f64) {
        let b = self.body(body);
        let angle = match b.spin {
            Spin::Free { rate, start } => start + TAU * (rate / TAU * t).fract(),
            Spin::Locked => mean_anomaly(b, t) + PI,
        };
        (b.pole, angle)
    }

    fn axes(&self, frame: SpaceFrame, t: f64) -> Axes {
        let SpaceFrame::Fixed(key) = frame else {
            return Axes {
                turn: DQuat::IDENTITY,
                spin: DVec3::ZERO,
            };
        };
        let (pole, angle) = self.pole_and_spin(key, t);
        let b = self.body(key);
        let rate = match b.spin {
            Spin::Free { rate, .. } => rate,
            Spin::Locked => TAU / b.period_s,
        };
        Axes {
            turn: pole * DQuat::from_rotation_y(angle),
            spin: pole * DVec3::Y * rate,
        }
    }

    /// How a frame's axes stand in the system's.
    pub fn turn(&self, frame: SpaceFrame, t: f64) -> DQuat {
        self.axes(frame, t).turn
    }

    /// The same place, speed and attitude told in another frame at time `t`.
    pub fn convert(
        &self,
        motion: SpaceMotion,
        from: SpaceFrame,
        to: SpaceFrame,
        t: f64,
    ) -> SpaceMotion {
        if from == to {
            return motion;
        }
        let (old, new) = (self.axes(from, t), self.axes(to, t));
        let (off, off_speed) = self.apart(from.body(), to.body(), t);
        // Seen from the old frame's middle in the system's axes ..
        let arm = old.turn * motion.at;
        let speed = old.turn * motion.velocity + old.spin.cross(arm);
        // .. then from the new one's.
        let (at, speed) = (arm + off, speed + off_speed);
        let back = new.turn.inverse();
        SpaceMotion {
            at: back * at,
            velocity: back * (speed - new.spin.cross(at)),
            turn: (back * old.turn * motion.turn).normalize(),
        }
    }

    /// The body whose pull rules at a place: the smallest reach it lies in,
    /// or the sun that pulls hardest. `None` only for an empty system.
    pub fn ruler(&self, at: DVec3, frame: SpaceFrame, t: f64) -> Option<BodyKey> {
        let axes = self.axes(frame, t);
        let at = axes.turn * at;
        let mut best: Option<(BodyKey, f64, f64)> = None;
        for (key, b) in self.bodies() {
            let far = (at + self.apart(frame.body(), Some(key), t).0).length();
            if far > b.reach_m {
                continue;
            }
            let pull = b.gm() / (far * far).max(1.0);
            let wins = best.is_none_or(|(_, reach, most)| {
                b.reach_m < reach || (b.reach_m == reach && pull > most)
            });
            if wins {
                best = Some((key, b.reach_m, pull));
            }
        }
        best.map(|(key, ..)| key)
    }

    /// Height over what stops a ship at a body ([`SpaceBody::floor_m`]).
    pub fn altitude(&self, body: BodyKey, at: DVec3, frame: SpaceFrame, t: f64) -> f64 {
        let to = SpaceFrame::Fixed(body);
        let at = self.convert(SpaceMotion::at(at), frame, to, t).at;
        at.length() - self.body(body).floor_m(at)
    }
}

/// How far along its orbit a body is, as if it went evenly, within a round.
fn mean_anomaly(b: &SpaceBody, t: f64) -> f64 {
    b.orbit.start_deg.to_radians() + TAU * (t / b.period_s).fract()
}

/// Kepler's equation: the angle from the middle of the ellipse.
fn eccentric_anomaly(mean: f64, e: f64) -> f64 {
    let mean = crate::angle::wrap_rad(mean);
    if e == 0.0 {
        return mean;
    }
    // Newton's steps, kept between the two ends the answer must lie in.
    let (mut lo, mut hi) = (mean - e, mean + e);
    let mut at = mean + e * mean.sin();
    for _ in 0..50 {
        let off = at - e * at.sin() - mean;
        if off > 0.0 {
            hi = hi.min(at);
        } else {
            lo = lo.max(at);
        }
        let next = at - off / (1.0 - e * at.cos());
        let next = if (lo..=hi).contains(&next) {
            next
        } else {
            (lo + hi) * 0.5
        };
        if (next - at).abs() < 1e-15 {
            return next;
        }
        at = next;
    }
    at
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A sun, a world that leans and turns, its moon, and a far giant.
    pub(crate) fn small_system() -> (StarSystem, [BodyKey; 4]) {
        let mut s = StarSystem::new();
        let sun = s.add(SpaceBody::star("sun", 7.0e8, 274.0)).unwrap();
        let way = Orbit::circle(AU).eccentricity(0.1).start_deg(40.0);
        let home = SpaceBody::rock("home", 6.4e6, 9.8)
            .orbits(sun, way)
            .day(86_164.0)
            .tilt_deg(23.0, 70.0)
            .air_top(8.0e4);
        let home = s.add(home).unwrap();
        let way = Orbit::circle(3.8e8).eccentricity(0.05).leaning(5.0, 30.0);
        let moon = SpaceBody::rock("moon", 1.7e6, 1.6).orbits(home, way);
        let moon = s.add(moon.locked()).unwrap();
        let way = Orbit::circle(30.0 * AU).start_deg(200.0);
        let far = SpaceBody::gas("giant", 7.0e7, 25.0).orbits(sun, way);
        let far = s.add(far.day(-36_000.0)).unwrap();
        (s, [sun, home, moon, far])
    }

    #[test]
    fn bodies_keep_keplers_laws() {
        let (s, [sun, home, ..]) = small_system();
        let year = s.body(home).period_s();
        assert!((year / 86_400.0 - 365.0).abs() < 12.0, "{year}");
        let gm = s.body(sun).gm();
        for i in 0..12 {
            let t = year * 1000.0 + year * f64::from(i) / 12.0;
            let (at, v) = s.apart(Some(home), Some(sun), t);
            // Speed and distance belong together all the way round.
            let energy = v.length_squared() * 0.5 - gm / at.length();
            assert!((energy / (-gm / (2.0 * AU)) - 1.0).abs() < 1e-9);
            // And the speed is that of the places.
            let h = 10.0;
            let apart = s.place(home, t + h) - s.place(home, t - h);
            assert!((apart / (2.0 * h) - v).length() < 0.01);
        }
    }

    #[test]
    fn a_motion_told_in_another_frame_and_back_is_the_same() {
        let (s, [_, home, moon, far]) = small_system();
        let m = SpaceMotion {
            at: DVec3::new(1.1e6, -4.0e5, 1.3e6),
            velocity: DVec3::new(120.0, -40.0, 7.0),
            turn: DQuat::from_rotation_x(0.7),
        };
        let (here, t) = (SpaceFrame::Fixed(moon), 4.0e9);
        for (there, mm) in [
            (SpaceFrame::Around(moon), 1e-6),
            (SpaceFrame::Fixed(home), 1e-3),
            (SpaceFrame::System, 0.2),
            (SpaceFrame::Fixed(far), 5.0),
        ] {
            let back = s.convert(s.convert(m, here, there, t), there, here, t);
            assert!((back.at - m.at).length() < mm * 1e-3 * 10.0, "{there:?}");
            assert!((back.velocity - m.velocity).length() < 1e-4, "{there:?}");
            assert!(back.turn.angle_between(m.turn) < 1e-7);
        }
    }

    #[test]
    fn what_lies_still_on_a_turning_moon_moves_as_its_places_say() {
        let (s, [_, home, moon, _]) = small_system();
        let (on, seen) = (SpaceFrame::Fixed(moon), SpaceFrame::Fixed(home));
        let m = SpaceMotion::at(DVec3::new(0.0, 1.0e6, 1.4e6));
        let (t, h) = (5.0e6, 0.5);
        let at = |t| s.convert(m, on, seen, t);
        let moved = (at(t + h).at - at(t - h).at) / (2.0 * h);
        let speed = at(t).velocity;
        assert!((moved - speed).length() < 1e-3, "{moved} {speed}");
        // It keeps its face to the world it goes round.
        let face = s.convert(
            SpaceMotion::at(DVec3::ZERO),
            SpaceFrame::Around(home),
            on,
            t,
        );
        assert!(face.at.normalize().x > 0.99, "{}", face.at);
    }

    #[test]
    fn the_nearest_reach_rules() {
        let (s, [sun, home, moon, far]) = small_system();
        let ruler = |body, off: DVec3| s.ruler(off, SpaceFrame::Around(body), 1.0e7);
        assert_eq!(ruler(moon, DVec3::X * 2.0e6), Some(moon));
        assert_eq!(ruler(home, DVec3::Y * 1.0e8), Some(home));
        assert_eq!(ruler(home, DVec3::Y * 2.0e9), Some(sun));
        assert_eq!(ruler(far, DVec3::Y * 1.0e9), Some(far));
        assert_eq!(
            StarSystem::new().ruler(DVec3::X, SpaceFrame::System, 0.0),
            None
        );
    }

    #[test]
    fn altitude_follows_the_ground_as_it_turns() {
        let (mut s, [_, home, ..]) = small_system();
        let b = s.body(home).clone();
        let hill: GroundHeight = Arc::new(|up: DVec3| if up.x > 0.9 { 500.0 } else { 0.0 });
        *s.body_mut(home) = b.ground(hill);
        let t = 12_345.0;
        let on = SpaceMotion::at(DVec3::X * (6.4e6 + 800.0));
        let still = SpaceFrame::Around(home);
        let seen = s.convert(on, SpaceFrame::Fixed(home), still, t);
        assert!((s.altitude(home, seen.at, still, t) - 300.0).abs() < 1e-3);
    }

    #[test]
    fn a_system_refuses_what_has_no_way_round() {
        let mut s = StarSystem::new();
        assert!(s.add(SpaceBody::rock("none", 0.0, 1.0)).is_err());
        assert!(s.add(SpaceBody::rock("moon", 1.0, 1.0).locked()).is_err());
        let sun = s.add(SpaceBody::star("sun", 7.0e8, 274.0)).unwrap();
        let open = Orbit::circle(AU).eccentricity(1.0);
        let comet = SpaceBody::rock("comet", 1.0e3, 0.001).orbits(sun, open);
        assert!(s.add(comet).is_err());
        let lost = SpaceBody::rock("lost", 1.0e6, 1.0).orbits(BodyKey(7), Orbit::circle(1.0e9));
        assert!(s.add(lost).is_err());
    }
}
