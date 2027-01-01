//! Flying a ship through a [`StarSystem`]: off a pad, up out of the air, to
//! another world and down onto it, in one piece.
//!
//! A [`Ship`] has a place, a speed and an attitude in `f64`, told against the
//! body whose pull rules where it is: turning with the ground low down, still
//! among the stars farther out. It changes from one to the other by itself.
//! It is flown in one of two ways:
//!
//! * [`FlightMode::Assisted`]: the drive holds the speed asked for and the
//!   ship's own weight, and the closer a surface is the slower it lets one
//!   go. One can cross a system and stop over a roof with the same stick.
//! * [`FlightMode::Free`]: the engines push, the pull of the body bends the
//!   way, and nothing slows the ship down. Without a push it stays in its
//!   orbit for ever, also when a frame skips hours.
//!
//! [`Ship::go`] hands it to the autopilot: fly to a body, into an orbit or
//! down to a landing site, round what stands in the way, and with a
//! [`Leap`] where the way is too long to fly.
//!
//! ```
//! use engine::prelude::*;
//! use engine::star_system::AU;
//!
//! let mut system = StarSystem::new();
//! let sun = system.add(SpaceBody::star("Sun", 7.0e8, 274.0))?;
//! let home = system.add(SpaceBody::rock("Home", 6.4e6, 9.8).orbits(sun, Orbit::circle(AU)))?;
//! let mut ship = Ship::landed(&system, ShipSpec::default(), home, DVec3::X, 0.0);
//!
//! // Every frame: the clock is the game's, for all ships the same.
//! let (mut time, dt) = (0.0, 1.0 / 60.0);
//! for _ in 0..600 {
//!     ship.step(&system, time, dt, &Helm { lift: 1.0, ..Helm::default() });
//!     time += dt;
//! }
//! assert!(ship.altitude_m() > 100.0);
//! ship.go(ShipGoal::Orbit { body: home, altitude_m: 4.0e5 });
//! # Ok::<(), EngineError>(())
//! ```
//!
//! Nothing here draws or knows the world: put the ship's entity at
//! [`crate::space_anchor::SpaceAnchor::place`] of [`Ship::motion`].

use crate::star_system::{
    BodyKey, SpaceBodyKind, SpaceFrame, SpaceMotion, StarSystem, LIGHT_SPEED,
};
use glam::{DMat3, DQuat, DVec3};

/// What a ship can do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipSpec {
    /// The most its drive gives, metres a second squared.
    pub max_accel: f64,
    /// Assisted: what the drive gives close to a surface. It rises with the
    /// height up to `max_accel`.
    pub gentle_accel: f64,
    /// Assisted: the fastest it goes, metres a second.
    pub max_speed: f64,
    /// Assisted: how fast it may go right at a surface, metres a second.
    pub low_speed: f64,
    /// How fast it turns in pitch, yaw and roll, degrees a second.
    pub turn_deg: [f64; 3],
    /// From the ship's zero down to what it stands on, metres.
    pub feet_m: f64,
    /// The hardest landing it takes standing, metres a second.
    pub touch_speed: f64,
    /// The steepest ground it stands on, degrees.
    pub stands_on_deg: f64,
    /// How wide it stands, metres from the middle.
    pub stance_m: f64,
    /// For ways too long to fly; `None`: it flies them.
    pub leap: Option<Leap>,
}

impl Default for ShipSpec {
    /// A nimble ship of a far future that crosses a system in minutes.
    fn default() -> Self {
        Self {
            max_accel: 6.0e5,
            gentle_accel: 45.0,
            max_speed: 0.5 * LIGHT_SPEED,
            low_speed: 95.0,
            turn_deg: [63.0, 63.0, 80.0],
            feet_m: 0.0,
            touch_speed: 10.0,
            stands_on_deg: 12.0,
            stance_m: 10.0,
            leap: None,
        }
    }
}

impl ShipSpec {
    /// A rocket of our own time: a push of 30 m/s², for [`FlightMode::Free`].
    pub fn rocket() -> Self {
        Self {
            max_accel: 30.0,
            gentle_accel: 15.0,
            max_speed: 2.0e4,
            turn_deg: [20.0, 20.0, 30.0],
            touch_speed: 5.0,
            ..Self::default()
        }
    }

    pub fn leap(mut self, leap: Leap) -> Self {
        self.leap = Some(leap);
        self
    }

    /// Assisted: what the drive gives at a height.
    fn accel_at(&self, altitude: f64) -> f64 {
        (self.gentle_accel + altitude.max(0.0) * 0.8).min(self.max_accel)
    }
}

/// How the autopilot crosses what would take hours: the ship leaves its place
/// and is at the other a few seconds later. What that looks like is the
/// game's ([`Ship::leaping`], `SpaceSky::rush`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leap {
    /// Ways longer than this are leapt, metres.
    pub beyond_m: f64,
    /// Seconds of run-up towards the target.
    pub charge_s: f64,
    /// Seconds from place to place.
    pub seconds: f64,
}

impl Default for Leap {
    fn default() -> Self {
        Self {
            beyond_m: 2.0e9,
            charge_s: 3.0,
            seconds: 10.0,
        }
    }
}

/// What the pilot asks for, each -1 to 1 unless it says otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Helm {
    /// Nose down is above 0, as a turn about the ship's +X.
    pub pitch: f64,
    /// Above 0 turns +Z towards +X, as everywhere in Engine.
    pub yaw: f64,
    /// A turn about the ship's +Z.
    pub roll: f64,
    /// 0 to 1. Assisted: the share of the speed allowed here. Free: the share
    /// of the push.
    pub throttle: f64,
    /// Along the ship's +X.
    pub strafe: f64,
    /// Assisted: up from the ground, or along the ship's +Y far from any.
    /// Free: along the ship's +Y. Above 0 it lifts a landed ship off.
    pub lift: f64,
}

/// Who holds the ship up. See the [module](self).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlightMode {
    #[default]
    Assisted,
    Free,
}

/// Where the autopilot takes the ship.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShipGoal {
    /// To a body, to a distance from which one sees it whole.
    Approach(BodyKey),
    /// Once round a body and on without an engine ([`FlightMode::Free`]).
    Orbit { body: BodyKey, altitude_m: f64 },
    /// Down on a rock at a direction in its own axes ([`SpaceFrame::Fixed`]),
    /// with the nose along `nose` (any length, `None`: as it comes).
    Land {
        body: BodyKey,
        site: DVec3,
        nose: Option<DVec3>,
    },
}

impl ShipGoal {
    pub fn body(self) -> BodyKey {
        match self {
            Self::Approach(body) | Self::Orbit { body, .. } | Self::Land { body, .. } => body,
        }
    }
}

/// What the autopilot is at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoStage {
    /// Up from the ground and clear of the body.
    Climb,
    /// The way there, round what stands in it.
    Cruise,
    /// The run-up before a leap.
    Charge,
    /// Between two places.
    Leap,
    /// Into the orbit's height and speed.
    Circle,
    /// Over to the landing site.
    Approach,
    /// Straight down on it.
    Descend,
}

/// What happened, for sounds and the game's own rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShipEvent {
    Liftoff(BodyKey),
    /// It stands; how fast it came down, metres a second.
    Touchdown(BodyKey, f64),
    /// It met ground, the depths of a giant of gas or a sun's heat too fast to stand, and was
    /// thrown back; how fast, metres a second.
    Struck(BodyKey, f64),
    /// Another body's pull rules now.
    Entered(BodyKey),
    LeapBegan,
    LeapEnded,
    /// The autopilot has done what it was asked and let go.
    Arrived(ShipGoal),
}

#[derive(Clone, Copy, Debug)]
struct Auto {
    goal: ShipGoal,
    stage: AutoStage,
    /// Seconds in this stage.
    time: f64,
}

#[derive(Clone, Copy, Debug)]
struct Leaping {
    /// Both ends seen from the middle of the target, axes still.
    from: DVec3,
    to: DVec3,
    time: f64,
    seconds: f64,
}

/// A ship under way. See the [module](self).
#[derive(Clone, Debug)]
pub struct Ship {
    pub spec: ShipSpec,
    motion: SpaceMotion,
    frame: SpaceFrame,
    mode: FlightMode,
    landed: bool,
    auto: Option<Auto>,
    leap: Option<Leaping>,
    altitude: f64,
    limit: f64,
    felt: DVec3,
    /// How fast it turns now, radians a second about its own axes.
    rate: DVec3,
    events: Vec<ShipEvent>,
}

/// Low over a rock a ship is told in the turning frame, up to this height.
fn low_m(radius: f64) -> f64 {
    radius * 0.03 + 60_000.0
}

/// An attitude with +Z along `ahead` and +Y as near `up` as that allows.
fn facing(ahead: DVec3, up: DVec3) -> DQuat {
    let z = ahead.normalize_or(DVec3::Z);
    let x = up.cross(z);
    let x = if x.length_squared() > 1e-8 {
        x.normalize()
    } else {
        z.any_orthonormal_vector()
    };
    DQuat::from_mat3(&DMat3::from_cols(x, z.cross(x), z)).normalize()
}

/// The speed at which one can still stop in `way` metres: at most `quick`
/// times the way a second, and never braking harder than `accel`.
fn stopping(way: f64, accel: f64, quick: f64) -> f64 {
    let (way, accel) = (way.max(0.0), accel.max(1e-6));
    let slack = 1.0 / quick;
    accel * ((slack * slack + 2.0 * way / accel).sqrt() - slack)
}

/// The part of `v` that lies along the ground.
fn level(v: DVec3, up: DVec3) -> DVec3 {
    v - up * v.dot(up)
}

impl Ship {
    /// In flight at a place.
    pub fn new(spec: ShipSpec, motion: SpaceMotion, frame: SpaceFrame) -> Self {
        Self {
            spec,
            motion,
            frame,
            mode: FlightMode::Assisted,
            landed: false,
            auto: None,
            leap: None,
            altitude: f64::INFINITY,
            limit: 0.0,
            felt: DVec3::ZERO,
            rate: DVec3::ZERO,
            events: Vec::new(),
        }
    }

    /// Standing on a body, `toward` a direction in its own axes. The heading
    /// is that of [`crate::space_anchor::SpaceAnchor::on_ground`].
    pub fn landed(
        system: &StarSystem,
        spec: ShipSpec,
        body: BodyKey,
        toward: DVec3,
        heading_deg: f64,
    ) -> Self {
        let up = toward.normalize_or(DVec3::Y);
        let on = crate::space_anchor::SpaceAnchor::on_ground(system, body, up, 0.0, heading_deg);
        let at = up * (system.body(body).floor_m(up) + spec.feet_m);
        let motion = SpaceMotion {
            turn: on.turn,
            ..SpaceMotion::at(at)
        };
        let mut ship = Self::new(spec, motion, SpaceFrame::Fixed(body));
        ship.landed = true;
        ship.altitude = 0.0;
        ship
    }

    /// Where it is, told in [`Self::frame`].
    pub fn motion(&self) -> SpaceMotion {
        self.motion
    }

    pub fn frame(&self) -> SpaceFrame {
        self.frame
    }

    /// Put it somewhere else: a saved game, a station's dock. It flies, and
    /// the autopilot lets go.
    pub fn set_motion(&mut self, motion: SpaceMotion, frame: SpaceFrame) {
        (self.motion, self.frame) = (motion, frame);
        self.landed = false;
        self.auto = None;
        self.leap = None;
        self.altitude = f64::INFINITY;
    }

    /// The body it is told against.
    pub fn body(&self) -> Option<BodyKey> {
        self.frame.body()
    }

    /// Height of its feet over ground, sea or the depths of a giant, as of the last step.
    pub fn altitude_m(&self) -> f64 {
        self.altitude
    }

    /// Assisted: the fastest it may go here, metres a second.
    pub fn speed_limit(&self) -> f64 {
        self.limit
    }

    /// What those aboard were pushed by in the last step, in the ship's own
    /// axes, metres a second squared: for sound, lean and shake.
    pub fn felt(&self) -> DVec3 {
        self.felt
    }

    pub fn is_landed(&self) -> bool {
        self.landed
    }

    pub fn mode(&self) -> FlightMode {
        self.mode
    }

    /// Change who holds it up. The autopilot lets go.
    pub fn set_mode(&mut self, mode: FlightMode) {
        self.mode = mode;
        if self.leap.is_none() {
            self.auto = None;
        }
    }

    /// Hand it to the autopilot. Says no during a leap, and to a landing on
    /// what has no ground.
    pub fn go(&mut self, goal: ShipGoal) -> bool {
        if self.leap.is_some() {
            return false;
        }
        self.mode = FlightMode::Assisted;
        self.auto = Some(Auto {
            goal,
            stage: AutoStage::Climb,
            time: 0.0,
        });
        true
    }

    /// Take the ship back from the autopilot. A leap is finished first.
    pub fn take_over(&mut self) {
        if self.leap.is_none() {
            self.auto = None;
        }
    }

    /// What the autopilot is at.
    pub fn autopilot(&self) -> Option<(ShipGoal, AutoStage)> {
        self.auto.map(|a| (a.goal, a.stage))
    }

    /// How far a leap has come, 0 to 1.
    pub fn leaping(&self) -> Option<f64> {
        self.leap.map(|l| (l.time / l.seconds).min(1.0))
    }

    /// What happened since this was last asked.
    pub fn take_events(&mut self) -> Vec<ShipEvent> {
        std::mem::take(&mut self.events)
    }

    /// Push it out of something solid the game knows of (a hangar, another
    /// ship): along `normal` in [`Self::frame`], by `depth_m`. It keeps no
    /// speed into it.
    pub fn push_out(&mut self, normal: DVec3, depth_m: f64) {
        let n = normal.normalize_or(DVec3::Y);
        self.motion.at += n * depth_m;
        self.motion.velocity -= n * self.motion.velocity.dot(n).min(0.0);
    }

    /// Let `dt` seconds pass from the time `t` on. `dt` may be a frame's or,
    /// to let time fly, far more: coasting stays true for hours a step, while
    /// assisted flight wants a second at most.
    pub fn step(&mut self, system: &StarSystem, t: f64, dt: f64, helm: &Helm) {
        if !(dt > 0.0 && dt.is_finite()) {
            return;
        }
        if self.leap.is_some() {
            self.leap_on(system, t, dt);
            return;
        }
        if self.landed {
            self.felt = DVec3::ZERO;
            if helm.lift <= 0.1 && self.auto.is_none() {
                return;
            }
            self.lift_off();
        }
        self.settle_frame(system, t);
        let most = match self.mode {
            FlightMode::Assisted => 0.06,
            FlightMode::Free => self.free_step(system, helm),
        };
        // So many at most; a longer stretch then takes longer steps.
        let n = (dt / most).ceil().clamp(1.0, 4000.0);
        let h = dt / n;
        for i in 0..n as u32 {
            let now = t + h * f64::from(i);
            match self.mode {
                FlightMode::Assisted => self.assisted(system, now, h, helm),
                FlightMode::Free => self.free(system, now, h, helm),
            }
            if let Some(auto) = &mut self.auto {
                auto.time += h;
            }
            if self.landed {
                return;
            }
            if self.leap.is_some() {
                // What is left of the step belongs to the leap.
                self.leap_on(system, now + h, dt - h * f64::from(i + 1));
                return;
            }
            self.settle_frame(system, now + h);
        }
    }

    fn lift_off(&mut self) {
        self.landed = false;
        let up = self.motion.at.normalize_or(DVec3::Y);
        self.motion.velocity = up * 1.5;
        self.motion.at += up * 0.05;
        if let Some(body) = self.body() {
            self.events.push(ShipEvent::Liftoff(body));
        }
    }

    /// Told against the body whose pull rules, turning with it low down. Each
    /// border lies a little farther out on the way out than on the way in, so
    /// nothing flickers between two frames.
    fn settle_frame(&mut self, system: &StarSystem, t: f64) {
        let Some(mut ruler) = system.ruler(self.motion.at, self.frame, t) else {
            return;
        };
        if let Some(old) = self.body().filter(|&old| old != ruler) {
            let back = self.seen_from(system, old, t).length();
            let inner = system.body(ruler).reach_m() < system.body(old).reach_m();
            if !inner && back < system.body(old).reach_m() * 1.01 {
                ruler = old;
            }
        }
        let b = system.body(ruler);
        let high = self.seen_from(system, ruler, t).length() - b.radius_m;
        let was_low = self.frame == SpaceFrame::Fixed(ruler);
        let edge = low_m(b.radius_m) * if was_low { 1.05 } else { 1.0 };
        let low = b.kind == SpaceBodyKind::Rock && high < edge;
        let frame = if low {
            SpaceFrame::Fixed(ruler)
        } else {
            SpaceFrame::Around(ruler)
        };
        if self.body().is_some_and(|old| old != ruler) {
            self.events.push(ShipEvent::Entered(ruler));
        }
        self.motion = system.convert(self.motion, self.frame, frame, t);
        self.frame = frame;
    }

    /// From a body's middle to the ship, in the system's axes.
    fn seen_from(&self, system: &StarSystem, body: BodyKey, t: f64) -> DVec3 {
        let to = SpaceFrame::Around(body);
        system.convert(self.motion, self.frame, to, t).at
    }

    /// From the ship to a body's middle, and that body's own speed, both in
    /// the axes of the ship's frame.
    fn toward(&self, system: &StarSystem, body: BodyKey, t: f64) -> (DVec3, DVec3) {
        let there = SpaceMotion::at(DVec3::ZERO);
        let m = system.convert(there, SpaceFrame::Around(body), self.frame, t);
        (m.at - self.motion.at, m.velocity)
    }

    /// From the middle of its body to where the ship's zero is when it
    /// stands, below the ship.
    fn stand_m(&self, system: &StarSystem, body: BodyKey, t: f64) -> f64 {
        let b = system.body(body);
        // Far up the exact ground does not matter, and may be dear to ask.
        if self.motion.at.length() > b.radius_m + 4.0 * low_m(b.radius_m) {
            return b.radius_m + self.spec.feet_m;
        }
        let to = SpaceFrame::Fixed(body);
        b.floor_m(system.convert(self.motion, self.frame, to, t).at) + self.spec.feet_m
    }

    // --- free flight ------------------------------------------------------

    /// The longest step in which the body's pull stays about the same.
    fn free_step(&self, system: &StarSystem, helm: &Helm) -> f64 {
        let Some(body) = self.body() else { return 1.0 };
        let round = (self.motion.at.length().powi(3) / system.body(body).gm()).sqrt();
        // Coasting is exact, so only what it may run into asks for steps.
        let busy = [helm.throttle, helm.strafe, helm.lift, helm.pitch, helm.yaw];
        if busy.iter().any(|v| *v != 0.0) || helm.roll != 0.0 || self.rate != DVec3::ZERO {
            (round * 0.01).min(0.1)
        } else {
            round * 0.05
        }
    }

    fn free(&mut self, system: &StarSystem, t: f64, h: f64, helm: &Helm) {
        let Some(body) = self.body() else { return };
        let gm = system.body(body).gm();
        let still = SpaceFrame::Around(body);
        let mut m = system.convert(self.motion, self.frame, still, t);
        self.spin_by(&mut m, h, helm);
        let side = DVec3::new(helm.strafe, helm.lift, helm.throttle.clamp(0.0, 1.0));
        let push = side.clamp_length_max(1.0) * self.spec.max_accel;
        // Half the push, the body's pull for the whole step, the other half.
        m.velocity += m.turn * push * (h * 0.5);
        (m.at, m.velocity) = coast(m.at, m.velocity, gm, h);
        m.velocity += m.turn * push * (h * 0.5);
        self.felt = push;
        self.motion = system.convert(m, still, self.frame, t + h);
        self.touch(system, body, t + h);
    }

    /// Turn about the ship's own axes as the stick says, with some weight.
    fn spin_by(&mut self, m: &mut SpaceMotion, h: f64, helm: &Helm) {
        let [x, y, z] = self.spec.turn_deg.map(f64::to_radians);
        let want = DVec3::new(helm.pitch * x, helm.yaw * y, helm.roll * z);
        self.rate += (want - self.rate) * (1.0 - (-h * 5.0).exp());
        if want == DVec3::ZERO && self.rate.length() < 1e-4 {
            self.rate = DVec3::ZERO;
        }
        m.turn = (m.turn * DQuat::from_scaled_axis(self.rate * h)).normalize();
    }

    // --- assisted flight --------------------------------------------------

    /// As fast as the way to the nearest surface lets one stop again.
    fn limit_here(&self, system: &StarSystem, t: f64) -> f64 {
        let mut near = f64::INFINITY;
        for (key, b) in system.bodies() {
            let far = if Some(key) == self.body() {
                self.altitude
            } else {
                self.toward(system, key, t).0.length() - b.radius_m
            };
            near = near.min(far.max(0.0));
        }
        let s = &self.spec;
        let stop = stopping(near, 0.6 * s.accel_at(near), 0.5);
        let mut most = (s.low_speed + stop).min(s.max_speed);
        if let Some(b) = self.body().map(|key| system.body(key)) {
            if self.altitude < b.air_top_m {
                most = most.min(s.low_speed + self.altitude.max(0.0) * 0.2);
            }
        }
        most
    }

    fn assisted(&mut self, system: &StarSystem, t: f64, h: f64, helm: &Helm) {
        let Some(body) = self.body() else { return };
        let up = self.motion.at.normalize_or(DVec3::Y);
        self.altitude = self.motion.at.length() - self.stand_m(system, body, t);
        self.limit = self.limit_here(system, t);
        let before = self.motion.velocity;
        if self.auto.is_some() {
            self.rate = DVec3::ZERO;
            self.steer(system, t, h, up);
            if self.leap.is_some() {
                return;
            }
        } else {
            self.by_hand(h, up, helm);
        }
        let changed = (self.motion.velocity - before) / h;
        self.felt = self.motion.turn.inverse() * changed;
        self.motion.at += self.motion.velocity * h;
        self.touch(system, body, t + h);
    }

    fn by_hand(&mut self, h: f64, up: DVec3, helm: &Helm) {
        let near = matches!(self.frame, SpaceFrame::Fixed(_)) && self.altitude < 30_000.0;
        let mut m = self.motion;
        self.spin_by(&mut m, h, helm);
        if near && helm.roll == 0.0 {
            // Near the ground the horizon comes level by itself.
            let ahead = m.turn * DVec3::Z;
            if ahead.dot(up).abs() < 0.97 {
                let share = 1.0 - (-h * 2.2).exp();
                m.turn = m.turn.slerp(facing(ahead, up), share).normalize();
            }
        }
        self.motion.turn = m.turn;
        let throttle = helm.throttle.clamp(0.0, 1.0);
        // Squared: fine at the bottom, all of it at the top.
        let mut want = m.turn * DVec3::Z * (throttle * throttle * self.limit);
        let aside = (self.altitude * 0.4).clamp(6.0, (self.limit * 0.6).max(6.0));
        let rise = if near { up } else { m.turn * DVec3::Y };
        want += rise * (helm.lift * aside) + m.turn * DVec3::X * (helm.strafe * aside);
        // Coming down, the drive holds the ship back before the ground does.
        let most = (self.altitude * 0.42).max(1.4);
        want += up * (-want.dot(up) - most).max(0.0);
        self.chase(want, self.spec.accel_at(self.altitude), h, 1.7);
    }

    /// Bring the speed to `want`, `quick` times a second by two thirds, with
    /// `most` metres a second squared.
    fn chase(&mut self, want: DVec3, most: f64, h: f64, quick: f64) {
        let off = want - self.motion.velocity;
        let size = off.length();
        if size > 1e-9 {
            let share = (1.0 - (-h * quick).exp()).min(most * h / size);
            self.motion.velocity += off * share;
        }
    }

    /// Turn the nose towards a direction; says how far off it still is,
    /// radians.
    fn face(&mut self, ahead: DVec3, up: DVec3, h: f64) -> f64 {
        let want = facing(ahead, up);
        let off = self.motion.turn.angle_between(want);
        if off > 1e-6 {
            let most = self.spec.turn_deg[0]
                .min(self.spec.turn_deg[1])
                .to_radians();
            let by = (off * 1.6).clamp(0.02, most.max(0.02)) * h;
            let share = (by / off).min(1.0);
            self.motion.turn = self.motion.turn.slerp(want, share).normalize();
        }
        (self.motion.turn * DVec3::Z).angle_between(ahead)
    }

    // --- the autopilot ----------------------------------------------------

    fn stage(&mut self, stage: AutoStage) {
        if let Some(auto) = &mut self.auto {
            (auto.stage, auto.time) = (stage, 0.0);
        }
    }

    fn arrive(&mut self, goal: ShipGoal) {
        self.auto = None;
        self.events.push(ShipEvent::Arrived(goal));
    }

    /// How far from a goal's middle the way there ends.
    fn way_ends(&self, system: &StarSystem, goal: ShipGoal) -> f64 {
        let b = system.body(goal.body());
        match (goal, b.kind) {
            (ShipGoal::Orbit { altitude_m, .. }, _) => b.radius_m + altitude_m.max(0.0) * 1.2,
            (ShipGoal::Land { .. }, _) => b.radius_m * 1.6,
            (_, SpaceBodyKind::Star) => b.radius_m * 9.0,
            _ => b.radius_m * 3.4,
        }
    }

    fn steer(&mut self, system: &StarSystem, t: f64, h: f64, up: DVec3) {
        let Some(Auto { goal, stage, time }) = self.auto else {
            return;
        };
        let (to, own) = self.toward(system, goal.body(), t);
        let far = to.length().max(1.0);
        let way = to / far;
        let here = self.body() == Some(goal.body());
        let mine = self.motion.turn * DVec3::Y;
        match stage {
            AutoStage::Climb => {
                let Some(b) = self.body().map(|key| system.body(key)) else {
                    return;
                };
                let clear = match (here, goal) {
                    // Over to another place on the same body, or up to it.
                    (true, ShipGoal::Land { .. }) => 400.0,
                    (true, _) => 2000.0,
                    (false, _) => (b.radius_m * 0.35).max(b.air_top_m * 1.5),
                };
                let inside = here && far < self.way_ends(system, goal) * 1.05;
                if self.altitude > clear || b.kind == SpaceBodyKind::Star {
                    self.stage(match goal {
                        ShipGoal::Land { .. } if inside => AutoStage::Approach,
                        ShipGoal::Orbit { .. } if inside => AutoStage::Circle,
                        _ => AutoStage::Cruise,
                    });
                    return;
                }
                // Straight up at first, clear of everything round the pad,
                // then leaning over towards the way.
                let high = (self.altitude / clear).clamp(0.0, 1.0);
                let ahead = self.motion.turn * DVec3::Z;
                let lean = level(way, up).normalize_or(level(ahead, up).normalize_or(ahead));
                let out = (up + lean * high * 0.5).normalize();
                if self.altitude > 200.0 {
                    self.face(out, mine, h);
                }
                let slow = 5.0 + time * time * 1.5 + self.altitude * 0.25;
                let most = self.spec.accel_at(self.altitude);
                self.chase(out * slow.min(self.limit), most, h, 1.4);
            }
            AutoStage::Cruise => {
                let rest = far - self.way_ends(system, goal);
                if rest <= (system.body(goal.body()).radius_m * 0.004).max(50.0) {
                    match goal {
                        ShipGoal::Approach(_) => self.arrive(goal),
                        ShipGoal::Orbit { .. } => self.stage(AutoStage::Circle),
                        ShipGoal::Land { .. } => self.stage(AutoStage::Approach),
                    }
                    return;
                }
                let round = self.round_about(system, way, far, up, here);
                let off = self.face(round.unwrap_or(way), mine, h);
                let leaps = self.spec.leap.filter(|l| far > l.beyond_m);
                if leaps.is_some() && round.is_none() {
                    // Nose on the mark before the run-up.
                    self.chase(DVec3::ZERO, self.spec.accel_at(self.altitude), h, 1.5);
                    if off < 0.02 {
                        self.stage(AutoStage::Charge);
                    }
                    return;
                }
                let s = &self.spec;
                let stop = stopping(rest, 0.6 * s.max_accel, 0.5) + 2.0;
                let mut most = stop.min(self.limit);
                // Turn first, then go.
                most *= (1.0 - off).clamp(0.05, 1.0);
                // The target runs on its own way: go along with it.
                let share = if here { 1.0 } else { (1.0e9 / far).min(1.0) };
                let want = round.unwrap_or(way) * most + own * share;
                self.chase(want, s.accel_at(self.altitude), h, 2.4);
            }
            AutoStage::Charge => {
                let Some(leap) = self.spec.leap else {
                    self.stage(AutoStage::Cruise);
                    return;
                };
                self.face(way, mine, h);
                let run = (self.spec.max_speed * 0.25).min(self.limit);
                self.chase(way * run, self.spec.max_accel, h, 1.0);
                if time >= leap.charge_s {
                    self.begin_leap(system, t, goal, leap);
                }
            }
            AutoStage::Leap => {}
            AutoStage::Circle => self.circle(system, t, h, up, goal),
            AutoStage::Approach | AutoStage::Descend => {
                self.come_down(system, t, h, up, goal, stage);
            }
        }
    }

    /// A direction past the body it is at, when that stands in the way.
    fn round_about(
        &self,
        system: &StarSystem,
        way: DVec3,
        far: f64,
        up: DVec3,
        here: bool,
    ) -> Option<DVec3> {
        let b = system.body(self.body()?);
        let along = -self.motion.at.dot(way);
        if here || along < 0.0 || along > far {
            return None;
        }
        let miss = self.motion.at + way * along;
        if miss.length() > b.radius_m * 1.25 {
            return None;
        }
        // Dead behind it every side is as good.
        let side = if miss.length() > b.radius_m * 1e-3 {
            miss.normalize()
        } else {
            way.any_orthonormal_vector()
        };
        // To a place well beside it: from anywhere outside, the line there
        // keeps clear of the ground.
        let beside = (side * 1.6 + up * 0.5) * b.radius_m;
        Some((beside - self.motion.at).normalize_or(side))
    }

    /// Into a round orbit, the way the ship goes already, then engines off.
    fn circle(&mut self, system: &StarSystem, t: f64, h: f64, up: DVec3, goal: ShipGoal) {
        let ShipGoal::Orbit { body, altitude_m } = goal else {
            return;
        };
        // An orbit stands still among the stars, not over the ground.
        let still = SpaceFrame::Around(body);
        let m = system.convert(self.motion, self.frame, still, t);
        let b = system.body(body);
        let high = m.at.normalize_or(DVec3::Y);
        let radius = b.radius_m + altitude_m;
        let quick = (b.gm() / radius).sqrt();
        let along = level(m.velocity, high);
        let along = if along.length() > quick * 0.05 {
            along.normalize()
        } else {
            let ahead = level(m.turn * DVec3::Z, high);
            ahead.normalize_or(high.any_orthonormal_vector())
        };
        let off = radius - m.at.length();
        // Near it straight to the height; from afar no faster than it stops.
        let most = stopping(off.abs(), 0.5 * self.spec.max_accel, 0.5);
        let climb = most.copysign(off);
        let want = SpaceMotion {
            velocity: along * quick + high * climb,
            ..m
        };
        let close =
            off.abs() < radius * 1e-5 && (m.velocity - along * quick).length() < quick * 2e-5;
        if close {
            let m = SpaceMotion {
                velocity: along * quick,
                ..m
            };
            self.motion = system.convert(m, still, self.frame, t);
            self.mode = FlightMode::Free;
            self.arrive(goal);
            return;
        }
        let want = system.convert(want, still, self.frame, t).velocity;
        let (push, ahead) = (self.spec.max_accel, system.convert(m, still, self.frame, t));
        // The drive holds the ship's weight; here it falls round instead.
        let nose = level(ahead.velocity, up).normalize_or(self.motion.turn * DVec3::Z);
        self.face(nose, up, h);
        self.chase(want, push, h, 1.5);
    }

    fn come_down(
        &mut self,
        system: &StarSystem,
        t: f64,
        h: f64,
        up: DVec3,
        goal: ShipGoal,
        stage: AutoStage,
    ) {
        let ShipGoal::Land { body, site, nose } = goal else {
            return;
        };
        let b = system.body(body);
        if b.kind != SpaceBodyKind::Rock {
            // No ground: near it is as good as it gets.
            self.arrive(goal);
            return;
        }
        let site = site.normalize_or(DVec3::Y);
        let floor = b.floor_m(site) + self.spec.feet_m;
        // The site turns with the ground, in whatever axes the ship is told.
        let on = SpaceFrame::Fixed(body);
        let mark = system.convert(SpaceMotion::at(site * floor), on, self.frame, t);
        let to_site = mark.at.normalize();
        let miss = level(self.motion.at, to_site);
        let arc = up.angle_between(to_site) * floor;
        let off = if arc < 5000.0 { miss.length() } else { arc };
        let most = self.spec.accel_at(self.altitude);
        let limit = self.limit;
        if stage == AutoStage::Approach {
            let tangent = level(to_site, up).normalize_or((-miss).normalize_or(DVec3::ZERO));
            // High over what lies between while it is far, lower as it nears.
            let over = (arc * 0.5).clamp(600.0, b.radius_m * 0.6);
            let tall = self.motion.at.length() - floor;
            let across = (off * 0.42 + 1.0).min(limit);
            let sink = (self.altitude * 0.42).max(20.0);
            let climb = ((over - tall) * 0.4).clamp(-sink, limit);
            self.chase(tangent * across + up * climb + mark.velocity, most, h, 1.8);
            if off > 300.0 {
                self.face(tangent - up * 0.12, up, h);
            }
            let slow = (self.motion.velocity - mark.velocity).length();
            if off < 40.0 && slow < (self.altitude * 0.5).max(80.0) {
                self.stage(AutoStage::Descend);
            }
            return;
        }
        let high = self.motion.at.dot(to_site) - floor;
        let sink = (high * 0.3).clamp(1.1, (limit * 0.6).max(4.0));
        let want = to_site * -sink - miss * 0.7 + mark.velocity;
        self.chase(want, most, h, 2.2);
        let nose = nose.map(|n| system.turn(self.frame, t).inverse() * (system.turn(on, t) * n));
        let nose = level(nose.unwrap_or(self.motion.turn * DVec3::Z), up);
        if nose.length_squared() > 1e-9 {
            self.face(nose, up, h);
        }
    }

    // --- the leap ---------------------------------------------------------

    fn begin_leap(&mut self, system: &StarSystem, t: f64, goal: ShipGoal, leap: Leap) {
        let body = goal.body();
        let there = SpaceFrame::Around(body);
        let m = system.convert(self.motion, self.frame, there, t);
        // Out on the side it comes from, a little off the line, with some of
        // the way left to fly.
        let b = system.body(body);
        let back = m.at.normalize_or(DVec3::Z);
        let aside = back.cross(DVec3::Y).normalize_or(DVec3::X);
        let ends = (self.way_ends(system, goal) * 1.25).max(b.radius_m * 3.0);
        self.motion = m;
        self.frame = there;
        self.leap = Some(Leaping {
            from: m.at,
            to: (back + aside * 0.5).normalize() * ends,
            time: 0.0,
            seconds: leap.seconds.max(1e-3),
        });
        self.stage(AutoStage::Leap);
        self.events.push(ShipEvent::LeapBegan);
    }

    fn leap_on(&mut self, system: &StarSystem, t: f64, dt: f64) {
        let Some(mut leap) = self.leap else { return };
        leap.time += dt;
        let way = (leap.to - leap.from).normalize_or(DVec3::Z);
        let share = crate::ease::ease(leap.time / leap.seconds);
        self.felt = DVec3::ZERO;
        self.motion.at = leap.from.lerp(leap.to, share);
        self.motion.velocity = DVec3::ZERO;
        self.face(way, self.motion.turn * DVec3::Y, dt);
        if leap.time < leap.seconds {
            self.leap = Some(leap);
            return;
        }
        self.leap = None;
        self.events.push(ShipEvent::LeapEnded);
        self.stage(AutoStage::Cruise);
        self.settle_frame(system, t + dt);
    }

    // --- contact ----------------------------------------------------------

    fn touch(&mut self, system: &StarSystem, body: BodyKey, t: f64) {
        let stand = self.stand_m(system, body, t);
        self.altitude = self.motion.at.length() - stand;
        if self.altitude > 0.0 {
            return;
        }
        let b = system.body(body);
        let on = SpaceFrame::Fixed(body);
        // Against the ground, which may turn under a ship told in still axes.
        let mut m = system.convert(self.motion, self.frame, on, t);
        let up = m.at.normalize_or(DVec3::Y);
        let down = -m.velocity.dot(up);
        let along = level(m.velocity, up).length();
        let gentle = down <= self.spec.touch_speed && along <= self.spec.touch_speed;
        let upright = (m.turn * DVec3::Y).dot(up) > 0.7;
        m.at = up * stand;
        if b.kind == SpaceBodyKind::Rock && gentle && upright && self.level_enough(system, body, up)
        {
            let ahead = level(m.turn * DVec3::Z, up).normalize_or(m.turn * DVec3::Z);
            m.turn = facing(ahead, up);
            m.velocity = DVec3::ZERO;
            (self.motion, self.frame) = (m, on);
            self.rate = DVec3::ZERO;
            self.altitude = 0.0;
            self.landed = true;
            self.events.push(ShipEvent::Touchdown(body, down.max(0.0)));
            if let Some(Auto { goal, .. }) = self.auto {
                self.arrive(goal);
            }
            return;
        }
        // Thrown back a little, and it slides on.
        if down > 0.0 {
            m.velocity += up * (down * 1.25);
            m.velocity -= level(m.velocity, up) * 0.1;
        }
        if down > self.spec.touch_speed || along > self.spec.touch_speed * 4.0 {
            self.events.push(ShipEvent::Struck(body, down.hypot(along)));
        }
        self.motion = system.convert(m, on, self.frame, t);
        self.altitude = 0.0;
    }

    /// Whether the ground under its feet is level enough to stand on.
    fn level_enough(&self, system: &StarSystem, body: BodyKey, up: DVec3) -> bool {
        system.slope_deg(body, up, self.spec.stance_m) <= self.spec.stands_on_deg
    }
}

impl StarSystem {
    /// How steep a body's ground is under something `reach_m` wide each way,
    /// degrees. `toward` is a direction in the body's own axes.
    pub fn slope_deg(&self, body: BodyKey, toward: DVec3, reach_m: f64) -> f64 {
        let b = self.body(body);
        let up = toward.normalize_or(DVec3::Y);
        let (x, z) = up.any_orthonormal_pair();
        let by = reach_m.max(0.1) / b.radius_m;
        let rise = |way: DVec3| b.floor_m(up + way * by) - b.floor_m(up - way * by);
        let (a, c) = (rise(x), rise(z));
        (a.hypot(c) / (2.0 * by * b.radius_m)).atan().to_degrees()
    }

    /// The most level dry spot within `within_m` of a direction (the body's
    /// own axes), for a ship that stands `reach_m` wide: a direction again.
    /// `dry` says which are not water.
    pub fn level_site(
        &self,
        body: BodyKey,
        toward: DVec3,
        within_m: f64,
        reach_m: f64,
        dry: impl Fn(DVec3) -> bool,
    ) -> Option<DVec3> {
        let up = toward.normalize_or(DVec3::Y);
        let (x, z) = up.any_orthonormal_pair();
        let size = self.body(body).radius_m;
        let mut best: Option<(f64, DVec3)> = None;
        for i in 0..120 {
            // Round and out like the seeds of a sunflower.
            let (s, c) = (f64::from(i) * 2.399_963).sin_cos();
            let out = (f64::from(i) / 120.0).sqrt() * within_m / size;
            let at = (up + x * c * out + z * s * out).normalize();
            if !dry(at) {
                continue;
            }
            // A degree less is worth a tenth of the way.
            let score = self.slope_deg(body, at, reach_m) + 10.0 * f64::from(i) / 120.0;
            if best.is_none_or(|(least, _)| score < least) {
                best = Some((score, at));
            }
        }
        best.map(|(_, at)| at)
    }
}

/// Where a body's pull alone takes a thing in `h` seconds: exact for any
/// length of step and any shape of orbit (universal variables).
pub fn coast(at: DVec3, velocity: DVec3, gm: f64, h: f64) -> (DVec3, DVec3) {
    let r0 = at.length();
    if r0 < 1.0 || gm <= 0.0 {
        return (at + velocity * h, velocity);
    }
    let root = gm.sqrt();
    let radial = at.dot(velocity) / root;
    // One over half the long axis: below 0 for a way that never comes back.
    let alpha = 2.0 / r0 - velocity.length_squared() / gm;
    let mut h = h;
    if alpha > 0.0 {
        // Whole rounds change nothing.
        h %= std::f64::consts::TAU / (root * alpha.powf(1.5));
    }
    // Time rises with x all the way, so the answer lies between two ends.
    let time = |x: f64| {
        let (c, s) = stumpff(alpha * x * x);
        let passed = radial * x * x * c + (1.0 - alpha * r0) * x.powi(3) * s + r0 * x;
        let away =
            x * x * c + radial * x * (1.0 - alpha * x * x * s) + r0 * (1.0 - alpha * x * x * c);
        (passed / root, away)
    };
    let (mut lo, mut hi) = (0.0, root * h / r0);
    for _ in 0..200 {
        if time(hi).0 >= h {
            break;
        }
        (lo, hi) = (hi, hi * 2.0);
    }
    let mut x = (lo + hi) * 0.5;
    for _ in 0..100 {
        let (passed, away) = time(x);
        if passed < h {
            lo = x;
        } else {
            hi = x;
        }
        let next = x + (h - passed) * root / away;
        let next = if next > lo && next < hi {
            next
        } else {
            (lo + hi) * 0.5
        };
        let done = (next - x).abs() <= x.abs() * 1e-15;
        x = next;
        if done {
            break;
        }
    }
    let z = alpha * x * x;
    let (c, s) = stumpff(z);
    let f = 1.0 - x * x / r0 * c;
    let g = h - x.powi(3) / root * s;
    let new = at * f + velocity * g;
    let r = new.length();
    let fd = root / (r * r0) * x * (z * s - 1.0);
    let gd = 1.0 - x * x / r * c;
    (new, at * fd + velocity * gd)
}

/// (1 - cos √z) / z and (√z - sin √z) / √z³, for z of either sign.
fn stumpff(z: f64) -> (f64, f64) {
    if z.abs() < 1e-2 {
        // The difference of two near equals would lose its digits.
        let c = 0.5 - z * (1.0 / 24.0 - z * (1.0 / 720.0 - z * (1.0 / 40_320.0 - z / 3_628_800.0)));
        let s = 1.0 / 6.0
            - z * (1.0 / 120.0 - z * (1.0 / 5040.0 - z * (1.0 / 362_880.0 - z / 39_916_800.0)));
        return (c, s);
    }
    let q = z.abs().sqrt();
    if z > 0.0 {
        ((1.0 - q.cos()) / z, (q - q.sin()) / (z * q))
    } else {
        ((q.cosh() - 1.0) / -z, (q.sinh() - q) / (-z * q))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::star_system::tests::small_system;
    use std::sync::Arc;

    const DT: f64 = 1.0 / 30.0;

    /// Step until `done` or the time is up; the time then.
    fn fly(
        ship: &mut Ship,
        system: &StarSystem,
        seconds: f64,
        mut each: impl FnMut(&Ship) -> bool,
    ) -> f64 {
        let mut t = 1000.0;
        while t < 1000.0 + seconds {
            ship.step(system, t, DT, &Helm::default());
            t += DT;
            if each(ship) {
                break;
            }
        }
        t
    }

    #[test]
    fn coasting_is_exact_for_any_step_and_any_orbit() {
        let gm = 4.0e14;
        let at = DVec3::new(7.0e6, 1.0e5, 0.0);
        for speed in [5000.0, 7500.0, 9500.0, 10_690.0, 14_000.0] {
            let v = DVec3::new(300.0, 0.0, -speed);
            let once = coast(at, v, gm, 1700.0);
            let mut steps = (at, v);
            for _ in 0..170 {
                steps = coast(steps.0, steps.1, gm, 10.0);
            }
            assert!((once.0 - steps.0).length() < 0.01, "{speed}");
            let energy = |(p, v): (DVec3, DVec3)| v.length_squared() * 0.5 - gm / p.length();
            assert!((energy(once) - energy((at, v))).abs() < 1e-3, "{speed}");
            assert!((once.0.cross(once.1) - at.cross(v)).length() / 1e10 < 1e-6);
        }
    }

    #[test]
    fn an_orbit_left_alone_stays_one_while_time_flies() {
        let (s, [_, home, ..]) = small_system();
        let r = 6.4e6 + 4.0e5;
        let quick = (s.body(home).gm() / r).sqrt();
        let m = SpaceMotion {
            velocity: DVec3::NEG_Z * quick,
            ..SpaceMotion::at(DVec3::X * r)
        };
        let mut ship = Ship::new(ShipSpec::rocket(), m, SpaceFrame::Around(home));
        ship.set_mode(FlightMode::Free);
        // A month at 1000 seconds a frame.
        let mut t = 0.0;
        while t < 30.0 * 86_400.0 {
            ship.step(&s, t, 1000.0, &Helm::default());
            t += 1000.0;
        }
        assert!(
            (ship.altitude_m() - 4.0e5).abs() < 1.0,
            "{}",
            ship.altitude_m()
        );
    }

    #[test]
    fn a_ship_lifts_off_hovers_and_lands_on_its_feet() {
        let (s, [_, home, ..]) = small_system();
        let spec = ShipSpec {
            feet_m: 4.0,
            ..ShipSpec::default()
        };
        let mut ship = Ship::landed(&s, spec, home, DVec3::new(0.2, 0.4, 0.7), 30.0);
        let pad = ship.motion();
        ship.step(&s, 0.0, 5.0, &Helm::default());
        assert!(ship.is_landed() && ship.motion() == pad);
        let (mut t, mut peak) = (0.0, 0.0f64);
        for i in 0..1800 {
            let lift = match i {
                0..=300 => 1.0,
                301..=500 => 0.0,
                _ => -1.0,
            };
            let helm = Helm {
                lift,
                ..Helm::default()
            };
            let before = ship.altitude_m();
            ship.step(&s, t, DT, &helm);
            t += DT;
            peak = peak.max(ship.altitude_m());
            if (400..500).contains(&i) {
                // Hands off, it hangs where it is.
                assert!((ship.altitude_m() - before).abs() < 0.2);
            }
            if i > 500 && ship.is_landed() {
                break;
            }
        }
        assert!(peak > 100.0, "{peak}");
        assert!(ship.is_landed());
        assert!((ship.motion().at - pad.at).length() < 1.0);
        let events = ship.take_events();
        assert!(matches!(events[0], ShipEvent::Liftoff(_)));
        assert!(
            matches!(events[1], ShipEvent::Touchdown(_, v) if v < 5.0),
            "{events:?}"
        );
    }

    #[test]
    fn the_frame_changes_under_way_and_the_way_does_not() {
        let (s, [_, home, ..]) = small_system();
        let m = SpaceMotion {
            velocity: DVec3::new(900.0, 0.0, -400.0),
            ..SpaceMotion::at(DVec3::X * 6.64e6)
        };
        let mut ship = Ship::new(ShipSpec::rocket(), m, SpaceFrame::Fixed(home));
        ship.set_mode(FlightMode::Free);
        let still = SpaceFrame::Around(home);
        let start = s.convert(m, SpaceFrame::Fixed(home), still, 0.0);
        let (mut t, mut frames) = (0.0, vec![ship.frame()]);
        for _ in 0..3000 {
            ship.step(&s, t, 0.1, &Helm::default());
            t += 0.1;
            if *frames.last().unwrap() != ship.frame() {
                frames.push(ship.frame());
            }
        }
        // Up through the border and down again, once each.
        assert_eq!(frames.len(), 3, "{frames:?}");
        let end = s.convert(ship.motion(), ship.frame(), still, t);
        let want = coast(start.at, start.velocity, s.body(home).gm(), t);
        assert!((end.at - want.0).length() < 0.05);
    }

    #[test]
    fn the_autopilot_flies_from_the_ground_to_an_orbit_round_the_moon() {
        let (s, [_, home, moon, _]) = small_system();
        let mut ship = Ship::landed(&s, ShipSpec::default(), home, DVec3::NEG_X, 0.0);
        let goal = ShipGoal::Orbit {
            body: moon,
            altitude_m: 1.0e5,
        };
        assert!(ship.go(goal));
        let mut lowest = f64::INFINITY;
        fly(&mut ship, &s, 900.0, |ship| {
            if ship.autopilot().is_some_and(|a| a.1 != AutoStage::Climb) {
                lowest = lowest.min(ship.altitude_m());
            }
            ship.autopilot().is_none()
        });
        let events = ship.take_events();
        assert_eq!(events.last(), Some(&ShipEvent::Arrived(goal)), "{events:?}");
        assert!(events.contains(&ShipEvent::Entered(moon)));
        assert!(lowest > 5.0e4, "{lowest}");
        assert_eq!(ship.mode(), FlightMode::Free);
        // And it stays there by itself.
        ship.step(&s, 5000.0, 50_000.0, &Helm::default());
        assert!(
            (ship.altitude_m() - 1.0e5).abs() < 200.0,
            "{}",
            ship.altitude_m()
        );
    }

    #[test]
    fn the_autopilot_lands_on_its_mark_from_the_far_side() {
        let (mut s, [_, _, moon, _]) = small_system();
        let b = s.body(moon).clone();
        let hills = Arc::new(|up: DVec3| 300.0 * (up.x * 9.0).sin() * (up.z * 7.0).cos());
        *s.body_mut(moon) = b.ground(hills);
        let mut ship = Ship::landed(&s, ShipSpec::default(), moon, DVec3::X, 0.0);
        let site = DVec3::new(-0.8, 0.3, 0.2).normalize();
        let nose = level(DVec3::Y, site).normalize();
        ship.go(ShipGoal::Land {
            body: moon,
            site,
            nose: Some(nose),
        });
        ship.step(&s, 999.0, DT, &Helm::default());
        fly(&mut ship, &s, 900.0, Ship::is_landed);
        assert!(ship.is_landed(), "{:?}", ship.autopilot());
        let m = ship.motion();
        let off = (m.at - site * s.body(moon).floor_m(site)).length();
        assert!(off < 3.0, "{off}");
        assert!((m.turn * DVec3::Z).dot(nose) > 0.99);
        assert!((m.turn * DVec3::Y).dot(site) > 0.999);
        let struck = |e: &ShipEvent| matches!(e, ShipEvent::Struck(..));
        assert!(!ship.take_events().iter().any(struck));
    }

    #[test]
    fn a_leap_crosses_the_system() {
        let (s, [_, home, _, far]) = small_system();
        let spec = ShipSpec::default().leap(Leap::default());
        let mut ship = Ship::landed(&s, spec, home, DVec3::Y, 0.0);
        ship.go(ShipGoal::Approach(far));
        let t = fly(&mut ship, &s, 400.0, |ship| ship.autopilot().is_none());
        let events = ship.take_events();
        assert!(events.contains(&ShipEvent::LeapBegan) && events.contains(&ShipEvent::LeapEnded));
        assert_eq!(ship.body(), Some(far), "{events:?}");
        let off = ship.motion().at.length() / 7.0e7;
        assert!((3.3..3.6).contains(&off), "{off} after {t}");
        // It goes along with the giant, not past it.
        assert!(ship.motion().velocity.length() < 1.0e6);
    }

    #[test]
    fn ground_met_too_fast_throws_a_ship_back() {
        let (s, [_, home, ..]) = small_system();
        let m = SpaceMotion {
            velocity: DVec3::X * -300.0,
            ..SpaceMotion::at(DVec3::X * (6.4e6 + 500.0))
        };
        let mut ship = Ship::new(ShipSpec::rocket(), m, SpaceFrame::Fixed(home));
        ship.set_mode(FlightMode::Free);
        let mut low = f64::INFINITY;
        fly(&mut ship, &s, 4.0, |ship| {
            low = low.min(ship.altitude_m());
            false
        });
        assert!(low >= 0.0 && !ship.is_landed());
        let struck = |e: &ShipEvent| matches!(e, ShipEvent::Struck(_, v) if *v > 290.0);
        assert!(ship.take_events().iter().any(struck));
    }
}
