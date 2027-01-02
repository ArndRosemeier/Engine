//! Things one drives: on wheels with springs, or floating a little over the
//! ground. What a vehicle is ([`Vehicle`]), what the driver wants ([`Drive`]),
//! what it does ([`VehicleState`]) and a camera that suits it
//! ([`VehicleView`]).
//!
//! A vehicle is an ordinary dynamic body, so it is pushed, falls, floats and
//! rides on moving ground like every other. Under it each wheel feels for the
//! ground with rays. Nothing in it knows a world's up: wheels work along the
//! vehicle's own axes, against whatever pulls there, so the same rover drives
//! on a planet, round a small moon, inside a ring and on a lift that sinks.
//!
//! [`World::add_vehicle`] makes one, [`World::drive`] steers it,
//! [`World::board`] and [`World::leave`] take a character in and out.

use crate::error::{EngineError, EngineResult};
use crate::input::{Input, Key};
use crate::physics::BodyShape;
use crate::place::Place;
use crate::world::{EntityId, World};
use glam::{Quat, Vec2, Vec3};

/// The pull the springs are made for (m/s²): under it a vehicle stands as it
/// was modelled. Where less pulls it stands a little higher.
pub(crate) const MADE_FOR: f32 = 9.81;
/// A seat's way out is tried this far beside the vehicle's side (m).
const BESIDE_M: f32 = 0.55;
/// The view turns back to straight ahead after this long without a look (s).
const LOOKS_BACK_S: f32 = 1.5;
/// ... while it goes at least this fast (m/s).
const LOOKS_BACK_MPS: f32 = 2.0;

/// One wheel. Its place is its hub in the vehicle's own metres (+Z ahead,
/// +X to the left, as for every entity), as modelled: standing on level
/// ground at 9.81 m/s².
#[derive(Clone, Debug, PartialEq)]
pub struct Wheel {
    pub hub: Vec3,
    pub radius: f32,
    pub width: f32,
    /// Turns with the steering. One behind the middle of the turn turns the
    /// other way by itself.
    pub steers: bool,
    /// The motor turns it.
    pub driven: bool,
    /// What is drawn of it: an entity whose origin is the hub, axle along X.
    /// [`World::add_vehicle`] hangs it on the vehicle and turns it.
    pub model: Option<EntityId>,
}

impl Wheel {
    pub fn new(hub: impl Into<Vec3>, radius: f32) -> Self {
        Self {
            hub: hub.into(),
            radius,
            width: radius * 0.7,
            steers: false,
            driven: true,
            model: None,
        }
    }
    pub fn width(mut self, metres: f32) -> Self {
        self.width = metres;
        self
    }
    pub fn steers(mut self) -> Self {
        self.steers = true;
        self
    }
    /// No motor on this one.
    pub fn free(mut self) -> Self {
        self.driven = false;
        self
    }
    pub fn model(mut self, entity: EntityId) -> Self {
        self.model = Some(entity);
        self
    }
}

/// What carries a vehicle.
#[derive(Clone, Debug, PartialEq)]
pub enum Ride {
    Wheels(Vec<Wheel>),
    /// It floats `height` metres over the ground or the water, held up under
    /// each of these points of its underside (its own metres; at least three).
    Hover {
        pads: Vec<Vec3>,
        height: f32,
    },
}

/// How a vehicle is built. Start from [`Vehicle::wheeled`] or
/// [`Vehicle::hovering`] and change what differs.
///
/// ```ignore
/// let rover = Vehicle::wheeled(vec![
///     Wheel::new((0.9, 0.45, 1.5), 0.45).steers().model(front_left),
///     // ...
/// ])
/// .mass(2400.0)
/// .top_speed(18.0)
/// .seats(vec![Place::new(0.4, 0.8, 0.5)]);
/// world.add_vehicle(hull, rover)?;
/// ```
#[derive(Clone, Debug)]
pub struct Vehicle {
    pub ride: Ride,
    /// Kilograms, all of it.
    pub mass: f32,
    /// Where its weight is, in its own metres. `None`: in the middle of the
    /// hull, a third up. Lower tips over less.
    pub centre: Option<Vec3>,
    /// The hull's shape; by default the convex hull of its own mesh, without
    /// what hangs on it.
    pub shape: BodyShape,
    /// m/s ahead. Backwards it reaches a third.
    pub top_speed: f32,
    /// How quickly it gains speed on level ground (m/s²). Uphill the motor
    /// gives as much more as the slope takes, so the grip decides what it climbs.
    pub acceleration: f32,
    /// How hard the brake slows it, where the grip allows it (m/s²).
    pub braking: f32,
    /// Grip of the tyres: 1 is rubber on dry rock, 0.3 is ice. It climbs and
    /// stands on slopes up to about `atan(grip)`. A body with a `friction`
    /// under 0.4 (ice) gives less.
    pub grip: f32,
    /// How far the steered wheels turn at walking pace, degrees. At speed
    /// they turn only as far as the grip holds.
    pub steer_deg: f32,
    /// How softly it is sprung: swings a second. 1 is a limousine, 2 a truck.
    pub spring_hz: f32,
    /// How quickly the springs come to rest: 0 never, 1 without a swing.
    pub spring_damping: f32,
    /// How far a wheel can go up from where it stands before it hits the stop (m).
    pub bump: f32,
    /// Where less than this pulls (m/s²), it presses itself to the ground with
    /// the rest (thrusters, magnets), while it has ground near under it. An
    /// asteroid needs it: without weight a wheel has no grip. 0 is never.
    pub cling: f32,
    /// In the air it turns itself upright this eagerly, 0 to 1.
    pub level: f32,
    /// Closed like a boat: it floats by its hull. Otherwise it sinks.
    pub floats: bool,
    /// Where people sit: the feet of a character, in the vehicle's metres,
    /// facing as the place says. The first is the driver's.
    pub seats: Vec<Place>,
}

impl Vehicle {
    fn on(ride: Ride) -> Self {
        Self {
            ride,
            mass: 1500.0,
            centre: None,
            shape: BodyShape::Hull,
            top_speed: 22.0,
            acceleration: 4.0,
            braking: 8.0,
            grip: 0.95,
            steer_deg: 32.0,
            spring_hz: 1.4,
            spring_damping: 0.45,
            bump: 0.15,
            cling: 0.0,
            level: 0.4,
            floats: false,
            seats: vec![Place::default()],
        }
    }
    pub fn wheeled(wheels: Vec<Wheel>) -> Self {
        Self::on(Ride::Wheels(wheels))
    }
    /// A hovering car: give the corners of its underside.
    pub fn hovering(pads: Vec<Vec3>, height: f32) -> Self {
        Self {
            top_speed: 45.0,
            acceleration: 8.0,
            bump: height * 0.8,
            spring_damping: 0.7,
            floats: true,
            ..Self::on(Ride::Hover { pads, height })
        }
    }
    pub fn mass(mut self, kg: f32) -> Self {
        self.mass = kg;
        self
    }
    pub fn centre(mut self, at: impl Into<Vec3>) -> Self {
        self.centre = Some(at.into());
        self
    }
    pub fn shape(mut self, shape: BodyShape) -> Self {
        self.shape = shape;
        self
    }
    pub fn top_speed(mut self, mps: f32) -> Self {
        self.top_speed = mps;
        self
    }
    pub fn acceleration(mut self, mps2: f32) -> Self {
        self.acceleration = mps2;
        self
    }
    pub fn grip(mut self, grip: f32) -> Self {
        self.grip = grip;
        self
    }
    pub fn steer_deg(mut self, degrees: f32) -> Self {
        self.steer_deg = degrees;
        self
    }
    /// Swings a second, and how far a wheel can go up before it hits the stop.
    pub fn springs(mut self, hz: f32, bump_m: f32) -> Self {
        (self.spring_hz, self.bump) = (hz, bump_m);
        self
    }
    /// See [`Vehicle::cling`].
    pub fn clings(mut self, mps2: f32) -> Self {
        self.cling = mps2;
        self
    }
    pub fn seats(mut self, seats: Vec<Place>) -> Self {
        self.seats = seats;
        self
    }

    /// How far a wheel hangs down from where it stands once nothing is under it.
    pub(crate) fn droop(&self) -> f32 {
        MADE_FOR / self.spring_rate()
    }
    /// The springs' (1/s²).
    pub(crate) fn spring_rate(&self) -> f32 {
        (self.spring_hz * std::f32::consts::TAU).powi(2)
    }

    pub fn validate(&self) -> EngineResult<()> {
        let bad = |what: &str| Err(EngineError::InvalidValue(format!("vehicle {what}")));
        let positive = |v: f32| v.is_finite() && v > 0.0;
        let share = |v: f32| (0.0..=1.0).contains(&v);
        match &self.ride {
            Ride::Wheels(wheels) => {
                if wheels.len() < 3 {
                    return bad("needs at least 3 wheels");
                }
                let fits = |w: &Wheel| w.hub.is_finite() && positive(w.radius) && positive(w.width);
                if !wheels.iter().all(fits) {
                    return bad("wheels need a finite hub, a radius and a width > 0");
                }
            }
            Ride::Hover { pads, height } => {
                if pads.len() < 3 || !pads.iter().all(|p| p.is_finite()) {
                    return bad("needs at least 3 finite pads to hover");
                }
                if !positive(*height) {
                    return bad("height must be > 0");
                }
            }
        }
        let numbers = [
            ("mass", self.mass),
            ("top_speed", self.top_speed),
            ("acceleration", self.acceleration),
            ("braking", self.braking),
            ("grip", self.grip),
            ("bump", self.bump),
        ];
        if let Some((name, v)) = numbers.into_iter().find(|n| !positive(n.1)) {
            return bad(&format!("{name} must be finite and > 0, got {v}"));
        }
        if !(0.5..=4.0).contains(&self.spring_hz) {
            return bad("spring_hz must be in 0.5..=4");
        }
        if !(0.0..=60.0).contains(&self.steer_deg) {
            return bad("steer_deg must be in 0..=60");
        }
        if !(self.cling.is_finite() && self.cling >= 0.0) {
            return bad("cling must be finite and >= 0");
        }
        if !share(self.spring_damping) || !share(self.level) {
            return bad("spring_damping and level must be in 0..=1");
        }
        if !self.centre.is_none_or(Vec3::is_finite) {
            return bad("centre must be finite");
        }
        Ok(())
    }
}

/// What the driver wants. It stays until told otherwise ([`World::drive`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    /// 1 ahead, -1 back. Against the way it goes it brakes first.
    pub throttle: f32,
    /// 1 to the right, -1 to the left.
    pub steer: f32,
    /// 0 to 1.
    pub brake: f32,
    /// The hand brake. A hovering one comes down.
    pub parked: bool,
}

impl Default for Drive {
    /// Parked.
    fn default() -> Self {
        Self {
            throttle: 0.0,
            steer: 0.0,
            brake: 0.0,
            parked: true,
        }
    }
}

impl Drive {
    pub fn new(throttle: f32, steer: f32) -> Self {
        Self {
            throttle,
            steer,
            brake: 0.0,
            parked: false,
        }
    }
    /// W and S, A and D, Space to brake.
    pub fn from_input(input: &Input) -> Self {
        Self {
            brake: f32::from(u8::from(input.down(Key::Space))),
            ..Self::new(input.axis(Key::S, Key::W), input.axis(Key::A, Key::D))
        }
    }
    /// What keeps it at `want` m/s ([`VehicleState::speed`] says `now`), up
    /// and down hills; below 0 it goes back.
    pub fn at_speed(want: f32, now: f32, steer: f32) -> Self {
        let way = if want < 0.0 { -1.0 } else { 1.0 };
        let more = ((want - now) * way * 1.5).clamp(-1.0, 1.0);
        Self {
            brake: (-more).max(0.0),
            ..Self::new(more.max(0.0) * way, steer)
        }
    }
    pub(crate) fn checked(self) -> EngineResult<Self> {
        if ![self.throttle, self.steer, self.brake]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(EngineError::InvalidValue("drive must be finite".into()));
        }
        Ok(Self {
            throttle: self.throttle.clamp(-1.0, 1.0),
            steer: self.steer.clamp(-1.0, 1.0),
            brake: self.brake.clamp(0.0, 1.0),
            parked: self.parked,
        })
    }
}

/// What a wheel (or a hover pad) did in the last physics step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelState {
    /// Where it touches the ground, for dust and tracks.
    pub touches: Option<Vec3>,
    pub normal: Vec3,
    /// How far the hub is under its place at rest (m); less than 0 is up.
    pub drop: f32,
    /// What it carries, newtons.
    pub load: f32,
    /// How fast the tyre slides over the ground (m/s).
    pub slides_mps: f32,
    /// Turns, in radians a second.
    pub spin: f32,
    /// To the right, in radians.
    pub steer: f32,
}

/// What a vehicle did in the last physics step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VehicleState {
    /// Over the ground it is on, ahead (m/s); less than 0 is back.
    pub speed: f32,
    /// In the world.
    pub velocity: Vec3,
    pub drive: Drive,
    /// Against what pulls on it, or as it stands where nothing does.
    pub up: Vec3,
    /// 1 upright, 0 on its side, -1 on its roof.
    pub upright: f32,
    /// How hard the motor works, 0 to 1, for its sound.
    pub motor: f32,
    pub wheels: Vec<WheelState>,
    /// Seconds since a wheel last touched the ground.
    pub air_s: f32,
}

impl VehicleState {
    pub fn touching(&self) -> usize {
        self.wheels.iter().filter(|w| w.touches.is_some()).count()
    }
}

/// A camera for a vehicle: behind it, easing after its turns and holes, or
/// out of a seat. Keep one for as long as somebody drives.
///
/// ```ignore
/// view.look(frame.input.look_delta(0.1));
/// view.follow(world, car, frame.dt)?;            // or:
/// view.ride(world, car, eye_in_its_metres)?;
/// ```
#[derive(Clone, Copy, Debug)]
pub struct VehicleView {
    /// How far behind and how far over its origin the camera is (m).
    pub distance: f32,
    pub height: f32,
    /// The look beside straight ahead, degrees.
    yaw: f32,
    pitch: f32,
    unmoved_s: f32,
    /// What it eases: up, ahead and the point it looks at, off the vehicle's.
    was: Option<(Vec3, Vec3)>,
    /// Where it stands round the vehicle because there is no room behind it:
    /// degrees aside and up of the look, as it is and as it is to be.
    aside: Vec2,
    wants: Vec2,
    /// How long it has been too close or could go back (s).
    tight_s: f32,
}

/// Where a camera goes that has no room behind, the least turn first.
const ASIDE_DEG: [f32; 13] = [
    0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 100.0, -100.0, 130.0, -130.0, 160.0, -160.0,
];
/// Flatter than usual, to look in under something low.
const FLATTER_DEG: [f32; 2] = [0.0, 13.0];
/// It stays this far off the vehicle's box (m).
const OFF_BODY_M: f32 = 0.45;

/// How far a ray from within a box goes until it is `off` outside it.
fn out_of_box(from: Vec3, way: Vec3, (lo, hi): (Vec3, Vec3), off: f32) -> f32 {
    let (lo, hi) = (lo - off, hi + off);
    if !(from.cmpge(lo).all() && from.cmple(hi).all()) {
        return 0.0;
    }
    let to = |from: f32, way: f32, lo: f32, hi: f32| {
        if way.abs() < 1e-6 {
            f32::INFINITY
        } else {
            (if way > 0.0 { hi - from } else { lo - from }) / way
        }
    };
    to(from.x, way.x, lo.x, hi.x)
        .min(to(from.y, way.y, lo.y, hi.y))
        .min(to(from.z, way.z, lo.z, hi.z))
}

impl VehicleView {
    pub fn new(distance: f32, height: f32) -> Self {
        Self {
            distance,
            height,
            yaw: 0.0,
            pitch: 0.0,
            unmoved_s: 0.0,
            was: None,
            aside: Vec2::ZERO,
            wants: Vec2::ZERO,
            tight_s: 0.0,
        }
    }

    /// Look about: degrees, as [`Input::look_delta`] gives them.
    pub fn look(&mut self, (yaw, pitch): (f32, f32)) {
        if yaw != 0.0 || pitch != 0.0 {
            self.unmoved_s = 0.0;
        }
        self.yaw = crate::angle::wrap_deg(self.yaw + yaw);
        self.pitch = (self.pitch + pitch).clamp(-70.0, 60.0);
    }

    /// From behind. Nothing stands between the camera and the vehicle, and
    /// while it goes and nobody looks about it turns back to straight ahead.
    /// Where there is no room behind, under a ship or before a wall, it looks
    /// from the nearest side that shows the whole vehicle. It is never inside
    /// the vehicle's body: where no side has room it goes through the wall.
    pub fn follow(&mut self, world: &mut World, vehicle: EntityId, dt: f32) -> EngineResult<()> {
        let m = world.world_transform(vehicle)?;
        let state = world.vehicle(vehicle).ok_or(EngineError::UnknownEntity)?;
        let (speed, up) = (state.speed, state.up);
        let nose = m.transform_vector3(Vec3::Z);
        let level = |v: Vec3, up: Vec3| (v - up * v.dot(up)).try_normalize();
        let fresh = self.was.is_none();
        let (mut seen_up, mut ahead) = self.was.unwrap_or((up, nose));
        let ease = |per_s: f32| 1.0 - (-per_s * dt.max(0.0)).exp();
        seen_up = seen_up.lerp(up, ease(6.0)).normalize_or(up);
        // On its nose or its tail it has no heading: keep the last.
        let want = level(nose, seen_up).filter(|_| nose.dot(seen_up).abs() < 0.9);
        let before = level(ahead, seen_up).or(want);
        let before = before.unwrap_or_else(|| seen_up.any_orthonormal_vector());
        ahead = match want {
            Some(want) => {
                let turn = before.angle_between(want);
                crate::physics::turn_towards(before, want, turn * ease(5.0))
            }
            None => before,
        };
        self.was = Some((seen_up, ahead));
        self.unmoved_s += dt;
        if self.unmoved_s > LOOKS_BACK_S && speed.abs() > LOOKS_BACK_MPS {
            let back = 1.0 - ease(2.5);
            (self.yaw, self.pitch) = (self.yaw * back, self.pitch * back);
        }
        let over = m.w_axis.truncate() + seen_up * self.height * 0.55;
        let whole = self.distance.hypot(self.height * 0.45);
        let rise = (self.height / self.distance.max(0.1)).atan() * 0.8;
        let bounds = world.vehicle_bounds(vehicle)?;
        let (yaw, tilt) = (self.yaw, self.pitch.to_radians() - rise);
        let back = m.inverse();
        // The look, how far there is room behind it, and where the body ends.
        let view = |world: &World, aside: Vec2| {
            let turn = (yaw + aside.x).to_radians();
            let look = Quat::from_axis_angle(seen_up, turn) * ahead;
            let pitch = (tilt + aside.y.to_radians()).clamp(-1.4, 0.9);
            let look = Quat::from_axis_angle(look.cross(seen_up), pitch) * look;
            let free = world.cast_sphere_ignoring(over, -look, 0.3, whole, vehicle);
            let (from, way) = (back.transform_point3(over), back.transform_vector3(-look));
            let body = out_of_box(from, way, bounds, OFF_BODY_M);
            (look, free.map_or(whole, |hit| hit.distance), body)
        };
        // From here the whole vehicle is seen.
        let enough = whole.min((bounds.1 - bounds.0).length() * 0.85);
        let (_, free, body) = view(world, self.wants);
        let cramped = free < if fresh { enough } else { body };
        // Who looks about themselves is not turned away.
        let asks = fresh || self.unmoved_s > 0.5;
        let goes_back = self.wants != Vec2::ZERO && view(world, Vec2::ZERO).1 >= enough;
        self.tight_s = if asks && (cramped || goes_back) {
            self.tight_s + dt
        } else {
            0.0
        };
        if (fresh && cramped) || self.tight_s > 0.4 {
            self.tight_s = 0.0;
            let mut best = (f32::NEG_INFINITY, Vec2::ZERO);
            'found: for yaw in ASIDE_DEG {
                for flatter in FLATTER_DEG {
                    let aside = Vec2::new(yaw, flatter);
                    let (_, free, body) = view(world, aside);
                    if free >= enough.max(body) {
                        best.1 = aside;
                        break 'found;
                    }
                    if free - body > best.0 {
                        best = (free - body, aside);
                    }
                }
            }
            self.wants = best.1;
        }
        self.aside = if fresh {
            self.wants
        } else {
            self.aside.lerp(self.wants, ease(3.0))
        };
        let (look, free, body) = view(world, self.aside);
        let length = free.max(body);
        world.look_at_up(over - look * length, over, seen_up);
        world.ride_camera(vehicle, false)
    }

    /// Out of a seat: `eye` in the vehicle's own metres. It tips and shakes
    /// with the vehicle.
    pub fn ride(&mut self, world: &mut World, vehicle: EntityId, eye: Vec3) -> EngineResult<()> {
        let m = world.world_transform(vehicle)?;
        self.was = None;
        let look = Quat::from_rotation_y(self.yaw.to_radians())
            * Quat::from_rotation_x(-self.pitch.to_radians());
        let ahead = m.transform_vector3(look * Vec3::Z);
        let eye = m.transform_point3(eye);
        // Far ahead: a point close by, kilometres from the world's middle, is
        // told so coarsely that the view would tremble.
        let to = eye + ahead * LOOKS_AHEAD_M;
        world.look_at_up(eye, to, m.transform_vector3(look * Vec3::Y));
        world.ride_camera(vehicle, true)
    }
}

/// The point a driver looks at from the seat is this far off.
const LOOKS_AHEAD_M: f32 = 16.0;

/// Where somebody in `seat` may get out, best first: places on the ground
/// beside a hull of this box, in the vehicle's metres.
pub(crate) fn ways_out(seat: Vec3, (lo, hi): (Vec3, Vec3)) -> [Vec3; 5] {
    let side = if seat.x < (lo.x + hi.x) * 0.5 {
        -1.0
    } else {
        1.0
    };
    let beside = |s: f32| {
        if s > 0.0 {
            hi.x + BESIDE_M
        } else {
            lo.x - BESIDE_M
        }
    };
    let middle = (lo.x + hi.x) * 0.5;
    [
        Vec3::new(beside(side), seat.y, seat.z),
        Vec3::new(beside(-side), seat.y, seat.z),
        Vec3::new(middle, seat.y, lo.z - BESIDE_M),
        Vec3::new(middle, seat.y, hi.z + BESIDE_M),
        Vec3::new(middle, hi.y + 0.1, seat.z),
    ]
}
