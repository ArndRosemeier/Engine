//! Vehicles on their springs: what each wheel or hover pad feels under it in
//! a step, and the forces that follow.
//!
//! Part of `crate::physics`, split out by topic.

use super::physics_character::WaterLevelFn;
use super::physics_gameplay::body_groups;
use super::*;
use crate::vehicle::{Drive, Ride, Vehicle, VehicleState, Wheel, WheelState, MADE_FOR};
use rapier3d::dynamics::{CoefficientCombineRule, MassProperties};
use rapier3d::geometry::SharedShape;
use rapier3d::parry::query::ShapeCastOptions;

/// A wheel feels for the ground along its rim at these angles (degrees).
const RIM_DEG: [f32; 7] = [0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0];
/// What sticks up more than this share of the radius over the stop is a wall
/// to a wheel: its cylinder hits that, the springs don't lift it on top.
const CLIMBS: f32 = 0.3;
/// The cylinder behind a tyre that meets walls: so much of its radius, and
/// so high that it touches nothing the springs climb.
const SOLID_SHARE: f32 = 1.0 - CLIMBS * 0.5;
/// Ground that faces less up than this (cosine) carries nothing.
const CARRIES: f32 = 0.2;
/// The stop at the end of a spring: this much stiffer.
const STOP: f32 = 6.0;
/// And it pushes less the faster the wheel leaves it: nothing from here (m/s).
const GIVES_MPS: f32 = 0.8;
/// How strongly an opening spring is damped at least (1: it never swings).
const OPENS: f32 = 0.6;
/// It waits for ground it would be on so soon (s).
const HOLDS_S: f32 = 0.15;
/// What the hull would clear if it were so much higher is a scrape (m).
const SCRAPES_M: f32 = 0.35;
/// A tyre's sideways force grows by this for each radian it is off its
/// heading, in loads, and follows within this way (m).
const CORNERING: f32 = 12.0;
const RELAXES_M: f32 = 0.4;
/// Tyre forces act this share of the way up to the centre of mass, so that
/// a vehicle leans less than its height would have it.
const LEANS_LESS: f32 = 0.4;
/// Slower than this with no throttle it stands (m/s).
const STANDS_MPS: f32 = 0.35;
/// How a rolling one slows down by itself (m/s²).
const COASTS: f32 = 0.6;
/// The steering turns this fast (degrees a second).
const STEERS_DEG_S: f32 = 110.0;
/// Clinging goes on this long in the air (s).
const CLINGS_S: f32 = 2.5;
/// How long righting takes at most (s).
const RIGHTS_S: f32 = 5.0;
/// A hovering one: how fast it turns (degrees a second), how high it stands
/// when parked (m), how far its probes look up into the hull (m), and how
/// quickly its keel stops a drift (1/s).
const YAWS_DEG_S: f32 = 75.0;
const PARKED_M: f32 = 0.12;
const PAD_UP_M: f32 = 0.5;
const KEEL: f32 = 2.5;

/// What one wheel remembers between steps.
#[derive(Clone, Copy, Debug, Default)]
struct Rolling {
    /// Kilograms it carries at rest.
    load: f32,
    /// How far the tyre is bent along and across its heading (m).
    bent: (f32, f32),
    drop: f32,
    steer: f32,
    /// How far it has turned, and how fast.
    turned: f32,
    spin: f32,
}

/// What a wheel feels under it.
#[derive(Clone, Copy)]
struct Felt {
    drop: f32,
    at: Vec3,
    normal: Vec3,
    /// How fast the ground goes there.
    ground: Vec3,
    body: Option<RigidBodyHandle>,
    /// What the ground leaves of the grip.
    slick: f32,
}

#[derive(Debug)]
pub(super) struct VehicleTracked {
    id: EntityId,
    spec: Vehicle,
    /// Hull and wheels in its own metres.
    bounds: (Vec3, Vec3),
    /// How far under the hull it feels for the ground.
    pub reach: f32,
    /// Ahead of or behind this (z) a steered wheel turns; and how far off it is.
    axis: (f32, f32),
    drive: Drive,
    steer: f32,
    /// Of a hovering one, over the ground (m): it rises and comes down gently.
    height: f32,
    /// How long it still turns itself upright (s).
    righting: f32,
    rolling: Vec<Rolling>,
    /// Drop, steer and turn of each wheel in the step before, for drawing.
    before: Vec<(f32, f32, f32)>,
    state: VehicleState,
}

/// Each wheel's share of the mass, so that the vehicle stands level.
fn loads(hubs: &[Vec3], centre: Vec3, mass: f32) -> Vec<f32> {
    let n = hubs.len() as f32;
    let middle = hubs.iter().sum::<Vec3>() / n;
    let spread = hubs.iter().map(|h| (*h - middle).powf(2.0)).sum::<Vec3>() / n;
    let lean = |way: f32, off: f32, spread: f32| {
        if spread > 1e-4 {
            way * off / spread
        } else {
            0.0
        }
    };
    let shares = hubs.iter().map(|h| {
        let (at, off) = (*h - middle, centre - middle);
        (1.0 + lean(at.x, off.x, spread.x) + lean(at.z, off.z, spread.z)).max(0.1)
    });
    let shares: Vec<f32> = shares.collect();
    let whole: f32 = shares.iter().sum();
    shares.iter().map(|s| s / whole * mass).collect()
}

impl VehicleTracked {
    fn wheel(&self, i: usize) -> Option<&Wheel> {
        match &self.spec.ride {
            Ride::Wheels(wheels) => wheels.get(i),
            Ride::Hover { .. } => None,
        }
    }

    fn hub(&self, i: usize) -> Vec3 {
        match &self.spec.ride {
            Ride::Wheels(wheels) => wheels[i].hub,
            Ride::Hover { pads, .. } => pads[i],
        }
    }

    /// How far to the right the wheels may turn at this speed with this much
    /// weight on the ground (m/s²).
    fn steers_to(&self, speed: f32, weight: f32) -> f32 {
        let most = self.spec.steer_deg.to_radians();
        let holds = 0.7 * self.spec.grip * weight;
        most.min((self.axis.1 * holds / speed.powi(2).max(1e-3)).atan())
    }
}

impl Physics {
    /// Put wheels or pads under the body of `id`, which spans `bounds`.
    pub fn add_vehicle(
        &mut self,
        id: EntityId,
        spec: Vehicle,
        bounds: (Vec3, Vec3),
    ) -> EngineResult<()> {
        let t = self.bodies.get_mut(&id).ok_or(EngineError::UnknownEntity)?;
        let (size, handle) = ((bounds.1 - bounds.0).max(Vec3::splat(0.1)), t.handle);
        let centre = spec.centre.unwrap_or_else(|| {
            let middle = (bounds.0 + bounds.1) * 0.5;
            middle.with_y(bounds.0.y + size.y / 3.0)
        });
        if !spec.floats {
            // Full of water it weighs more than what it pushes aside.
            t.volume = t.volume.min(spec.mass / WATER_KG_M3 * 0.6);
        }
        // All of the mass is where the builder says, none in the shapes.
        let square = size * size;
        let inertia = Vec3::new(
            square.y + square.z,
            square.x + square.z,
            square.x + square.y,
        ) * (spec.mass / 12.0);
        for c in self.world.bodies[handle].colliders().to_vec() {
            self.world.colliders[c].set_density(0.0);
        }
        let mut reach = spec.droop() + spec.bump;
        let mut whole = bounds;
        match &spec.ride {
            Ride::Wheels(wheels) => {
                let over = |w: &Wheel| bounds.0.y - w.hub.y + w.radius;
                reach += wheels.iter().map(over).fold(0.0, f32::max);
                for w in wheels {
                    let half = Vec3::new(w.width * 0.5, w.radius, w.radius);
                    whole = (whole.0.min(w.hub - half), whole.1.max(w.hub + half));
                    // At the top of its way: it meets walls, hubs and kerbs,
                    // and slides over what the springs take.
                    let axle = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
                    let lift = w.radius * (1.0 - SOLID_SHARE);
                    let solid = SharedShape::cylinder(w.width * 0.5, w.radius * SOLID_SHARE);
                    // One part of a compound, because Rapier sweeps every
                    // fast body against what is fixed and cuts its step
                    // short where a lone cylinder first meets it: a kerb
                    // then held the whole vehicle still for a step. The
                    // cylinder in a compound is not swept; the hull is.
                    let solid =
                        SharedShape::compound(vec![(pose(Vec3::ZERO, Quat::IDENTITY), solid)]);
                    let solid = ColliderBuilder::new(solid)
                        .position(pose(w.hub + Vec3::Y * (spec.bump + lift), axle))
                        .density(0.0)
                        .friction(0.0)
                        .friction_combine_rule(CoefficientCombineRule::Min)
                        .user_data(tag(id))
                        .collision_groups(body_groups(0, u32::MAX));
                    self.world.insert_collider(solid, Some(handle));
                }
            }
            Ride::Hover { height, .. } => reach += height,
        }
        let b = &mut self.world.bodies[handle];
        b.set_additional_mass_properties(MassProperties::new(centre, spec.mass, inertia), true);
        b.recompute_mass_properties_from_colliders(&self.world.colliders);
        let hubs: Vec<Vec3> = match &spec.ride {
            Ride::Wheels(wheels) => wheels.iter().map(|w| w.hub).collect(),
            Ride::Hover { pads, .. } => pads.clone(),
        };
        let rolling = loads(&hubs, centre, spec.mass).into_iter();
        let rolling: Vec<Rolling> = rolling
            .map(|load| Rolling {
                load,
                ..Default::default()
            })
            .collect();
        let axis = match &spec.ride {
            Ride::Wheels(wheels) => {
                let mean = |of: Vec<f32>| of.iter().sum::<f32>() / of.len().max(1) as f32;
                let still: Vec<f32> = (wheels.iter().filter(|w| !w.steers))
                    .map(|w| w.hub.z)
                    .collect();
                let z = mean(if still.is_empty() {
                    wheels.iter().map(|w| w.hub.z).collect()
                } else {
                    still
                });
                let off = wheels
                    .iter()
                    .filter(|w| w.steers)
                    .map(|w| (w.hub.z - z).abs());
                (z, off.fold(0.0, f32::max).max(0.3))
            }
            Ride::Hover { .. } => (0.0, 1.0),
        };
        self.remove_vehicle(id);
        let tracked = VehicleTracked {
            id,
            bounds: whole,
            reach,
            axis,
            drive: Drive::default(),
            steer: 0.0,
            height: PARKED_M,
            righting: 0.0,
            before: vec![Default::default(); rolling.len()],
            state: VehicleState {
                up: Vec3::Y,
                upright: 1.0,
                wheels: vec![WheelState::default(); rolling.len()],
                ..Default::default()
            },
            rolling,
            spec,
        };
        // Kept by id, so that they are solved in the same order in every run.
        let at = self.vehicles.partition_point(|v| v.id.raw() < id.raw());
        self.vehicles.insert(at, tracked);
        Ok(())
    }

    /// Only the wheels go; [`Physics::remove`] takes the body with them.
    pub(super) fn remove_vehicle(&mut self, id: EntityId) {
        self.vehicles.retain(|v| v.id != id);
    }

    pub(super) fn vehicle_of(&self, id: EntityId) -> Option<&VehicleTracked> {
        let at = self
            .vehicles
            .binary_search_by_key(&id.raw(), |v| v.id.raw());
        at.ok().map(|i| &self.vehicles[i])
    }

    fn vehicle_mut(&mut self, id: EntityId) -> EngineResult<&mut VehicleTracked> {
        let at = self
            .vehicles
            .binary_search_by_key(&id.raw(), |v| v.id.raw());
        let at = at.map_err(|_| EngineError::UnknownEntity)?;
        Ok(&mut self.vehicles[at])
    }

    pub fn vehicle_spec(&self, id: EntityId) -> Option<&Vehicle> {
        self.vehicle_of(id).map(|v| &v.spec)
    }

    pub fn vehicle_state(&self, id: EntityId) -> Option<&VehicleState> {
        self.vehicle_of(id).map(|v| &v.state)
    }

    pub fn vehicle_bounds(&self, id: EntityId) -> Option<(Vec3, Vec3)> {
        self.vehicle_of(id).map(|v| v.bounds)
    }

    pub fn drive(&mut self, id: EntityId, drive: Drive) -> EngineResult<()> {
        let drive = drive.checked()?;
        let v = self.vehicle_mut(id)?;
        v.drive = drive;
        v.state.drive = drive;
        Ok(())
    }

    /// Begin to turn it back onto its wheels.
    pub fn right_vehicle(&mut self, id: EntityId) -> EngineResult<()> {
        self.vehicle_mut(id)?.righting = RIGHTS_S;
        self.body_mut(id)?.wake_up(true);
        Ok(())
    }

    /// Every wheel with a model as it is drawn, between the last two steps:
    /// the vehicle, the model, and where that is in the vehicle's metres.
    pub fn wheel_poses(&self) -> impl Iterator<Item = (EntityId, EntityId, Mat4)> + '_ {
        let alpha = self.alpha;
        let between = move |a: f32, b: f32| a + (b - a) * alpha;
        self.vehicles.iter().flat_map(move |v| {
            let steps = v.rolling.iter().zip(&v.before).enumerate();
            steps.filter_map(move |(i, (r, (drop, steer, turned)))| {
                let w = v.wheel(i)?;
                let turn = Quat::from_rotation_y(-between(*steer, r.steer))
                    * Quat::from_rotation_x(between(*turned, r.turned));
                let hub = w.hub - Vec3::Y * between(*drop, r.drop);
                Some((v.id, w.model?, Mat4::from_rotation_translation(turn, hub)))
            })
        })
    }

    /// One step of every vehicle. Runs after the forces of water and field,
    /// before the bodies move.
    pub(super) fn step_vehicles(&mut self, h: f32, water: Option<WaterLevelFn>) {
        let mut vehicles = std::mem::take(&mut self.vehicles);
        for v in &mut vehicles {
            self.step_vehicle(v, h, water);
        }
        self.vehicles = vehicles;
    }

    /// Vehicles stand still, with the speed they have, where the ground
    /// under them or right before them is not `ready`.
    pub fn hold_vehicles(&mut self, ready: impl Fn(Vec3) -> bool) {
        for v in &self.vehicles {
            let Some(t) = self.bodies.get(&v.id) else {
                continue;
            };
            let Some(b) = self.world.bodies.get_mut(t.handle) else {
                continue;
            };
            let at = b.translation();
            let goes = ready(at) && ready(at + b.linvel() * HOLDS_S);
            if goes != b.is_enabled() {
                b.set_enabled(goes);
            }
        }
    }

    /// Where every vehicle is before a step, for [`Self::free_scraped`].
    pub(super) fn vehicle_places(&self) -> Vec<(RigidBodyHandle, Vec3, Quat)> {
        let handles = self.vehicles.iter().filter_map(|v| self.bodies.get(&v.id));
        let places = handles.filter_map(|t| {
            let b = self.world.bodies.get(t.handle)?;
            Some((t.handle, b.translation(), *b.rotation()))
        });
        places.collect()
    }

    /// Rapier cuts the step of a fast body short where it first touches
    /// something, which for a wall is right. A hull that only scrapes the
    /// ground then stood still for a step at full speed: it gets its way.
    pub(super) fn free_scraped(&mut self, before: &[(RigidBodyHandle, Vec3, Quat)], h: f32) {
        for &(handle, at, turn) in before {
            let b = &self.world.bodies[handle];
            // One that is held stands still and keeps the mark of its last step.
            if !b.is_enabled() || !b.is_ccd_active() {
                continue;
            }
            let (velocity, spin) = (b.linvel(), b.angvel());
            let local = b.rotation().inverse() * (b.center_of_mass() - b.translation());
            let from = at + turn * local;
            let (went, whole) = (b.center_of_mass() - from, velocity * h);
            if went.dot(velocity) > whole.dot(velocity) * 0.95 {
                continue;
            }
            let Some(hull) = b.colliders().first().map(|c| &self.world.colliders[*c]) else {
                continue;
            };
            let filter = QueryFilter::default()
                .exclude_sensors()
                .exclude_rigid_body(handle);
            let raised = pose(at + turn * Vec3::Y * SCRAPES_M, turn);
            let ahead = ShapeCastOptions::with_max_time_of_impact(h);
            let hit = (self.world).cast_shape(&raised, velocity, hull.shape(), ahead, filter);
            if hit.is_none() {
                let turn = Quat::from_scaled_axis(spin * h) * turn;
                let to = pose(from + whole - turn * local, turn);
                self.world.bodies[handle].set_position(to, true);
            }
        }
    }

    /// The first ground along a ray from inside the vehicle.
    fn under(
        &self,
        own: RigidBodyHandle,
        from: Vec3,
        down: Vec3,
        far: f32,
        h: f32,
    ) -> Option<(f32, Felt)> {
        // What is hung on a layer of its own (a trigger, a ragdoll's limb)
        // carries nobody.
        let groups = body_groups(0, u32::MAX);
        let filter = QueryFilter::default()
            .exclude_sensors()
            .exclude_rigid_body(own)
            .groups(groups);
        let ray = Ray::new(from, down);
        let (handle, hit) = self
            .world
            .cast_ray_and_get_normal(&ray, far, false, filter)?;
        let at = from + down * hit.time_of_impact;
        let c = self.world.colliders.get(handle)?;
        let body = c.parent().filter(|b| !self.world.bodies[*b].is_fixed());
        let ground = body.map_or(Vec3::ZERO, |b| {
            let of = &self.world.bodies[b];
            if of.is_dynamic() {
                of.velocity_at_point(at)
            } else {
                self.carries(b, at) / h
            }
        });
        let normal = if hit.normal.dot(down) > 0.0 {
            -hit.normal
        } else {
            hit.normal
        };
        let slick = (c.friction() / 0.4).min(1.0);
        Some((
            hit.time_of_impact,
            Felt {
                drop: 0.0,
                at,
                normal,
                ground,
                body,
                slick,
            },
        ))
    }

    /// What is under a wheel, if it touches it.
    fn felt(
        &self,
        v: &VehicleTracked,
        i: usize,
        (own, at, turn): (RigidBodyHandle, Vec3, Quat),
        water: Option<WaterLevelFn>,
        h: f32,
    ) -> Option<Felt> {
        let up = turn * Vec3::Y;
        let hub = at + turn * v.hub(i);
        let (bump, droop) = (v.spec.bump, v.spec.droop());
        let Some(w) = v.wheel(i) else {
            let far = PAD_UP_M + v.height + droop;
            let solid = self.under(own, hub + up * PAD_UP_M, -up, far, h);
            let wet = water.filter(|_| up.y > 0.5).and_then(|level| {
                let away = (hub.y - level(hub, Vec3::Y)?) / up.y + PAD_UP_M;
                let felt = Felt {
                    drop: 0.0,
                    at: hub + up * (PAD_UP_M - away),
                    normal: Vec3::Y,
                    ground: Vec3::ZERO,
                    body: None,
                    slick: 1.0,
                };
                (away < far).then_some((away.max(0.0), felt))
            });
            let near = solid
                .into_iter()
                .chain(wet)
                .min_by(|a, b| a.0.total_cmp(&b.0));
            return near.map(|(away, felt)| Felt {
                drop: (away - PAD_UP_M - v.height).max(-v.height),
                ..felt
            });
        };
        let ahead = turn * Quat::from_rotation_y(-v.rolling[i].steer) * Vec3::Z;
        let wall = -(bump + CLIMBS * w.radius);
        let mut best: Option<Felt> = None;
        for deg in RIM_DEG {
            let (s, c) = deg.to_radians().sin_cos();
            let from = hub + ahead * (w.radius * s) + up * (bump + w.radius);
            let far = bump + w.radius * (1.0 + c) + droop;
            let Some((away, felt)) = self.under(own, from, -up, far, h) else {
                continue;
            };
            let drop = away - bump - w.radius * (1.0 + c);
            if drop < wall && deg != 0.0 || felt.normal.dot(up) < CARRIES {
                continue;
            }
            if best.is_none_or(|b| drop < b.drop) {
                best = Some(Felt {
                    drop: drop.max(wall),
                    ..felt
                });
            }
        }
        best
    }

    fn step_vehicle(&mut self, v: &mut VehicleTracked, h: f32, water: Option<WaterLevelFn>) {
        let Some(t) = self.bodies.get(&v.id) else {
            return;
        };
        let (handle, own) = (t.handle, t.handle);
        let b = &self.world.bodies[handle];
        if !b.is_enabled() {
            return;
        }
        let (at, turn) = (b.translation(), *b.rotation());
        let (centre, velocity, mass) = (b.center_of_mass(), b.linvel(), b.mass());
        let asleep = b.is_sleeping();
        for (was, r) in v.before.iter_mut().zip(&mut v.rolling) {
            // A wheel's turns are kept small without a jump between two steps.
            r.turned %= std::f32::consts::TAU;
            *was = (r.drop, r.steer, r.turned);
        }
        let pull = self.gravity_for(v.id.raw(), FieldBody::Body, (centre, velocity), mass);
        let felt: Vec<Option<Felt>> = (0..v.rolling.len())
            .map(|i| self.felt(v, i, (own, at, turn), water, h))
            .collect();
        let drive = v.drive;
        if asleep {
            // It wakes for its driver, and when the ground goes.
            let wants = drive.throttle != 0.0;
            let moved = felt.iter().zip(&v.rolling).any(|(f, r)| match f {
                Some(f) => f.ground.length() > 1e-3 || (f.drop - r.drop).abs() > 0.01,
                None => r.drop < v.spec.droop() - 0.01,
            });
            let changed = matches!(v.spec.ride, Ride::Hover { .. }) && !drive.parked;
            if !(wants || moved || changed || v.righting > 0.0) {
                return;
            }
            self.world.bodies[handle].wake_up(true);
        }

        let (up, ahead) = (turn * Vec3::Y, turn * Vec3::Z);
        let right = -(turn * Vec3::X);
        let touching: Vec<&Felt> = felt.iter().flatten().collect();
        let n = touching.len() as f32;
        let normal = touching
            .iter()
            .map(|f| f.normal)
            .sum::<Vec3>()
            .normalize_or(up);
        let ground = touching.iter().map(|f| f.ground).sum::<Vec3>() / n.max(1.0);
        v.state.air_s = if n > 0.0 { 0.0 } else { v.state.air_s + h };
        let strength = pull.length();
        let pulls = strength > 0.05;
        let over = if pulls { -pull / strength } else { normal };
        v.state.up = if pulls {
            over
        } else {
            v.state.up.lerp(up, h * 2.0).normalize_or(up)
        };
        v.state.upright = up.dot(over);
        v.state.velocity = velocity;
        let speed = (velocity - ground).dot(ahead);
        v.state.speed = speed;

        // Press itself down where little pulls.
        let held = (pull.dot(-normal)).max(0.0);
        let cling = if v.state.air_s < CLINGS_S && v.righting <= 0.0 {
            (v.spec.cling - held).max(0.0)
        } else {
            0.0
        };
        let mut force = -(if n > 0.0 { normal } else { over }) * cling * mass;
        let weight = held + cling;

        // The steering.
        let most = v.steers_to(speed, weight) * drive.steer;
        let by = STEERS_DEG_S.to_radians() * h;
        v.steer += (most - v.steer).clamp(-by, by);

        // What the motor and the brake give, as accelerations of the whole.
        let against = drive.throttle * speed < 0.0 && speed.abs() > 0.5;
        let hover = matches!(v.spec.ride, Ride::Hover { .. });
        let gas = if against || drive.parked {
            0.0
        } else {
            drive.throttle
        };
        let top = if gas < 0.0 {
            v.spec.top_speed / 3.0
        } else {
            v.spec.top_speed
        };
        let quick = speed.abs();
        let left = ((top - quick) / (0.12 * top)).clamp(0.0, 1.0);
        let strong = (0.45 * top / quick.max(0.1)).min(1.0);
        let level_pull = pull - normal * pull.dot(normal);
        let uphill = (-level_pull.dot(ahead) * gas.signum()).clamp(0.0, 2.0 * MADE_FOR);
        let motor = gas * (v.spec.acceleration * left * strong + uphill);
        let stands = drive.parked || (gas == 0.0 && quick < STANDS_MPS && !against);
        let brake = drive
            .brake
            .max(if against { drive.throttle.abs() } else { 0.0 });
        let brake = brake * v.spec.braking + if gas == 0.0 { COASTS } else { 0.0 };
        v.state.motor = if n > 0.0 {
            (gas.abs() * (0.35 + 0.65 * left * strong)).min(1.0)
        } else {
            gas.abs() * 0.5
        };

        let mut forces: Vec<(Vec3, Vec3, Option<RigidBodyHandle>)> = Vec::new();
        let (rate, damping) = (
            v.spec.spring_rate(),
            2.0 * v.spec.spring_damping * v.spec.spring_rate().sqrt(),
        );
        let opens = damping.max(2.0 * OPENS * rate.sqrt());
        let droop = v.spec.droop();
        // A hovering one lies into its turns: its right side is held that
        // much lower for each metre across.
        let fast = (speed / v.spec.top_speed).clamp(-1.0, 1.0);
        let lean = if hover { 0.2 * drive.steer * fast } else { 0.0 };
        let b = &self.world.bodies[handle];
        // First the springs, then the tyres: they share out by load.
        let carried: Vec<f32> = (felt.iter().zip(&v.rolling))
            .map(|(f, r)| {
                let Some(f) = f else { return 0.0 };
                let drop = f.drop + (f.at - at).dot(right) * lean;
                let coming = -(b.velocity_at_point(f.at) - f.ground).dot(f.normal);
                // The stop takes a blow and gives little of it back, and a
                // spring is held back as it opens: otherwise a kerb at speed
                // throws the vehicle metres high.
                let past = (-v.spec.bump - drop).max(0.0) * rate * STOP;
                let stop = past * (1.0 + coming / GIVES_MPS).clamp(0.0, 1.0);
                let damping = if coming < 0.0 { opens } else { damping };
                let a = (droop - drop).max(0.0) * rate + stop + coming * damping;
                (a * r.load).clamp(0.0, r.load * 12.0 * MADE_FOR)
            })
            .collect();
        let whole: f32 = carried.iter().sum();
        let driven: f32 = (carried.iter().enumerate())
            .filter(|(i, _)| v.wheel(*i).is_none_or(|w| w.driven))
            .map(|(_, load)| load)
            .sum();
        for (i, f) in felt.iter().enumerate() {
            let wheel = v.wheel(i).map(|w| (w.radius, w.steers, w.driven, w.hub));
            let (steer, axis) = (v.steer, v.axis);
            let r = &mut v.rolling[i];
            let s = &mut v.state.wheels[i];
            if let Some((_, true, _, hub)) = wheel {
                // All wheels turn about one point beside the vehicle.
                let bend = steer.tan() / axis.1;
                r.steer = ((hub.z - axis.0) * bend / (1.0 + bend * hub.x).max(0.2)).atan();
            }
            let target = gas * v.spec.top_speed / wheel.map_or(1.0, |w| w.0);
            let Some(f) = f else {
                r.drop += (droop - r.drop) * (1.0 - (-12.0 * h).exp());
                r.bent = (0.0, 0.0);
                if gas != 0.0 {
                    r.spin += (target - r.spin) * (1.0 - (-2.5 * h).exp());
                } else {
                    r.spin *= 1.0 - 0.5 * h;
                }
                r.turned += r.spin * h;
                *s = WheelState {
                    drop: r.drop,
                    spin: r.spin,
                    steer: r.steer,
                    ..Default::default()
                };
                continue;
            };
            let load = carried[i];
            r.drop = f.drop.min(droop);
            forces.push((f.normal * load, f.at, f.body));
            *s = WheelState {
                touches: Some(f.at),
                normal: f.normal,
                drop: r.drop,
                load,
                slides_mps: 0.0,
                spin: 0.0,
                steer: r.steer,
            };
            let Some((radius, _, is_driven, _)) = wheel else {
                continue;
            };
            let heading = turn * Quat::from_rotation_y(-r.steer) * Vec3::Z;
            let along = (heading - f.normal * heading.dot(f.normal)).normalize_or(ahead);
            let across = along.cross(f.normal);
            let slip = b.velocity_at_point(f.at) - f.ground;
            let (fast, aside) = (slip.dot(along), slip.dot(across));
            let limit = v.spec.grip * f.slick * load;
            // A tyre is a brush: it bends until it slides, and rolling
            // straightens it. So it holds still on a slope, too.
            let stiff = CORNERING * MADE_FOR * r.load / RELAXES_M;
            let damped = (stiff * r.load).sqrt();
            r.bent.1 = (r.bent.1 + aside * h) / (1.0 + fast.abs() * h / RELAXES_M);
            let side = -(stiff * r.bent.1 + damped * aside);
            let sides = side.abs() > limit;
            if sides {
                r.bent.1 *= limit / side.abs();
            }
            let side = side.clamp(-limit, limit);
            let left = (limit * limit - side * side).max(0.0).sqrt();
            let share = load / whole.max(1e-3);
            let asked = if is_driven {
                motor * mass * load / driven.max(1e-3)
            } else {
                0.0
            };
            let hold = if stands {
                f32::INFINITY
            } else {
                brake * mass * share
            };
            let slow = if hold > 0.0 {
                r.bent.0 += fast * h;
                let holds = hold.min(left);
                let slow = -(stiff * r.bent.0 + damped * fast);
                if slow.abs() > holds {
                    r.bent.0 *= holds / slow.abs();
                }
                slow.clamp(-holds, holds)
            } else {
                r.bent.0 = 0.0;
                0.0
            };
            let push = (asked + slow).clamp(-left, left);
            let high = (centre - f.at).dot(f.normal).max(0.0) * LEANS_LESS;
            forces.push((along * push + across * side, f.at + f.normal * high, f.body));
            // It rolls with the ground, or spins where the motor is too strong.
            let rolls = fast / radius;
            if asked.abs() > left * 1.3 && gas != 0.0 {
                r.spin += (target.clamp(-60.0, 60.0) - r.spin) * (1.0 - (-2.0 * h).exp());
            } else {
                r.spin += (rolls - r.spin) * (1.0 - (-25.0 * h).exp());
            }
            r.turned += r.spin * h;
            s.spin = r.spin;
            let drifts = if sides { aside } else { 0.0 };
            s.slides_mps = drifts.hypot(r.spin * radius - fast);
        }

        // Hovering it pushes itself along, and its keel keeps it straight.
        let mut turns = Vec3::ZERO;
        let spin = b.angvel();
        if hover {
            let want = match v.spec.ride {
                Ride::Hover { height, .. } if !drive.parked => height,
                _ => PARKED_M,
            };
            v.height += (want - v.height) * (1.0 - (-1.8 * h).exp());
            if n > 0.0 {
                let slip = velocity - ground;
                let (fast, aside) = (slip.dot(ahead), slip.dot(right));
                let most = v.spec.grip * MADE_FOR;
                let slow = if stands {
                    -(fast * 4.0).clamp(-v.spec.braking, v.spec.braking)
                } else {
                    -fast.signum() * brake.min(fast.abs() / h)
                };
                let keel = -(aside * KEEL).clamp(-most, most);
                let level = |a: Vec3| a - normal * a.dot(normal);
                // The pads hold it on a slope as a brake would.
                force += (level(ahead) * (motor + slow) + level(right) * keel) * mass;
                force -= level_pull * mass * if gas == 0.0 { 1.0 } else { 0.0 };
                force -= right * level_pull.dot(right) * mass * if gas == 0.0 { 0.0 } else { 1.0 };
                let yaw = YAWS_DEG_S.to_radians().min(most * 0.8 / quick.max(0.1));
                let yaw = -drive.steer * yaw * if fast < -0.5 { -1.0 } else { 1.0 };
                turns += up * (yaw - spin.dot(up)) * (1.0 - (-5.0 * h).exp());
            }
        }

        // In the air it levels itself; on its roof it is helped up.
        let tip = up.cross(over);
        let off = up.angle_between(over);
        let axis = tip.try_normalize().unwrap_or(ahead);
        if v.righting > 0.0 {
            v.righting -= h;
            let b = &mut self.world.bodies[handle];
            if off < 0.2 {
                v.righting = 0.0;
            } else {
                // Lifted as it turns, so that it has room to.
                let rise = over * if off > 0.6 { 0.7 } else { 0.0 };
                b.set_angvel(axis * (off * 2.5).min(1.5), true);
                b.set_linvel(velocity.lerp(rise, (6.0 * h).min(1.0)), true);
                b.add_force(-pull * mass, true);
            }
            forces.clear();
        } else if n == 0.0 && v.spec.level > 0.0 {
            let want = axis * off * 3.0;
            let calm = spin - over * spin.dot(over);
            turns += (want - calm) * (1.0 - (-3.0 * v.spec.level * h).exp());
        }

        let b = &mut self.world.bodies[handle];
        b.add_force(force, false);
        if turns != Vec3::ZERO {
            b.set_angvel(b.angvel() + turns, false);
        }
        for (f, at, _) in &forces {
            b.add_force_at_point(*f, *at, false);
        }
        // What carries it feels its weight.
        for (f, at, body) in forces {
            let other = body.and_then(|o| self.world.bodies.get_mut(o));
            if let Some(other) = other.filter(|o| o.is_dynamic()) {
                other.apply_impulse_at_point(-f * h, at, true);
            }
        }
    }
}

#[cfg(test)]
#[path = "physics_vehicle_tests.rs"]
mod tests;
