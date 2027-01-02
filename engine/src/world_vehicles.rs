//! Driving: vehicles, who sits in them, and their wheels on the screen.
//!
//! Part of `impl World`, split from `world.rs` by topic. See
//! [`crate::vehicle`] and `crate::physics` (`physics_vehicle.rs`).

use super::*;
use crate::physics::{Body, Character, FieldBody};
use crate::vehicle::{ways_out, Drive, Ride, Vehicle, VehicleState};

/// Ground to get out on is looked for this far under a seat (m), and no
/// steeper than this (cosine).
const STEP_DOWN_M: f32 = 2.5;
const LEVEL: f32 = 0.6;

/// Somebody in a seat.
#[derive(Clone, Debug)]
struct Rider {
    vehicle: EntityId,
    seat: usize,
    /// What they were on foot.
    character: Option<Character>,
}

/// What the world keeps of vehicles beside the physics.
#[derive(Debug, Default)]
pub(super) struct Driven {
    riders: HashMap<EntityId, Rider>,
    /// How each wheel's model is turned and sized on its hub.
    models: HashMap<EntityId, Mat4>,
}

impl World {
    /// Make a mesh entity a vehicle: it gets a dynamic body of its hull and
    /// wheels (or pads) under it. Wheel models are hung on it and turned by
    /// the engine. It stands parked until [`Self::drive`]. Replaces a body
    /// or vehicle the entity has; [`Self::remove_body`] takes both away.
    ///
    /// The entity's origin is anywhere in the vehicle, +Z ahead, and its
    /// scale is 1. Everything told of it is in its own metres.
    pub fn add_vehicle(&mut self, id: EntityId, vehicle: Vehicle) -> EngineResult<()> {
        vehicle.validate()?;
        let (scale, ..) = self.world_transform(id)?.to_scale_rotation_translation();
        if !scale.abs_diff_eq(Vec3::ONE, 1e-3) {
            return Err(EngineError::InvalidValue(format!(
                "a vehicle needs scale 1, {id} has {scale}"
            )));
        }
        let models: Vec<(EntityId, Vec3)> = match &vehicle.ride {
            Ride::Wheels(wheels) => wheels
                .iter()
                .filter_map(|w| Some((w.model?, w.hub)))
                .collect(),
            Ride::Hover { .. } => Vec::new(),
        };
        for (model, hub) in &models {
            let now = self.world_transform(*model)?;
            let local = match self.hierarchy.links.get(model).filter(|l| l.parent == id) {
                // One that has rolled already is taken as it was hung on first.
                Some(link) => self.driven.models.get(model).copied().unwrap_or(link.local),
                None => Mat4::from_scale(now.to_scale_rotation_translation().0),
            };
            let on_hub = Mat4 {
                w_axis: Vec3::ZERO.extend(1.0),
                ..local
            };
            self.link_child(*model, id, Mat4::from_translation(*hub) * on_hub, None)?;
            self.driven.models.insert(*model, on_hub);
        }
        let body = Body {
            shape: vehicle.shape.clone(),
            ccd: vehicle.top_speed > 20.0,
            friction: 0.4,
            damping: 0.01,
            ..Body::dynamic()
        };
        self.put_body(id, body, false)?;
        let mesh = &self
            .entities
            .get(&id)
            .ok_or(EngineError::UnknownEntity)?
            .mesh;
        let none = (Vec3::MAX, Vec3::MIN);
        let bounds = (mesh.positions.iter()).fold(none, |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        self.physics.add_vehicle(id, vehicle, bounds)
    }

    pub fn is_vehicle(&self, id: EntityId) -> bool {
        self.physics.vehicle_state(id).is_some()
    }

    /// What a vehicle did in the last physics step: its speed, each wheel,
    /// how upright it is.
    pub fn vehicle(&self, id: EntityId) -> Option<&VehicleState> {
        self.physics.vehicle_state(id)
    }

    /// What it was made with.
    pub fn vehicle_spec(&self, id: EntityId) -> Option<&Vehicle> {
        self.physics.vehicle_spec(id)
    }

    /// What the driver wants, until told otherwise: call it every frame with
    /// [`Drive::from_input`], or for a driver of your own with
    /// [`Self::drive_to`].
    pub fn drive(&mut self, id: EntityId, drive: Drive) -> EngineResult<()> {
        self.physics.drive(id, drive)
    }

    /// Drive straight for `target` at up to `speed` m/s and stop there, as a
    /// simple driver does; call it every frame. It sees nothing in its way:
    /// hand it the next point of a path. `true` once it is there.
    pub fn drive_to(&mut self, id: EntityId, target: Vec3, speed: f32) -> EngineResult<bool> {
        let m = self.world_transform(id)?;
        let now = self.vehicle(id).ok_or(EngineError::UnknownEntity)?.speed;
        let to = m.inverse().transform_point3(target).with_y(0.0);
        let far = to.length();
        let braking = self.vehicle_spec(id).map_or(1.0, |v| v.braking);
        if far < 1.5 + now.abs() * 0.3 {
            self.drive(id, Drive::default())?;
            return Ok(true);
        }
        // To the right is -X.
        let off = (-to.x).atan2(to.z);
        // Round a bend, and up to the end, no faster than it can take.
        let calm = (1.0 - off.abs() / 1.2).clamp(0.2, 1.0);
        let want = (speed * calm).min((far * braking * 0.5).sqrt());
        let throttle = ((want - now) * 0.6).clamp(-1.0, 1.0);
        self.drive(
            id,
            Drive {
                brake: (-throttle).max(0.0),
                ..Drive::new(throttle.max(0.0), (off * 2.0).clamp(-1.0, 1.0))
            },
        )?;
        Ok(false)
    }

    /// Help a vehicle that lies on its side or its roof back onto its wheels:
    /// over the next seconds it lifts itself and turns.
    pub fn right_vehicle(&mut self, id: EntityId) -> EngineResult<()> {
        self.physics.right_vehicle(id)
    }

    /// Take a seat: a character (or any entity) is carried by the vehicle
    /// from now on, at that seat of [`Vehicle::seats`]. It can't walk until
    /// [`Self::leave`]. Whether it came near enough is the game's to ask.
    pub fn board(&mut self, who: EntityId, vehicle: EntityId, seat: usize) -> EngineResult<()> {
        let no = |why: String| Err(EngineError::InvalidValue(why));
        let spec = self
            .vehicle_spec(vehicle)
            .ok_or(EngineError::UnknownEntity)?;
        let Some(place) = spec.seats.get(seat).copied() else {
            return no(format!("{vehicle} has no seat {seat}"));
        };
        if self.riding(who).is_some() {
            return no(format!("{who} sits in a vehicle already"));
        }
        if self
            .driven
            .riders
            .values()
            .any(|r| (r.vehicle, r.seat) == (vehicle, seat))
        {
            return no(format!("seat {seat} of {vehicle} is taken"));
        }
        let character = self.character_spec(who);
        self.attach(who, vehicle, place)?;
        self.remove_character(who);
        let rider = Rider {
            vehicle,
            seat,
            character,
        };
        self.driven.riders.insert(who, rider);
        Ok(())
    }

    /// The vehicle and seat somebody is in.
    pub fn riding(&self, who: EntityId) -> Option<(EntityId, usize)> {
        self.driven.riders.get(&who).map(|r| (r.vehicle, r.seat))
    }

    /// Get out: onto the ground beside the vehicle, on the seat's own side if
    /// there is room, and a character walks again. The vehicle is parked when
    /// its driver goes. `false`, and nothing changes, when there is no room
    /// anywhere round it.
    pub fn leave(&mut self, who: EntityId) -> EngineResult<bool> {
        let rider = self
            .driven
            .riders
            .get(&who)
            .ok_or(EngineError::UnknownEntity)?;
        let spec = rider.character.unwrap_or_default();
        let (vehicle, seat) = (rider.vehicle, rider.seat);
        let Some((feet, up)) = self.way_out(vehicle, seat, &spec)? else {
            return Ok(false);
        };
        let nose = self.world_transform(vehicle)?.transform_vector3(Vec3::Z);
        let yaw = crate::walk_surface::heading_of(up, nose);
        self.put_out(who, feet, crate::walk_surface::standing(up, yaw))?;
        if seat == 0 {
            self.drive(vehicle, Drive::default())?;
        }
        Ok(true)
    }

    /// Out of the seat and onto their feet, here.
    fn put_out(&mut self, who: EntityId, feet: Vec3, turn: glam::Quat) -> EngineResult<()> {
        let Some(rider) = self.driven.riders.remove(&who) else {
            return Ok(());
        };
        self.detach(who)?;
        let place = Place::new(feet.x, feet.y, feet.z).with_rotation(turn);
        self.set_place(who, place)?;
        match rider.character {
            Some(character) => self.add_character(who, character),
            None => Ok(()),
        }
    }

    /// Room to stand beside a vehicle, and the up there.
    fn way_out(
        &self,
        vehicle: EntityId,
        seat: usize,
        body: &Character,
    ) -> EngineResult<Option<(Vec3, Vec3)>> {
        let m = self.world_transform(vehicle)?;
        let spec = self
            .vehicle_spec(vehicle)
            .ok_or(EngineError::UnknownEntity)?;
        let seat = spec.seats[seat].to_matrix().w_axis.truncate();
        let bounds = self.vehicle_bounds(vehicle)?;
        let at = (m.w_axis.truncate(), Vec3::ZERO);
        let pull = self
            .physics
            .gravity_for(vehicle.raw(), FieldBody::Body, at, body.mass);
        let up = (-pull).try_normalize().filter(|_| pull.length() > 0.05);
        let weightless = up.is_none();
        let up = up.unwrap_or_else(|| m.transform_vector3(Vec3::Y).normalize_or(Vec3::Y));
        let (r, half) = (body.radius * 0.9, body.height * 0.5);
        let middle = |local: Vec3| m.transform_point3(local) + up * half;
        let from = middle(seat);
        for out in ways_out(seat, bounds) {
            let to = middle(out);
            let way = to - from;
            if (self.cast_sphere_ignoring(from, way, r, way.length(), vehicle)).is_some() {
                continue;
            }
            if weightless {
                return Ok(Some((to - up * half, up)));
            }
            let floor = self.cast_ray(to, -up, half + STEP_DOWN_M);
            let Some(floor) = floor.filter(|f| f.normal.dot(up) > LEVEL) else {
                continue;
            };
            let feet = floor.point + up * 0.05;
            let knees = feet + up * (body.radius + 0.1);
            let high = (body.height - 2.0 * body.radius).max(0.1);
            if self.cast_sphere(knees, up, r, high).is_none() {
                return Ok(Some((feet, up)));
            }
        }
        Ok(None)
    }

    /// Before an entity goes: who sits in it stays, on their feet, and what
    /// was known of it as a rider or a wheel is forgotten.
    pub(super) fn forget_driven(&mut self, id: EntityId) {
        self.driven.models.remove(&id);
        self.driven.riders.remove(&id);
        self.put_all_out(id);
    }

    /// Everybody out of a vehicle that is one no more, where they sit.
    pub(super) fn put_all_out(&mut self, id: EntityId) {
        let aboard = self.driven.riders.iter().filter(|(_, r)| r.vehicle == id);
        let mut aboard: Vec<EntityId> = aboard.map(|(who, _)| *who).collect();
        aboard.sort_unstable_by_key(|who| who.raw());
        for who in aboard {
            if let Ok(m) = self.world_transform(who) {
                let (_, turn, at) = m.to_scale_rotation_translation();
                // It can only fail for an entity that is gone.
                let _ = self.put_out(who, at, turn);
            }
        }
    }

    /// The wheels as they stand and roll between the last two steps.
    pub(super) fn turn_wheels(&mut self) {
        let mut moved = Vec::new();
        for (vehicle, model, pose) in self.physics.wheel_poses() {
            let Some(on_hub) = self.driven.models.get(&model) else {
                continue;
            };
            let Some(link) = self.hierarchy.links.get_mut(&model) else {
                continue;
            };
            let local = pose * *on_hub;
            if link.parent == vehicle && link.local != local {
                link.local = local;
                moved.push(vehicle);
            }
        }
        moved.dedup();
        for id in moved {
            self.hierarchy.mark_moved(id);
        }
    }

    /// The box round a vehicle's body, in its own metres.
    pub(crate) fn vehicle_bounds(&self, vehicle: EntityId) -> EngineResult<(Vec3, Vec3)> {
        let bounds = self.physics.vehicle_bounds(vehicle);
        bounds.ok_or(EngineError::UnknownEntity)
    }

    /// Who sits in this vehicle, by seat.
    pub fn riders(&self, vehicle: EntityId) -> Vec<(usize, EntityId)> {
        let all = self
            .driven
            .riders
            .iter()
            .filter(|(_, r)| r.vehicle == vehicle);
        let mut all: Vec<_> = all.map(|(who, r)| (r.seat, *who)).collect();
        all.sort_unstable_by_key(|(seat, _)| *seat);
        all
    }
}
