//! Floating: a character where nothing pulls. It drifts on its momentum,
//! turns any way about its middle, uses thrusters, takes hold of what is in
//! reach, pushes off it, and walks on any hull in magnetic boots.
//!
//! Part of `physics_character`, split out by topic.

use super::*;
use rapier3d::prelude::QueryFilterFlags;

/// How a character moves without weight ([`Character::floats`]). It floats
/// wherever the gravity acting on it is weaker than its `drift_below`
/// ([`CharacterUp::Field`]), and stands and walks as usual where it is not:
/// flying out of a ship's gravity and back needs no switch.
///
/// Tell it what to do each frame with
/// [`crate::world::World::float_move`]; push it off a wall with
/// [`crate::world::World::push_off`]. Its entity turns with it: physics
/// writes the rotation as well as the place ([`CharacterState::attitude`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Float {
    /// Acceleration of its thrusters at full push, m/s². Zero for somebody
    /// with none, who can only push off and hold on.
    pub thrust: f32,
    /// Thrusters add no speed beyond this, m/s (a push or a throw may).
    pub top_speed: f32,
    /// Fastest turn, degrees a second.
    pub turn_deg_per_s: f32,
    /// How far from its body it can take hold or push off, metres.
    pub reach: f32,
    /// The hardest it pushes itself off, m/s.
    pub push_speed: f32,
    /// How hard magnetic boots pull it to the hull, m/s².
    pub boots: f32,
}

impl Default for Float {
    /// A person in a suit with a small thruster pack.
    fn default() -> Self {
        Self {
            thrust: 3.0,
            top_speed: 8.0,
            turn_deg_per_s: 110.0,
            reach: 0.7,
            push_speed: 3.0,
            boots: 6.0,
        }
    }
}

impl Float {
    pub(super) fn validate(&self) -> bool {
        let at_least_0 = |v: f32| v.is_finite() && v >= 0.0;
        let pos = |v: f32| v.is_finite() && v > 0.0;
        at_least_0(self.thrust)
            && at_least_0(self.reach)
            && at_least_0(self.push_speed)
            && pos(self.top_speed)
            && pos(self.turn_deg_per_s)
            && pos(self.boots)
    }
}

/// What a floating character should do until told otherwise; set it every
/// frame like `walk`. The default does nothing: it drifts.
///
/// ```ignore
/// let wish = look.direction(input.move_xz(), input.axis(Key::C, Key::Space));
/// world.float_move(player, FloatMove::thrust(wish).facing(look.rotation()).steady(Vec3::ZERO))?;
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloatMove {
    /// Which way the thrusters push, in the world; length 1 is full push.
    pub thrust: Vec3,
    /// Turn to this attitude (+z ahead, +y to the head). On its feet only
    /// the heading counts. `None` keeps the one it has.
    pub facing: Option<Quat>,
    /// Let the thrusters take out all motion the push does not ask for, as
    /// seen from something moving at this velocity (zero for a station that
    /// stands still, the ship's own velocity beside a ship).
    pub steady: Option<Vec3>,
    /// Hold on to what is in reach: it comes to rest against it and goes
    /// where that goes. Thrust does nothing meanwhile.
    pub hold: bool,
    /// Magnetic boots: a fixed or kinematic surface in reach becomes its
    /// floor, and it walks there with `walk`, round edges and up walls.
    pub boots: bool,
}

impl FloatMove {
    pub fn thrust(direction: impl Into<Vec3>) -> Self {
        Self {
            thrust: direction.into(),
            ..Self::default()
        }
    }
    pub fn facing(mut self, attitude: Quat) -> Self {
        self.facing = Some(attitude);
        self
    }
    pub fn steady(mut self, beside: impl Into<Vec3>) -> Self {
        self.steady = Some(beside.into());
        self
    }
    pub fn hold(mut self, on: bool) -> Self {
        self.hold = on;
        self
    }
    pub fn boots(mut self, on: bool) -> Self {
        self.boots = on;
        self
    }
}

/// What a floating character carries between steps.
#[derive(Clone, Copy, Debug)]
pub(super) struct Floating {
    pub(super) wish: FloatMove,
    /// Its attitude, last step's (for drawing between) and what was written.
    attitude: Quat,
    prev: Quat,
    written: Quat,
    /// How it turns now, radians a second about each world axis.
    spin: Vec3,
    /// The floor its boots hold: out of the hull.
    sole: Option<Vec3>,
    /// Seconds the boots stay off after a jump or a push.
    boots_off_s: f32,
    /// Seconds a wall it walked onto keeps being its floor (in the corner
    /// the old floor is just as near).
    corner_s: f32,
}

impl Floating {
    pub(super) fn new() -> Self {
        Self {
            wish: FloatMove::default(),
            attitude: Quat::IDENTITY,
            prev: Quat::IDENTITY,
            written: Quat::IDENTITY,
            spin: Vec3::ZERO,
            sole: None,
            boots_off_s: 0.0,
            corner_s: 0.0,
        }
    }
}

/// Something to touch: how far off the body, which way out of it, and what.
#[derive(Clone, Copy, Debug)]
struct Near {
    distance: f32,
    normal: Vec3,
    collider: ColliderHandle,
}

/// Seconds the boots stay off after leaving the hull on purpose.
const BOOTS_OFF_S: f32 = 1.0;
/// Seconds a corner's new floor is kept before the nearest one counts.
const CORNER_S: f32 = 0.5;
/// How quickly a turn answers (1/s): the ease in and the ease out.
const TURN_ANSWER: f32 = 10.0;
const TURN_EASE: f32 = 5.0;
/// How quickly a hand on something stops the body (1/s).
const HOLD_ANSWER: f32 = 6.0;

impl Physics {
    /// See [`crate::world::World::float_move`].
    pub fn float_move(&mut self, id: EntityId, wish: FloatMove) -> EngineResult<()> {
        crate::place::ensure_finite3(wish.thrust, "float thrust")?;
        crate::place::ensure_finite3(wish.steady.unwrap_or_default(), "float steady")?;
        let mut wish = wish;
        if let Some(q) = wish.facing {
            if !q.is_finite() || q.length_squared() < 1e-6 {
                return Err(EngineError::InvalidValue(
                    "float facing must be a rotation".into(),
                ));
            }
            wish.facing = Some(q.normalize());
        }
        self.floating_mut(id)?.wish = wish;
        Ok(())
    }

    fn floating_mut(&mut self, id: EntityId) -> EngineResult<&mut Floating> {
        let c = self.characters.get_mut(&id).ok_or_else(not_a_character)?;
        c.floating.as_mut().ok_or_else(|| {
            EngineError::InvalidValue("not a floating character: add it with floats()".into())
        })
    }

    /// See [`crate::world::World::push_off`].
    pub fn push_off(&mut self, id: EntityId, direction: Vec3, speed: f32) -> EngineResult<bool> {
        crate::place::ensure_finite3(direction, "push off direction")?;
        if !(speed.is_finite() && speed >= 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "push off speed must be >= 0, got {speed}"
            )));
        }
        self.floating_mut(id)?;
        let c = &self.characters[&id];
        let (Some(float), Some(dir)) = (c.spec.float, direction.try_normalize()) else {
            return Ok(false);
        };
        if !(c.state.floating || c.state.boots) {
            return Ok(false);
        }
        // Feet, hands or back: whatever has something behind it to press on.
        let behind = self
            .touchable(c, float.reach)
            .into_iter()
            .filter(|n| n.normal.dot(dir) > 0.2)
            .min_by(|a, b| a.distance.total_cmp(&b.distance));
        let Some(near) = behind else { return Ok(false) };
        let speed = speed.min(float.push_speed);
        let (surface, light) = self.surface(near.collider, c.cur);
        // What it pushes against goes the other way, by its own mass.
        let mut own_share = 1.0;
        if let Some((body, mass)) = light {
            own_share = mass / (mass + c.spec.mass);
            let at = c.spec.center(c.cur, c.up) - near.normal * near.distance;
            if let Some(b) = self.world.bodies.get_mut(body) {
                b.apply_impulse_at_point(-dir * speed * own_share * c.spec.mass, at, true);
            }
        }
        let c = self.characters.get_mut(&id).expect("character");
        // Moving with what it held, plus the push.
        let along = (c.fall - surface).dot(dir).max(0.0);
        c.fall = surface + dir * along.max(speed * own_share);
        c.state.grounded = false;
        c.support = None;
        let f = c.floating.as_mut().expect("floating");
        f.boots_off_s = BOOTS_OFF_S;
        f.sole = None;
        Ok(true)
    }

    /// How fast a surface moves at a point, and its body and mass when a
    /// push moves it.
    fn surface(&self, h: ColliderHandle, at: Vec3) -> (Vec3, Option<(RigidBodyHandle, f32)>) {
        let body = self.world.colliders.get(h).and_then(|c| c.parent());
        let Some((handle, b)) = body.and_then(|h| Some((h, self.world.bodies.get(h)?))) else {
            return (Vec3::ZERO, None);
        };
        if b.is_fixed() {
            return (Vec3::ZERO, None);
        }
        let v = b.velocity_at_point(at);
        let light = b.is_dynamic().then(|| (handle, b.mass()));
        (if v.is_finite() { v } else { Vec3::ZERO }, light)
    }

    /// The nearest surface to `point`, at most `max` from it.
    fn nearest(&self, own: ColliderHandle, point: Vec3, max: f32, held: bool) -> Option<Near> {
        let skip = self.plane;
        let not_floor = |h: ColliderHandle, _: &rapier3d::prelude::Collider| Some(h) != skip;
        let mut flags = QueryFilterFlags::empty();
        if held {
            // Boots hold on hulls, not on crates.
            flags |= QueryFilterFlags::EXCLUDE_DYNAMIC;
        }
        let filter = self.meets(own, flags).predicate(&not_floor);
        let (collider, p) = self.world.project_point(point, max, true, filter)?;
        let away = point - p.point;
        let distance = away.length();
        if p.is_inside || distance > max || distance < 1e-4 {
            return None;
        }
        Some(Near {
            distance,
            normal: away / distance,
            collider,
        })
    }

    /// What the head, the middle and the feet can touch within `reach` of
    /// the body, `distance` from the skin.
    fn touchable(&self, c: &CharacterTracked, reach: f32) -> Vec<Near> {
        let middle = c.spec.center(c.cur, c.up);
        let half = c.up * c.spec.half_height();
        let r = c.spec.radius;
        [middle, middle - half, middle + half]
            .into_iter()
            .filter_map(|p| self.nearest(c.collider, p, r + reach, false))
            .map(|n| Near {
                distance: (n.distance - r).max(0.0),
                ..n
            })
            .collect()
    }

    /// The floor under magnetic boots now, if they hold one.
    fn find_sole(&self, c: &CharacterTracked, f: &Floating, h: f32) -> Option<(Vec3, bool)> {
        let float = c.spec.float?;
        if !f.wish.boots || f.boots_off_s > 0.0 {
            return None;
        }
        let r = c.spec.radius;
        let foot = c.cur + c.up * (r - SKIN);
        // Walking against a wall: that is the floor now.
        if let (Some(sole), Some(dir)) = (f.sole, c.walk.try_normalize()) {
            let into = (dir - c.up * dir.dot(c.up)).normalize_or_zero();
            let wall = |from: Vec3| {
                let filter = self.meets(c.collider, QueryFilterFlags::EXCLUDE_DYNAMIC);
                let reach = r + SKIN * 2.0 + c.walk.length() * h;
                self.world
                    .cast_ray_and_get_normal(&Ray::new(from, into), reach, false, filter)
                    .map(|(_, hit)| hit.normal)
                    .filter(|n| n.dot(into) < -0.7 && n.dot(sole).abs() < 0.5)
            };
            // Tall enough to stand on, not a step or a rail.
            if into != Vec3::ZERO && c.state.grounded {
                let high = foot + c.up * (c.spec.height * 0.5);
                if let (Some(n), Some(_)) = (wall(foot), wall(high)) {
                    return Some((n, true));
                }
            }
        }
        if f.corner_s > 0.0 {
            return f.sole.map(|n| (n, false));
        }
        // The face under the soles, so that seams and small steps in the
        // plating do not rock it.
        if f.sole.is_some() {
            let filter = self.meets(c.collider, QueryFilterFlags::EXCLUDE_DYNAMIC);
            let ray = Ray::new(foot, -c.up);
            let under = self
                .world
                .cast_ray_and_get_normal(&ray, r + c.spec.step_height, false, filter)
                .filter(|(_, hit)| hit.normal.dot(c.up) > 0.6);
            if let Some((_, hit)) = under {
                return Some((hit.normal, false));
            }
        }
        // A ball rolling over the hull: its nearest point is the floor, and
        // over an edge that turns smoothly from one face to the next.
        let max = r + float.reach;
        let near = self.nearest(c.collider, foot, max, true).or_else(|| {
            let middle = c.spec.center(c.cur, c.up);
            let head = middle + c.up * c.spec.half_height();
            [middle, head]
                .into_iter()
                .filter_map(|p| self.nearest(c.collider, p, max, true))
                .min_by(|a, b| a.distance.total_cmp(&b.distance))
        })?;
        Some((near.normal, false))
    }

    /// Before a floating character's step: boots, and turning about its
    /// middle in the air. Returns the pull of its boots while they hold.
    pub(super) fn step_boots(&mut self, id: EntityId, h: f32) -> Option<Vec3> {
        let c = &self.characters[&id];
        let (float, mut f) = (c.spec.float?, c.floating?);
        let jumped = c.jump.is_some() && f.sole.is_some();
        f.boots_off_s = if jumped {
            BOOTS_OFF_S
        } else {
            (f.boots_off_s - h).max(0.0)
        };
        f.corner_s = (f.corner_s - h).max(0.0);
        // A jump still leaves from the floor it stood on.
        let found = if jumped {
            f.sole.map(|n| (n, false))
        } else {
            self.find_sole(c, &f, h)
        };
        if let Some((_, true)) = found {
            f.corner_s = CORNER_S;
        }
        f.sole = found.map(|(n, _)| n);
        if jumped {
            self.characters.get_mut(&id)?.floating = Some(Floating { sole: None, ..f });
            return found.map(|_| Vec3::ZERO);
        }
        self.characters.get_mut(&id)?.floating = Some(f);
        found.map(|(n, _)| -n * float.boots)
    }

    /// Something pulls again: the boots have nothing to do.
    pub(super) fn boots_unneeded(&mut self, id: EntityId) {
        if let Some(f) = self
            .characters
            .get_mut(&id)
            .and_then(|c| c.floating.as_mut())
        {
            f.sole = None;
            f.corner_s = 0.0;
        }
    }

    /// Where the feet are after turning from `c.up` to `up`: a body in the
    /// air turns about its middle, one in boots about the ankles.
    pub(super) fn turned_feet(c: &CharacterTracked, up: Vec3) -> Vec3 {
        if c.spec.float.is_none() {
            return c.cur;
        }
        let booted = c.floating.is_some_and(|f| f.sole.is_some());
        let arm = if booted {
            c.spec.radius
        } else if c.state.grounded {
            0.0
        } else {
            c.spec.height * 0.5
        };
        c.cur + (c.up - up) * (arm - SKIN).max(0.0)
    }

    /// After a walking step of a character that can float: it keeps its
    /// attitude, brings it upright with `up` and turns its heading.
    pub(super) fn stand_attitude(&mut self, id: EntityId, h: f32) {
        let c = self.characters.get_mut(&id).expect("character");
        let (Some(float), Some(mut f)) = (c.spec.float, c.floating) else {
            return;
        };
        f.prev = f.attitude;
        let upright = Quat::from_rotation_arc(f.attitude * Vec3::Y, c.up) * f.attitude;
        let flat = |v: Vec3| (v - c.up * v.dot(c.up)).try_normalize();
        let want = match f.wish.facing {
            Some(q) => flat(q * Vec3::Z),
            None if c.walk.length() > 0.1 => flat(c.walk),
            None => None,
        };
        let turn = match (want, flat(upright * Vec3::Z)) {
            (Some(want), Some(now)) => {
                let angle = now.cross(want).dot(c.up).atan2(now.dot(want));
                // People turn on their feet quicker than in the air.
                let most = (float.turn_deg_per_s * 4.0).to_radians() * h;
                angle.clamp(-most, most)
            }
            _ => 0.0,
        };
        f.attitude = (Quat::from_axis_angle(c.up, turn) * upright).normalize();
        f.spin = Vec3::ZERO;
        c.state.attitude = f.attitude;
        c.state.boots = f.sole.is_some();
        c.floating = Some(f);
    }

    /// One step without weight.
    pub(super) fn step_floating(&mut self, id: EntityId, h: f32, gravity: Vec3) {
        let c = &self.characters[&id];
        let spec = c.spec;
        let (Some(float), Some(mut f)) = (spec.float, c.floating) else {
            return;
        };
        let own = c.collider;
        let middle = spec.center(c.cur, c.up);
        // Turn: ease in, never faster than it can, ease out.
        let mut spin = Vec3::ZERO;
        if let Some(want) = f.wish.facing {
            let mut d = want * f.attitude.inverse();
            if d.w < 0.0 {
                d = -d;
            }
            let (axis, angle) = d.to_axis_angle();
            if angle > 1e-4 && axis.is_finite() {
                spin = axis * (angle * TURN_EASE).min(float.turn_deg_per_s.to_radians());
            }
        }
        f.spin += (spin - f.spin) * (1.0 - (-TURN_ANSWER * h).exp());
        f.prev = f.attitude;
        let attitude = (Quat::from_scaled_axis(f.spin * h) * f.attitude).normalize();
        let shape = Capsule::new_y(spec.half_height(), spec.radius);
        // A turn that swings the legs into a wall moves the body off it; one
        // with no room does not happen. The same step gets it out of the
        // way of a hull that comes at it.
        let (attitude, middle) = match self.cleared(own, &shape, middle, attitude) {
            Some(at) => (attitude, at),
            None => {
                f.spin = Vec3::ZERO;
                let at = self.cleared(own, &shape, middle, f.attitude);
                (f.attitude, at.unwrap_or(middle))
            }
        };
        // Speed.
        let mut v = c.fall + gravity * h;
        let near = self
            .touchable(c, float.reach)
            .into_iter()
            .min_by(|a, b| a.distance.total_cmp(&b.distance));
        let held = near.filter(|_| f.wish.hold);
        if let Some(n) = held {
            let (surface, _) = self.surface(n.collider, middle);
            // Rest at arm's length bent: a hand's breadth off.
            let draw = -n.normal * ((n.distance - 0.15) * 2.0).clamp(-0.5, 0.5);
            v += (surface + draw - v) * (1.0 - (-HOLD_ANSWER * h).exp());
        } else {
            v = thrusted(v, &f.wish, &float, h);
        }
        let ctl = KinematicCharacterController {
            offset: CharacterLength::Absolute(SKIN),
            autostep: None,
            max_slope_climb_angle: 89.9f32.to_radians(),
            min_slope_slide_angle: 89.9f32.to_radians(),
            snap_to_ground: None,
            ..KinematicCharacterController::default()
        };
        let mut hits = Vec::new();
        let filter = self.meets(own, QueryFilterFlags::empty());
        let moved = {
            let queries = self.world.query_pipeline_with_filter(filter);
            ctl.move_shape(h, &queries, &shape, &pose(middle, attitude), v * h, |hit| {
                hits.push(hit)
            })
        };
        // What moves, and how fast, before it is shoved.
        let met: Vec<_> = hits
            .iter()
            .map(|hit| {
                let (surface, light) = self.surface(hit.handle, hit.hit.witness1);
                let share = light.map_or(1.0, |(_, mass)| mass / (mass + spec.mass));
                (hit.hit.normal1, surface, share)
            })
            .collect();
        if !hits.is_empty() {
            let w = &mut self.world;
            let dispatcher = w.narrow_phase.query_dispatcher();
            let mut queries = w.broad_phase.as_query_pipeline_mut(
                dispatcher,
                &mut w.bodies,
                &mut w.colliders,
                filter,
            );
            ctl.solve_character_collision_impulses(h, &mut queries, &shape, spec.mass, &hits);
        }
        // What it ran into takes the motion into it, as seen from there. Something loose takes only
        // its share by weight, so a light box neither stops nor throws anybody.
        for (n, surface, share) in met {
            let into = (v - surface).dot(-n);
            if into > 0.0 {
                v += n * into * share;
            }
        }
        let up = attitude * Vec3::Y;
        let middle = middle + moved.translation;
        let feet = middle - up * (spec.height * 0.5 - SKIN);
        f.attitude = attitude;
        let c = self.characters.get_mut(&id).expect("character");
        c.jump = None;
        c.support = None;
        c.fall = v;
        c.loose = false;
        c.up = up;
        c.prev = c.cur;
        c.cur = feet;
        c.floating = Some(f);
        c.state = CharacterState {
            velocity: v,
            feet,
            up,
            fall: v,
            gravity,
            floating: true,
            holding: held.is_some(),
            in_reach: near.map(|n| n.normal),
            attitude,
            ..CharacterState::default()
        };
        if let Some(b) = self.world.bodies.get_mut(c.handle) {
            b.set_next_kinematic_position(pose(middle, attitude));
        }
    }

    /// The middle of a capsule moved out of everything it is in, or `None`
    /// when there is no room.
    fn cleared(
        &self,
        own: ColliderHandle,
        shape: &Capsule,
        middle: Vec3,
        attitude: Quat,
    ) -> Option<Vec3> {
        let filter = self.meets(own, QueryFilterFlags::empty());
        let mut at = middle;
        for _ in 0..4 {
            let here = pose(at, attitude);
            let mut push = Vec3::ZERO;
            for (_, c) in self.world.intersect_shape(here, shape, filter) {
                let contact =
                    rapier3d::parry::query::contact(c.position(), c.shape(), &here, shape, 0.0);
                if let Ok(Some(k)) = contact {
                    let out = k.normal1 * (-k.dist).max(0.0);
                    // Several faces: the furthest out along each.
                    let more = (out.length() - push.dot(k.normal1)).max(0.0);
                    push += k.normal1 * more;
                }
            }
            if push.length_squared() < 1e-10 {
                return Some(at);
            }
            at += push + push.normalize() * SKIN * 0.5;
        }
        None
    }

    /// Attitudes to draw, between the last two steps.
    pub(in crate::physics) fn character_attitudes(&mut self, alpha: f32) -> Vec<(EntityId, Quat)> {
        let mut out = Vec::new();
        for id in self.character_ids() {
            let c = self.characters.get_mut(&id).expect("character");
            let Some(f) = c.floating.as_mut() else {
                continue;
            };
            let q = f.prev.slerp(f.attitude, alpha);
            if q != f.written {
                f.written = q;
                out.push((id, q));
            }
        }
        out
    }

    /// Give a floating character an attitude at once (when it is made, or
    /// put somewhere).
    pub fn set_attitude(&mut self, id: EntityId, attitude: Quat) -> EngineResult<()> {
        if !attitude.is_finite() || attitude.length_squared() < 1e-6 {
            return Err(EngineError::InvalidValue(
                "attitude must be a rotation".into(),
            ));
        }
        let q = attitude.normalize();
        let f = self.floating_mut(id)?;
        f.attitude = q;
        f.prev = q;
        f.spin = Vec3::ZERO;
        let c = self.characters.get_mut(&id).expect("character");
        c.up = q * Vec3::Y;
        c.state.up = c.up;
        c.state.attitude = q;
        Ok(())
    }
}

/// The thrusters' part of a step.
fn thrusted(v: Vec3, wish: &FloatMove, float: &Float, h: f32) -> Vec3 {
    let beside = wish.steady.unwrap_or(Vec3::ZERO);
    let push = wish.thrust.clamp_length_max(1.0);
    let mut rel = v - beside;
    if wish.steady.is_some() {
        // Keep what goes the way it is asked to, take out the rest.
        let dir = push.normalize_or_zero();
        let keep = dir * rel.dot(dir).max(0.0);
        let rest = rel - keep;
        rel = keep + rest - rest.clamp_length_max(float.thrust * h);
    }
    let most = float.top_speed.max(rel.length());
    beside + (rel + push * float.thrust * h).clamp_length_max(most)
}

#[cfg(test)]
#[path = "physics_float_tests.rs"]
mod tests;
