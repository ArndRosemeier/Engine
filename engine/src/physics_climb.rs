//! Climbing: a character that walks into a wall for a moment takes hold of
//! it and climbs; at the top it pulls itself up onto the ledge; a box or a
//! wall lower than its head it pulls itself straight up onto.
//!
//! Part of `physics_character`, split out by topic.

use super::*;
use crate::ease::ease;
use rapier3d::prelude::QueryFilterFlags;

/// How a character climbs ([`Character::climbs`]). Walk into a steep face
/// (a wall, a cliff, a crate stack) for `grab_after_s` and the hands take
/// it. Holding on, `walk` moves it over the face: towards the wall is up,
/// away from it down, along it sideways (a `walk` y part climbs too).
/// Gravity is off. At the top, or at a face lower than its head, it pulls
/// itself up onto the ledge over `mantle_s`; at the bottom its feet find
/// the ground and it lets go; [`crate::world::World::jump`] pushes off,
/// and [`crate::world::World::let_go`] drops it. After a push off or a
/// let go it takes no new hold until it is down on walkable ground or
/// afloat ([`CharacterState::off_wall`]), whatever it walks into.
///
/// Only faces wider than `min_width` count, so posts, trunks and thin
/// railings are not walls. A railing or a parapet lower than the head, with
/// no ledge on top and no ground behind it, stops a walker like any wall and
/// is not taken hold of; moving bodies (crates, doors, other
/// characters) are never climbed. A character that stands against the
/// gravity field ([`CharacterUp::Field`]) climbs along its own up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Climb {
    /// Faces at least this steep (degrees from level) are walls.
    pub min_steep_deg: f32,
    /// Seconds of walking into a wall before the hands take it.
    pub grab_after_s: f32,
    /// The narrowest face it climbs, metres.
    pub min_width: f32,
    /// Seconds a pull-up onto a ledge takes.
    pub mantle_s: f32,
}

impl Default for Climb {
    fn default() -> Self {
        Self {
            min_steep_deg: 70.0,
            grab_after_s: 0.25,
            min_width: 0.7,
            mantle_s: 1.0,
        }
    }
}

impl Climb {
    /// How far a pull-up has come `t` of the way through (0..1 of
    /// `mantle_s`): the share of its rise done, and the share of its way
    /// over the edge. It rises first, then moves over. A clip played over
    /// a pull-up takes its own travel out along these shares, so the
    /// character's move and the clip's add up to the clip's path.
    pub fn mantle_shares(t: f32) -> (f32, f32) {
        let rise = ease(t / RISE_SHARE);
        let over = ease((t - RISE_SHARE) / (1.0 - RISE_SHARE));
        (rise, over)
    }

    pub(super) fn validate(&self) -> bool {
        let pos = |v: f32| v.is_finite() && v > 0.0;
        (self.min_steep_deg.is_finite() && (30.0..=90.0).contains(&self.min_steep_deg))
            && self.grab_after_s.is_finite()
            && self.grab_after_s >= 0.0
            && pos(self.min_width)
            && pos(self.mantle_s)
    }
}

/// What a climbing character holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Hold {
    /// On a wall, facing `-normal` (`normal` is level where the character
    /// is, out of the wall).
    Wall { normal: Vec3 },
    /// Pulling itself up from `from` onto `to`, `t` of the way (0..1).
    Mantle { from: Vec3, to: Vec3, t: f32 },
}

impl Hold {
    /// The same after what it holds on to went `way`.
    pub fn carried(self, way: &rapier3d::math::Pose) -> Self {
        match self {
            Hold::Wall { normal } => Hold::Wall {
                normal: way.rotation * normal,
            },
            Hold::Mantle { from, to, t } => Hold::Mantle {
                from: way * from,
                to: way * to,
                t,
            },
        }
    }
}

/// How far in front of the capsule a wall is felt.
const REACH: f32 = 0.45;
/// The gap kept between the capsule and the wall while climbing.
const HOLD_GAP: f32 = 0.06;
/// Hands reach this far over the head for a ledge (share of the height).
const HANDS_UP: f32 = 1.25;
/// The share of a pull-up spent rising (the rest moves over the edge).
const RISE_SHARE: f32 = 0.6;

/// The part of `v` that is level for somebody standing along `up`.
fn level(v: Vec3, up: Vec3) -> Vec3 {
    v - up * v.dot(up)
}

impl Physics {
    /// A ray for climbing: what stays put (fixed bodies, the ground,
    /// colliders without a body), never moving bodies or characters.
    fn climb_ray(
        &self,
        own: ColliderHandle,
        from: Vec3,
        dir: Vec3,
        max: f32,
    ) -> Option<(f32, Vec3)> {
        let dir = dir.try_normalize()?;
        let (_, hit) = self.climb_hit(own, from, dir, max)?;
        Some((hit.time_of_impact, hit.normal))
    }

    /// What a hand finds: things that stay, and lands, which may move with
    /// whoever climbs on them.
    fn climb_hit(
        &self,
        own: ColliderHandle,
        from: Vec3,
        dir: Vec3,
        max: f32,
    ) -> Option<(ColliderHandle, rapier3d::parry::query::RayIntersection)> {
        let holds = |_: ColliderHandle, c: &rapier3d::prelude::Collider| {
            c.parent().is_none_or(|b| {
                !self.world.bodies.get(b).is_some_and(|b| b.is_kinematic())
                    || self.is_moving_land(b)
            })
        };
        let filter = QueryFilter::from(
            QueryFilterFlags::EXCLUDE_SENSORS | QueryFilterFlags::EXCLUDE_DYNAMIC,
        )
        .exclude_collider(own)
        .predicate(&holds);
        self.world
            .cast_ray_and_get_normal(&Ray::new(from, dir), max, true, filter)
    }

    /// The land that moves under the hands of a character that holds on.
    pub(super) fn held_land(
        &self,
        c: &CharacterTracked,
        hold: Hold,
        up: Vec3,
    ) -> Option<platform::Support> {
        if self.lands.is_empty() {
            return None;
        }
        let (from, into) = match hold {
            Hold::Wall { normal } => (c.cur + up * c.spec.height * 0.6, -normal),
            Hold::Mantle { to, .. } => (to + up * 0.2, -up),
        };
        let (found, _) = self.climb_hit(c.collider, from, into, c.spec.radius + 2.0 * REACH)?;
        self.support(found)
    }

    /// The wall in front of a character at `share` of its height, along
    /// level `into`: steep enough and wide enough to climb. Returns its
    /// distance from the capsule's axis and its level outward normal.
    fn wall_ahead(
        &self,
        c: &CharacterTracked,
        climb: &Climb,
        feet: Vec3,
        into: Vec3,
        share: f32,
    ) -> Option<(f32, Vec3)> {
        let up = c.up;
        let into = level(into, up).try_normalize()?;
        let side = up.cross(into);
        let at = feet + up * c.spec.height * share;
        let steep = climb.min_steep_deg.to_radians().cos() + 1e-4;
        let reach = c.spec.radius + REACH;
        let probe = |p: Vec3| {
            self.climb_ray(c.collider, p, into, reach)
                .filter(|(_, n)| n.dot(up).abs() < steep)
        };
        let (d, n) = probe(at)?;
        let half = climb.min_width * 0.5;
        probe(at + side * half)?;
        probe(at - side * half)?;
        Some((d, level(n, up).try_normalize()?))
    }

    /// Anything in front of the head (along level `into`)?
    fn head_blocked(&self, c: &CharacterTracked, feet: Vec3, into: Vec3) -> bool {
        let head = feet + c.up * c.spec.height * 0.95;
        self.climb_ray(c.collider, head, into, c.spec.radius + REACH)
            .is_some()
    }

    /// Where the feet go on top of a face `d` in front of the axis: level
    /// enough ground within the hands' reach, with room for the body.
    fn ledge_over(&self, c: &CharacterTracked, feet: Vec3, into: Vec3, d: f32) -> Option<Vec3> {
        let spec = &c.spec;
        let up = c.up;
        let into = level(into, up).try_normalize()?;
        let over = feet + into * (d + spec.radius + 0.1);
        let reach = spec.height * HANDS_UP;
        let (t, n) = self.climb_ray(c.collider, over + up * reach, -up, reach)?;
        if t <= 0.0 || n.dot(up) < spec.max_slope_deg.to_radians().cos() {
            return None; // inside something, or no place to stand
        }
        if reach - t < spec.step_height * 0.5 {
            return None; // not a ledge, only the ground beyond
        }
        let g = over + up * (reach - t);
        let shape = Capsule::new_y(spec.half_height(), spec.radius);
        let filter = QueryFilter::default()
            .exclude_sensors()
            .exclude_collider(c.collider);
        let center = spec.center(g, up) + up * 0.05;
        let crowded = self
            .world
            .intersect_shape(pose(center, up_rotation(up)), &shape, filter)
            .next()
            .is_some();
        (!crowded).then_some(g)
    }

    /// A face lower than the head, `d` in front of the axis, with nothing
    /// behind it higher than the feet: a railing, a parapet, a fence.
    fn is_railing(&self, c: &CharacterTracked, feet: Vec3, into: Vec3, d: f32) -> bool {
        let up = c.up;
        let reach = c.spec.height * HANDS_UP;
        let over = feet + into * (d + c.spec.radius + 0.1) + up * reach;
        self.climb_ray(c.collider, over, -up, reach)
            .is_none_or(|(t, _)| t > 0.0 && reach - t < c.spec.step_height * 0.5)
    }

    /// After a normal step: a character that has walked into a wall long
    /// enough takes hold of it, or pulls itself onto a low one. `walls`
    /// are the normals of what the step bumped into.
    pub(super) fn try_grab(&mut self, id: EntityId, h: f32, walls: &[Vec3]) {
        let c = &self.characters[&id];
        let Some(climb) = c.spec.climb else { return };
        let up = c.up;
        if c.hold.is_some() {
            return;
        }
        if c.loose {
            // Fell off a wall: no new hold before the ground (or water).
            self.characters.get_mut(&id).expect("character").pressing_s = 0.0;
            return;
        }
        let steep = climb.min_steep_deg.to_radians().cos() + 1e-4;
        let walk = level(c.walk, up);
        let into = walk.normalize_or_zero();
        let pressing = walk.length() > 0.2
            && walls.iter().any(|n| {
                n.dot(up).abs() < steep && into.dot(-level(*n, up).normalize_or_zero()) > 0.7
            });
        let pressed_s = if pressing { c.pressing_s + h } else { 0.0 };
        if pressed_s < climb.grab_after_s || !pressing {
            self.characters.get_mut(&id).expect("character").pressing_s = pressed_s;
            return;
        }
        let feet = c.cur;
        let chest = self.wall_ahead(c, &climb, feet, into, 0.6);
        let on_land = (c.support).filter(|s| self.is_moving_land(s.body));
        let hold = match chest {
            Some((d, normal)) => {
                let tall = self.head_blocked(c, feet, -normal);
                let ledge = (!tall)
                    .then(|| self.ledge_over(c, feet, -normal, d))
                    .flatten();
                match ledge {
                    Some(to) => Some(Hold::Mantle {
                        from: feet,
                        to,
                        t: 0.0,
                    }),
                    // Nothing to stand on behind it: hands on it would only
                    // let go at its top again, over and over.
                    None if !tall && self.is_railing(c, feet, -normal, d) => None,
                    None => Some(Hold::Wall { normal }),
                }
            }
            // Lower than the chest: a box, a wall top at the hips.
            None => self
                .wall_ahead(c, &climb, feet, into, 0.3)
                .and_then(|(d, normal)| self.ledge_over(c, feet, -normal, d))
                .map(|to| Hold::Mantle {
                    from: feet,
                    to,
                    t: 0.0,
                }),
        };
        let c = self.characters.get_mut(&id).expect("character");
        c.pressing_s = 0.0;
        if let Some(hold) = hold {
            c.hold = Some(hold);
            c.fall = Vec3::ZERO;
            c.state.swimming = false;
            c.state.carried = Vec3::ZERO;
            c.state.head_under = false;
            c.state.climbing = matches!(hold, Hold::Wall { .. });
            c.state.mantling = matches!(hold, Hold::Mantle { .. });
            c.support = on_land;
            c.state.grounded = false;
            c.state.wall_normal = match hold {
                Hold::Wall { normal } => normal,
                Hold::Mantle { from, to, .. } => level(from - to, up).normalize_or_zero(),
            };
        }
    }

    /// One step of a character that holds on (a wall or a pull-up).
    /// Returns false when it let go by jumping: the normal step runs.
    pub(super) fn step_holding(&mut self, id: EntityId, h: f32) -> bool {
        // Holding on, it still turns with the place it climbs in.
        let c = &self.characters[&id];
        let up = match c.spec.up {
            CharacterUp::Y => Vec3::Y,
            CharacterUp::Field {
                turn_deg_per_s,
                drift_below,
            } => {
                let at = c.spec.center(c.cur, c.up);
                let pull = self.gravity_for(
                    id.raw(),
                    FieldBody::Character,
                    (at, Vec3::ZERO),
                    c.spec.mass,
                ) * c.spec.gravity_scale;
                if pull.length() < drift_below.max(1e-6) {
                    c.up
                } else {
                    turn_towards(c.up, -pull.normalize(), turn_deg_per_s.to_radians() * h)
                }
            }
        };
        self.characters.get_mut(&id).expect("character").up = up;
        let c = &self.characters[&id];
        let (Some(hold), Some(climb)) = (c.hold, c.spec.climb) else {
            self.characters.get_mut(&id).expect("character").hold = None;
            return false;
        };
        let spec = c.spec;
        let feet = c.cur;
        let (feet, hold, grounded, velocity) = match hold {
            Hold::Mantle { from, to, t } => {
                let t = (t + h / climb.mantle_s).min(1.0);
                let (rise, over) = Climb::mantle_shares(t);
                let way = to - from;
                let p = from + level(way, up) * over + up * (way.dot(up) * rise);
                let done = t >= 1.0;
                let next = (!done).then_some(Hold::Mantle { from, to, t });
                (p, next, done, (p - feet) / h)
            }
            Hold::Wall { normal } => {
                if let Some(speed) = c.jump {
                    // Push off the wall.
                    let c = self.characters.get_mut(&id).expect("character");
                    c.hold = None;
                    c.jump = None;
                    c.fall = normal * 2.5 + up * speed * 0.5;
                    c.loose = true;
                    c.state.climbing = false;
                    c.state.wall_normal = Vec3::ZERO;
                    c.state.off_wall = true;
                    return false;
                }
                let into = -normal;
                let walk = c.walk;
                let flat = level(walk, up);
                let climb_up = flat.dot(into) + walk.dot(up);
                let across = flat - normal * flat.dot(normal);
                let mut v = across + up * climb_up;
                // Keep a hand's breadth off the wall.
                if let Some((d, _)) = self.climb_ray(
                    c.collider,
                    feet + up * spec.height * 0.6,
                    into,
                    spec.radius + REACH,
                ) {
                    v += into * ((d - spec.radius - HOLD_GAP) / h).clamp(-1.0, 1.0);
                }
                let shape = Capsule::new_y(spec.half_height(), spec.radius);
                let ctl = KinematicCharacterController {
                    up,
                    offset: CharacterLength::Absolute(SKIN),
                    autostep: None,
                    max_slope_climb_angle: 89.9f32.to_radians(),
                    min_slope_slide_angle: 89.9f32.to_radians(),
                    snap_to_ground: None,
                    ..KinematicCharacterController::default()
                };
                let own = c.collider;
                let moved = {
                    let filter = QueryFilter::default()
                        .exclude_sensors()
                        .exclude_collider(own);
                    let queries = self.world.query_pipeline_with_filter(filter);
                    ctl.move_shape(
                        h,
                        &queries,
                        &shape,
                        &pose(spec.center(feet, up), up_rotation(up)),
                        v * h,
                        |_| {},
                    )
                };
                let next = feet + moved.translation;
                let c = &self.characters[&id];
                // Still on a wall? Follow its turns.
                let wall = self.wall_ahead(c, &climb, next, into, 0.6);
                let going_up = climb_up > 0.05;
                let top = going_up && !self.head_blocked(c, next, into);
                let ledge = |d: f32| self.ledge_over(c, next, into, d);
                match wall {
                    Some((d, n)) if top => match ledge(d) {
                        Some(to) => (
                            next,
                            Some(Hold::Mantle {
                                from: next,
                                to,
                                t: 0.0,
                            }),
                            false,
                            moved.translation / h,
                        ),
                        None => (
                            next,
                            Some(Hold::Wall { normal: n }),
                            false,
                            moved.translation / h,
                        ),
                    },
                    Some((_, n)) => {
                        // At the bottom, climbing down: stand.
                        let floor = climb_up < -0.05 && moved.grounded;
                        let hold = (!floor).then_some(Hold::Wall {
                            normal: normal.lerp(n, 0.3).normalize(),
                        });
                        (next, hold, floor, moved.translation / h)
                    }
                    // The wall ended (its top edge at the chest, or round a
                    // corner): over the top if there is one, else let go.
                    None => {
                        let edge = self.climb_ray(
                            c.collider,
                            next + up * spec.height * 0.3,
                            into,
                            spec.radius + REACH,
                        );
                        let to = edge.and_then(|(d, _)| ledge(d));
                        match to {
                            Some(to) => (
                                next,
                                Some(Hold::Mantle {
                                    from: next,
                                    to,
                                    t: 0.0,
                                }),
                                false,
                                moved.translation / h,
                            ),
                            None => (next, None, moved.grounded, moved.translation / h),
                        }
                    }
                }
            }
        };
        let c = self.characters.get_mut(&id).expect("character");
        c.hold = hold;
        c.fall = Vec3::ZERO;
        c.jump = None;
        c.prev = c.cur;
        c.cur = feet;
        c.state.feet = feet;
        c.state.velocity = velocity;
        c.state.fall = Vec3::ZERO;
        c.state.up = up;
        c.state.grounded = grounded;
        // On a wall is out of the water.
        c.state.swimming = false;
        c.state.carried = Vec3::ZERO;
        c.state.head_under = false;
        c.state.water_depth = 0.0;
        c.state.climbing = matches!(hold, Some(Hold::Wall { .. }));
        c.state.mantling = matches!(hold, Some(Hold::Mantle { .. }));
        c.state.wall_normal = match hold {
            Some(Hold::Wall { normal }) => normal,
            Some(Hold::Mantle { from, to, .. }) => level(from - to, up).normalize_or_zero(),
            None => Vec3::ZERO,
        };
        let held = hold.and_then(|hold| self.held_land(&self.characters[&id], hold, up));
        let c = self.characters.get_mut(&id).expect("character");
        c.support = held;
        if let Some(b) = self.world.bodies.get_mut(c.handle) {
            b.set_next_kinematic_position(pose(spec.center(feet, up), up_rotation(up)));
        }
        true
    }

    /// Let go of a wall (a pull-up already under way finishes).
    pub fn let_go(&mut self, id: EntityId) -> EngineResult<()> {
        let c = self.characters.get_mut(&id).ok_or_else(not_a_character)?;
        if matches!(c.hold, Some(Hold::Wall { .. })) {
            c.hold = None;
            c.loose = true;
            c.state.climbing = false;
            c.state.wall_normal = Vec3::ZERO;
            c.state.off_wall = true;
        }
        c.pressing_s = 0.0;
        Ok(())
    }
}
