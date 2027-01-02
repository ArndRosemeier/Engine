//! Walk relative to the old floor first. Then carry feet by the displacement
//! of the contact point in this substep, before Rapier commits the new poses.
use super::*;
use rapier3d::math::Pose;
use rapier3d::prelude::QueryFilterFlags;

#[derive(Clone, Copy, Debug)]
pub(super) struct Support {
    pub body: RigidBodyHandle,
    pub velocity: Vec3,
}

impl Physics {
    /// A distant door should not trigger an extra capsule cast for every
    /// grounded walker. Test the broad phase around the possible step first.
    pub(super) fn near_platform(&self, c: &CharacterTracked, desired: Vec3) -> bool {
        if c.support.is_some() {
            return true;
        }
        let range = c.spec.height
            + c.spec.step_height.max(c.spec.snap_to_ground)
            + desired.length()
            + GROUND_PROBE
            + SKIN;
        let bounds =
            rapier3d::parry::bounding_volume::Aabb::from_half_extents(c.cur, Vec3::splat(range));
        let filter = QueryFilter::only_kinematic()
            .exclude_collider(c.collider)
            .exclude_sensors();
        self.world
            .query_pipeline_with_filter(filter)
            .intersect_aabb_conservative(bounds)
            .any(|(h, _)| self.support(h).is_some())
    }

    /// Only game-controlled kinematics count. Other capsules (including
    /// walkers) are kinematic to Rapier too, but are never platforms.
    pub(super) fn support(&self, collider: ColliderHandle) -> Option<Support> {
        let c = self.world.colliders.get(collider)?;
        let body = c.parent()?;
        if self.is_moving_land(body) {
            return Some(Support {
                body,
                velocity: Vec3::ZERO,
            });
        }
        let t = self.bodies.get(&EntityId::from_raw(c.user_data as u64))?;
        (t.kind == BodyKind::Kinematic && t.handle == body).then_some(Support {
            body,
            velocity: Vec3::ZERO,
        })
    }

    /// A land that lay still is about to go: who stands or climbs on it goes
    /// along from the first step.
    pub(in crate::physics) fn find_riders(&mut self) {
        for id in self.character_ids() {
            let c = &self.characters[&id];
            if c.support.is_some() {
                continue;
            }
            let support = match c.hold {
                Some(hold) => self.held_land(c, hold, c.up),
                None if c.state.grounded => self.stands_on(c),
                None => None,
            };
            self.characters.get_mut(&id).expect("character").support = support;
        }
    }

    /// The moving thing under the feet of a character that stands.
    fn stands_on(&self, c: &CharacterTracked) -> Option<Support> {
        let shape = Capsule::new_y(c.spec.half_height(), c.spec.radius);
        let filter = QueryFilter::only_kinematic()
            .exclude_sensors()
            .exclude_collider(c.collider);
        let (under, _) = self.world.cast_shape(
            &pose(c.spec.center(c.cur, c.up), up_rotation(c.up)),
            -c.up,
            &shape,
            ShapeCastOptions::with_max_time_of_impact(SKIN + 2.0 * GROUND_PROBE),
            filter,
        )?;
        self.support(under)
    }

    pub fn character_platform(&self, id: EntityId) -> Option<(EntityId, Vec3)> {
        let (body, velocity) = self.character_support(id)?;
        let body = self.world.bodies.get(body)?;
        (body.user_data != GROUND_TAG)
            .then(|| (EntityId::from_raw(body.user_data as u64), velocity))
    }

    /// The moving body a character stands on and how fast it carried it.
    pub(in crate::physics) fn character_support(
        &self,
        id: EntityId,
    ) -> Option<(RigidBodyHandle, Vec3)> {
        let s = self.characters.get(&id)?.support?;
        Some((s.body, s.velocity))
    }

    /// Whoever leaps, falls or swims near a land that moves does so in its
    /// metres and is taken along like one who stands there: the motion of its
    /// own is then motion over that ground, so a leap on a moon at 50 m/s
    /// lands where it began, also where the ground comes up from below.
    /// Weightless (`drifting`), one goes by oneself. On the way from one to
    /// the other the speed in the world stays the same.
    pub(super) fn go_along(&mut self, id: EntityId, drifting: bool, h: f32) {
        let c = &self.characters[&id];
        if !drifting && (c.state.grounded || !self.has_moving_land()) {
            return;
        }
        let was = c
            .support
            .map(|s| s.body)
            .filter(|b| self.is_moving_land(*b));
        let near = (!drifting).then(|| self.moving_land_near(c.cur)).flatten();
        if was == near {
            return;
        }
        let speed =
            |b: Option<RigidBodyHandle>| b.map_or(Vec3::ZERO, |b| self.carries(b, c.cur) / h);
        let gained = speed(was) - speed(near);
        let c = self.characters.get_mut(&id).expect("character");
        c.fall += gained;
        c.support = near.map(|body| Support {
            body,
            velocity: Vec3::ZERO,
        });
    }

    /// How far `body` takes a point on it in this step.
    pub(in crate::physics) fn carries(&self, body: RigidBodyHandle, at: Vec3) -> Vec3 {
        let b = &self.world.bodies[body];
        let (old, next) = (*b.position(), *b.next_position());
        if old.rotation == next.rotation {
            next.translation - old.translation
        } else {
            next * old.inverse_transform_point(at) - at
        }
    }

    /// Check the entire load before moving anybody. A passenger pinned under
    /// a ceiling stops the support and all other riders at the last safe pose.
    /// A land stops for nobody: all that stands on it goes along with it.
    pub(super) fn carry_riders(&mut self, h: f32) {
        let mut rides = Vec::new();
        for id in self.character_ids() {
            let c = &self.characters[&id];
            let Some(s) = c.support else { continue };
            let b = &self.world.bodies[s.body];
            let next = *b.next_position();
            if b.position() == &next {
                continue;
            }
            let old = *b.position();
            let delta = self.carries(s.body, c.cur);
            if delta == Vec3::ZERO {
                continue;
            }
            if self.is_moving_land(s.body) {
                rides.push((id, s.body, delta));
                continue;
            }
            let start = pose(c.spec.center(c.cur, c.up), up_rotation(c.up));
            let shape = Capsule::new_y(c.spec.half_height(), c.spec.radius);
            // The other passengers will move with us. Their old positions
            // are not obstacles to the shared displacement.
            let outside = |handle: ColliderHandle, collider: &rapier3d::prelude::Collider| {
                self.characters
                    .get(&EntityId::from_raw(collider.user_data as u64))
                    .is_none_or(|other| {
                        other.collider != handle || other.support.is_none_or(|r| r.body != s.body)
                    })
            };
            let filter = self
                .meets(c.collider, QueryFilterFlags::empty())
                .predicate(&outside)
                .exclude_rigid_body(s.body);
            let sweep = ShapeCastOptions {
                target_distance: SKIN * 0.5,
                stop_at_penetration: false,
                ..ShapeCastOptions::with_max_time_of_impact(1.)
            };
            if self
                .world
                .cast_shape(&start, delta, &shape, sweep, filter)
                .is_some()
            {
                self.world.bodies[s.body].set_next_kinematic_position(old);
            } else {
                rides.push((id, s.body, delta));
            }
        }
        for (id, body, delta) in rides {
            let b = &self.world.bodies[body];
            if b.position() == b.next_position() {
                continue;
            }
            let c = self.characters.get_mut(&id).expect("rider");
            let velocity = delta / h;
            let way = *b.next_position() * b.position().inverse();
            c.hold = c.hold.map(|hold| hold.carried(&way));
            c.fall = way.rotation * c.fall;
            c.cur += delta;
            c.state.feet = c.cur;
            c.state.velocity += velocity;
            c.support = Some(Support { body, velocity });
            self.world.bodies[c.handle]
                .set_next_kinematic_position(pose(c.spec.center(c.cur, c.up), up_rotation(c.up)));
        }
    }
}

/// A frame may cover several physics steps. Spread the requested pose across
/// them so a moving floor doesn't jump on step one and brake on step two.
pub(in crate::physics) struct Motion {
    body: RigidBodyHandle,
    start: Pose,
    end: Pose,
    expected: Pose,
}

impl Physics {
    pub(in crate::physics) fn platform_motion(&self, steps: u32) -> Vec<Motion> {
        let none = self.moving_bodies.len() == self.dynamic_bodies.len();
        if steps < 2 || (none && self.lands.is_empty()) {
            return Vec::new();
        }
        let platforms = self.moving_bodies.iter().filter_map(|id| {
            let t = &self.bodies[id];
            (t.kind == BodyKind::Kinematic).then_some(t.handle)
        });
        let lands = self.lands.iter().filter_map(|(_, g)| {
            let body = g.placed.as_ref()?.body;
            (!self.world.bodies[body].is_fixed()).then_some(body)
        });
        platforms
            .chain(lands)
            .filter_map(|handle| {
                let b = &self.world.bodies[handle];
                let start = *b.position();
                let end = *b.next_position();
                (start != end).then_some(Motion {
                    body: handle,
                    start,
                    end,
                    expected: start,
                })
            })
            .collect()
    }

    pub(in crate::physics) fn advance_platforms(&mut self, paths: &mut Vec<Motion>, fraction: f32) {
        paths.retain_mut(|p| {
            let b = &mut self.world.bodies[p.body];
            // A blocked support cancelled the remainder of this move.
            if *b.position() != p.expected {
                return false;
            }
            p.expected = if fraction == 1. {
                p.end
            } else {
                pose(
                    p.start.translation.lerp(p.end.translation, fraction),
                    p.start.rotation.slerp(p.end.rotation, fraction),
                )
            };
            b.set_next_kinematic_position(p.expected);
            true
        });
    }
}
