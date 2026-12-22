//! Walk relative to the old floor first. Then carry feet by the displacement
//! of the contact point in this substep, before Rapier commits the new poses.
use super::*;
use rapier3d::math::Pose;

#[derive(Clone, Copy, Debug)]
pub(super) struct Support {
    body: RigidBodyHandle,
    velocity: Vec3,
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
        let t = self.bodies.get(&EntityId::from_raw(c.user_data as u64))?;
        (t.kind == BodyKind::Kinematic && t.handle == body).then_some(Support {
            body,
            velocity: Vec3::ZERO,
        })
    }

    pub fn character_platform(&self, id: EntityId) -> Option<(EntityId, Vec3)> {
        let s = self.characters.get(&id)?.support?;
        let body = self.world.bodies.get(s.body)?;
        Some((EntityId::from_raw(body.user_data as u64), s.velocity))
    }

    /// Check the entire load before moving anybody. A passenger pinned under
    /// a ceiling stops the support and all other riders at the last safe pose.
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
            let delta = if old.rotation == next.rotation {
                next.translation - old.translation
            } else {
                next * old.inverse_transform_point(c.cur) - c.cur
            };
            if delta == Vec3::ZERO {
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
            let filter = QueryFilter::default()
                .predicate(&outside)
                .exclude_sensors()
                .exclude_collider(c.collider)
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
        if steps < 2 || self.moving_bodies.len() == self.dynamic_bodies.len() {
            return Vec::new();
        }
        self.moving_bodies
            .iter()
            .filter_map(|id| {
                let t = &self.bodies[id];
                if t.kind != BodyKind::Kinematic {
                    return None;
                }
                let b = &self.world.bodies[t.handle];
                let start = *b.position();
                let end = *b.next_position();
                (start != end).then_some(Motion {
                    body: t.handle,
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
