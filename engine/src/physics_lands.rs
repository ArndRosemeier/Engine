//! The lands of a world ([`crate::lands`]) as bodies: each has one, with its
//! ground and everything solid on it, so that all of it moves as one and
//! whoever stands on any of it goes along.
//!
//! A land lies fixed until it is moved for the first time. From then on it is
//! kinematic: it goes where the game wants it in whole steps, and is drawn
//! between two of them like every other body.

use super::physics_ground::{LandBody, TiledGround};
use super::*;
use crate::lands::{LandId, Pose, Pull, Pulls};

/// A solid thing on a land, from [`Physics::add_land_solid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LandSolid(u32);

/// Owner key of what stands on lands among the physics statics.
const LAND_SOLID_OWNER: u64 = u64::MAX - 0x1a2d;

impl Physics {
    pub(super) fn land_ground(&mut self, at: Pose) -> TiledGround {
        let body = RigidBodyBuilder::fixed()
            .pose(pose(at.at, at.turn))
            .user_data(GROUND_TAG);
        TiledGround {
            placed: Some(LandBody {
                body: self.world.insert_body(body),
                prev: at,
                cur: at,
            }),
            ..Default::default()
        }
    }

    fn land_body(&self, id: LandId) -> Option<&LandBody> {
        (self.lands.iter().find(|(l, _)| *l == id)).and_then(|(_, g)| g.placed.as_ref())
    }

    /// Send the lands where the game wants them.
    pub(super) fn aim_lands(&mut self, around: &Surroundings) {
        for land in around.lands {
            let Some(LandBody { body, cur, .. }) = self.land_body(land.id).copied() else {
                continue;
            };
            let b = &mut self.world.bodies[body];
            if b.is_fixed() {
                if cur == land.goal {
                    continue;
                }
                b.set_body_type(
                    rapier3d::prelude::RigidBodyType::KinematicPositionBased,
                    true,
                );
                self.find_riders();
            }
            self.world.bodies[body].set_next_kinematic_position(pose(land.goal.at, land.goal.turn));
        }
    }

    /// Nobody is about: they are where they should be at once.
    pub(super) fn put_lands(&mut self, around: &Surroundings, out: &mut TickResult) {
        for land in around.lands {
            if let Some((_, g)) = self.lands.iter_mut().find(|(id, _)| *id == land.id) {
                if let Some(l) = g.placed.as_mut().filter(|l| l.cur != land.goal) {
                    self.world.bodies[l.body]
                        .set_position(pose(land.goal.at, land.goal.turn), false);
                    (l.prev, l.cur) = (land.goal, land.goal);
                }
            }
            out.lands.push((land.id, land.goal, None));
        }
    }

    /// After a step: where each land got to.
    pub(super) fn read_lands(&mut self) {
        for (_, g) in &mut self.lands {
            let Some(l) = g.placed.as_mut() else { continue };
            let b = &self.world.bodies[l.body];
            l.prev = l.cur;
            if !b.is_fixed() {
                let (at, turn) = (b.translation(), *b.rotation());
                if (at, turn) != (l.cur.at, l.cur.turn) {
                    l.cur = Pose { at, turn };
                }
            }
        }
    }

    /// Where each land is drawn: between its last two steps.
    pub(super) fn draw_lands(&self, around: &Surroundings, alpha: f32, out: &mut TickResult) {
        let h = 1.0 / self.settings.steps_per_second;
        for land in around.lands {
            out.lands.push(match self.land_body(land.id) {
                Some(l) if l.prev != l.cur => {
                    let seen = l.prev.toward(l.cur, alpha);
                    (land.id, seen, Some(l.speed(h)))
                }
                Some(l) => (land.id, l.cur, None),
                None => (land.id, land.goal, None),
            });
        }
    }

    pub fn pulls(&self) -> Pulls {
        self.pulls.clone()
    }

    pub fn set_pulls(&mut self, lands: impl Iterator<Item = (LandId, Pull)>) {
        *self.pulls.write().expect("pulls") = lands.collect();
        self.tell_pulls();
    }

    /// Let the lands' gravity know where they are in this step.
    pub(super) fn tell_pulls(&self) {
        if self.lands.is_empty() {
            return;
        }
        for (id, pull) in self.pulls.write().expect("pulls").iter_mut() {
            if let Some(l) = self.land_body(*id) {
                pull.pose = l.cur;
            }
        }
    }

    /// Put something solid on a land at a place of its own metres; `thing`
    /// is what rays find there.
    pub fn add_land_solid(
        &mut self,
        land: LandId,
        stands: Pose,
        (at, turn): (Vec3, Quat),
        shape: LandShape<'_>,
        thing: Option<EntityId>,
    ) -> LandSolid {
        if self.land_body(land).is_none() {
            let ground = self.land_ground(stands);
            self.lands.push((land, ground));
        }
        let body = self.land_body(land).expect("a land's body").body;
        let builder = match shape {
            LandShape::Box(half) => {
                let half = half.max(Vec3::splat(0.01));
                ColliderBuilder::cuboid(half.x, half.y, half.z)
            }
            LandShape::Solid(mesh) => ColliderBuilder::new(mesh.shape.clone()),
        };
        let c = builder
            .position(pose(at, turn))
            .friction(0.7)
            .user_data(thing.map_or(SOLID_TAG, |id| u128::from(id.raw())))
            .collision_groups(ground_groups());
        let id = LandSolid(self.next_land_solid);
        self.next_land_solid = self.next_land_solid.wrapping_add(1);
        let handle = self.world.insert_collider(c, Some(body));
        self.statics.insert((LAND_SOLID_OWNER, id.0), handle);
        id
    }

    pub fn remove_land_solid(&mut self, id: LandSolid) {
        self.remove_static(LAND_SOLID_OWNER, id.0);
    }

    /// The moving land a character stands on.
    pub fn character_land(&self, id: EntityId) -> Option<LandId> {
        let (body, _) = self.character_support(id)?;
        (self.lands.iter())
            .find(|(_, g)| g.placed.as_ref().is_some_and(|l| l.body == body))
            .map(|(land, _)| *land)
    }

    /// How fast what a character stands on carries it.
    pub fn carried_at(&self, id: EntityId) -> Vec3 {
        self.character_support(id).map_or(Vec3::ZERO, |(_, v)| v)
    }

    pub(super) fn has_moving_land(&self) -> bool {
        self.lands.iter().any(|(_, g)| {
            (g.placed.as_ref()).is_some_and(|l| !self.world.bodies[l.body].is_fixed())
        })
    }

    /// Whether `body` is a land that moves.
    pub(super) fn is_moving_land(&self, body: RigidBodyHandle) -> bool {
        self.lands.iter().any(|(_, g)| {
            (g.placed.as_ref()).is_some_and(|l| l.body == body)
                && !self.world.bodies[body].is_fixed()
        })
    }
}

/// What stands solid on a land.
pub(crate) enum LandShape<'a> {
    /// Half its size.
    Box(Vec3),
    Solid(&'a SolidMesh),
}
