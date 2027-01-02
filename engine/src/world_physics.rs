//! Rigid bodies, pushes, blasts, rays and the physics tick.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;

/// A character in water deeper than this (m), moving faster than this
/// (m/s), leaves a wake of this radius.
const WAKE_DEPTH_M: f32 = 0.35;
const WAKE_MPS: f32 = 0.3;
const WAKE_RADIUS_M: f32 = 0.8;
/// How often a wake push comes, and its strongest outward flow (m/s).
const WAKE_EVERY_S: f32 = 0.4;
const WAKE_MAX_MPS: f32 = 0.35;

/// A fixed box collider with no mesh, from [`World::add_collider_box`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColliderBox(u32);

/// Owner key of the mesh-less colliders among the physics statics.
const COLLIDER_BOX_OWNER: u64 = u64::MAX - 0x0c0b;

impl World {
    /// A fixed box that bodies and characters bump into, with nothing drawn:
    /// for things drawn as LOD instances (field walls, fences, rocks), whose
    /// meshes cannot carry bodies, or for invisible barriers. `place` is the
    /// box's middle and turn (its stretch and scale are ignored); `half` its
    /// half extents. Rays and sphere sweeps hit it ([`Self::cast_ray`],
    /// [`Self::cast_sphere`], a follow camera's pull-in), with no entity.
    /// [`Self::slide`] knows it too (unless it is tilted: a ramp, a stair).
    ///
    /// Its collider is there from the start and stays. For the many small
    /// things of a land (trunks, posts, rocks) use [`Self::add_solids`]:
    /// those get a collider only while a body is near.
    pub fn add_collider_box(&mut self, place: Place, half: Vec3) -> EngineResult<ColliderBox> {
        if !(half.is_finite() && half.min_element() > 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "collider box half extents must be positive, got {half}"
            )));
        }
        let (_, rot, pos) = place.to_matrix().to_scale_rotation_translation();
        let id = self.next_id as u32;
        self.next_id += 1;
        self.physics
            .add_solid_box(COLLIDER_BOX_OWNER, id, pos, rot, half);
        self.index_collider_box(id, &place, pos, half);
        Ok(ColliderBox(id))
    }

    /// Take a collider box away (whatever rested on it wakes and falls).
    pub fn remove_collider_box(&mut self, id: ColliderBox) {
        self.physics.remove_static(COLLIDER_BOX_OWNER, id.0);
        self.unindex_collider_box(id.0);
    }

    /// Give an entity a rigid body: from now on physics moves it (or, for
    /// fixed bodies, other bodies bump into it). Moving the entity with
    /// [`Self::set_place`] still works and teleports the body. Adding a body
    /// to an entity that has one replaces it. See [`crate::physics`].
    ///
    /// A hull or bounding-box body also wraps the meshes hanging on the
    /// entity (attach the wheels first, then add the body).
    ///
    /// A dynamic body on a child (see [`Self::attach`]) lets go of its parent:
    /// physics moves it from then on. Fixed and kinematic children keep
    /// following their parent.
    pub fn add_body(&mut self, id: EntityId, body: crate::physics::Body) -> EngineResult<()> {
        self.put_body(id, body, true)
    }

    /// `wraps`: a hull or box goes round what hangs on the entity, too.
    pub(super) fn put_body(
        &mut self,
        id: EntityId,
        body: crate::physics::Body,
        wraps: bool,
    ) -> EngineResult<()> {
        if body.kind == crate::physics::BodyKind::Dynamic && self.hierarchy.links.contains_key(&id)
        {
            self.detach(id)?;
        }
        // Triangles made ready beforehand need no mesh: a piece of something
        // large gets its body long after the card has the mesh.
        if !matches!(body.shape, crate::physics::BodyShape::Solid(_)) {
            self.needs_cpu_mesh(id, "add_body")?;
        }
        let e = self.entities.get(&id).ok_or(EngineError::UnknownEntity)?;
        if e.instanced || e.instance_of.is_some() {
            return Err(EngineError::InvalidValue(
                "bodies work on single (non-instanced) mesh entities".into(),
            ));
        }
        let mesh = &e.mesh;
        // A hull or box also wraps the meshes hanging on this entity (a
        // cart's wheels), so the whole thing rests on the ground.
        let mut points = std::borrow::Cow::Borrowed(&mesh.positions[..]);
        if matches!(
            body.shape,
            crate::physics::BodyShape::Hull | crate::physics::BodyShape::BoundingBox
        ) && wraps
            && self.hierarchy.children.contains_key(&id)
        {
            let to_local = e.transform.inverse();
            let mut all = mesh.positions.clone();
            for child in self.hierarchy.subtree(id).into_iter().skip(1) {
                if let Some(c) = self.entities.get(&child) {
                    let m = to_local * c.transform;
                    all.extend(c.mesh.positions.iter().map(|p| m.transform_point3(*p)));
                }
            }
            points = std::borrow::Cow::Owned(all);
        }
        self.physics.add(id, &points, e.transform, &body, None, || {
            mesh.triangle_indices()
        })
    }

    /// Take an entity's body away; it stays where it is and stops moving.
    /// Who sits in a vehicle is put on their feet.
    pub fn remove_body(&mut self, id: EntityId) {
        self.put_all_out(id);
        self.physics.remove(id);
    }

    pub fn has_body(&self, id: EntityId) -> bool {
        self.physics.contains(id)
    }

    /// Velocity of a body in m/s.
    pub fn body_velocity(&self, id: EntityId) -> Option<Vec3> {
        self.physics.velocity(id)
    }

    pub fn set_body_velocity(
        &mut self,
        id: EntityId,
        velocity: impl Into<Vec3>,
    ) -> EngineResult<()> {
        self.physics.set_velocity(id, velocity.into())
    }

    /// Put a dynamic body (a crate, a vehicle with all its wheels) elsewhere
    /// at once. It goes on as it went, turned with the place: for a map laid
    /// anew under it, a doorway, a second try. [`Self::set_place`] can't: physics
    /// owns where such a body is.
    pub fn carry_body(&mut self, id: EntityId, place: Place) -> EngineResult<()> {
        let (_, turn, at) = place.to_matrix().to_scale_rotation_translation();
        if !(at.is_finite() && turn.is_finite()) {
            return Err(EngineError::InvalidValue(
                "carry_body: place must be finite".into(),
            ));
        }
        self.physics.carry(id, at, turn)?;
        let scale = self.world_transform(id)?.to_scale_rotation_translation().0;
        self.set_matrix(id, Mat4::from_scale_rotation_translation(scale, turn, at))
    }

    /// Spin of a body in rad/s around each axis.
    pub fn body_spin(&self, id: EntityId) -> Option<Vec3> {
        self.physics.spin(id)
    }

    pub fn set_body_spin(&mut self, id: EntityId, spin: impl Into<Vec3>) -> EngineResult<()> {
        self.physics.set_spin(id, spin.into())
    }

    /// Mass of a body in kg (volume times density times 1000).
    pub fn body_mass(&self, id: EntityId) -> Option<f32> {
        self.physics.mass(id)
    }

    /// Give a body a kick through its centre. `impulse` is in kg·m/s, so
    /// `direction * speed * world.body_mass(id)` changes its speed by `speed`.
    pub fn push(&mut self, id: EntityId, impulse: impl Into<Vec3>) -> EngineResult<()> {
        self.physics.push(id, impulse.into(), None)
    }

    /// Kick a body at a world point, so it also starts to spin.
    pub fn push_at(
        &mut self,
        id: EntityId,
        impulse: impl Into<Vec3>,
        point: impl Into<Vec3>,
    ) -> EngineResult<()> {
        self.physics.push(id, impulse.into(), Some(point.into()))
    }

    /// Throw every body within `radius` of `center` outward: `speed` m/s at
    /// the centre, fading to nothing at the edge. Mass doesn't matter.
    pub fn blast(&mut self, center: impl Into<Vec3>, radius: f32, speed: f32) {
        let c = center.into();
        if c.is_finite() && radius.is_finite() && radius > 0.0 && speed.is_finite() {
            self.physics.blast(c, radius, speed);
        }
    }

    /// Hard hits since the last call (for impact sounds, damage or dust),
    /// hardest first.
    pub fn take_impacts(&mut self) -> Vec<crate::physics::Impact> {
        self.physics.take_impacts()
    }

    /// First body or piece of terrain along a ray, within `max_distance`.
    /// On land that curves ([`Self::set_land_curve`]) it goes as one sees, so
    /// it meets what shows in that direction, far up the ring too; `point` and
    /// `normal` are the flat land's.
    pub fn cast_ray(
        &self,
        origin: impl Into<Vec3>,
        direction: impl Into<Vec3>,
        max_distance: f32,
    ) -> Option<crate::physics::RayHit> {
        self.cast_ray_ignoring(origin, direction, max_distance, None)
    }

    /// [`Self::cast_ray`] that passes through one entity's body or
    /// character, such as the player a ray starts inside.
    pub fn cast_ray_ignoring(
        &self,
        origin: impl Into<Vec3>,
        direction: impl Into<Vec3>,
        max_distance: f32,
        ignore: impl Into<Option<EntityId>>,
    ) -> Option<crate::physics::RayHit> {
        let (origin, dir) = (origin.into(), direction.into().try_normalize()?);
        if !origin.is_finite() || !max_distance.is_finite() || max_distance <= 0.0 {
            return None;
        }
        let ignore = ignore.into();
        self.along_sight(origin, dir, max_distance, |origin, dir, max| {
            let body = self.physics.cast_ray_ignoring(origin, dir, max, ignore);
            let reach = body.map_or(max, |h| h.distance);
            match (body, self.ground_ray(origin, dir, reach)) {
                (Some(b), Some(g)) if g.distance < b.distance => Some(g),
                (Some(b), _) => Some(b),
                (None, g) => g,
            }
        })
    }

    /// How far along a ray the first thing stands that stays put: a wall, a
    /// building, a fixed body. Ground, and what moves, are passed through. It
    /// is quick over any length, which [`Self::cast_ray`] is not: where the
    /// ground of a streamed world is not loaded, that one asks the world's
    /// rule at every half voxel of its way.
    pub fn cast_ray_still(
        &self,
        origin: impl Into<Vec3>,
        direction: impl Into<Vec3>,
        max_distance: f32,
    ) -> Option<f32> {
        let (origin, dir) = (origin.into(), direction.into().try_normalize()?);
        if !origin.is_finite() || !max_distance.is_finite() || max_distance <= 0.0 {
            return None;
        }
        let hit = self.along_sight(origin, dir, max_distance, |from, dir, max| {
            let distance = self.physics.cast_ray_still(from, dir, max)?;
            Some(crate::physics::RayHit {
                entity: None,
                point: from + dir * distance,
                normal: -dir,
                distance,
            })
        });
        hit.map(|h| h.distance)
    }

    /// Where a mark on the floor under `p` goes: the nearest of the ground and
    /// what one can stand on, no more than `depth` below. Whoever stands at `p`
    /// is not in the way ([`Self::cast_ray`] would end inside their body).
    pub(crate) fn mark_below(&self, p: Vec3, depth: f32) -> Option<crate::physics::RayHit> {
        self.along_sight(p, Vec3::NEG_Y, depth, |p, down, depth| {
            let floor = self.physics.mark_below(p, depth);
            let ground = self.ground_ray(p, down, floor.map_or(depth, |h| h.distance));
            [floor, ground].into_iter().flatten().reduce(|a, b| {
                if b.distance < a.distance {
                    b
                } else {
                    a
                }
            })
        })
    }

    /// `cast` along a straight ray, or along what is a straight ray for the
    /// eye where the land curves ([`Self::set_land_curve`]).
    fn along_sight(
        &self,
        origin: Vec3,
        dir: Vec3,
        max: f32,
        cast: impl Fn(Vec3, Vec3, f32) -> Option<crate::physics::RayHit>,
    ) -> Option<crate::physics::RayHit> {
        match self.land_curve {
            Some(curve) => curve.along_sight(origin, dir, max, cast),
            None => cast(origin, dir, max),
        }
    }

    /// Is something that stays put straight overhead, within `reach`
    /// metres of `point`: a ceiling, a roof, a bridge deck, a cave? Fixed
    /// bodies, collider boxes and the ground count (also when `point` is
    /// inside one); bodies that move and characters do not. For what
    /// belongs under the open sky only: rain, small life, a camera that
    /// comes close indoors.
    pub fn roof_over(&self, point: impl Into<Vec3>, reach: f32) -> bool {
        let p = point.into();
        if !p.is_finite() || !reach.is_finite() || reach <= 0.0 {
            return false;
        }
        self.physics.cast_ray_still(p, Vec3::Y, reach).is_some()
            || self.ground_ray(p, Vec3::Y, reach).is_some()
    }

    pub(super) fn ground_ray(
        &self,
        origin: Vec3,
        dir: Vec3,
        max: f32,
    ) -> Option<crate::physics::RayHit> {
        let own = self.own_ground_ray(origin, dir, max);
        let nearest = |a: crate::physics::RayHit, b: crate::physics::RayHit| {
            if b.distance < a.distance {
                b
            } else {
                a
            }
        };
        (self.lands.iter())
            .filter_map(|l| l.raycast(origin, dir, max))
            .chain(own)
            .reduce(nearest)
    }

    /// Against the ground that has no place of its own.
    fn own_ground_ray(&self, origin: Vec3, dir: Vec3, max: f32) -> Option<crate::physics::RayHit> {
        use crate::physics::{PhysicsGround, RayHit};
        let hit = |p: Vec3, n: Vec3| RayHit {
            entity: None,
            point: p,
            normal: n,
            distance: (p - origin).length(),
        };
        let plane = |y: f32| {
            (dir.y.abs() > 1e-6)
                .then(|| (y - origin.y) / dir.y)
                .filter(|t| *t >= 0.0 && *t <= max)
                .map(|t| hit(origin + dir * t, Vec3::Y))
        };
        match self.physics.settings().ground {
            PhysicsGround::None => None,
            PhysicsGround::Plane(y) => plane(y),
            PhysicsGround::Auto => {
                if let Some(v) = self.voxel_terrain.as_ref() {
                    if v.volume().chunk_keys().next().is_some() {
                        return v.raycast(origin, dir, max).map(|p| hit(p, v.normal_at(p)));
                    }
                }
                if let Some(f) = self.height_field.as_ref() {
                    return crate::physics::height_ray(&|x, z| f.height_at(x, z), origin, dir, max)
                        .map(|(p, n)| hit(p, n));
                }
                plane(0.0)
            }
        }
    }

    // ---- Joints ----

    /// Join two bodies: a hinge, ball joint, slider, rope or weld (see
    /// [`crate::physics::Joint`]). Both entities need a body
    /// ([`Self::add_body`]); the joint goes when either body does.
    pub fn add_joint(
        &mut self,
        a: EntityId,
        b: EntityId,
        joint: crate::physics::Joint,
    ) -> EngineResult<crate::physics::JointId> {
        self.physics.add_joint(a, Some(b), &joint)
    }

    /// Join a body to a fixed point in the world (`joint.at(point)`, or the
    /// body's own place): a door on its frame, a lamp on a chain.
    pub fn pin(
        &mut self,
        body: EntityId,
        joint: crate::physics::Joint,
    ) -> EngineResult<crate::physics::JointId> {
        self.physics.add_joint(body, None, &joint)
    }

    /// Take a joint away (break the hinge, cut the rope).
    pub fn remove_joint(&mut self, joint: crate::physics::JointId) {
        self.physics.remove_joint(joint);
    }

    /// Is this joint still there (its bodies may have been removed)?
    pub fn has_joint(&self, joint: crate::physics::JointId) -> bool {
        self.physics.has_joint(joint)
    }

    pub fn joint_count(&self) -> usize {
        self.physics.joint_count()
    }

    // ---- Characters ----

    /// Make an entity (a mesh, an animated model or a pivot) a walking
    /// character: from now on [`Self::walk`] and [`Self::jump`] move it, and
    /// it slides along walls, climbs steps and slopes, falls and pushes
    /// crates. Its place is its feet; physics writes its position every
    /// frame and keeps its rotation (turn it with `set_place` as usual).
    /// `set_place` to somewhere else teleports it.
    pub fn add_character(
        &mut self,
        id: EntityId,
        character: crate::physics::Character,
    ) -> EngineResult<()> {
        let feet = self.world_transform(id)?.w_axis.truncate();
        self.physics.add_character(id, &character, feet)
    }

    /// Change the steepest slope (degrees, 0..90) a character walks up,
    /// while it runs. Errors for a bad angle or an entity that is not a
    /// character.
    pub fn set_character_max_slope(&mut self, id: EntityId, degrees: f32) -> EngineResult<()> {
        self.physics.set_character_max_slope(id, degrees)
    }

    pub fn remove_character(&mut self, id: EntityId) {
        self.physics.remove_character(id);
    }

    pub fn is_character(&self, id: EntityId) -> bool {
        self.physics.is_character(id)
    }

    /// How many characters there are.
    pub fn character_count(&self) -> usize {
        self.physics.character_ids().len()
    }

    /// Walk at `velocity` m/s until told otherwise: call it every frame with
    /// what the keys say, `Vec3::ZERO` to stop. Only the part along the
    /// ground counts (x and z for an upright character; across its up for
    /// one that follows the gravity field, see [`crate::physics::CharacterUp`]).
    pub fn walk(&mut self, id: EntityId, velocity: impl Into<Vec3>) -> EngineResult<()> {
        self.physics.walk(id, velocity.into())
    }

    /// Jump at `speed` m/s (5 is a person's jump). Only from the ground, at
    /// a swimmer's surface, or off a wall it climbs (a push away from it):
    /// returns whether it jumped.
    pub fn jump(&mut self, id: EntityId, speed: f32) -> EngineResult<bool> {
        self.physics.jump(id, speed)
    }

    /// Let a climbing character go of its wall: it falls (a pull-up onto
    /// a ledge already under way finishes). See [`Climb`].
    pub fn let_go(&mut self, id: EntityId) -> EngineResult<()> {
        self.physics.let_go(id)
    }

    /// What a character that [`crate::physics::Character::floats`] does
    /// while nothing pulls on it: thrust, turn, hold on, use its boots.
    /// Call it every frame, beside `walk` (which counts on its feet).
    pub fn float_move(
        &mut self,
        id: EntityId,
        wish: crate::physics::FloatMove,
    ) -> EngineResult<()> {
        self.physics.float_move(id, wish)
    }

    /// Push a floating character off what is in reach behind it, towards
    /// `direction` at up to `speed` m/s (at most
    /// [`crate::physics::Float::push_speed`]). A loose body it pushes against
    /// goes the other way. Returns whether there was something to push
    /// against; also lets go and frees the boots.
    pub fn push_off(
        &mut self,
        id: EntityId,
        direction: impl Into<Vec3>,
        speed: f32,
    ) -> EngineResult<bool> {
        self.physics.push_off(id, direction.into(), speed)
    }

    /// Turn a floating character at once (a start, a new place); while it
    /// moves use [`crate::physics::FloatMove::facing`].
    pub fn set_attitude(&mut self, id: EntityId, attitude: glam::Quat) -> EngineResult<()> {
        self.physics.set_attitude(id, attitude)
    }

    /// Add to a character's own motion: a push off a wall while drifting,
    /// a blast, the drag of something pulling it. Grounded characters keep
    /// only the part that leaves the ground.
    pub fn push_character(
        &mut self,
        id: EntityId,
        velocity_change: impl Into<Vec3>,
    ) -> EngineResult<()> {
        self.physics.push_character(id, velocity_change.into())
    }

    /// What a character was made with ([`World::add_character`]). `None`
    /// when the entity is not one. To notice that another part of the game
    /// made it anew.
    pub fn character_spec(&self, id: EntityId) -> Option<crate::physics::Character> {
        self.physics.character_spec(id)
    }

    /// What a character did in the last physics step: on the ground,
    /// sliding, its real velocity and where its feet are.
    pub fn character(&self, id: EntityId) -> Option<crate::physics::CharacterState> {
        self.physics.character_state(id)
    }

    /// The kinematic body carrying this walker in the last physics step.
    /// Static ground, airborne characters and removed supports return None.
    pub fn character_platform(&self, id: EntityId) -> Option<EntityId> {
        self.physics
            .character_platform(id)
            .map(|(platform, _)| platform)
    }

    /// Velocity contributed by the platform at this character's feet, or
    /// zero off a platform. Subtract it from the world velocity for gait.
    pub fn character_platform_velocity(&self, id: EntityId) -> Vec3 {
        self.physics.carried_at(id)
    }

    /// The land that moves ([`Self::set_land_place`]) and takes this character
    /// along: it stands or climbs there, or leaps, falls or swims within the
    /// land's reach. None on one that lies still.
    pub fn character_land(&self, id: EntityId) -> Option<crate::lands::LandId> {
        self.physics.character_land(id)
    }

    // ---- Triggers and shape queries ----

    /// Give an entity (a mesh, a pivot, anything with a place) an invisible
    /// trigger zone that follows it. Read who went in and out with
    /// [`Self::take_trigger_events`], or who is inside with
    /// [`Self::in_trigger`]. Replaces a trigger the entity already has; it
    /// goes away when the entity is despawned.
    ///
    /// ```ignore
    /// let pad = world.spawn_trigger(Place::new(0.0, 1.0, 5.0), Trigger::cuboid((1.0, 1.0, 1.0)))?;
    /// for e in world.take_trigger_events() {
    ///     if e.trigger == pad && e.entered { /* something stepped on the pad */ }
    /// }
    /// ```
    pub fn add_trigger(
        &mut self,
        id: EntityId,
        trigger: crate::physics::Trigger,
    ) -> EngineResult<()> {
        let m = self.world_transform(id)?;
        self.physics.add_trigger(id, &trigger, m)
    }

    /// A new invisible entity at `place` carrying a trigger zone (a pivot:
    /// move it with [`Self::set_place`], hang it on things with
    /// [`Self::attach`]).
    pub fn spawn_trigger(
        &mut self,
        place: Place,
        trigger: crate::physics::Trigger,
    ) -> EngineResult<EntityId> {
        trigger.validate()?;
        let id = self.spawn_pivot(place);
        self.add_trigger(id, trigger)?;
        Ok(id)
    }

    pub fn remove_trigger(&mut self, id: EntityId) {
        self.physics.remove_trigger(id);
    }

    pub fn has_trigger(&self, id: EntityId) -> bool {
        self.physics.has_trigger(id)
    }

    /// How many trigger zones there are.
    pub fn trigger_count(&self) -> usize {
        self.physics.trigger_count()
    }

    /// Bodies inside a trigger after the last physics step, in id order.
    pub fn in_trigger(&self, trigger: EntityId) -> Vec<EntityId> {
        self.physics.in_trigger(trigger)
    }

    /// Everything that went into or came out of a trigger since the last
    /// call, in the order it happened. Call it every frame.
    pub fn take_trigger_events(&mut self) -> Vec<crate::physics::TriggerEvent> {
        self.physics.take_trigger_events()
    }

    /// Entities with a body (or a ragdoll) touching a sphere, in id order.
    /// Triggers and the ground are left out. Sees bodies as of the last
    /// physics step.
    pub fn overlap_sphere(&self, center: impl Into<Vec3>, radius: f32) -> Vec<EntityId> {
        let c = center.into();
        if !c.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return Vec::new();
        }
        self.physics.overlap_ball(c, radius)
    }

    /// Entities with a body touching an axis-aligned box, in id order.
    pub fn overlap_box(
        &self,
        center: impl Into<Vec3>,
        half_extents: impl Into<Vec3>,
    ) -> Vec<EntityId> {
        let (c, h) = (center.into(), half_extents.into());
        if !c.is_finite() || !h.is_finite() || h.min_element() <= 0.0 {
            return Vec::new();
        }
        self.physics.overlap_box(c, h, glam::Quat::IDENTITY)
    }

    /// Sweep a ball of `radius` from `origin` along `direction`: the first
    /// body or ground it touches within `max_distance`. A fat ray, for
    /// thrown things, "can I fit through here" and aiming help.
    /// `distance` is how far the ball's centre got; `point` is where it
    /// touched. Height and voxel ground count as locally flat.
    pub fn cast_sphere(
        &self,
        origin: impl Into<Vec3>,
        direction: impl Into<Vec3>,
        radius: f32,
        max_distance: f32,
    ) -> Option<crate::physics::RayHit> {
        self.cast_sphere_ignoring(origin, direction, radius, max_distance, None)
    }

    /// [`Self::cast_sphere`] that passes through one entity's body or
    /// character: a cast from the player's head does not hit the player.
    pub fn cast_sphere_ignoring(
        &self,
        origin: impl Into<Vec3>,
        direction: impl Into<Vec3>,
        radius: f32,
        max_distance: f32,
        ignore: impl Into<Option<EntityId>>,
    ) -> Option<crate::physics::RayHit> {
        let ignore = ignore.into();
        let (origin, dir) = (origin.into(), direction.into().try_normalize()?);
        if !origin.is_finite()
            || !max_distance.is_finite()
            || max_distance <= 0.0
            || !radius.is_finite()
            || radius <= 0.0
        {
            return None;
        }
        self.along_sight(origin, dir, max_distance, |origin, dir, max_distance| {
            let body = self
                .physics
                .cast_ball(origin, dir, radius, max_distance, ignore);
            // The ground: a ray from the centre, pulled back by how far the
            // ball reaches towards the surface along the ray.
            let ground = self
                .ground_ray(origin, dir, max_distance + radius * 8.0)
                .and_then(|g| {
                    let facing = (-dir.dot(g.normal)).max(0.125);
                    let distance = (g.distance - radius / facing).max(0.0);
                    (distance <= max_distance).then(|| crate::physics::RayHit {
                        point: origin + dir * distance - g.normal * radius,
                        distance,
                        ..g
                    })
                });
            match (body, ground) {
                (Some(b), Some(g)) if g.distance < b.distance => Some(g),
                (Some(b), _) => Some(b),
                (None, g) => g,
            }
        })
    }

    pub fn physics_settings(&self) -> crate::physics::PhysicsSettings {
        self.physics.settings()
    }

    pub fn set_physics_settings(
        &mut self,
        settings: crate::physics::PhysicsSettings,
    ) -> EngineResult<()> {
        settings.validate()?;
        self.physics.set_settings(settings);
        Ok(())
    }

    /// Let the game decide which way and how hard each body falls. From
    /// the next physics step on, every moving dynamic body, ragdoll part
    /// and character asks `field` for its acceleration (m/s², zero allowed)
    /// instead of using [`PhysicsSettings::gravity`](crate::physics::PhysicsSettings::gravity).
    /// `None` goes back to that global gravity.
    ///
    /// Replace the field whenever its sources change (it is cheap: an `Arc`
    /// of the game's own snapshot). A sleeping body wakes when the
    /// acceleration at its place changes. Characters stand upright in y and
    /// follow the field's vertical part unless made with
    /// [`CharacterUp::field`](crate::physics::CharacterUp::field); water stays level in y and
    /// lifts bodies against the field's downward part.
    ///
    /// ```ignore
    /// // Everything falls towards a small planet at the origin.
    /// world.set_gravity_field(Some(std::sync::Arc::new(|p: &FieldProbe| {
    ///     -p.position.normalize_or_zero() * 9.81
    /// })));
    /// ```
    pub fn set_gravity_field(&mut self, field: Option<crate::physics::SharedField>) {
        self.physics.set_gravity_field(field);
    }

    /// Whether a gravity field (not the global gravity) moves bodies.
    pub fn has_gravity_field(&self) -> bool {
        self.physics.has_gravity_field()
    }

    /// Bodies in the world, and how many of them are moving (not asleep).
    pub fn body_count(&self) -> (usize, usize) {
        (self.physics.body_count(), self.physics.awake_count())
    }

    /// Step physics. The engine calls this every frame.
    pub fn tick_physics(&mut self, dt: f32) {
        self.hold_vehicles();
        for id in self.physics.trigger_ids() {
            let m = self.world_transform(id).ok();
            self.physics.move_trigger(id, m);
        }
        for id in self.physics.character_ids() {
            let feet = self.world_transform(id).ok().map(|m| m.w_axis.truncate());
            self.physics.sync_character(id, feet);
        }
        let field = self.height_field.as_ref();
        let height = |x: f32, z: f32| field.map_or(0.0, |f| f.height_at(x, z));
        let (own, still, sim, stream) = (
            self.water_level.as_ref(),
            &self.still_waters,
            self.water.as_ref(),
            self.stream.as_deref(),
        );
        let depth = self.water_depth.as_ref();
        // Along the character's up. Water with a level lies flat on +y, so
        // only who stands upright is in it.
        let water_level = |p: Vec3, up: Vec3| match depth {
            Some(d) => d.at(p).map(|deep| p.dot(up) + deep),
            None if up.y > 0.999 => world_terrain::water_surface(own, still, sim, stream, p),
            None => None,
        };
        let water_current = |p: Vec3| match depth {
            Some(_) => Vec3::ZERO,
            None => world_terrain::water_current(own, still, sim, p),
        };
        let around = crate::physics::Surroundings {
            voxels: self.voxel_terrain.as_ref(),
            lands: &self.lands,
            heights: field.map(|f| (f as *const _ as usize, &height as crate::physics::HeightFn)),
            water: self.water.as_ref(),
            fluids: &self.fluids.list,
            solids: Some(&self.solids),
            water_level: Some(&water_level),
            water_current: Some(&water_current),
        };
        let (entities, pivots) = (&self.entities, &self.hierarchy.pivots);
        let impacts_before = self.physics.pending_impacts().len();
        let result = self.physics.tick(dt, &around, |id| {
            let drawn = entities.get(&id).map(|e| e.transform);
            drawn.or_else(|| pivots.get(&id).copied())
        });
        if let Some(water) = self.water.as_mut() {
            for s in &result.splashes {
                water.disturb(s.at, 1.5, (s.speed * 0.3).min(4.0));
            }
            // Swimmers and waders push the water aside as they go: a small
            // push now and then (each stroke, as it were), so the wake is
            // rings and a little foam, not a churned pool.
            self.wake_s += dt;
            if self.wake_s >= WAKE_EVERY_S {
                self.wake_s = 0.0;
                for id in self.physics.character_ids() {
                    let Some(c) = self.physics.character_state(id) else {
                        continue;
                    };
                    // (Who only drifts with a river pushes nothing aside.)
                    let own = c.velocity - c.carried;
                    let flat = Vec3::new(own.x, 0.0, own.z);
                    let speed = flat.length();
                    if c.water_depth < WAKE_DEPTH_M || speed < WAKE_MPS || c.climbing || c.mantling
                    {
                        continue;
                    }
                    let ahead = flat / speed * 0.4;
                    let surface = c.feet.y + c.water_depth;
                    water.disturb(
                        Vec3::new(c.feet.x + ahead.x, surface - 0.2, c.feet.z + ahead.z),
                        WAKE_RADIUS_M,
                        (speed * 0.12).min(WAKE_MAX_MPS),
                    );
                }
            }
        }
        if self.audio.auto_sounds {
            let splashes: Vec<(Vec3, f32)> =
                result.splashes.iter().map(|s| (s.at, s.speed)).collect();
            self.sound_splashes(&splashes);
            let pending = self.physics.pending_impacts();
            let new = pending.get(impacts_before..).unwrap_or(pending).to_vec();
            self.sound_impacts(&new, dt);
        }
        self.move_lands(result.lands);
        for (id, m) in result.moved {
            if let Some(e) = self.entities.get_mut(&id) {
                e.transform = m;
                e.bump_xform();
                self.touch(id);
                self.hierarchy.mark_moved(id);
            }
        }
        for (id, dy) in result.sink {
            if let Some(e) = self.entities.get_mut(&id) {
                e.transform.w_axis.y -= dy;
                e.bump_xform();
                self.touch(id);
                self.hierarchy.mark_moved(id);
            }
        }
        for (id, turned) in result.attitudes {
            if let Some(m) = self.matrix_of(id) {
                let (scale, _, at) = m.to_scale_rotation_translation();
                let m = Mat4::from_scale_rotation_translation(scale, turned, at);
                if self.write_matrix(id, m).is_ok() {
                    if self.hierarchy.children.contains_key(&id) {
                        let _ = self.update_subtree(id);
                    } else {
                        self.hierarchy.mark_moved(id);
                    }
                }
            }
        }
        self.turn_wheels();
        self.carry_camera();
        for (id, feet) in result.characters {
            if let Some(mut m) = self.matrix_of(id) {
                m.w_axis = feet.extend(1.0);
                if self.write_matrix(id, m).is_ok() {
                    if self.hierarchy.children.contains_key(&id) {
                        let _ = self.update_subtree(id);
                    } else {
                        self.hierarchy.mark_moved(id);
                    }
                }
            }
        }
        for id in result.expired {
            self.despawn(id);
        }
        self.tick_fluids(dt);
    }

    /// A vehicle faster than the land loads waits at its edge and then goes
    /// on as it went: without ground under it, it would fall out of the world.
    fn hold_vehicles(&mut self) {
        let flat = self.stream.as_ref().filter(|s| s.round_place().is_none());
        let land = flat.filter(|_| self.voxel_terrain.is_some());
        self.physics
            .hold_vehicles(|p| land.is_none_or(|s| s.block_ready_at(p)));
    }

    /// The camera was just set by where `on` is now, which physics moves
    /// after the game's own frame. It goes along then: otherwise the frame
    /// shows it one step behind, and each late frame as a jerk.
    pub(crate) fn ride_camera(&mut self, on: EntityId, turns: bool) -> EngineResult<()> {
        let (was, eye) = (self.world_transform(on)?, self.camera.eye());
        self.camera_ride = Some(CameraRide {
            on,
            was,
            eye,
            turns,
        });
        Ok(())
    }

    fn carry_camera(&mut self) {
        let Some(ride) = self.camera_ride.take() else {
            return;
        };
        let Ok(now) = self.world_transform(ride.on) else {
            return;
        };
        let (eye, ahead) = (self.camera.eye(), self.camera.target() - self.camera.eye());
        if eye != ride.eye || now == ride.was {
            return;
        }
        let (from, to) = (ride.was.w_axis.truncate(), now.w_axis.truncate());
        if ride.turns {
            let turn = |m: Mat4| m.to_scale_rotation_translation().1;
            let turned = turn(now) * turn(ride.was).inverse();
            let eye = to + turned * (eye - from);
            self.look_at_up(eye, eye + turned * ahead, turned * self.camera.up());
        } else {
            let eye = eye + (to - from);
            self.look_at_up(eye, eye + ahead, self.camera.up());
        }
    }
}
