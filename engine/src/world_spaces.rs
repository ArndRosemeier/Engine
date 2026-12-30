//! Collision actors, spaces and portals.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::portal::{DoorSide, Doorways};

impl World {
    /// Static obstacles actors slide against.
    pub fn collision(&self) -> &CollisionWorld {
        &self.collision
    }

    pub fn collision_mut(&mut self) -> &mut CollisionWorld {
        &mut self.collision
    }

    /// Slide `from` by `(dx, dz)` using `body`. Collision-off bodies translate.
    /// Only colliders in [`Self::living_in`] that overlap the actor vertically
    /// participate.
    pub fn move_actor(&self, body: &ActorBody, feet: GlobalPosition, dx: f64, dz: f64) -> GlobalXZ {
        self.collision
            .move_in(self.live_space, body, feet.horizontal(), dx, dz, feet.y)
    }

    /// Sweep a vertical actor capsule through finite walls, floors, and ceilings.
    ///
    /// `from` is the actor's feet. The caller owns gravity and velocity.
    pub fn move_actor_3d(
        &self,
        body: &ActorBody,
        from: GlobalPosition,
        dx: f64,
        dy: f64,
        dz: f64,
    ) -> ActorMove {
        self.collision
            .move_3d_in(self.live_space, body, from, dx, dy, dz)
    }

    /// Intern a disconnected space. Does not change where new entities spawn;
    /// call [`Self::in_space`] or [`Self::spawn_in`] for that.
    pub fn space(&mut self, name: impl Into<String>) -> EngineResult<SpaceId> {
        let name = name.into();
        if name.is_empty() {
            return Err(EngineError::InvalidValue(
                "space name must not be empty".into(),
            ));
        }
        if let Some(&id) = self.space_by_name.get(&name) {
            return Ok(id);
        }
        let id = SpaceId::from_raw(self.next_space_id);
        self.next_space_id = self
            .next_space_id
            .checked_add(1)
            .expect("space id overflow");
        self.space_by_name.insert(name, id);
        Ok(id)
    }

    /// Subsequent [`Self::spawn`] / [`Self::place`] calls go into `space`.
    pub fn in_space(&mut self, space: SpaceId) -> EngineResult<()> {
        self.require_space(space)?;
        self.spawn_space = space;
        Ok(())
    }

    /// Which space the main camera is standing in.
    pub fn live_in(&mut self, space: SpaceId) -> EngineResult<()> {
        self.require_space(space)?;
        if self.live_space != space {
            self.live_space = space;
            self.travel_prev = None;
        }
        Ok(())
    }

    pub fn living_in(&self) -> SpaceId {
        self.live_space
    }

    pub fn spawning_in(&self) -> SpaceId {
        self.spawn_space
    }

    /// Sky and clipmap belong to the default outdoor space, and to any named
    /// space that opted in with [`Self::set_space_draws_environment`].
    pub fn space_draws_environment(&self, space: SpaceId) -> bool {
        space == SpaceId::DEFAULT || self.environment_spaces.contains(&space)
    }

    /// The spaces besides the default one that draw the environment.
    pub(crate) fn environment_spaces(&self) -> impl Iterator<Item = SpaceId> + '_ {
        self.environment_spaces.iter().copied()
    }

    /// Let a named space draw the outdoor sky and clipmap, or take that back.
    ///
    /// The default space always draws the environment. Asking to disable it is
    /// a caller bug, not a silent no-op.
    pub fn set_space_draws_environment(&mut self, space: SpaceId, draws: bool) -> EngineResult<()> {
        self.require_space(space)?;
        if space == SpaceId::DEFAULT {
            if draws {
                return Ok(());
            }
            return Err(EngineError::InvalidValue(
                "the default space always draws the outdoor environment".into(),
            ));
        }
        if draws {
            self.environment_spaces.insert(space);
        } else {
            self.environment_spaces.remove(&space);
        }
        Ok(())
    }

    pub(super) fn require_space(&self, space: SpaceId) -> EngineResult<()> {
        if space == SpaceId::DEFAULT || self.space_by_name.values().any(|&id| id == space) {
            return Ok(());
        }
        Err(EngineError::InvalidValue(format!(
            "unknown space {}",
            space.raw()
        )))
    }

    /// Spawn every part of a model (one entity per material) at `place`.
    /// Move them together by giving each the same place.
    pub fn spawn_model(
        &mut self,
        model: &crate::model::ModelScene,
        place: Place,
    ) -> EngineResult<Vec<EntityId>> {
        model
            .parts
            .iter()
            .map(|part| self.place(part.clone(), place))
            .collect()
    }

    /// Spawn a mesh at the origin.
    pub fn spawn(&mut self, mesh: Mesh) -> EntityId {
        self.place(mesh, Place::default())
            .expect("spawn at identity")
    }

    pub fn spawn_in(&mut self, space: SpaceId, mesh: Mesh) -> EngineResult<EntityId> {
        self.require_space(space)?;
        let prev = self.spawn_space;
        self.spawn_space = space;
        let id = self.spawn(mesh);
        self.spawn_space = prev;
        Ok(id)
    }

    pub fn place_in(&mut self, space: SpaceId, mesh: Mesh, place: Place) -> EngineResult<EntityId> {
        self.require_space(space)?;
        let prev = self.spawn_space;
        self.spawn_space = space;
        let id = self.place(mesh, place);
        self.spawn_space = prev;
        id
    }

    pub fn set_space(&mut self, id: EntityId, space: SpaceId) -> EngineResult<()> {
        self.require_space(space)?;
        if let Some(e) = self.entities.get_mut(&id) {
            if e.space != space {
                e.space = space;
                self.bump_render_epoch();
            }
            return Ok(());
        }
        if let Some(e) = self.animated.get_mut(&id) {
            e.space = space;
            return Ok(());
        }
        Err(EngineError::UnknownEntity)
    }

    /// Two openings become the same portal. Both meshes should face their own
    /// space (`+Z` local). Looking through shows the other space; walking
    /// through teleports when [`PortalSettings::teleport`] is true.
    pub fn create_portal(
        &mut self,
        a: EntityId,
        b: EntityId,
        settings: PortalSettings,
    ) -> EngineResult<PortalId> {
        self.validate_portal_sides(a, b)?;
        let id = PortalId::from_raw(self.next_portal_id);
        self.next_portal_id = self
            .next_portal_id
            .checked_add(1)
            .expect("portal id overflow");
        self.portals.push(Portal {
            id,
            sides: [a, b],
            teleport: settings.teleport,
            enabled: true,
        });
        self.bump_render_epoch();
        Ok(id)
    }

    /// Toggle whether [`Self::travel`] crosses this portal.
    pub fn set_portal_teleport(&mut self, id: PortalId, teleport: bool) -> EngineResult<()> {
        let portal = self
            .portals
            .iter_mut()
            .find(|p| p.id == id)
            .ok_or_else(|| EngineError::InvalidValue(format!("unknown portal {id:?}")))?;
        portal.teleport = teleport;
        Ok(())
    }

    /// Remove a portal by id. The opening entities stay in the world.
    pub fn destroy_portal(&mut self, id: PortalId) -> EngineResult<()> {
        let before = self.portals.len();
        self.portals.retain(|p| p.id != id);
        if self.portals.len() == before {
            return Err(EngineError::InvalidValue(format!("unknown portal {id:?}")));
        }
        self.bump_render_epoch();
        Ok(())
    }

    /// Open or shut a portal's view (and its crossing). Cheap enough to do
    /// every cast: the openings stay what they are (holes, never drawn as
    /// meshes), so the renderer's lists need no rebuild; link the openings
    /// you need once with [`Self::create_portal`] and switch them here.
    pub fn set_portal_enabled(&mut self, id: PortalId, enabled: bool) -> EngineResult<()> {
        let portal = self
            .portals
            .iter_mut()
            .find(|p| p.id == id)
            .ok_or_else(|| EngineError::InvalidValue(format!("unknown portal {id:?}")))?;
        portal.set_enabled(enabled);
        Ok(())
    }

    pub fn portal_recursion(&self) -> u8 {
        self.portal_recursion
    }

    pub fn set_portal_recursion(&mut self, depth: u8) {
        if depth == 0 {
            panic!("portal recursion depth must be at least 1");
        }
        self.portal_recursion = depth;
    }

    /// Draw an opening's far side only while it is within `distance`
    /// metres (measured to the nearest point of the opening, from the
    /// camera or from [`Self::set_portal_view_from`]); `None` draws it at
    /// any distance (the default). Farther away the opening shows its own
    /// colour (its points' colour, see [`crate::mesh::Mesh::opening_colour`]),
    /// in the air like everything else, and costs no more than a wall;
    /// over the last [`crate::portal::PORTAL_VIEW_FADE_M`] the view fades into
    /// it. A view through a doorway is a second scene drawn behind it, so
    /// the saving is most of that scene for every doorway out of reach.
    /// The far side then also loads only within the distance plus
    /// [`crate::portal::FAR_VIEW_LEAD_M`] (see [`Self::far_view_pull_m`]).
    pub fn set_portal_view_distance(&mut self, distance: Option<f32>) -> EngineResult<()> {
        if let Some(d) = distance {
            if !d.is_finite() || d <= 0.0 {
                return Err(EngineError::InvalidValue(format!(
                    "portal view distance must be finite and above 0, got {d}"
                )));
            }
        }
        self.portal_view_distance = distance;
        Ok(())
    }

    /// See [`Self::set_portal_view_distance`].
    pub fn portal_view_distance(&self) -> Option<f32> {
        self.portal_view_distance
    }

    /// Measure the portal view distance from this point (the player, so a
    /// follow camera's zoom changes nothing) instead of the camera; `None`
    /// goes back to the camera. Views through a doorway seen through
    /// another doorway measure from their own eye.
    pub fn set_portal_view_from(&mut self, from: Option<Vec3>) -> EngineResult<()> {
        if let Some(p) = from {
            if !p.is_finite() {
                return Err(EngineError::InvalidValue(format!(
                    "portal view point {p} is not finite"
                )));
            }
        }
        self.portal_view_from = from;
        Ok(())
    }

    /// See [`Self::set_portal_view_from`].
    pub fn portal_view_from(&self) -> Option<Vec3> {
        self.portal_view_from
    }

    /// How near an open portal must be for its far side to load (an eye
    /// lent in [`Self::far_views`]): [`FAR_VIEW_PULL_M`], or with a portal
    /// view distance that distance plus [`crate::portal::FAR_VIEW_LEAD_M`].
    /// A game that loads far ends itself uses the same reach.
    pub fn far_view_pull_m(&self) -> f32 {
        match self.portal_view_distance {
            Some(d) => (d + crate::portal::FAR_VIEW_LEAD_M).min(FAR_VIEW_PULL_M),
            None => FAR_VIEW_PULL_M,
        }
    }

    pub(super) fn validate_portal_sides(&self, a: EntityId, b: EntityId) -> EngineResult<()> {
        if a == b {
            return Err(EngineError::InvalidValue(
                "a portal cannot link an opening to itself".into(),
            ));
        }
        let plane_a = self.portal_plane(a)?;
        let plane_b = self.portal_plane(b)?;
        if plane_a.half_width <= 0.0 || plane_a.half_height <= 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "entity {a} has no XY extent to use as an opening"
            )));
        }
        if plane_b.half_width <= 0.0 || plane_b.half_height <= 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "entity {b} has no XY extent to use as an opening"
            )));
        }
        if self.is_portal_surface(a) || self.is_portal_surface(b) {
            return Err(EngineError::InvalidValue(
                "opening is already part of a portal".into(),
            ));
        }
        Ok(())
    }

    pub fn portals(&self) -> &[Portal] {
        &self.portals
    }

    /// Places the camera should be ready to see from besides its own eye,
    /// in the default space: where a portal is about to open, say. A
    /// streamed world loads its land (and solid ground) around them too,
    /// models keep their detail for them and the voxel ground is meshed
    /// finely there. At most [`MAX_FAR_VIEWS`]; an empty list clears them.
    ///
    /// Open portals add their own: an opening within [`Self::far_view_pull_m`]
    /// (at most [`FAR_VIEW_PULL_M`]) of the camera, which the camera is in
    /// front of, adds the eye it lends
    /// the view through it. So a portal needs no call; set far views to
    /// load a destination before its portal opens (during a spell's cast).
    pub fn set_far_views(&mut self, points: &[Vec3]) -> EngineResult<()> {
        if points.len() > MAX_FAR_VIEWS {
            return Err(EngineError::InvalidValue(format!(
                "{} far views; at most {MAX_FAR_VIEWS}",
                points.len()
            )));
        }
        if let Some(p) = points.iter().find(|p| !p.is_finite()) {
            return Err(EngineError::InvalidValue(format!(
                "far view {p} is not a finite point"
            )));
        }
        self.far_views = points.to_vec();
        Ok(())
    }

    /// Every place the camera can see from this frame besides its own eye:
    /// the far views set with [`Self::set_far_views`], then the eyes lent
    /// by nearby open portals. Each comes with the space it looks into.
    pub fn far_views(&self) -> Vec<(Vec3, SpaceId)> {
        let mut out: Vec<(Vec3, SpaceId)> = self
            .far_views
            .iter()
            .map(|p| (*p, SpaceId::DEFAULT))
            .collect();
        let eye = self.camera.eye();
        if !eye.is_finite() {
            return out;
        }
        let live = self.live_space;
        let pull = self.far_view_pull_m();
        let from = self.portal_view_from.unwrap_or(eye);
        let screen = self.screen_view_portal();
        for portal in &self.portals {
            // A screen view's doorway hangs at the camera: nothing to stream.
            if Some(portal.id()) == screen {
                continue;
            }
            let (Some(a), Some(b)) = (
                self.entities.get(&portal.a()),
                self.entities.get(&portal.b()),
            ) else {
                continue;
            };
            for (src, dst) in portal.directions(a.space, b.space, live) {
                let Ok(plane) = self.portal_plane(src) else {
                    continue;
                };
                if plane.signed_distance(eye) <= -crate::portal::PORTAL_VISIBILITY_PLANE_EPS
                    || plane.distance_to(from) > pull
                {
                    continue;
                }
                let dst_e = if dst == portal.a() { a } else { b };
                let virt = crate::portal::portal_matrix(plane.transform, dst_e.transform)
                    .transform_point3(eye);
                if !virt.is_finite() || (dst_e.space == live && virt.distance(eye) < FAR_VIEW_MIN_M)
                {
                    continue;
                }
                out.push((virt, dst_e.space));
            }
        }
        out
    }

    /// The far views that look into `space`, as points.
    pub(crate) fn far_views_in(&self, space: SpaceId) -> Vec<Vec3> {
        self.far_views()
            .into_iter()
            .filter(|(_, s)| *s == space)
            .map(|(p, _)| p)
            .collect()
    }

    /// The camera the scene is drawn from: the game's own, kept a small
    /// step back from the opening when it looks through a portal from very
    /// close, so the doorway's stencil stays past the near plane.
    pub(crate) fn main_scene_camera(&self) -> Camera {
        let camera = self.camera();
        let look = camera.target() - camera.eye();
        if look.length_squared() <= 0.0 {
            return camera.clone();
        }
        let live = self.living_in();
        let portals = self
            .visible_portals(camera.eye(), look, live)
            .expect("portal visibility invariants must hold while rendering");
        let Some(visible) = portals.first() else {
            return camera.clone();
        };
        let plane = self
            .portal_plane(visible.src)
            .expect("visible portal source must retain its validated plane");
        crate::portal::portal_render_camera(camera, plane)
    }

    /// All openings in `live` the camera is facing, nearest first.
    pub(crate) fn visible_portals(
        &self,
        eye: Vec3,
        look: Vec3,
        live: SpaceId,
    ) -> EngineResult<Vec<VisiblePortal>> {
        self.visible_portals_past(eye, look, live, None)
    }

    /// [`Self::visible_portals`] for a view that came out of an opening
    /// (`entry`: its centre and outward normal), see
    /// [`Doorways::visible_past`]. The drawing code asks its frame's own
    /// doorway list instead.
    pub(crate) fn visible_portals_past(
        &self,
        eye: Vec3,
        look: Vec3,
        live: SpaceId,
        entry: Option<(Vec3, Vec3)>,
    ) -> EngineResult<Vec<VisiblePortal>> {
        let mut doors = Doorways::default();
        self.doorways_into(&mut doors);
        doors.visible_past(eye, look, live, entry)
    }

    /// Every portal with where its openings stand now, into `out`.
    pub(crate) fn doorways_into(&self, out: &mut Doorways) {
        out.clear();
        for portal in &self.portals {
            let sides = match (portal.is_enabled(), self.door_side(portal.a())) {
                (true, Some(a)) => self.door_side(portal.b()).map(|b| [a, b]),
                _ => None,
            };
            out.push(*portal, sides);
        }
    }

    /// An entity as the opening of a doorway.
    fn door_side(&self, id: EntityId) -> Option<DoorSide> {
        let e = self.entities.get(&id)?;
        let half_size = match &e.released {
            _ if e.instanced => (0.0, 0.0),
            Some(r) if r.lo.x <= r.hi.x => (
                r.lo.x.abs().max(r.hi.x.abs()),
                r.lo.y.abs().max(r.hi.y.abs()),
            ),
            Some(_) => (0.0, 0.0),
            None => opening_extents(&e.mesh),
        };
        Some(DoorSide {
            id,
            space: e.space,
            transform: e.transform,
            half_size,
            instanced: e.instanced,
        })
    }

    /// Whether this entity is portal stencil geometry, enabled or disabled.
    /// Disabled portals must remain excluded from ordinary mesh rendering.
    pub fn is_portal_surface(&self, id: EntityId) -> bool {
        self.portals.iter().any(|p| p.a() == id || p.b() == id)
    }

    pub(crate) fn portal_plane(&self, id: EntityId) -> EngineResult<PortalPlane> {
        self.door_side(id)
            .ok_or(EngineError::UnknownEntity)?
            .plane()
    }

    /// If `position` crossed an opening this frame, move it to the other side
    /// and switch [`Self::living_in`]. Call before the camera helper.
    ///
    /// Returns the space you entered. For somebody who may stand on a wall or
    /// goes through an opening in one: [`Self::travel_upright`].
    pub fn travel(&mut self, position: &mut Vec3, yaw_degrees: &mut f32) -> Option<SpaceId> {
        if !yaw_degrees.is_finite() {
            panic!("travel yaw must be finite, got {yaw_degrees}");
        }
        let (space, src, dst) = self.travel_through(position)?;
        *yaw_degrees = teleport_yaw(*yaw_degrees, src, dst);
        Some(space)
    }

    /// [`Self::travel`] for openings at any angle, on a wall, a ceiling or a
    /// moon, whose lower edge is on the ground. `feet`, `up` and `yaw_degrees`
    /// say how the traveller stands ([`crate::walk_surface::standing`]) and
    /// become how they come out: as upright before the far opening as they
    /// were before the near one, and a hand's breadth clear of it, so that a
    /// ground that tips them there never takes them back in.
    pub fn travel_upright(
        &mut self,
        feet: &mut Vec3,
        up: &mut Vec3,
        yaw_degrees: &mut f32,
    ) -> Option<SpaceId> {
        if !(yaw_degrees.is_finite() && up.is_finite()) {
            panic!("travel up and yaw must be finite, got {up} and {yaw_degrees}");
        }
        // Low over the feet: that hardly moves when they tip over.
        const OVER_FEET: f32 = 0.25;
        const CLEAR: f32 = 0.12;
        let ahead = crate::walk_surface::standing(*up, *yaw_degrees) * Vec3::Z;
        let mut at = *feet + *up * OVER_FEET;
        let (space, src, dst) = self.travel_through(&mut at)?;
        let front = dst.transform_vector3(Vec3::Z).normalize_or(Vec3::Z);
        at += front * (CLEAR - (at - dst.w_axis.truncate()).dot(front)).max(0.0);
        self.travel_prev = Some((space, at));
        let through = crate::portal::portal_matrix(src, dst);
        *up = through.transform_vector3(*up).normalize_or(Vec3::Y);
        *yaw_degrees = crate::walk_surface::heading_of(*up, through.transform_vector3(ahead));
        *feet = at - *up * OVER_FEET;
        Some(space)
    }

    /// Whoever crossed an opening this frame is moved: the space they are in
    /// now, and how the opening they went into and the other one stand.
    fn travel_through(&mut self, position: &mut Vec3) -> Option<(SpaceId, Mat4, Mat4)> {
        if !position.is_finite() {
            panic!("travel position must be finite, got {position}");
        }
        let live = self.live_space;
        let prev = match self.travel_prev {
            Some((space, p)) if space == live => p,
            _ => {
                self.travel_prev = Some((live, *position));
                return None;
            }
        };
        let links: Vec<Portal> = self.portals.clone();
        for portal in links {
            if !portal.is_enabled() || !portal.teleport {
                continue;
            }
            let a_space = self.entities.get(&portal.a()).map(|e| e.space);
            let b_space = self.entities.get(&portal.b()).map(|e| e.space);
            let (Some(a_space), Some(b_space)) = (a_space, b_space) else {
                continue;
            };
            for (src, dst) in portal.directions(a_space, b_space, live) {
                if self.travel_gate == Some(dst) {
                    continue;
                }
                let src_plane = self
                    .portal_plane(src)
                    .expect("linked opening still has a plane");
                if !segment_crosses_opening(prev, *position, src_plane) {
                    continue;
                }
                let dst_e = self
                    .entities
                    .get(&dst)
                    .expect("linked opening still exists");
                let t_src = src_plane.transform;
                let t_dst = dst_e.transform;
                *position = crate::portal::portal_matrix(t_src, t_dst).transform_point3(*position);
                if dst_e.space != live {
                    let dst_plane = self
                        .portal_plane(dst)
                        .expect("linked opening still has a plane");
                    *position += dst_plane.normal * crate::portal::PORTAL_TELEPORT_SETBACK;
                }
                self.live_space = dst_e.space;
                self.travel_prev = Some((self.live_space, *position));
                self.travel_gate = Some(dst);
                return Some((self.live_space, t_src, t_dst));
            }
        }
        self.travel_gate = None;
        self.travel_prev = Some((live, *position));
        None
    }
}
