//! Rooms and openings on the World: see [`crate::rooms`].

use super::{EntityId, World};
use crate::error::{EngineError, EngineResult};
use crate::rooms::{Opening, OpeningId, Room, RoomId, Spill};
use glam::Vec3;

/// Seconds in which a lamp's light outside its own room comes and goes.
const SPILL_S: f32 = 0.5;

impl World {
    /// Add a room (a box). Put things in it with [`World::set_room`].
    pub fn add_room(&mut self, room: Room) -> EngineResult<RoomId> {
        room.validate()?;
        Ok(self.rooms.add_room(room, None))
    }

    /// Remove a room and its openings. What was in it is drawn as usual.
    pub fn remove_room(&mut self, id: RoomId) {
        self.rooms.remove_room(id);
        self.entity_rooms.retain(|_, r| *r != id);
    }

    /// A room's box. One of an interior ([`crate::interior`]) is in that
    /// interior's own metres.
    pub fn room(&self, id: RoomId) -> Option<&Room> {
        self.rooms.room(id)
    }

    /// The smallest room containing `point`.
    pub fn room_at(&self, point: impl Into<glam::Vec3>) -> Option<RoomId> {
        self.rooms.room_at(point.into())
    }

    /// Add an opening (a door, window or hole), open or closed.
    pub fn add_opening(&mut self, opening: Opening, open: bool) -> EngineResult<OpeningId> {
        self.rooms.add_opening(opening, open)
    }

    /// Open or close an opening (a door swinging, a wall blown out).
    pub fn set_opening_open(&mut self, id: OpeningId, open: bool) -> EngineResult<()> {
        self.rooms.set_open(id, open)
    }

    /// There is a pane in it: one sees through, and sound comes as through a
    /// shut door. (An interior's [`crate::Doorway::window`] has one.)
    pub fn set_opening_glazed(&mut self, id: OpeningId, glazed: bool) {
        self.rooms.set_glazed(id, glazed);
    }

    pub fn remove_opening(&mut self, id: OpeningId) {
        self.rooms.remove_opening(id);
    }

    /// Put an entity (mesh or animated character) in a room, or take it out
    /// (`None`): it is drawn only while the room can be seen.
    pub fn set_room(&mut self, id: EntityId, room: Option<RoomId>) -> EngineResult<()> {
        if !self.entities.contains_key(&id) && !self.animated.contains_key(&id) {
            return Err(EngineError::UnknownEntity);
        }
        let prev = match room {
            Some(r) => {
                if self.rooms.room(r).is_none() {
                    return Err(EngineError::InvalidValue("no such room".into()));
                }
                self.entity_rooms.insert(id, r)
            }
            None => self.entity_rooms.remove(&id),
        };
        if self.rooms.exterior.remove(&id) || prev != room {
            self.rooms.bump_vis_rev();
        }
        Ok(())
    }

    /// Mark outdoor-only scenery. Keep enclosing walls and shared
    /// geometry unassigned, since they are visible from either side.
    pub fn set_exterior(&mut self, id: EntityId, exterior: bool) -> EngineResult<()> {
        if exterior {
            if !self.entities.contains_key(&id) && !self.animated.contains_key(&id) {
                return Err(EngineError::UnknownEntity);
            }
            self.entity_rooms.remove(&id);
            if self.rooms.exterior.insert(id) {
                self.rooms.bump_vis_rev();
            }
        } else if self.rooms.exterior.remove(&id) {
            self.rooms.bump_vis_rev();
        }
        Ok(())
    }

    /// Whether a room can contribute to the last computed camera view.
    pub fn room_visible(&self, id: RoomId) -> bool {
        !self.rooms.enabled
            || !self.rooms.computed
            || self.rooms.visible.get(id.0 as usize) != Some(&false)
    }

    /// Gate a lamp before ranking shadow casters and building light clusters.
    pub fn set_lamp_room(
        &mut self,
        lamp: crate::lamps::LampId,
        room: Option<RoomId>,
    ) -> EngineResult<()> {
        if self.lamp(lamp).is_none() {
            return Err(EngineError::UnknownEntity);
        }
        if let Some(r) = room {
            if self.room(r).is_none() {
                return Err(EngineError::InvalidValue("no such room".into()));
            }
            self.rooms.lamps.insert(lamp, r);
        } else {
            self.rooms.lamps.remove(&lamp);
        }
        Ok(())
    }

    /// Whether a lamp can light something one sees: its room is seen, or its
    /// light falls through open doorways into one that is.
    pub(crate) fn lamp_visible(&self, lamp: crate::lamps::LampId) -> bool {
        let Some(&room) = self.rooms.lamps.get(&lamp) else {
            return true;
        };
        self.room_visible(room)
            || (self.lamp(lamp)).is_some_and(|l| self.rooms.shines_into_view(room, l))
    }

    /// A lamp of a room burns while the room is in view. One without shadows
    /// shines through its walls, so the wall next door would go from lit to
    /// dark in the frame its room leaves the view. What falls outside the room
    /// therefore comes and goes in [`SPILL_S`]; inside it is there at once.
    /// Call after [`Self::update_room_visibility`], `dt` seconds after the last.
    pub(crate) fn step_lamp_spill(&mut self, dt: f32) {
        if self.rooms.lamps.is_empty() {
            self.rooms.spill.clear();
            self.rooms.spilled = false;
            return;
        }
        let mut spill = std::mem::take(&mut self.rooms.spill);
        // (The first picture of all starts as it stays.)
        let fresh = Spill {
            outside: if self.rooms.spilled { 0.0 } else { 1.0 },
            glow: 1.0,
        };
        self.rooms.spilled = true;
        let step = dt.max(0.0) / SPILL_S;
        spill.retain(|id, _| self.rooms.lamps.contains_key(id));
        for id in self.rooms.lamps.keys() {
            if self.lamp_visible(*id) {
                let s = spill.entry(*id).or_insert(fresh);
                // (Back before it was gone: outside it goes on from there.)
                s.outside = (s.outside * s.glow + step).min(1.0);
                s.glow = 1.0;
            } else if let Some(s) = spill.get_mut(id) {
                s.glow -= step;
            }
        }
        spill.retain(|_, s| s.glow > 0.0);
        self.rooms.spill = spill;
    }

    /// The room whose walls hold this lamp's light ([`Room::walled`]), and
    /// how much of it: some, while its light outside comes or goes.
    pub(crate) fn lamp_walls(&self, lamp: crate::lamps::LampId) -> Option<(Room, f32)> {
        let room = self.rooms.room_in_world(*self.rooms.lamps.get(&lamp)?)?;
        // (The light knows walls that stand upright only.)
        let upright = (room.rotation * Vec3::Y).y > 0.999;
        if !upright {
            return None;
        }
        if room.walled {
            let half = room.half + room.light_past;
            return Some((Room { half, ..room }, 1.0));
        }
        let outside = self.rooms.spill.get(&lamp).map_or(1.0, |s| s.outside);
        (outside < 1.0).then_some((room, 1.0 - outside))
    }

    /// Put an entity in the room its origin is in (or none).
    pub fn set_room_by_position(&mut self, id: EntityId) -> EngineResult<Option<RoomId>> {
        let m = self.matrix_of(id).ok_or(EngineError::UnknownEntity)?;
        let room = self.rooms.room_at(m.w_axis.truncate());
        self.set_room(id, room)?;
        Ok(room)
    }

    pub fn room_of(&self, id: EntityId) -> Option<RoomId> {
        self.entity_rooms.get(&id).copied()
    }

    /// Turn indoor culling off (everything in rooms is drawn) or on (default).
    pub fn set_room_culling(&mut self, on: bool) {
        if self.rooms.enabled != on {
            self.rooms.enabled = on;
            self.rooms.bump_vis_rev();
        }
    }

    pub fn room_culling(&self) -> bool {
        self.rooms.enabled
    }

    /// Rooms the camera could see last frame.
    pub fn visible_rooms(&self) -> Vec<RoomId> {
        self.rooms
            .visible
            .iter()
            .enumerate()
            .filter(|(i, v)| **v && self.rooms.rooms[*i].is_some())
            .map(|(i, _)| RoomId(i as u32))
            .collect()
    }

    /// Rooms, openings, and rooms seen last frame.
    pub fn room_count(&self) -> (usize, usize, usize) {
        let (r, o) = self.rooms.count();
        (r, o, self.visible_rooms().len())
    }

    /// Work out which rooms the camera sees (the engine does this before
    /// every frame; call it yourself in a headless world).
    pub fn update_room_visibility(&mut self, aspect: f32) {
        if self.rooms.rooms.is_empty() {
            return;
        }
        let aspect = if aspect.is_finite() && aspect > 0.0 {
            aspect
        } else {
            1.0
        };
        self.rooms.aspect = aspect;
        let vp = self.camera().view_projection(aspect);
        let eye = self.camera().eye();
        let from = self.rooms.room_of_eye(eye);
        let (next, outside_hidden) = self.rooms.traverse(eye, vp, from);
        if !self.rooms.computed
            || self.rooms.visible != next
            || self.rooms.outside_hidden != outside_hidden
        {
            self.rooms.outside_hidden = outside_hidden;
            self.rooms.visible = next;
            self.rooms.computed = true;
            self.rooms.bump_vis_rev();
        }
    }

    /// What the camera's room stands on.
    pub(crate) fn light_rides(&self) -> crate::render::gi::Riding {
        self.rooms.riding()
    }

    /// Monotonic revision of the visible room set and culling state, so GPU
    /// scene tables only rebuild when room visibility actually changes.
    pub(crate) fn room_vis_rev(&self) -> u64 {
        self.rooms.vis_rev()
    }

    pub(crate) fn room_hidden(&self, id: EntityId) -> bool {
        self.hidden_rooms()(id)
    }

    /// What the camera's view leaves out, as two sets (emptied first):
    /// everything unseen, and everything in a room the camera cannot see
    /// into. They hold until [`Self::draw_vis_rev`] changes.
    pub(crate) fn hidden_into(
        &self,
        unseen: &mut crate::fast_map::HashSet<EntityId>,
        in_hidden_rooms: &mut crate::fast_map::HashSet<EntityId>,
    ) {
        unseen.clear();
        unseen.extend(self.unseen.iter().copied());
        in_hidden_rooms.clear();
        if self.rooms.computed && self.rooms.enabled && self.rooms.outside_hidden {
            in_hidden_rooms.extend(&self.rooms.exterior);
        }
        let hidden = self.hidden_rooms();
        in_hidden_rooms.extend(self.entity_rooms.keys().copied().filter(|&id| hidden(id)));
    }

    /// Draw `id` in no pass, or again (`false`): no colour, depth, shadow
    /// or motion. It still moves, collides, triggers and animates, and its
    /// body looks ([`crate::BodyFx`]) still draw: a sword held by a body
    /// under a [`crate::BodyLook::Veil`] goes unseen with it. Only `id`,
    /// not its children.
    pub fn set_unseen(&mut self, id: EntityId, unseen: bool) -> EngineResult<()> {
        if !self.entities.contains_key(&id) && !self.animated.contains_key(&id) {
            return Err(EngineError::UnknownEntity);
        }
        let changed = if unseen {
            self.unseen.insert(id)
        } else {
            self.unseen.remove(&id)
        };
        if changed {
            self.unseen_rev += 1;
        }
        Ok(())
    }

    /// Whether [`Self::set_unseen`] keeps `id` from being drawn.
    pub fn is_unseen(&self, id: EntityId) -> bool {
        self.unseen.contains(&id)
    }

    /// Bend the land on the screen: the inside of a ring that rises ahead,
    /// or a small planet that falls away ([`crate::land_curve`]). The
    /// land, characters and colliders stay flat, with x along the ring; the
    /// picture, sun shadows and rays follow the bend, and with
    /// [`crate::land_curve::LandCurve::gravity`] so does whatever flies. `None` (the default) is flat land.
    ///
    /// While it is on, occlusion culling is off. Lakes and seas bend too. A
    /// skinned character, a particle and a label stand on the bent land; a
    /// mesh that is round already goes to [`Self::set_outside_curve`].
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # let mut world = World::new();
    /// world.set_land_curve(Some(LandCurve::ring(7_000.0)))?;
    /// # Ok::<(), EngineError>(())
    /// ```
    pub fn set_land_curve(
        &mut self,
        curve: Option<crate::land_curve::LandCurve>,
    ) -> EngineResult<()> {
        if let Some(c) = &curve {
            c.validate()?;
        }
        self.land_curve = curve;
        Ok(())
    }

    /// Lay one shadow over the land that is far too large for the shadow maps:
    /// of a ring's walls and roof, of a mountain, of a city in the sky. The
    /// game works it out ([`crate::land_shade::LandShade`]); it falls on the
    /// ground and all that stands on it, on water and the air, until the sun
    /// has moved on. `None` (the default) is no such shadow.
    ///
    /// It says nothing of heights, so what throws it must not wear it: a mesh
    /// that stands outside the curve ([`Self::set_outside_curve`]) does not.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # let mut world = World::new();
    /// // A band of shade 200 m wide, for a sun overhead.
    /// let light: Vec<u8> = (0..64 * 64)
    ///     .map(|i| if (20..45).contains(&(i / 64)) { 0 } else { 255 })
    ///     .collect();
    /// let (min, max) = (Vec2::splat(-256.0), Vec2::splat(256.0));
    /// world.set_land_shade(Some(LandShade::new(min, max, [64, 64], Vec3::Y, light)?));
    /// # Ok::<(), EngineError>(())
    /// ```
    pub fn set_land_shade(&mut self, shade: Option<crate::land_shade::LandShade>) {
        self.land_shade = shade;
    }

    /// What [`Self::set_land_shade`] last set.
    pub fn land_shade(&self) -> Option<&crate::land_shade::LandShade> {
        self.land_shade.as_ref()
    }

    /// What [`Self::set_land_curve`] last set.
    pub fn land_curve(&self) -> Option<crate::land_curve::LandCurve> {
        self.land_curve
    }

    /// Say that this world is a round place: a small moon, a hollow one, the
    /// inside of a drum ([`crate::round`]). Its answer to "which way is up
    /// here" then goes for the light from sky and ground, for snow, moss and
    /// wet on surfaces, for climbing and for still water in it. `None` (the
    /// default): up is +Y. Ground made by
    /// [`crate::stream::WorldStream::round`] sets it by itself; set it
    /// yourself for a place built of meshes.
    ///
    /// Gravity is a matter of its own: give the place's to
    /// [`Self::set_gravity_field`].
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # let mut world = World::new();
    /// let moon = Round::moon(Vec3::ZERO, 80.0);
    /// world.set_round(Some(moon))?;
    /// world.set_gravity_field(Some(moon.gravity(4.0)));
    /// # Ok::<(), EngineError>(())
    /// ```
    pub fn set_round(&mut self, round: Option<crate::round::Round>) -> EngineResult<()> {
        if let Some(r) = &round {
            r.validate()?;
        }
        self.round = round;
        Ok(())
    }

    /// What [`Self::set_round`] last set.
    pub fn round(&self) -> Option<crate::round::Round> {
        self.round
    }

    /// Which way is up at `p`: what a walk surface there says
    /// ([`Self::add_walk_surface`]), else the land ([`Self::land_at`]), else the round place, else +Y.
    pub fn up_at(&self, p: impl Into<glam::Vec3>) -> glam::Vec3 {
        let p = p.into();
        if let Some(up) = self.walk_up_at(p) {
            return up;
        }
        match self.placed_land_at(p) {
            Some(land) => land.up(p),
            None => self.round.map_or(glam::Vec3::Y, |r| r.up(p)),
        }
    }

    /// Draw a mesh where it stands, whatever the land's curve: what is
    /// round already, such as the far side of a ring or its hull, given in
    /// the frame of the floor under the camera
    /// ([`crate::land_curve::LandCurve::bend`]). Static, moving and instanced
    /// meshes; not animated models or streamed land.
    pub fn set_outside_curve(&mut self, id: EntityId, outside: bool) -> EngineResult<()> {
        let entity = self
            .entities
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        if entity.outside_curve != outside {
            entity.outside_curve = outside;
            entity.bump_xform();
            self.redraw(id);
        }
        Ok(())
    }

    /// Whether a thing with all that hangs on it is drawn in its own shape
    /// however high it is over land that curves ([`Self::set_land_curve`]).
    /// Off for whatever stands on the land: a tower on a ring narrows toward
    /// the middle with the land under it. Dynamic bodies and characters keep
    /// their shape by themselves; a ship the game moves asks for it here.
    pub fn set_keeps_shape(&mut self, id: EntityId, on: bool) -> EngineResult<()> {
        self.world_transform(id)?;
        self.shaped.retain(|s| *s != id);
        if on {
            self.shaped.push(id);
        }
        Ok(())
    }

    /// The bend draws what is high up narrower along the ring, as a metre of
    /// the floor there is less than a metre in the air. True for a tower that
    /// is one with the land, wrong for a ship: so what flies ([`Self::set_keeps_shape`]), with
    /// all that hangs on it, is made wider first by as much, and is seen in
    /// the shape it has.
    pub(crate) fn keep_shapes(&mut self) {
        /// Less than this share of its width is not seen.
        const LEAST: f32 = 0.02;
        let mut were = std::mem::take(&mut self.widened);
        let (mut wide, mut gone) = (Vec::new(), false);
        if let Some(curve) = self.land_curve {
            for root in self
                .physics
                .loose_things()
                .chain(self.shaped.iter().copied())
            {
                let Ok(m) = self.world_transform(root) else {
                    gone = true;
                    continue;
                };
                let at = m.w_axis.truncate();
                let by = curve.narrows(at).recip();
                if (by - 1.0).abs() < LEAST {
                    continue;
                }
                let by = glam::Vec3::new(by, 1.0, if curve.ball { by } else { 1.0 });
                let widened = glam::Mat4::from_translation(at)
                    * glam::Mat4::from_scale(by)
                    * glam::Mat4::from_translation(-at);
                for id in self.hierarchy.subtree(root) {
                    wide.push((id, widened));
                }
            }
        }
        if gone {
            let mut shaped = std::mem::take(&mut self.shaped);
            shaped.retain(|id| self.world_transform(*id).is_ok());
            self.shaped = shaped;
        }
        let now: crate::fast_map::HashSet<EntityId> = wide.iter().map(|(id, _)| *id).collect();
        were.retain(|id| !now.contains(id));
        let none = were.into_iter().map(|id| (id, None));
        let some = wide.iter().map(|(id, w)| (*id, Some(*w)));
        for (id, widened) in none.chain(some) {
            if let Some(e) = self.entities.get_mut(&id) {
                if e.widened != widened && !e.outside_curve {
                    e.widened = widened;
                    e.bump_xform();
                    self.touch(id);
                }
            } else if let Some(e) = self.animated.get_mut(&id) {
                e.widened = widened;
            }
        }
        self.widened = wide.into_iter().map(|(id, _)| id).collect();
    }

    /// Where a point of the flat land shows ([`Self::set_land_curve`]).
    pub(crate) fn drawn_at(&self, p: glam::Vec3) -> glam::Vec3 {
        self.land_curve
            .map_or(p, |c| c.bend(self.camera().eye(), p))
    }

    /// Changes whenever what is drawn may have changed: the rooms the camera
    /// sees or what is unseen. (Skinning still runs for an unseen body, so
    /// its body looks keep its pose.)
    pub(crate) fn draw_vis_rev(&self) -> u64 {
        self.room_vis_rev()
            .wrapping_add(self.unseen_rev.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// Whether a thing stands in a room the camera cannot see into.
    fn hidden_rooms(&self) -> impl Fn(EntityId) -> bool + '_ {
        let active = self.rooms.enabled && self.rooms.computed;
        let rooms = &self.entity_rooms;
        let visible = &self.rooms.visible;
        move |id| {
            active
                && ((self.rooms.outside_hidden && self.rooms.exterior.contains(&id))
                    || rooms
                        .get(&id)
                        .is_some_and(|r| visible.get(r.0 as usize) == Some(&false)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building::{BuildingPlan, ElementId, ElementKind, TowerSpec};
    use crate::camera::Camera;
    use crate::color::rgb;
    use crate::mesh::Mesh;
    use crate::place::Place;
    use std::sync::Arc;

    #[test]
    fn pan_patches_camera_rows_and_keeps_light_casters() {
        let mut world = World::new();
        let room = world
            .add_room(Room::new(Vec3::Z * 5., Vec3::splat(2.)))
            .unwrap();
        world
            .add_opening(
                Opening::rect(room, None, Vec3::new(0., -1., 3.), -Vec3::Z, 1., 2.),
                true,
            )
            .unwrap();
        let id = world.spawn(Mesh::box_at(Vec3::Z * 5., Vec3::ONE, rgb(1, 2, 3)).unwrap());
        world.set_room(id, Some(room)).unwrap();
        let mut lists = crate::scene::FrameLists::default();
        let mut camera = crate::scene::VisibilityChanges::default();
        let mut light = crate::scene::VisibilityChanges::default();
        for (i, dir) in [Vec3::Z, -Vec3::Z, Vec3::Z, Vec3::Z]
            .into_iter()
            .enumerate()
        {
            if i == 3 {
                world.set_unseen(id, true).unwrap();
            }
            look(&mut world, Vec3::ZERO, dir);
            let vw = world.view();
            lists.fill(&world, &vw);
            let sc = crate::scene::Scene::new(&world, &vw, &lists);
            let mut rows = vec![];
            camera.update(sc, |e| rows.push(e));
            assert_eq!(rows, if i == 0 { vec![] } else { vec![id] });
            rows.clear();
            light.update(sc.every_room(), |e| rows.push(e));
            assert_eq!(rows, if i == 3 { vec![id] } else { vec![] });
        }
    }

    #[test]
    fn closed_room_hides_exterior_and_releases_lamps_on_reuse() {
        let mut w = World::new();
        let room = w.add_room(Room::new(Vec3::ZERO, Vec3::splat(2.))).unwrap();
        let mesh = w.spawn(Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(1, 2, 3)).unwrap());
        w.set_exterior(mesh, true).unwrap();
        let lamp = w.add_lamp(crate::lamps::Lamp::fire(Vec3::ZERO)).unwrap();
        w.set_lamp_room(lamp, Some(room)).unwrap();
        look(&mut w, Vec3::ZERO, Vec3::Z);
        w.update_room_visibility(1.);
        assert!(w.room_hidden(mesh) && w.lamp_visible(lamp));
        let door = w
            .add_opening(
                Opening::rect(room, None, 2. * Vec3::Z - Vec3::Y, Vec3::Z, 1., 2.),
                true,
            )
            .unwrap();
        w.update_room_visibility(1.);
        assert!(!w.room_hidden(mesh));
        w.set_opening_open(door, false).unwrap();
        look(&mut w, 5. * Vec3::Z, Vec3::ZERO);
        w.update_room_visibility(1.);
        assert!(!w.room_hidden(mesh) && !w.lamp_visible(lamp));
        w.remove_room(room);
        assert!(w.lamp_visible(lamp));
    }

    #[test]
    fn a_lamp_in_an_unseen_room_lights_the_seen_one_through_an_open_door() {
        let mut w = World::new();
        // Three rooms in a row along x, and the eye in the first looking away from the others.
        let rooms = [0.0, 4.0, 8.0].map(|x| {
            w.add_room(Room::new(Vec3::X * x, Vec3::splat(2.0)))
                .unwrap()
        });
        let doors = [0, 1].map(|i| {
            let at = Vec3::new(i as f32 * 4.0 + 2.0, -1.0, 0.0);
            let door = Opening::rect(rooms[i], Some(rooms[i + 1]), at, Vec3::X, 1.0, 2.0);
            w.add_opening(door, true).unwrap()
        });
        let lamp = |w: &mut World, room: usize, range: f32| {
            let at = Vec3::X * (room as f32 * 4.0);
            let lamp = crate::lamps::Lamp::point(at, rgb(255, 255, 255), 1.0, range);
            let id = w.add_lamp(lamp).unwrap();
            w.set_lamp_room(id, Some(rooms[room])).unwrap();
            id
        };
        let (near, weak) = (lamp(&mut w, 1, 5.0), lamp(&mut w, 1, 1.5));
        let (far, short) = (lamp(&mut w, 2, 7.0), lamp(&mut w, 2, 5.0));
        look(&mut w, Vec3::ZERO, -Vec3::X);
        assert_eq!(w.visible_rooms(), vec![rooms[0]]);
        assert!(w.lamp_visible(near) && w.lamp_visible(far));
        assert!(!w.lamp_visible(weak) && !w.lamp_visible(short));
        w.set_opening_open(doors[0], false).unwrap();
        assert!(!w.lamp_visible(near) && !w.lamp_visible(far));
    }

    /// A lamp whose room leaves the view goes on lighting the wall next door
    /// a little less each frame, and comes back the same way.
    #[test]
    fn light_outside_a_lamps_room_comes_and_goes_without_a_jump() {
        let mut w = World::new();
        let rooms = [0.0, 4.0].map(|x| {
            w.add_room(Room::new(Vec3::X * x, Vec3::splat(2.0)))
                .unwrap()
        });
        let at = Vec3::new(2.0, -1.0, 0.0);
        let door = Opening::rect(rooms[0], Some(rooms[1]), at, Vec3::X, 1.0, 2.0);
        let door = w.add_opening(door, true).unwrap();
        let lamp = crate::lamps::Lamp::point(Vec3::X * 4.0, rgb(255, 255, 255), 1.0, 9.0);
        let id = w.add_lamp(lamp).unwrap();
        w.set_lamp_room(id, Some(rooms[1])).unwrap();
        let next_door = |w: &mut World| {
            look(w, Vec3::ZERO, Vec3::X);
            w.step_lamp_spill(0.1);
            let lamp = w.lamps_in_view(w.living_in()).next();
            lamp.map(|(_, l, ..)| l.intensity * l.walls.map_or(1.0, |(_, held)| 1.0 - held))
        };
        assert_eq!(
            next_door(&mut w),
            Some(1.0),
            "the first picture is as it stays"
        );
        w.set_opening_open(door, false).unwrap();
        let going: Vec<_> = (0..6).map(|_| next_door(&mut w)).collect();
        assert!(going[..4].windows(2).all(|p| p[0] > p[1]), "{going:?}");
        assert_eq!(going[5], None, "gone once nothing of it is left");
        w.set_opening_open(door, true).unwrap();
        assert!(
            next_door(&mut w).is_some_and(|h| h < 0.3),
            "it does not start at full"
        );
        let _ = (0..5).map(|_| next_door(&mut w)).count();
        assert_eq!(next_door(&mut w), Some(1.0));
    }

    fn look(world: &mut World, eye: Vec3, at: Vec3) {
        world.camera = Camera::look_at(eye, at);
        world.update_room_visibility(16.0 / 9.0);
    }

    #[test]
    fn a_tower_hides_its_rooms_until_a_wall_breaks() {
        let plan = Arc::new(BuildingPlan::tower(&TowerSpec::default()).unwrap());
        assert_eq!(plan.rooms().len(), 12, "front and back on six floors");
        let mut world = World::default();
        let tower = world
            .spawn_building(plan.clone(), Place::new(0.0, 0.0, 20.0))
            .unwrap();
        let (rooms, openings, _) = world.room_count();
        assert_eq!(rooms, 12);
        assert!(openings > 100, "walls, slabs and doorways: {openings}");
        // A sofa in the ground-floor front room.
        let sofa = world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(200, 0, 0)).unwrap());
        world.set_place(sofa, Place::new(0.0, 0.5, 16.0)).unwrap();
        let room = world
            .set_room_by_position(sofa)
            .unwrap()
            .expect("in a room");

        // From the street, solid walls hide everything.
        look(
            &mut world,
            Vec3::new(0.0, 1.7, -10.0),
            Vec3::new(0.0, 1.7, 20.0),
        );
        assert_eq!(world.room_count().2, 0);
        assert!(world.room_hidden(sofa));

        // Break the wall panel in front of the sofa: that room shows.
        let front: Vec<ElementId> = plan
            .elements()
            .iter()
            .enumerate()
            .filter(|(_, e)| e.floor == 0 && e.outward.z < -0.9 && e.center.x.abs() < 2.0)
            .map(|(i, _)| ElementId(i as u32))
            .collect();
        world.break_building_elements(tower, &front).unwrap();
        look(
            &mut world,
            Vec3::new(0.0, 1.7, -10.0),
            Vec3::new(0.0, 1.7, 20.0),
        );
        let seen = world.visible_rooms();
        assert!(seen.contains(&room), "{seen:?}");
        assert!(!world.room_hidden(sofa));
        assert!(
            seen.len() <= 2,
            "only the room behind the hole, and maybe through its doorway: {seen:?}"
        );

        // Culling off draws everything.
        world.set_room_culling(false);
        look(
            &mut world,
            Vec3::new(0.0, 1.7, -10.0),
            Vec3::new(0.0, -10.0, -40.0),
        );
        assert!(!world.room_hidden(sofa));
        world.set_room_culling(true);
        assert!(world.room_hidden(sofa), "looking away");
        // A reflection probe's scene draws every room; the camera's does not.
        let vw = world.view();
        let mut lists = crate::scene::FrameLists::default();
        lists.fill(&world, &vw);
        let sc = crate::scene::Scene::new(&world, &vw, &lists);
        assert!(sc.not_drawn(sofa) && sc.room_hidden(sofa));
        let all = sc.every_room();
        assert!(!all.not_drawn(sofa) && !all.room_hidden(sofa));
        // Unseen is left out of every view, and the frame's lists follow
        // the world when they are filled again.
        world.set_unseen(sofa, true).unwrap();
        world.set_room_culling(false);
        let vw = world.view();
        lists.fill(&world, &vw);
        let sc = crate::scene::Scene::new(&world, &vw, &lists);
        assert!(sc.not_drawn(sofa) && !sc.room_hidden(sofa));
        assert!(sc.every_room().not_drawn(sofa));
        world.set_unseen(sofa, false).unwrap();
        world.set_room_culling(true);
        let vw = world.view();
        lists.fill(&world, &vw);
        let sc = crate::scene::Scene::new(&world, &vw, &lists);
        assert!(sc.not_drawn(sofa) && sc.room_hidden(sofa));

        // The building goes: its rooms go, the sofa is drawn again.
        world.despawn(tower);
        assert_eq!(world.room_count().0, 0);
        assert_eq!(world.room_of(sofa), None);
    }

    #[test]
    fn windows_are_open_and_inside_sees_its_room() {
        let spec = TowerSpec {
            glazing: 1.0,
            ..Default::default()
        };
        let plan = Arc::new(BuildingPlan::tower(&spec).unwrap());
        assert!(plan
            .elements()
            .iter()
            .any(|e| e.kind == ElementKind::Window));
        let mut world = World::default();
        world
            .spawn_building(plan, Place::new(0.0, 0.0, 20.0))
            .unwrap();
        look(
            &mut world,
            Vec3::new(0.0, 1.7, -10.0),
            Vec3::new(0.0, 1.7, 20.0),
        );
        let from_street = world.visible_rooms().len();
        assert!(from_street >= 2, "rooms behind the glass: {from_street}");
        // Standing in the third-floor back room looking at its back wall.
        let eye = Vec3::new(0.0, 2.0 * 3.4 + 1.7, 23.0);
        let here = world.room_at(eye).expect("inside");
        look(&mut world, eye, eye + Vec3::Z);
        let seen = world.visible_rooms();
        assert!(seen.contains(&here));
        assert!(seen.len() < 6, "not the whole tower: {seen:?}");
    }

    #[test]
    fn vis_rev_stays_constant_when_visible_rooms_do_not_change() {
        let mut world = World::default();
        let r0 = world.room_vis_rev();
        let room = world
            .add_room(Room::new(
                Vec3::new(0.0, 2.0, 20.0),
                Vec3::new(4.0, 2.0, 4.0),
            ))
            .unwrap();
        let door = world
            .add_opening(
                Opening::rect(room, None, Vec3::new(0.0, 0.0, 16.0), -Vec3::Z, 2.0, 3.0),
                false,
            )
            .unwrap();
        let r_spawn = world.room_vis_rev();
        assert!(r_spawn > r0, "adding a room bumps vis_rev");

        // First visibility evaluation computes the hidden room and bumps.
        look(
            &mut world,
            Vec3::new(0.0, 1.7, -10.0),
            Vec3::new(0.0, 1.7, 20.0),
        );
        let r1 = world.room_vis_rev();
        assert!(r1 > r_spawn);
        assert!(world.visible_rooms().is_empty());

        // Same view or slight camera nudge with identical visible rooms: unchanged.
        look(
            &mut world,
            Vec3::new(0.2, 1.7, -10.0),
            Vec3::new(0.0, 1.7, 20.0),
        );
        assert_eq!(world.room_vis_rev(), r1);

        // Opening the door changes the visible room set: bumps.
        world.set_opening_open(door, true).unwrap();
        look(
            &mut world,
            Vec3::new(0.0, 1.7, -10.0),
            Vec3::new(0.0, 1.7, 20.0),
        );
        let r2 = world.room_vis_rev();
        assert!(r2 > r1, "visibility change bumps vis_rev");
        assert_eq!(world.visible_rooms(), vec![room]);

        // Repeat with the same visible rooms: unchanged.
        world.update_room_visibility(16.0 / 9.0);
        assert_eq!(world.room_vis_rev(), r2);

        // A scene of every room (a probe's view) never has the number of
        // the camera's scene, and making one changes nothing in the world.
        let vw = world.view();
        let mut lists = crate::scene::FrameLists::default();
        lists.fill(&world, &vw);
        let sc = crate::scene::Scene::new(&world, &vw, &lists);
        assert_ne!(sc.draw_vis_rev(), sc.every_room().draw_vis_rev());
        assert_eq!(sc.draw_vis_rev(), world.draw_vis_rev());
        let r4 = world.room_vis_rev();
        assert_eq!(r4, r2);

        // Culling toggle bumps only on state change.
        world.set_room_culling(true);
        assert_eq!(world.room_vis_rev(), r4);
        world.set_room_culling(false);
        let r5 = world.room_vis_rev();
        assert!(r5 > r4);
        world.set_room_culling(true);
        let r6 = world.room_vis_rev();
        assert!(r6 > r5);

        // Removing the room bumps.
        world.remove_room(room);
        assert!(world.room_vis_rev() > r6);
    }
}
