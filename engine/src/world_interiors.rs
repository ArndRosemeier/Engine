//! The insides of very large things ([`crate::interior`]).
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::interior::{
    Here, Interior, InteriorHome, InteriorPlan, InteriorSettings, InteriorState, Looking, Made,
    RoomContent, RoomDetail,
};
use crate::lamps::LampId;
use crate::physics::{Body, BodyShape};
use crate::platform::{thread, time::Duration, time::Instant};
use crate::rooms::{Opening, OpeningId, RoomId};

/// The world as an interior's rooms see it.
struct Home<'a> {
    world: &'a mut World,
    root: EntityId,
    space: SpaceId,
    ids: &'a [RoomId],
}

impl Home<'_> {
    fn fill(&mut self, room: usize, at: Place, made: Made, here: &mut Here) -> EngineResult<()> {
        let w = &mut *self.world;
        let id = self.ids[room];
        w.attach(here.pivot, self.root, at)?;
        for (mesh, material) in made.parts {
            let part = w.spawn_card_ready(mesh);
            here.parts.push(part);
            if let Some(m) = material {
                w.set_custom_material(part, m)?;
            }
            w.set_unseen(part, true)?;
            w.set_room(part, Some(id))?;
            w.attach(part, here.pivot, Place::default())?;
        }
        for solid in made.solids {
            // (A body needs an entity: one with nothing to draw.)
            let stop = w.spawn_built(BuiltMesh::default(), Mat4::IDENTITY);
            here.solids.push((stop, solid));
            w.set_unseen(stop, true)?;
            w.attach(stop, here.pivot, Place::default())?;
        }
        let way = w.world_transform(here.pivot)?;
        for (model, own) in made.models {
            let copy = w.spawn_lod_like(model, &[])?;
            here.models.push((copy, Vec::new()));
            for level in w.lod_levels(copy)? {
                w.set_unseen(level, true)?;
                w.set_room(level, Some(id))?;
            }
            w.lod_rides(copy, Some(here.pivot));
            w.move_lod_places(copy, &own, way);
            if let Some(last) = here.models.last_mut() {
                last.1 = own;
            }
        }
        here.lamps = made.lamps;
        Ok(())
    }
}

impl InteriorHome for Home<'_> {
    fn put(&mut self, room: usize, at: Place, made: Made) -> EngineResult<Here> {
        let before = std::mem::replace(&mut self.world.spawn_space, self.space);
        let mut here = Here {
            pivot: self.world.spawn_pivot(Place::default()),
            parts: Vec::new(),
            solids: Vec::new(),
            models: Vec::new(),
            lamps: Vec::new(),
            lit: Vec::new(),
            shown: false,
            solid: false,
        };
        let filled = self.fill(room, at, made, &mut here);
        self.world.spawn_space = before;
        match filled {
            Ok(()) => Ok(here),
            Err(e) => {
                self.drop(here);
                Err(e)
            }
        }
    }

    fn show(&mut self, room: usize, here: &mut Here, on: bool) {
        here.shown = on;
        // Only what the game took away itself is not there.
        for part in &here.parts {
            let _ = self.world.set_unseen(*part, !on);
        }
        for (model, _) in &here.models {
            for level in self.world.lod_levels(*model).unwrap_or_default() {
                let _ = self.world.set_unseen(level, !on);
            }
        }
        if !on {
            for lamp in here.lit.drain(..) {
                self.world.remove_lamp(lamp);
            }
            return;
        }
        let before = std::mem::replace(&mut self.world.spawn_space, self.space);
        for lamp in &here.lamps {
            let lit = self.world.add_lamp(*lamp).and_then(|id| {
                here.lit.push(id);
                self.world.set_lamp_room(id, Some(self.ids[room]))?;
                (self.world).attach_lamp(id, here.pivot, lamp.position)
            });
            if let Err(e) = lit {
                eprintln!("engine: a room's lamp: {e}");
            }
        }
        self.world.spawn_space = before;
    }

    fn stop_bodies(&mut self, here: &mut Here, on: bool) {
        here.solid = on;
        for (id, shape) in &here.solids {
            if !on {
                self.world.remove_body(*id);
                continue;
            }
            let body = Body::kinematic().shape(BodyShape::Solid(shape.clone()));
            if let Err(e) = self.world.add_body(*id, body) {
                eprintln!("engine: a room cannot be solid: {e}");
            }
        }
    }

    fn drop(&mut self, here: Here) {
        for (model, _) in here.models {
            self.world.despawn_lod(model);
        }
        // Its parts, solids and lamps hang on it.
        self.world.despawn(here.pivot);
    }

    fn time_to_spare(&mut self) -> bool {
        self.world.spare_ms("interior") > 0.0
    }

    fn spent(&mut self, since: Instant) {
        self.world.spend_spare(since);
    }
}

impl World {
    /// Put the inside of something very large into the world: its rooms are
    /// loaded as one walks through it ([`crate::interior`]). `room` says
    /// what is in a room; it is called on worker threads, and the same room
    /// must always give the same content.
    ///
    /// It stands at the origin; move it, attach it to a hull and
    /// [`Self::despawn`] it as any entity. Leave its scale at 1. While it
    /// moves its models are put in place anew each frame: for a long flight
    /// seen from inside it is cheaper to let the ship stand and the stars move.
    pub fn spawn_interior(
        &mut self,
        plan: InteriorPlan,
        room: impl Fn(usize, RoomDetail) -> EngineResult<RoomContent> + Send + Sync + 'static,
        settings: InteriorSettings,
    ) -> EngineResult<EntityId> {
        let mut made = Interior::new(plan, Arc::new(room), settings, self.spawn_space)?;
        made.frame = self.rooms.add_frame(Mat4::IDENTITY);
        made.ids = (made.plan.rooms().iter())
            .map(|room| self.rooms.add_room_in(made.frame, *room, None))
            .collect();
        for d in made.plan.doorways() {
            let b = d.b.map(|b| made.ids[b]);
            let opening = Opening::door(made.ids[d.a], b, d.corners);
            let id = self.rooms.add_opening(opening, d.open)?;
            if !d.walk {
                self.rooms.set_glazed(id, true);
            }
            made.openings.push(id);
        }
        let root = self.spawn_pivot(Place::default());
        self.interiors.push((root, made));
        Ok(root)
    }

    fn interior(&self, id: EntityId) -> EngineResult<&Interior> {
        (self.interiors.iter())
            .find(|(root, _)| *root == id)
            .map(|(_, i)| i)
            .ok_or(EngineError::UnknownEntity)
    }

    /// The room with this number in an interior's plan, for
    /// [`Self::set_room`], [`Self::set_room_reverb`] and the like.
    pub fn interior_room(&self, id: EntityId, room: usize) -> EngineResult<RoomId> {
        let none = || EngineError::InvalidValue(format!("interior: there is no room {room}"));
        self.interior(id)?.ids.get(room).copied().ok_or_else(none)
    }

    /// Which room of an interior a place in the world is in, by its number.
    pub fn interior_room_at(&self, id: EntityId, at: impl Into<Vec3>) -> Option<usize> {
        let room = self.room_at(at)?;
        self.interior(id).ok()?.number_of(room)
    }

    fn interior_opening(&self, id: EntityId, doorway: usize) -> EngineResult<OpeningId> {
        let none = || EngineError::InvalidValue(format!("interior: there is no doorway {doorway}"));
        let of = self.interior(id)?;
        of.openings.get(doorway).copied().ok_or_else(none)
    }

    /// Open or shut a doorway of an interior, by its number: whether one
    /// sees through it. The leaf that swings or slides is the game's. Open it
    /// when the leaf begins to move and [`Self::interior_ready`] says that
    /// the room behind is there; shut it when the leaf has closed.
    pub fn set_doorway_open(
        &mut self,
        id: EntityId,
        doorway: usize,
        open: bool,
    ) -> EngineResult<()> {
        let opening = self.interior_opening(id, doorway)?;
        self.set_opening_open(opening, open)
    }

    /// Whether all of a room is in memory, so that one may walk into it.
    pub fn interior_ready(&self, id: EntityId, room: usize) -> bool {
        self.interior(id).is_ok_and(|i| i.ready(room))
    }

    /// The lamps burning in a room now, for a game that dims them or turns
    /// them red. They are others each time the room is loaded.
    pub fn interior_lamps(&self, id: EntityId, room: usize) -> Vec<LampId> {
        self.interior(id).map_or(Vec::new(), |i| i.lamps_in(room))
    }

    /// How far an interior's loading has come; `None` for anything else.
    pub fn interior_state(&self, id: EntityId) -> Option<InteriorState> {
        let of = self.interior(id).ok()?;
        let seen = of.ids.iter().filter(|r| self.room_visible(**r)).count();
        Some(InteriorState { seen, ..of.state() })
    }

    /// Change how an interior is loaded while it is there.
    pub fn set_interior_settings(
        &mut self,
        id: EntityId,
        settings: InteriorSettings,
    ) -> EngineResult<()> {
        settings.validate()?;
        let found = self.interiors.iter_mut().find(|(root, _)| *root == id);
        found.ok_or(EngineError::UnknownEntity)?.1.settings = settings;
        Ok(())
    }

    /// Load all that is wanted of an interior now and wait for it, at most
    /// `timeout_s` seconds. True when all is there. Set the camera and the
    /// interior's place first. For a start, a lift ride or a picture. On a
    /// page without threads it takes as long as it takes.
    pub fn prepare_interior(&mut self, id: EntityId, timeout_s: f32) -> bool {
        let Ok(usual) = self.interior(id).map(|i| i.settings) else {
            return false;
        };
        self.follow_interiors();
        self.update_room_visibility(self.rooms.aspect);
        let done = |w: &World| w.interior_state(id).is_some_and(|s| s.waiting == 0);
        if !crate::platform::THREADS {
            // No thread makes rooms while this waits: make them here.
            self.step_interiors(Some(id), true);
            return done(self);
        }
        // Nobody plays meanwhile, so every core may work on it.
        let cores = thread::available_parallelism().map_or(4, |n| n.get());
        let _ = self.set_interior_settings(id, usual.workers(cores.max(usual.workers) * 2));
        let start = Instant::now();
        while start.elapsed().as_secs_f32() < timeout_s {
            self.step_interiors(Some(id), false);
            if done(self) {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        let _ = self.set_interior_settings(id, usual);
        done(self)
    }

    /// Load and choose rooms for this frame. The engine calls this.
    pub fn tick_interiors(&mut self) {
        if !self.interiors.is_empty() {
            // A verify run never depends on how fast a thread was.
            self.step_interiors(None, crate::verify::steady_frames());
        }
    }

    fn step_interiors(&mut self, only: Option<EntityId>, at_once: bool) {
        let mut all = std::mem::take(&mut self.interiors);
        let eye = self.camera.eye();
        let from = self.rooms.room_of_eye(eye);
        for (root, interior) in &mut all {
            if only.is_some_and(|id| id != *root) {
                continue;
            }
            let Some(m) = self.matrix_of(*root) else {
                continue;
            };
            // Taken by value: the world is lent to the rooms' home below.
            let ids = Arc::clone(&interior.ids);
            let visible: Vec<bool> = (ids.iter())
                .map(|r| self.rooms.visible.get(r.raw() as usize) == Some(&true))
                .collect();
            let look = Looking {
                eye: m.inverse().transform_point3(eye),
                room: from.and_then(|r| interior.number_of(r)),
                sees: &|room| visible[room],
            };
            let mut home = Home {
                root: *root,
                space: interior.space,
                ids: &ids,
                world: &mut *self,
            };
            interior.step(&look, at_once, &mut home);
        }
        self.interiors = all;
    }

    /// Takes rooms and models along with what they belong to.
    pub(super) fn follow_interiors(&mut self) {
        let mut all = std::mem::take(&mut self.interiors);
        for (root, interior) in &mut all {
            let Some(m) = self.matrix_of(*root) else {
                continue;
            };
            if crate::hierarchy::same_up_to_rounding(interior.stood, m) {
                continue;
            }
            interior.stood = m;
            self.rooms.move_frame(interior.frame, m);
            for (model, own, at) in interior.models() {
                self.move_lod_places(model, own, m * at);
            }
        }
        self.interiors = all;
    }

    /// The interior goes with the entity it hangs on.
    pub(super) fn forget_interior(&mut self, root: EntityId) {
        let Some(k) = self.interiors.iter().position(|(r, _)| *r == root) else {
            return;
        };
        let (_, interior) = self.interiors.remove(k);
        self.rooms.remove_frame(interior.frame);
        let rooms = &self.rooms;
        (self.entity_rooms).retain(|_, r| rooms.room(*r).is_some());
        for here in interior.into_rooms() {
            for (model, _) in here.models {
                self.despawn_lod(model);
            }
        }
    }
}

#[cfg(test)]
#[path = "interior_tests.rs"]
mod tests;
