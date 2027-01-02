//! Spawning and despawning meshes, instancing, render origin, anchored chunks, pointer and screenshot requests.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::world_cpu_mesh::{self, StoodOn};
use super::*;

/// A mesh with all done that a worker can do: prepared, and its vertices
/// packed for the card, milliseconds for a big one. Whatever loads while one
/// plays hands these over ([`World::spawn_card_ready`]).
pub(crate) struct CardReady {
    pub mesh: PreparedMesh,
    packed: crate::render::gpu_mesh::PackedMesh,
    /// What feet stand on once the mesh is let go of.
    stood_on: StoodOn,
}

impl CardReady {
    pub(crate) fn new(mesh: Mesh) -> Self {
        let mesh = mesh.prepare();
        let packed = crate::render::gpu_mesh::PackedMesh::new(&mesh.built);
        let stood_on = world_cpu_mesh::stood_on(&mesh.built);
        Self {
            mesh,
            packed,
            stood_on,
        }
    }
}

impl World {
    /// Spawn a mesh at a friendly [`Place`].
    pub fn place(&mut self, mesh: Mesh, place: Place) -> EngineResult<EntityId> {
        self.place_prepared(mesh.prepare(), place)
    }

    /// Spawn a mesh made ready on another thread with [`Mesh::prepare`]:
    /// only the bookkeeping is left for this frame.
    pub fn spawn_prepared(&mut self, mesh: PreparedMesh) -> EntityId {
        self.place_prepared(mesh, Place::default())
            .expect("spawn at identity")
    }

    /// [`Self::spawn_prepared`] of a mesh whose vertices are packed already:
    /// sync only sends them to the card.
    pub(crate) fn spawn_card_ready(&mut self, mesh: CardReady) -> EntityId {
        let id = self.spawn_prepared(mesh.mesh);
        // Sync sends it to the card this frame: that is time spent, too.
        self.spare.spend(mesh.packed.upload_ms());
        self.cpu_meshes.stood_on_ahead(id, mesh.stood_on);
        self.packed_ahead.insert(id, mesh.packed);
        id
    }

    /// [`Self::spawn_prepared`] at `place`.
    pub fn place_prepared(&mut self, mesh: PreparedMesh, place: Place) -> EngineResult<EntityId> {
        let PreparedMesh {
            built,
            albedo,
            maps,
            key,
        } = mesh;
        let id = self.spawn_built(built, place.to_matrix());
        self.attach_albedo_keyed(id, (albedo, maps), key)?;
        Ok(id)
    }

    /// Spawn one mesh at many places (GPU instancing).
    pub fn spawn_many(
        &mut self,
        mesh: Mesh,
        places: impl Into<Vec<Place>>,
    ) -> EngineResult<EntityId> {
        let places = places.into();
        if places.len() as u64 > self.limits.max_instances_per_spawn {
            return Err(EngineError::ResourceLimit(format!(
                "spawn_many has {} instances (limit {})",
                places.len(),
                self.limits.max_instances_per_spawn
            )));
        }
        let instances: Vec<MeshInstance> = places.into_iter().map(Place::to_instance).collect();
        let albedo = (mesh.albedo().cloned(), mesh.material_maps().cloned());
        let id = self.spawn_built_instanced(mesh.build(), instances);
        self.attach_albedo(id, albedo)?;
        Ok(id)
    }

    /// Spawn an instanced entity that starts with nothing placed.
    ///
    /// The mesh is uploaded once; [`Self::set_instances`] then drives where it
    /// appears.
    pub fn spawn_instanced(&mut self, mesh: Mesh) -> EntityId {
        let albedo = (mesh.albedo().cloned(), mesh.material_maps().cloned());
        let id = self.spawn_built_instanced(mesh.build(), Vec::new());
        self.attach_albedo(id, albedo)
            .expect("albedo upload at spawn_instanced");
        id
    }

    /// Another instanced entity that draws `prototype`'s mesh and albedo.
    ///
    /// The prototype must itself own a mesh (not be a like-entity). This one
    /// starts with no placements; [`Self::set_instances`] fills them.
    pub fn spawn_instanced_like(&mut self, prototype: EntityId) -> EngineResult<EntityId> {
        let src = self
            .entities
            .get(&prototype)
            .ok_or(EngineError::UnknownEntity)?;
        if !src.instanced {
            return Err(EngineError::InvalidValue(format!(
                "entity {prototype} was not spawned instanced"
            )));
        }
        if src.instance_of.is_some() {
            return Err(EngineError::InvalidValue(format!(
                "entity {prototype} is already a like-entity; instance the prototype"
            )));
        }
        let albedo = src.albedo;
        let material = src.material;
        let casts_shadow = src.casts_shadow;
        // A copy of even one level may draw it while its owner is far away.
        // Pin it here so direct copies and whole like-sets cannot diverge.
        if let Some(&(lod, _)) = self.lod_members.get(&prototype) {
            self.set_lod_detail_unload(lod, false)?;
            self.lods
                .get_mut(&lod)
                .ok_or(EngineError::UnknownEntity)?
                .liked = true;
        }
        let id = EntityId(self.next_id);
        self.next_id += 1;
        self.entities.insert(
            id,
            Entity {
                mesh: BuiltMesh::default(),
                released: None,
                transform: Mat4::IDENTITY,
                instances: Vec::new(),
                instance_reserve: 0,
                instanced: true,
                material,
                albedo,
                xform_rev: 1,
                instance_of: Some(prototype),
                casts_shadow,
                space: self.spawn_space,
                outside_curve: false,
                widened: None,
                rides: None,
            },
        );
        self.order.push(id);
        self.spawned_member(id);
        Ok(id)
    }

    pub(crate) fn spawn_built(&mut self, mesh: BuiltMesh, transform: Mat4) -> EntityId {
        let id = EntityId(self.next_id);
        self.next_id += 1;
        self.entities.insert(
            id,
            Entity {
                mesh,
                released: None,
                transform,
                instances: Vec::new(),
                instance_reserve: 0,
                instanced: false,
                material: None,
                albedo: None,
                xform_rev: 1,
                instance_of: None,
                casts_shadow: true,
                space: self.spawn_space,
                outside_curve: false,
                widened: None,
                rides: None,
            },
        );
        self.order.push(id);
        self.cpu_meshes.spawned(id);
        self.spawned_member(id);
        id
    }

    pub(crate) fn spawn_built_instanced(
        &mut self,
        mesh: BuiltMesh,
        instances: Vec<MeshInstance>,
    ) -> EntityId {
        let instance_reserve = instances.len();
        let id = EntityId(self.next_id);
        self.next_id += 1;
        self.entities.insert(
            id,
            Entity {
                mesh,
                released: None,
                transform: Mat4::IDENTITY,
                instances,
                instance_reserve,
                instanced: true,
                material: None,
                albedo: None,
                xform_rev: 1,
                instance_of: None,
                casts_shadow: true,
                space: self.spawn_space,
                outside_curve: false,
                widened: None,
                rides: None,
            },
        );
        self.order.push(id);
        self.cpu_meshes.spawned(id);
        self.spawned_member(id);
        id
    }

    /// Grass and far stand-ins should not enter the cascaded depth maps.
    pub fn set_casts_shadow(&mut self, id: EntityId, casts: bool) -> EngineResult<()> {
        let e = self
            .entities
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        if e.casts_shadow == casts {
            return Ok(());
        }
        e.casts_shadow = casts;
        self.redraw(id);
        Ok(())
    }

    pub(super) fn attach_albedo(
        &mut self,
        id: EntityId,
        textures: (Option<AlbedoMap>, Option<MaterialMaps>),
    ) -> EngineResult<()> {
        self.attach_albedo_by_content(id, textures, false)
    }

    /// [`Self::attach_albedo`]; `share` looks every map up by content (not
    /// only large ones), for textures many entities reuse.
    pub(crate) fn attach_albedo_by_content(
        &mut self,
        id: EntityId,
        (albedo, maps): (Option<AlbedoMap>, Option<MaterialMaps>),
        share: bool,
    ) -> EngineResult<()> {
        let key = texture_key(albedo.as_ref(), maps.as_ref(), share);
        self.attach_albedo_keyed(id, (albedo, maps), key)
    }

    /// [`Self::attach_albedo_by_content`] with the content key worked out
    /// already (see [`texture_key`]).
    pub(super) fn attach_albedo_keyed(
        &mut self,
        id: EntityId,
        (albedo, maps): (Option<AlbedoMap>, Option<MaterialMaps>),
        key: Option<u64>,
    ) -> EngineResult<()> {
        let map = match (albedo, &maps) {
            (Some(map), _) => map,
            // Maps need an albedo to ride along with: a white texel.
            (None, Some(_)) => white_texel(),
            (None, None) => return Ok(()),
        };
        let shared = key
            .and_then(|k| self.texture_by_content.get(&k).copied())
            .filter(|tid| self.textures.contains_key(tid));
        let tid = match shared {
            Some(tid) => tid,
            None => {
                let tid = self.register_texture(map)?;
                if let Some(maps) = maps {
                    self.surface_maps.insert(tid, std::sync::Arc::new(maps));
                }
                if let Some(k) = key {
                    self.texture_by_content.insert(k, tid);
                }
                self.auto_textures.insert(tid);
                tid
            }
        };
        self.replace_albedo(id, Some(tid))?;
        Ok(())
    }

    /// Remove an entity, its children (and theirs) and the lamps riding on
    /// them. [`Self::detach`] a child first to keep it.
    pub fn despawn(&mut self, id: EntityId) {
        self.forget_driven(id);
        self.components.forget(id);
        self.forget_ground(id);
        self.lod_members.remove(&id);
        self.level_copies.forget(id);
        self.packed_ahead.remove(&id);
        self.cpu_meshes.forget(id);
        self.sim_poses.remove(&id);
        self.entity_names.remove(&id);
        self.floating.airborne.remove(&id);
        self.walk_through.passable.remove(&id);
        self.forget_ragdoll(id);
        self.body_fx.remove_on(id);
        self.plumes.remove_on(id);
        self.pieces.retain(|(root, _)| *root != id);
        self.forget_interior(id);
        self.rooms.exterior.remove(&id);
        self.entity_rooms.remove(&id);
        if self.unseen.remove(&id) {
            self.unseen_rev += 1;
        }
        if self.buildings.contains_key(&id) || self.falling.iter().any(|p| p.building == id) {
            self.forget_building(id);
        }
        if let Some(made) = self.prefab_instances.remove(&id) {
            for lamp in made.lamps {
                self.remove_lamp(lamp);
            }
            for part in made.parts {
                self.despawn(part);
            }
        }
        let (children, lamps) = self.hierarchy.forget(id);
        for lamp in lamps {
            self.remove_lamp(lamp);
        }
        for child in children {
            self.despawn(child);
        }
        self.physics.remove(id);
        // Not at the next step: a ray before it would name one that is gone.
        self.physics.remove_character(id);
        let removed = self.entities.remove(&id);
        let removed_static = removed.is_some();
        let prototype = removed.as_ref().and_then(|e| e.instance_of);
        if let Some(tid) = removed.and_then(|e| e.albedo) {
            // The prototype still holds this map. Its own removal or
            // texture change will schedule the sweep when needed.
            if self.auto_textures.contains(&tid)
                && prototype
                    .and_then(|p| self.entities.get(&p))
                    .and_then(|e| e.albedo)
                    != Some(tid)
            {
                self.texture_sweep = true;
            }
        }
        if removed_static {
            // `entities()` skips ids that are gone; compact now and then.
            self.order_stale += 1;
            if self.order_stale > 256 && self.order_stale * 2 > self.order.len() {
                let entities = &self.entities;
                self.order.retain(|x| entities.contains_key(x));
                self.order_stale = 0;
            }
        }
        if self.animated.remove(&id).is_some() {
            // An event still waiting would name an entity that is gone: a
            // game reading it (a hoof on the ground under a horse) would
            // ask the world about nothing.
            self.anim_events.retain(|e| e.entity != id);
        }
        self.animated_order.retain(|x| *x != id);
        self.chunk_entities.retain(|_, eid| *eid != id);
        self.anchored_entities.remove(&id);
        self.anchored_chunks.retain(|_, c| c.entity != id);
        let linked = self.portals.iter().any(|p| p.a() == id || p.b() == id);
        self.portals.retain(|p| p.a() != id && p.b() != id);
        if removed_static && !linked {
            self.despawned_member(id, prototype);
        } else if removed_static || linked {
            self.bump_render_epoch();
        }
    }

    /// Horizontal anchor that render-space coordinates are measured from.
    pub fn render_origin(&self) -> RenderOrigin {
        self.render_origin
    }

    /// Rebase render space onto a new origin.
    ///
    /// Every anchored entity and chunk transform is recomputed from its
    /// immutable global anchor, so repeated rebases never accumulate drift.
    /// Unanchored content (plain [`Self::spawn`] / [`Self::set_chunk_built`])
    /// is left alone: it was authored directly in render space.
    pub fn set_render_origin(&mut self, origin: RenderOrigin) -> EngineResult<()> {
        if self.render_origin == origin {
            return Ok(());
        }
        self.ground.mark_rebuild();
        self.render_origin = origin;
        let places: Vec<(EntityId, GlobalPlace)> = self
            .anchored_entities
            .iter()
            .map(|(id, place)| (*id, *place))
            .collect();
        for (id, place) in places {
            let local = place.to_place(origin)?;
            let e = self
                .entities
                .get_mut(&id)
                .ok_or(EngineError::UnknownEntity)?;
            e.transform = local.to_matrix();
            e.bump_xform();
            self.hierarchy.mark_moved(id);
        }
        let chunks: Vec<AnchoredChunk> = self.anchored_chunks.values().copied().collect();
        for chunk in chunks {
            let offset = chunk.anchor.to_render(origin)?.vec3();
            let e = self
                .entities
                .get_mut(&chunk.entity)
                .ok_or(EngineError::UnknownEntity)?;
            e.transform = Mat4::from_translation(offset);
            e.bump_xform();
            self.hierarchy.mark_moved(chunk.entity);
        }
        self.bump_render_epoch();
        Ok(())
    }

    /// Render-space position of a global point under the active origin.
    pub fn to_render(&self, position: GlobalPosition) -> EngineResult<Vec3> {
        Ok(position.to_render(self.render_origin)?.vec3())
    }

    /// Global position of a render-space point under the active origin.
    pub fn to_global(&self, position: Vec3) -> EngineResult<GlobalPosition> {
        Ok(crate::space::RenderPosition::new(position)?.to_global(self.render_origin))
    }

    /// Spawn a mesh anchored in absolute world metres (survives rebasing).
    pub fn spawn_anchored(&mut self, mesh: Mesh, place: GlobalPlace) -> EngineResult<EntityId> {
        let local = place.to_place(self.render_origin)?;
        let albedo = (mesh.albedo().cloned(), mesh.material_maps().cloned());
        let id = self.spawn_built(mesh.build(), local.to_matrix());
        self.attach_albedo(id, albedo)?;
        self.anchored_entities.insert(id, place);
        Ok(id)
    }

    /// Move an anchored entity to a new global place.
    pub fn set_anchored_place(&mut self, id: EntityId, place: GlobalPlace) -> EngineResult<()> {
        if !self.anchored_entities.contains_key(&id) {
            return Err(EngineError::InvalidValue(format!(
                "entity {id} is not anchored; use set_place for render-space entities"
            )));
        }
        let local = place.to_place(self.render_origin)?;
        let e = self
            .entities
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        e.transform = local.to_matrix();
        e.bump_xform();
        self.anchored_entities.insert(id, place);
        self.touch(id);
        self.hierarchy.mark_moved(id);
        Ok(())
    }

    /// Upload a streamed chunk whose vertices are relative to `anchor`.
    ///
    /// Chunk-local vertices keep `f32` mesh precision independent of how far the
    /// chunk sits from the world origin.
    pub fn set_anchored_chunk(
        &mut self,
        id: ChunkId,
        anchor: GlobalPosition,
        built: BuiltMesh,
    ) -> EngineResult<EntityId> {
        let offset = anchor.to_render(self.render_origin)?.vec3();
        if let Some(existing) = self.anchored_chunks.remove(&id) {
            // Remesh needs a new GPU upload — swap entity id so the renderer rebuilds.
            self.despawn(existing.entity);
        }
        let material = self.chunk_material(&built);
        let entity = self.spawn_built(built, Mat4::from_translation(offset));
        if material.is_some() {
            self.entities
                .get_mut(&entity)
                .expect("just spawned")
                .material = material;
        }
        self.anchored_chunks
            .insert(id, AnchoredChunk { entity, anchor });
        Ok(entity)
    }

    pub fn clear_anchored_chunk(&mut self, id: ChunkId) {
        if let Some(chunk) = self.anchored_chunks.remove(&id) {
            self.despawn(chunk.entity);
        }
    }

    pub fn has_anchored_chunk(&self, id: ChunkId) -> bool {
        self.anchored_chunks.contains_key(&id)
    }

    pub fn anchored_chunk_count(&self) -> usize {
        self.anchored_chunks.len()
    }

    /// Drop every anchored chunk (leaving a world / regenerating).
    pub fn clear_anchored_chunks(&mut self) {
        let ids: Vec<ChunkId> = self.anchored_chunks.keys().copied().collect();
        for id in ids {
            self.clear_anchored_chunk(id);
        }
    }

    /// Pin the pointer to the window and hide it, for mouse-look.
    ///
    /// While locked, look deltas arrive as [`crate::input::Input::mouse_delta`]
    /// and the UI no longer steals input on hover. Release it before showing a
    /// menu or map the player has to click.
    ///
    /// This is a request, not a guarantee: the window drops the grab when it
    /// loses focus and when Escape is pressed, and clears the flag with it, so
    /// a game that wants the pointer back has to ask again. Nothing should pin
    /// the cursor without the player having asked for it — a grab taken on
    /// startup follows them out of the window.
    pub fn set_pointer_lock(&mut self, locked: bool) {
        self.pointer_lock = locked;
    }

    /// Ask for the window to be borderless fullscreen (`true`) or windowed
    /// again. Applied by the window loop after the frame. The player can
    /// also flip it with Ctrl+Enter or Alt+Enter (see
    /// [`World::set_fullscreen_shortcut`]); `fullscreen()` follows that.
    /// Headless runs only remember it.
    pub fn set_fullscreen(&mut self, on: bool) {
        self.fullscreen = on;
    }

    pub fn fullscreen(&self) -> bool {
        self.fullscreen
    }

    /// Whether Ctrl+Enter and Alt+Enter flip full screen (on by default).
    /// The engine takes that key press: neither egui nor `frame.input` sees
    /// it, so Enter in a menu or chat line does not fire with it. Turn it
    /// off when the game wants those keys for something else.
    pub fn set_fullscreen_shortcut(&mut self, on: bool) {
        self.fullscreen_shortcut = on;
    }

    pub fn fullscreen_shortcut(&self) -> bool {
        self.fullscreen_shortcut
    }

    pub fn pointer_lock(&self) -> bool {
        self.pointer_lock
    }

    /// The ray under the mouse cursor, `(origin, unit direction)`, for
    /// picking, digging and placing. With the pointer locked or the cursor
    /// outside the window it is the ray through the screen centre.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn f(world: &mut World, frame: &Frame) {
    /// let (eye, dir) = world.cursor_ray(frame);
    /// if let Some(hit) = world.voxel_terrain().and_then(|t| t.raycast(eye, dir, 300.0)) {
    ///     world.voxel_terrain_mut().unwrap().dig_sphere(hit, 3.0);
    /// }
    /// # }
    /// ```
    pub fn cursor_ray(&self, frame: &Frame) -> (Vec3, Vec3) {
        let (w, h) = (frame.width as f32, frame.height as f32);
        let at = frame
            .input
            .cursor()
            .filter(|_| !self.pointer_lock)
            .unwrap_or(glam::Vec2::new(w * 0.5, h * 0.5));
        self.camera().ray_through(at.x, at.y, w, h)
    }

    /// Moves the pointer in place of the mouse from the next frame on, so that a check can click
    /// what a player clicks: the UI, [`Input`](crate::input::Input) and [`Self::cursor_ray`] all
    /// see it, and the real mouse counts for nothing. Set it each time it moves or a button goes
    /// down or up (one frame each); `None` gives the mouse back.
    pub fn play_pointer(&mut self, pointer: Option<crate::played_pointer::PlayedPointer>) {
        self.played_pointer = pointer;
    }

    /// Whether Escape closes the window when nothing else takes it (no modal
    /// open, the pointer not locked). True by default. A game with its own
    /// pause or game menu turns it off and reads Escape itself
    /// (`frame.ui.ctx().input(|i| i.key_pressed(egui::Key::Escape))`); Escape
    /// still closes modals and releases the pointer first.
    pub fn set_escape_quits(&mut self, quits: bool) {
        self.escape_quits = quits;
    }

    pub fn escape_quits(&self) -> bool {
        self.escape_quits
    }

    /// While true, Escape cancels bind-listen only: no modal close, unlock, or quit.
    pub fn set_bind_listen(&mut self, listening: bool) {
        self.bind_listen = listening;
    }

    pub fn bind_listen(&self) -> bool {
        self.bind_listen
    }

    /// Capture `path` as a PNG after this frame has been drawn, UI included.
    pub fn queue_screenshot(&mut self, path: impl AsRef<Path>) {
        self.take_screenshot(crate::screenshot::Screenshot::new(path));
    }

    /// Take a picture of the window once this frame is drawn: with or
    /// without the UI, written at once or on a background thread
    /// ([`crate::screenshot::Screenshot`]).
    pub fn take_screenshot(&mut self, shot: crate::screenshot::Screenshot) {
        self.screenshot_queue.push(shot);
    }

    /// Background screenshots ([`crate::screenshot::Screenshot::in_background`])
    /// finished since the last call: the path written, or why it failed.
    pub fn take_written_screenshots(&mut self) -> Vec<EngineResult<PathBuf>> {
        std::mem::take(&mut self.screenshots_written)
    }

    /// Tell a waiting screenshot harness that the scene is ready.
    pub fn mark_ready(&mut self) {
        self.ready = true;
    }

    pub fn ready(&self) -> bool {
        self.ready
    }

    /// Let the game handle the window close button and OS close shortcuts
    /// on the next update. By default they exit immediately. Turning this
    /// off discards a pending request. Escape has its own setting,
    /// [`Self::set_escape_quits`].
    pub fn set_handle_close(&mut self, enabled: bool) {
        if enabled {
            self.close_request.get_or_insert(false);
        } else {
            self.close_request = None;
        }
    }

    /// Consume one or more window close requests since the last call.
    /// After opting in with [`Self::set_handle_close`], call this every
    /// update and use [`Self::request_exit`] once it is safe to quit.
    pub fn take_close_requested(&mut self) -> bool {
        self.close_request.as_mut().is_some_and(std::mem::take)
    }

    /// True when the next game update owns the close decision.
    pub(crate) fn defer_close_request(&mut self) -> bool {
        let Some(pending) = &mut self.close_request else {
            return false;
        };
        *pending = true;
        true
    }

    /// Close the window after this frame, once any queued shots have been written.
    pub fn request_exit(&mut self) {
        self.exit_requested = true;
    }

    pub(crate) fn has_screenshot_queued(&self) -> bool {
        !self.screenshot_queue.is_empty()
    }

    /// Whether a queued picture wants the UI (`.0`) or the world alone (`.1`).
    pub(crate) fn screenshot_kinds(&self) -> (bool, bool) {
        let q = &self.screenshot_queue;
        (q.iter().any(|s| s.ui), q.iter().any(|s| !s.ui))
    }

    pub(crate) fn take_screenshot_queue(&mut self) -> Vec<crate::screenshot::Screenshot> {
        std::mem::take(&mut self.screenshot_queue)
    }

    pub(crate) fn take_exit_requested(&mut self) -> bool {
        let wanted = self.exit_requested;
        self.exit_requested = false;
        wanted
    }
}

#[cfg(test)]
mod tests {
    use super::World;

    #[test]
    fn window_close_is_immediate_unless_the_game_handles_it() {
        let mut world = World::new();
        assert!(!world.defer_close_request());
        assert!(!world.take_close_requested());
        world.set_handle_close(true);
        assert!(world.defer_close_request());
        assert!(world.defer_close_request());
        world.set_handle_close(true);
        assert!(world.take_close_requested());
        assert!(!world.take_close_requested());
        assert!(!world.take_exit_requested(), "the game may cancel");

        assert!(world.defer_close_request());
        world.set_handle_close(false);
        assert!(!world.take_close_requested());
        assert!(!world.defer_close_request());

        world.set_handle_close(true);
        assert!(world.defer_close_request());
        assert!(world.take_close_requested());
        world.request_exit();
        assert!(world.take_exit_requested());
    }
}
