//! Entities, chunks, textures, materials, instances, camera helpers and procedural terrain.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;

impl World {
    pub fn entity(&self, id: EntityId) -> EngineResult<&Entity> {
        self.entities.get(&id).ok_or(EngineError::UnknownEntity)
    }

    pub(crate) fn entities(&self) -> impl Iterator<Item = (EntityId, &Entity)> {
        self.order
            .iter()
            .filter_map(|id| self.entities.get(id).map(|e| (*id, e)))
    }

    pub(crate) fn contains_entity(&self, id: EntityId) -> bool {
        self.entities.contains_key(&id)
    }

    pub(crate) fn contains_animated(&self, id: EntityId) -> bool {
        self.animated.contains_key(&id)
    }

    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Replace or create a streamed chunk mesh (infinite terrain / LOD).
    pub fn set_chunk(&mut self, key: IVec3, mesh: Mesh) -> EntityId {
        self.set_chunk_built(key, mesh.build())
    }

    /// Like [`set_chunk`] but accepts a pre-built mesh (for background generation).
    pub fn set_chunk_built(&mut self, key: IVec3, built: BuiltMesh) -> EntityId {
        if let Some(&id) = self.chunk_entities.get(&key) {
            // Remesh requires a new GPU upload — swap entity id so renderer rebuilds.
            self.despawn(id);
            self.chunk_entities.remove(&key);
        }
        let material = self.chunk_material(&built);
        let id = self.spawn_built(built, Mat4::IDENTITY);
        if material.is_some() {
            self.entities.get_mut(&id).expect("just spawned").material = material;
        }
        self.chunk_entities.insert(key, id);
        id
    }

    /// Pick the default material for a streamed layer from its opacity.
    ///
    /// A fully opaque layer is ground; a fully translucent one is a water
    /// sheet. Mixed layers are left to the plain lit pipeline.
    pub(super) fn chunk_material(&self, built: &BuiltMesh) -> Option<SurfaceMaterialRef> {
        if built.index_count() == 0 {
            return None;
        }
        if built.opaque_index_count == built.index_count() {
            return self
                .default_terrain_material
                .map(SurfaceMaterialRef::Terrain);
        }
        if built.opaque_index_count == 0 {
            return self.default_water_material.map(SurfaceMaterialRef::Water);
        }
        None
    }

    /// Create an RGBA8 texture from raw bytes (`width * height * 4`).
    pub fn create_texture_rgba(
        &mut self,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> EngineResult<TextureId> {
        self.register_texture(CpuTexture {
            width,
            height,
            rgba: rgba.into(),
        })
    }

    pub(super) fn register_texture(&mut self, map: CpuTexture) -> EngineResult<TextureId> {
        let (width, height) = (map.width, map.height);
        if width == 0 || height == 0 {
            return Err(EngineError::InvalidValue(
                "texture size must be non-zero".into(),
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidValue("texture dimensions overflow".into()))?;
        if map.rgba.len() != expected {
            return Err(EngineError::InvalidValue(format!(
                "texture rgba len {} != {}x{}x4",
                map.rgba.len(),
                width,
                height
            )));
        }
        let id = TextureId(self.next_texture_id);
        self.next_texture_id += 1;
        self.textures.insert(id, map);
        self.bump_resource_epoch();
        Ok(id)
    }

    /// Replace a texture's pixels with new ones of the same size: pictures
    /// that change every frame, such as video or a painted canvas. Meshes
    /// showing it ([`Self::set_entity_texture`]) change on the next drawn
    /// frame, without a scene resync. Whether the texture has see-through
    /// texels is decided when it is first drawn, so keep a video opaque.
    pub fn update_texture_rgba(&mut self, id: TextureId, rgba: Vec<u8>) -> EngineResult<()> {
        let t = self.textures.get_mut(&id).ok_or_else(|| {
            EngineError::InvalidValue(format!("update_texture_rgba: no texture {id}"))
        })?;
        if rgba.len() != t.rgba.len() {
            return Err(EngineError::InvalidValue(format!(
                "update_texture_rgba: {} bytes for a {}x{} texture (needs {})",
                rgba.len(),
                t.width,
                t.height,
                t.rgba.len()
            )));
        }
        let cells = crate::changed_texels::changed(&t.rgba.texels(), &rgba, t.width as usize);
        t.rgba = rgba.into();
        match self.texture_updates.iter_mut().find(|(t, _)| *t == id) {
            Some((_, all)) => all.iter_mut().zip(cells).for_each(|(a, c)| *a |= c),
            None => self.texture_updates.push((id, cells)),
        }
        // The first rewrite: the renderer stores it again, uncompressed, and
        // the meshes showing it pick up the new copy.
        if self.live_textures.insert(id) {
            let users: Vec<EntityId> = self
                .entities
                .iter()
                .filter(|(_, e)| e.albedo == Some(id))
                .map(|(k, _)| *k)
                .collect();
            for e in users {
                self.redraw(e);
            }
            self.bump_resource_epoch();
        }
        Ok(())
    }

    /// Draw an entity with a texture the game made
    /// ([`Self::create_texture_rgba`]) in place of its mesh's own albedo
    /// map, sampled with the mesh's UVs. Many entities may share one.
    pub fn set_entity_texture(&mut self, id: EntityId, texture: TextureId) -> EngineResult<()> {
        if !self.textures.contains_key(&texture) {
            return Err(EngineError::InvalidValue(format!(
                "set_entity_texture: no texture {texture}"
            )));
        }
        if self.replace_albedo(id, Some(texture))? {
            self.bump_resource_epoch();
        }
        Ok(())
    }

    /// The one change path for an existing entity's map. Reapplying
    /// the same binding must not invalidate the entire renderer.
    pub(super) fn replace_albedo(
        &mut self,
        id: EntityId,
        texture: Option<TextureId>,
    ) -> EngineResult<bool> {
        let entity = self
            .entities
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        if entity.albedo == texture {
            return Ok(false);
        }
        if entity
            .albedo
            .is_some_and(|old| self.auto_textures.contains(&old))
        {
            self.texture_sweep = true;
        }
        entity.albedo = texture;
        self.redraw(id);
        Ok(true)
    }

    /// Free a texture the game made. Entities still showing it are drawn
    /// without a texture (white) from then on.
    pub fn remove_texture(&mut self, id: TextureId) -> EngineResult<()> {
        if self.textures.remove(&id).is_none() {
            return Err(EngineError::InvalidValue(format!(
                "remove_texture: no texture {id}"
            )));
        }
        self.auto_textures.remove(&id);
        self.surface_maps.remove(&id);
        self.texture_by_content.retain(|_, t| *t != id);
        self.texture_updates.retain(|(t, _)| *t != id);
        self.live_textures.remove(&id);
        if self.feed_textures.remove(&id).is_some() {
            self.camera_feed = self.camera_feed.filter(|f| f.picture != id);
        }
        let users: Vec<EntityId> = self
            .entities
            .iter()
            .filter(|(_, e)| e.albedo == Some(id))
            .map(|(k, _)| *k)
            .collect();
        for e in users {
            self.replace_albedo(e, None)?;
        }
        self.bump_resource_epoch();
        Ok(())
    }

    /// The textures whose pixels changed since the last call (the renderer
    /// rewrites them on the card), each with the parts that differ.
    pub(crate) fn take_texture_updates(
        &mut self,
    ) -> Vec<(TextureId, crate::changed_texels::Cells)> {
        std::mem::take(&mut self.texture_updates)
    }

    /// Whether the game rewrites this texture ([`Self::update_texture_rgba`]):
    /// such textures stay uncompressed on the card.
    pub(crate) fn texture_is_live(&self, id: TextureId) -> bool {
        self.live_textures.contains(&id)
    }

    /// Load a PNG from disk into an RGBA8 texture.
    pub fn load_texture_png(&mut self, path: impl AsRef<Path>) -> EngineResult<TextureId> {
        let (w, h, rgba) = load_rgba8_png(path)?;
        self.create_texture_rgba(w, h, rgba)
    }

    /// Create a built-in tileable terrain albedo.
    pub fn create_terrain_albedo(
        &mut self,
        kind: TerrainAlbedo,
        size: u32,
        seed: u32,
    ) -> EngineResult<TextureId> {
        let (w, h, rgba) = generate_terrain_albedo(kind, size, seed);
        self.create_texture_rgba(w, h, rgba)
    }

    /// Create a lush/dry/moor/sand/rock terrain material (world-XZ sampling).
    pub fn create_terrain_material(
        &mut self,
        desc: TerrainMaterialDesc,
    ) -> EngineResult<MaterialId> {
        for tid in [
            desc.grass,
            desc.grass_dry,
            desc.grass_moor,
            desc.mud,
            desc.tundra,
            desc.scree,
            desc.sand,
            desc.rock,
        ] {
            if !self.textures.contains_key(&tid) {
                return Err(EngineError::UnknownTexture);
            }
        }
        if desc.metres_per_tile <= 0.0 {
            return Err(EngineError::InvalidValue(
                "metres_per_tile must be > 0".into(),
            ));
        }
        let id = MaterialId(self.next_material_id);
        self.next_material_id += 1;
        self.materials.insert(id, TerrainMaterial { desc });
        self.bump_resource_epoch();
        Ok(id)
    }

    /// Fully-opaque chunk uploads (`set_chunk_built`) receive this material.
    pub fn set_default_terrain_material(&mut self, material: Option<MaterialId>) {
        self.default_terrain_material = material;
    }

    /// Create an animated water material.
    pub fn create_water_material(
        &mut self,
        desc: WaterMaterialDesc,
    ) -> EngineResult<WaterMaterialId> {
        if desc.depth_scale_m <= 0.0 || desc.wave_length_m <= 0.0 {
            return Err(EngineError::InvalidValue(
                "water depth scale and wave length must be > 0".into(),
            ));
        }
        let id = WaterMaterialId(self.next_material_id);
        self.next_material_id += 1;
        self.water_materials.insert(id, WaterMaterial { desc });
        self.bump_resource_epoch();
        Ok(id)
    }

    /// Fully-translucent chunk layers receive this material.
    pub fn set_default_water_material(&mut self, material: Option<WaterMaterialId>) {
        self.default_water_material = material;
    }

    pub fn set_entity_material(
        &mut self,
        id: EntityId,
        material: Option<SurfaceMaterialRef>,
    ) -> EngineResult<()> {
        match material {
            Some(SurfaceMaterialRef::Terrain(mat)) if !self.materials.contains_key(&mat) => {
                return Err(EngineError::UnknownMaterial)
            }
            Some(SurfaceMaterialRef::Water(mat)) if !self.water_materials.contains_key(&mat) => {
                return Err(EngineError::UnknownMaterial)
            }
            Some(SurfaceMaterialRef::Custom(mat)) if self.custom_material(mat).is_none() => {
                return Err(EngineError::UnknownMaterial)
            }
            _ => {}
        }
        let e = self
            .entities
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        if e.material == material {
            return Ok(());
        }
        self.ground.material_changed(id, e.material, material);
        e.material = material;
        self.redraw(id);
        Ok(())
    }

    /// Replace the placements of an instanced entity (see [`Self::spawn_many`]).
    ///
    /// Only the instance buffer is rewritten, so a scatter layer can follow the
    /// streamed world every frame without re-uploading its mesh.
    pub fn set_instances(&mut self, id: EntityId, places: &[Place]) -> EngineResult<()> {
        if places.len() as u64 > self.limits.max_instances_per_spawn {
            return Err(EngineError::ResourceLimit(format!(
                "set_instances has {} instances (limit {})",
                places.len(),
                self.limits.max_instances_per_spawn
            )));
        }
        let e = self
            .entities
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        if !e.instanced {
            return Err(EngineError::InvalidValue(format!(
                "entity {id} was not spawned instanced; use set_place"
            )));
        }
        e.instances.clear();
        e.instances
            .extend(places.iter().copied().map(Place::to_instance));
        e.bump_xform();
        // A touch even when the list empties or fills: the renderer brings
        // the batches of touched instanced entities up to date.
        self.touch(id);
        Ok(())
    }

    /// Changes an instanced entity's list for `list`, which gets the old one:
    /// no copy, for lists that are filled anew each frame.
    pub(crate) fn swap_instances(
        &mut self,
        id: EntityId,
        list: &mut Vec<crate::place::MeshInstance>,
    ) {
        let Some(e) = self.entities.get_mut(&id) else {
            return;
        };
        if e.instances.is_empty() && list.is_empty() {
            return;
        }
        std::mem::swap(&mut e.instances, list);
        e.bump_xform();
        self.touch(id);
    }

    /// Reserve room in an instanced entity's GPU batch slot without drawing
    /// placeholder instances.
    ///
    /// Streaming systems should reserve their known per-cell maximum before
    /// filling a reusable entity. Later instance-count changes within this
    /// capacity remain partial writes instead of rebuilding the whole batch.
    pub fn reserve_instances(&mut self, id: EntityId, minimum_capacity: usize) -> EngineResult<()> {
        if minimum_capacity as u64 > self.limits.max_instances_per_spawn {
            return Err(EngineError::ResourceLimit(format!(
                "reserve_instances requested {minimum_capacity} instances (limit {})",
                self.limits.max_instances_per_spawn
            )));
        }
        let entity = self
            .entities
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        if !entity.instanced {
            return Err(EngineError::InvalidValue(format!(
                "entity {id} was not spawned instanced; it cannot reserve instances"
            )));
        }
        if minimum_capacity <= entity.instance_reserve {
            return Ok(());
        }
        entity.instance_reserve = minimum_capacity;
        self.redraw(id);
        Ok(())
    }

    /// Seconds since start, for materials that animate.
    pub fn set_time(&mut self, seconds: f32) {
        self.time = seconds;
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    /// Textures the world holds (the game's own and those made from mesh
    /// albedo maps). Stays flat in a streamed world: a map made for a mesh
    /// is freed when no entity draws with it any more.
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Free the textures made from mesh albedo maps that no entity draws
    /// with any more (their entities were despawned or got a new map).
    /// Runs once a frame, and only does work after such a change, so an
    /// entity that is despawned and its pieces spawned in the same frame
    /// (shatter) keeps its texture.
    pub(crate) fn tick_textures(&mut self) {
        if !std::mem::take(&mut self.texture_sweep) {
            return;
        }
        let used: HashSet<TextureId> = self.entities.values().filter_map(|e| e.albedo).collect();
        let gone: Vec<TextureId> = self
            .auto_textures
            .iter()
            .copied()
            .filter(|t| !used.contains(t))
            .collect();
        if gone.is_empty() {
            return;
        }
        for t in &gone {
            self.auto_textures.remove(t);
            self.textures.remove(t);
            self.surface_maps.remove(t);
        }
        let textures = &self.textures;
        self.texture_by_content
            .retain(|_, t| textures.contains_key(t));
        self.bump_resource_epoch();
    }

    pub(crate) fn textures(&self) -> &HashMap<TextureId, CpuTexture> {
        &self.textures
    }

    pub(crate) fn surface_maps(&self, id: TextureId) -> Option<&std::sync::Arc<MaterialMaps>> {
        self.surface_maps.get(&id)
    }

    pub(crate) fn materials(&self) -> &HashMap<MaterialId, TerrainMaterial> {
        &self.materials
    }

    pub(crate) fn water_materials(&self) -> &HashMap<WaterMaterialId, WaterMaterial> {
        &self.water_materials
    }

    /// Remove a streamed chunk if present.
    pub fn clear_chunk(&mut self, key: IVec3) {
        if let Some(id) = self.chunk_entities.remove(&key) {
            self.despawn(id);
        }
    }

    pub fn has_chunk(&self, key: IVec3) -> bool {
        self.chunk_entities.contains_key(&key)
    }

    /// First-person camera (yaw in degrees, 0 = +Z; pitch positive is up).
    pub fn look_first_person(
        &mut self,
        eye: impl Into<Vec3>,
        yaw_degrees: f32,
        pitch_degrees: f32,
    ) {
        // Keep the game's lens (World::set_camera_lens): only the pose changes.
        let (fov, near) = (self.camera.fov_y_degrees(), self.camera.near());
        self.camera = Camera::first_person(eye, yaw_degrees, pitch_degrees).with_lens(
            fov,
            near,
            self.view_distance,
        );
    }

    /// Third-person follow camera (yaw in degrees, 0 = +Z).
    pub fn look_follow(
        &mut self,
        target: impl Into<Vec3>,
        yaw_degrees: f32,
        distance: f32,
        height: f32,
    ) {
        // Keep the game's lens (World::set_camera_lens): only the pose changes.
        let (fov, near) = (self.camera.fov_y_degrees(), self.camera.near());
        self.camera = Camera::follow(target, yaw_degrees, distance, height).with_lens(
            fov,
            near,
            self.view_distance,
        );
    }

    /// Third-person camera behind an entity (a player), pulled in when a
    /// wall, a body or the ground is between the player's head and where
    /// the camera wants to be, so it never looks through walls. Yaw in
    /// degrees (0 = +Z), the direction the player faces; `distance` back
    /// and `height` up, in metres. The entity itself is ignored.
    pub fn look_follow_entity(
        &mut self,
        entity: EntityId,
        yaw_degrees: f32,
        distance: f32,
        height: f32,
    ) -> EngineResult<()> {
        let feet = self.world_transform(entity)?.w_axis.truncate();
        let head = feet + Vec3::Y * 1.4;
        let want = -Camera::facing_xz(yaw_degrees) * distance + Vec3::Y * (height - 1.4);
        let length = want.length();
        let room = if length > 1e-3 {
            self.cast_sphere_ignoring(head, want, 0.3, length, entity)
                .map_or(1.0, |hit| (hit.distance / length).clamp(0.0, 1.0))
        } else {
            1.0
        };
        // Keep a little room so the camera does not touch the player.
        let room = room.max(0.25 / distance.max(0.25));
        self.look_follow(
            feet,
            yaw_degrees,
            distance * room,
            1.4 + (height - 1.4) * room,
        );
        Ok(())
    }

    /// A camera at `eye` looking at `target` with its own `up` (for a world
    /// where down changes, see [`Camera::with_up`]). Set it every frame.
    pub fn look_at_up(
        &mut self,
        eye: impl Into<Vec3>,
        target: impl Into<Vec3>,
        up: impl Into<Vec3>,
    ) {
        let lens = (self.camera.fov_y_degrees(), self.camera.near());
        self.camera =
            Camera::look_at(eye, target)
                .with_up(up)
                .with_lens(lens.0, lens.1, self.view_distance);
    }

    /// First-person camera at `eye`, looking along `forward`, with its own
    /// `up`. `forward` may point anywhere except straight along `up`.
    pub fn look_first_person_up(
        &mut self,
        eye: impl Into<Vec3>,
        forward: impl Into<Vec3>,
        up: impl Into<Vec3>,
    ) {
        let (eye, forward, up) = (eye.into(), forward.into(), up.into());
        let up = up.try_normalize().unwrap_or(Vec3::Y);
        let mut f = forward.try_normalize().unwrap_or(Vec3::Z);
        if f.dot(up).abs() > 0.999 {
            // Straight along up: tip it a little so the view stays defined.
            f = (f + up.any_orthonormal_vector() * 0.05).normalize();
        }
        self.look_at_up(eye, eye + f, up);
    }

    /// [`Self::look_follow_entity`] for a world where down changes: behind
    /// the entity, facing `forward` (any direction across `up`), `distance`
    /// back and `height` along `up`, pulled in when something is in the way.
    /// Use the character's smoothed up (see `CharacterState::up`).
    pub fn look_follow_entity_up(
        &mut self,
        entity: EntityId,
        up: impl Into<Vec3>,
        forward: impl Into<Vec3>,
        distance: f32,
        height: f32,
    ) -> EngineResult<()> {
        let up = up.into().try_normalize().unwrap_or(Vec3::Y);
        let forward = forward.into();
        let forward = (forward - up * forward.dot(up))
            .try_normalize()
            .unwrap_or_else(|| up.any_orthonormal_vector());
        let feet = self.world_transform(entity)?.w_axis.truncate();
        let head = feet + up * 1.4;
        let want = -forward * distance + up * (height - 1.4);
        let length = want.length();
        let room = if length > 1e-3 {
            self.cast_sphere_ignoring(head, want, 0.3, length, entity)
                .map_or(1.0, |hit| (hit.distance / length).clamp(0.0, 1.0))
        } else {
            1.0
        };
        let room = room.max(0.25 / distance.max(0.25));
        self.look_at_up(head + want * room, head, up);
        Ok(())
    }

    /// How far the camera helpers may see, in metres.
    ///
    /// The helpers rebuild the camera every frame, so a game that reaches into
    /// `world.camera.far()` has it overwritten on the next one; this is the knob
    /// that survives. Depth is reversed, so a horizon-scale distance costs
    /// nothing in precision.
    pub fn set_view_distance(&mut self, metres: f32) -> EngineResult<()> {
        if !(metres.is_finite() && metres > self.camera.near()) {
            return Err(EngineError::InvalidValue(format!(
                "view distance must be finite and beyond the near plane, got {metres}"
            )));
        }
        self.view_distance = metres;
        self.camera =
            self.camera
                .clone()
                .with_lens(self.camera.fov_y_degrees(), self.camera.near(), metres);
        Ok(())
    }

    pub fn view_distance(&self) -> f32 {
        self.view_distance
    }

    /// Enable GPU procedural terrain (clipmap). Replaces any previous proc terrain.
    /// Its texture layers start generating in the background right away, so
    /// they are ready by the first frame.
    pub fn set_proc_terrain(&mut self, terrain: ProcTerrain) {
        if let Some(layers) = &terrain.layers {
            let list: Vec<crate::texgen::Layer> =
                layers.as_array().iter().map(|&l| l.into()).collect();
            crate::texgen::prepare_in_background(&list);
        }
        self.height_field = Some(HeightField::new(terrain.rules.clone()));
        self.proc_terrain = Some(terrain);
    }

    /// Clear GPU procedural terrain (mesh-only mode).
    pub fn clear_proc_terrain(&mut self) {
        self.proc_terrain = None;
        self.height_field = None;
    }

    /// Update clipmap focus (usually the walker position).
    pub fn set_proc_focus(&mut self, focus: impl Into<Vec3>) {
        let focus = focus.into();
        if let Some(t) = self.proc_terrain.as_mut() {
            t.focus = focus;
        }
    }

    /// Height from the GPU terrain formula (CPU portable noise). Falls back to 0.
    pub fn proc_height_at(&self, x: f32, z: f32) -> f32 {
        self.height_field
            .as_ref()
            .map(|f| f.height_at(x, z))
            .unwrap_or(0.0)
    }

    /// Walkable height matching the rendered clipmap surface (finest-ring triangles).
    pub fn proc_walk_height(&self, x: f32, z: f32) -> f32 {
        match (&self.height_field, &self.proc_terrain) {
            (Some(field), Some(proc)) => {
                field.walk_height_on_clipmap(x, z, &proc.config, proc.focus)
            }
            (Some(field), None) => field.height_at(x, z),
            _ => 0.0,
        }
    }

    pub(crate) fn proc_terrain(&self) -> Option<&ProcTerrain> {
        self.proc_terrain.as_ref()
    }

    pub(crate) fn height_field(&self) -> Option<&HeightField> {
        self.height_field.as_ref()
    }
}
