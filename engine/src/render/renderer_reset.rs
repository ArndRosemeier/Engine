//! Dropping the old scene's GPU copies after [`World::reset`].
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::*;

impl Renderer {
    /// Runs once per [`World::reset`], before the frame's sync: every GPU
    /// copy made from the old scene goes (meshes, characters, cloth, crowds,
    /// textures and materials, terrain, water, decals, building damage,
    /// cached shadows and history), so nothing of it is drawn again or
    /// taken for part of the new scene. Pipelines, the window's buffers and
    /// the shader cache stay.
    pub(super) fn forget_world_if_reset(&mut self, world: &World) {
        if world.generation() == self.world_generation {
            return;
        }
        self.world_generation = world.generation();
        // Meshes and instance batches.
        self.gpu_meshes.clear();
        self.draw_records.clear();
        self.prepacked.clear();
        self.gpu_instance_batches.clear();
        if let Some(mega) = self.mega_instances.as_mut() {
            mega.clear();
        }
        self.gpu_batch_sources_stale = true;
        // Characters, their models (keyed by address, which a new model may
        // reuse) and cloth.
        self.gpu_skinned.clear();
        self.cloths.clear();
        self.cloth_places.clear();
        self.gpu_skinned_meshes.clear();
        self.skinned_reach.clear();
        self.skin_prep.retain(|_| false);
        self.skin_warm.clear();
        self.crowd.forget();
        // Textures and materials.
        self.gpu_textures.clear();
        self.gpu_mesh_albedo.clear();
        self.held_maps.clear();
        self.cutout_albedo.clear();
        self.non_opaque_albedo.clear();
        self.gpu_materials.clear();
        self.gpu_water_materials.clear();
        // Terrain, grass, ground paint and water.
        self.clipmap = None;
        self.portal_grass = None;
        self.portal_grass_input = None;
        self.voxel.clear();
        self.lands.clear();
        self.ground_paint = ground_paint::GroundPaintGpu::new(
            &self.device,
            &self.queue,
            &self.pipelines.ground_paint_layout,
        );
        self.water_gpu.forget();
        // Decals and broken building parts.
        self.shadow.decals.forget();
        self.queue.write_buffer(
            &self.shadow.element_states,
            0,
            bytemuck::cast_slice(&vec![0u32; ELEMENT_STATE_WORDS]),
        );
        // Moves, cached shadows, reflections and the frame history.
        self.moved_at.clear();
        self.carried.clear();
        self.rigid_moves.clear();
        self.new_pictures.clear();
        self.settling.clear();
        self.static_shadow_epoch += 1;
        self.lamp_shadow_epoch += 1;
        self.shadow_cache_policy.reset_all();
        self.terrain_bundle_ids.clear();
        self.terrain_bundle = [None, None];
        self.invalidate_shadow_bundles();
        self.reflect.clear_captured();
        self.taa.reset();
        // Everything is synced afresh.
        self.synced_render_epoch = u64::MAX;
        self.synced_instance_epoch = u64::MAX;
        self.synced_resource_epoch = u64::MAX;
        self.draw_source_epoch = u64::MAX;
        self.shadow_source_epoch = u64::MAX;
        self.reupload_seen = world.reupload;
    }
}
