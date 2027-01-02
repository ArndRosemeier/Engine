//! One frame: render_with, screenshots, scene uniforms and the world pass encoder.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::mega_instance::Detail;
use super::*;
use crate::land_curve::LandCurve;
use crate::snow_cover::SnowCover;

impl Renderer {
    /// Render the 3D world, then invoke `after` for overlay passes (egui).
    pub fn render_with(
        &mut self,
        sc: Scene<'_>,
        after: impl FnOnce(&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder, &wgpu::TextureView),
    ) -> Result<(), wgpu::SurfaceError> {
        let vw = sc.view();
        self.follow_render_scale(vw);
        self.gpu_stats.render_scale_pct = (self.render_scale * 100.0).round() as u32;
        self.occlusion_active = match vw.occlusion_mode() {
            crate::world::OcclusionMode::Off => false,
            crate::world::OcclusionMode::On => true,
            crate::world::OcclusionMode::Auto => {
                // Meshes and instanced batches (stalls, crates, plants) both
                // count: the depth pyramid culls both.
                let mut counts = self.occlusion.counts();
                counts.tris_tested += self.instance_tris.tested;
                counts.tris_hidden += self.instance_tris.hidden();
                let mega_batches = self
                    .mega_instances
                    .as_ref()
                    .filter(|_| self.mega_active)
                    .map_or(0, |m| m.active_batch_count());
                let candidates = self.gpu_scene.as_ref().map_or(0, |s| s.slots.len())
                    + self.draw_opaque.len()
                    + self.batch_opaque.len()
                    + mega_batches;
                self.occlusion_auto.decide(candidates, counts)
            }
        };
        let mut t = crate::platform::time::Instant::now();
        // The scene draws into Engine's own targets, and only the last
        // steps (post-processing, the UI) into the window's image. So the
        // scene is recorded and sent to the GPU first, and the window's
        // image is waited for afterwards: the GPU starts on the scene while
        // the display is still busy. The queue runs submissions in order,
        // so the post-processing always reads the finished scene.
        // The frame's encoder was begun by the sync phase, which recorded
        // the land's and the water's updates at its head.
        let mut encoder = self
            .frame_encoder
            .take()
            .expect("Renderer::sync_land_and_water runs before each frame that is drawn");
        if self.occlusion_active {
            self.occlusion.collect(&self.device);
            self.instance_tris = self.instance_tally.collect().add(self.mega_tally.collect());
            self.gpu_stats.occlusion_inst_ktris = self.instance_tris.tested / 1000;
            self.gpu_stats.occlusion_inst_hidden_ktris = self.instance_tris.hidden() / 1000;
        } else {
            self.instance_tally.clear();
            self.mega_tally.clear();
            self.instance_tris = Default::default();
        }
        self.portal_sight.collect(&self.device);
        let taa_on = vw.taa() && taa_env_enabled();
        let (width, height) = (self.config.width.max(1), self.config.height.max(1));
        // Jitter moves by a fraction of a scene pixel (smaller than a window
        // pixel when the scene is drawn at a lower scale).
        let (scene_w, scene_h) = self.scene_size();
        self.taa_jitter = if taa_on {
            self.taa_frame = self.taa_frame.wrapping_add(1);
            let j = taa::jitter_pixels(self.taa_frame);
            glam::Vec2::new(j.x * 2.0 / scene_w as f32, j.y * 2.0 / scene_h as f32)
        } else {
            glam::Vec2::ZERO
        };
        let (scene_view, scene_resolve) = self.postprocess.scene_attachment();
        // Command buffers recorded on other threads, in submission order,
        // all before `encoder`'s own (submitted together, so every buffer
        // write of this frame lands before any of them runs).
        let mut recorded: Vec<wgpu::CommandBuffer> = Vec::new();
        self.encode_world(
            &mut encoder,
            &mut recorded,
            &scene_view,
            scene_resolve.as_ref(),
            sc,
            vw,
        );
        let drew_view = self.encode_screen_view(sc, vw, &mut encoder);
        self.diagnose(sc);
        self.mark_gpu(&mut encoder, Mark::SceneDone);
        self.cpu_spans.mark("render.world", &mut t);
        {
            let aspect = width as f32 / height as f32;
            let view_proj =
                taa::jittered(vw.scene_camera().view_projection(aspect), self.taa_jitter);
            let (scene_view, scene_texture) = self.postprocess.scene_target();
            self.water_gpu.encode(
                &self.device,
                &self.queue,
                &mut encoder,
                &self.depth_texture,
                water_gpu::WaterFrame {
                    scene_view,
                    scene_texture,
                    late: Some(&self.late_draws),
                    second: None,
                    scene_bind: self.pipelines.scene_bind_group(self.main_uniform_slot),
                    view_proj,
                },
            );
        }
        if let Some(globe) = self.globe.as_mut().filter(|_| vw.globe().is_some()) {
            let (scene_view, _) = self.postprocess.scene_target();
            globe.draw_clouds(
                &self.device,
                &mut encoder,
                scene_view,
                &self.depth_texture,
                self.main_uniform_slot,
            );
        }
        self.mark_gpu(&mut encoder, Mark::WaterDone);
        self.cpu_spans.mark("render.water", &mut t);
        {
            let camera = vw.scene_camera();
            let aspect = width as f32 / height as f32;
            let view_proj = taa::jittered(camera.view_projection(aspect), self.taa_jitter);
            let (scene_view, scene_texture) = self.postprocess.scene_target();
            let (scene_view, scene_texture) = (scene_view.clone(), scene_texture.clone());
            let bodies: Vec<_> = sc
                .body_fx()
                .iter()
                .filter_map(|fx| {
                    let gpu = self.gpu_skinned.get(&fx.entity).filter(|g| g.is_posed())?;
                    self.frustum
                        .intersects(gpu.bounds)
                        .then(|| (gpu, fx_volumes_gpu::BodyRaw::of(fx)))
                })
                .collect();
            let drew_veils = self.fx_volumes.encode_bodies(
                &self.device,
                &self.queue,
                &mut encoder,
                &scene_view,
                &scene_texture,
                self.pipelines.scene_bind_group(self.main_uniform_slot),
                self.taa.reactive_view(),
                view_proj,
                camera.eye(),
                &bodies,
            );
            self.fx_volumes.curved = vw.land_curve().is_some();
            let drew_volumes = self.fx_volumes.encode(
                &self.device,
                &self.queue,
                &mut encoder,
                &scene_view,
                &scene_texture,
                self.taa.reactive_view(),
                self.pipelines.scene_bind_group(self.main_uniform_slot),
                view_proj,
                camera.eye(),
            );
            let drew_lines = self.fx_lines.encode(
                &self.device,
                &self.queue,
                &mut encoder,
                &scene_view,
                self.taa.reactive_view(),
                self.pipelines.scene_bind_group(self.main_uniform_slot),
                (scene_texture.width(), scene_texture.height()),
                view_proj,
                camera.projection_matrix(aspect),
                camera.eye(),
            );
            if drew_veils || drew_volumes || drew_lines || drew_view {
                self.taa.mark_reactive_dirty();
            }
            self.particles.encode_draw(
                &self.queue,
                &mut encoder,
                &scene_view,
                self.pipelines.scene_bind_group(self.main_uniform_slot),
                view_proj,
                camera.eye(),
                vw.living_in(),
            );
        }
        self.mark_gpu(&mut encoder, Mark::FxDone);
        if vw.screen_space_reflections().is_some() {
            let camera = vw.scene_camera();
            let aspect = width as f32 / height as f32;
            let projection = taa::jittered(camera.projection_matrix(aspect), self.taa_jitter);
            let view_proj = taa::jittered(camera.view_projection(aspect), self.taa_jitter);
            let (scene_view, _) = self.postprocess.scene_target();
            let scene_view = scene_view.clone();
            self.reflect.capture(
                &self.device,
                &self.queue,
                &mut encoder,
                &scene_view,
                &self.depth_texture,
                projection,
                view_proj,
                vw.render_origin(),
            );
        } else {
            self.reflect.clear_captured();
        }
        self.mark_gpu(&mut encoder, Mark::ReflectDone);
        // TAA, and the upscale to the window's size when the scene is drawn
        // smaller (it runs with TAA off too, then without history).
        let taa_slot = if taa_on || self.taa.upscaling() {
            if !taa_on {
                self.taa.reset();
            }
            let aspect = width as f32 / height as f32;
            let vp = vw.scene_camera().view_projection(aspect);
            if taa_on {
                let prev_vp = self.taa.prev_view_projection(vp);
                self.encode_motion(&mut encoder, sc, vw, vp, prev_vp);
            }
            self.mark_gpu(&mut encoder, Mark::MotionDone);
            let (view, _) = self.postprocess.scene_target();
            vw.land_moves().clone_into(&mut self.taa.land_moves);
            Some(self.taa.encode(
                &self.device,
                &self.queue,
                &mut encoder,
                view,
                vp,
                self.taa_jitter,
                taa_on,
            ))
        } else {
            self.taa.reset();
            self.mark_gpu(&mut encoder, Mark::MotionDone);
            None
        };
        self.mark_gpu(&mut encoder, Mark::TaaDone);
        // Depth of field and motion blur on the finished frame. When lens is
        // off, RCAS sharpening (if upscaling) is fused into postprocess
        // composite with zero extra pass and zero copy.
        let look = lens_gpu::LensLook {
            dof: vw.depth_of_field(),
            blur: vw.motion_blur(),
            painted: vw.painted(),
            dazed: vw.dazed(),
            ripples: vw.ripples(),
            time: vw.time(),
        };
        let mut post_sharpen = if taa_slot.is_some() {
            self.taa.sharpen_amount()
        } else {
            0.0
        };
        let lens_slot = if look.any() {
            let camera = vw.scene_camera();
            let vp = camera.view_projection(width as f32 / height as f32);
            let (source_key, external_view) = if let Some(slot) = taa_slot {
                if post_sharpen > 0.0 {
                    let rcas_dst = self.lens.ensure_spare(&self.device, 1, width, height);
                    self.taa
                        .encode_rcas(&self.device, &self.queue, &mut encoder, rcas_dst);
                    post_sharpen = 0.0;
                    (lens_gpu::LensSource::Spare(1), None)
                } else {
                    (
                        lens_gpu::LensSource::TaaHistory(slot),
                        Some(self.taa.current_history_view()),
                    )
                }
            } else {
                (
                    lens_gpu::LensSource::Scene,
                    Some(self.postprocess.scene_target().0),
                )
            };
            Some(self.lens.encode(
                &self.device,
                &self.queue,
                &mut encoder,
                source_key,
                external_view,
                (width, height),
                &self.depth_texture,
                self.taa.motion_view(),
                (vp, camera.eye()),
                &look,
                taa_on,
            ))
        } else {
            self.lens.idle();
            None
        };
        self.mark_gpu(&mut encoder, Mark::WorldDone);
        self.cpu_spans.mark("render.particles_fx", &mut t);
        self.queue.submit(
            recorded
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        self.cpu_spans.mark("render.submit_scene", &mut t);

        if !self.presenting {
            // A loading screen shows the window: the world was drawn (so
            // its pipelines are built and its data on the GPU by the time
            // it shows), but post-processing, the UI and the window's image
            // are the loading screen's thread's.
            self.last_acquire = None;
            self.acquire_interval = None;
            self.acquire_wait_ms = 0.0;
            self.occlusion.after_submit(&self.device);
            self.instance_tally.after_submit();
            self.mega_tally.after_submit();
            self.portal_sight.after_submit();
            if let Some(profiler) = self.gpu_profiler.as_ref() {
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("profile-encoder"),
                        });
                profiler.resolve(&mut encoder);
                self.queue.submit(std::iter::once(encoder.finish()));
            }
            if let Some(profiler) = self.gpu_profiler.as_mut() {
                profiler.read_and_report(&self.device);
            }
            self.settle_pipeline_cache();
            return Ok(());
        }
        // Held until the image is shown: a loading screen's thread takes
        // turns with this one.
        let surface = std::sync::Arc::clone(&self.surface);
        let surface = lock_surface(&surface);
        let asked = crate::platform::time::Instant::now();
        let frame = surface.get_current_texture()?;
        self.acquire_wait_ms = asked.elapsed().as_secs_f32() * 1000.0;
        self.cpu_spans.mark("render.acquire", &mut t);
        // Acquiring waits for the display, so the time between acquires is
        // the even rhythm frames reach the screen at.
        let acquired = crate::platform::time::Instant::now();
        if let Some(last) = self.last_acquire.replace(acquired) {
            self.acquire_interval = Some((acquired - last).as_secs_f32());
        }
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.surface_format()),
            ..Default::default()
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("present-encoder"),
            });
        let post_source = if let Some(slot) = lens_slot {
            postprocess::PostSource::External {
                slot,
                generation: self.lens.generation(),
                view: self.lens.spare_view(slot),
            }
        } else if let Some(slot) = taa_slot {
            postprocess::PostSource::TaaHistory(slot)
        } else {
            postprocess::PostSource::Scene
        };
        self.postprocess.encode(
            &self.device,
            &self.queue,
            &mut encoder,
            post_source,
            &view,
            post_sharpen,
            vw.bloom(),
            vw.screen_grade(),
            tone_map_env().unwrap_or(vw.tone_map()),
            (vw.eye_adaptation(), vw.time(), vw.eye_adaptation_epoch()),
        );
        self.mark_gpu(&mut encoder, Mark::PostDone);
        self.cpu_spans.mark("render.post", &mut t);
        if std::mem::take(&mut self.capture_bare_next) {
            self.store_composited(&mut encoder, &frame.texture, false);
        }
        after(&self.device, &self.queue, &mut encoder, &view);
        if std::mem::take(&mut self.capture_next_frame) {
            self.store_composited(&mut encoder, &frame.texture, true);
        }
        self.mark_gpu(&mut encoder, Mark::UiDone);
        self.cpu_spans.mark("render.post_ui", &mut t);
        if let Some(profiler) = self.gpu_profiler.as_ref() {
            profiler.resolve(&mut encoder);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        self.cpu_spans.mark("render.submit", &mut t);
        // Verification reads the meter synchronously. Charge the wait to
        // the readback so it cannot be mistaken for queue submission.
        self.postprocess.after_submit(&self.device);
        self.cpu_spans.mark("render.eye_readback", &mut t);
        self.occlusion.after_submit(&self.device);
        self.instance_tally.after_submit();
        self.mega_tally.after_submit();
        self.portal_sight.after_submit();
        self.cpu_spans.mark("render.visibility_readback", &mut t);
        if let Some(profiler) = self.gpu_profiler.as_mut() {
            profiler.read_and_report(&self.device);
            self.cpu_spans.mark("render.profile", &mut t);
        }
        frame.present();
        drop(surface);
        self.cpu_spans.mark("render.present", &mut t);
        self.settle_pipeline_cache();
        Ok(())
    }

    /// Once every startup worker has finished, save the pipeline cache so
    /// the next launch starts with all pipelines already compiled.
    pub(super) fn settle_pipeline_cache(&mut self) {
        if self.pipeline_cache_settled
            || !self.clipmap_pipelines.is_ready()
            || !self.water_gpu.prewarm_ready()
        {
            return;
        }
        self.pipeline_cache_settled = true;
        if let Some(cache) = self.pipeline_cache.as_mut() {
            cache.save();
        }
    }

    /// Stamp a part of the main scene pass (only the top level, not portals).
    pub(super) fn mark_scene(&self, pass: &mut wgpu::RenderPass<'_>, of: Timed, mark: SceneMark) {
        if let Some(profiler) = self.gpu_profiler.as_ref() {
            profiler.scene_mark(pass, of, mark);
        }
        // The next part begins, for who follows the steps (gpu_checkpoints.rs).
        if let (true, Some(part)) = (
            of == Timed::Main,
            super::gpu_profile::SCENE_PARTS.get(mark as usize),
        ) {
            pass.insert_debug_marker(part);
        }
    }

    pub(super) fn mark_gpu(&self, encoder: &mut wgpu::CommandEncoder, mark: Mark) {
        if let Some(profiler) = self.gpu_profiler.as_ref() {
            profiler.timestamp(encoder, mark);
        }
        #[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
        if let Some(marks) = self.checkpoints.as_ref() {
            marks.mark(encoder, self.frames_encoded, mark);
        }
    }

    /// Rough video memory held by meshes and textures (bytes): (mesh
    /// buffers, textures, mesh count, texture count). For diagnostics.
    pub fn mesh_and_texture_bytes(&self) -> (u64, u64, usize, usize) {
        // Vertices, indices and instances: the arenas' pages.
        // The GPU cull's compact pages, args and tables, plus the mega-buffer.
        let meshes: u64 = self.arenas.reserved_bytes()
            + self.instance_cull.reserved_bytes()
            + self
                .mega_instances
                .as_ref()
                .map_or(0, |m| m.reserved_bytes());
        let textures: u64 = self
            .gpu_textures
            .values()
            .map(|t| t.width as u64 * t.height as u64 * 4)
            .sum::<u64>()
            + self.material_maps.usage().1;
        (
            meshes,
            textures,
            self.gpu_meshes.len() + self.gpu_instance_batches.len(),
            self.gpu_textures.len() + self.gpu_mesh_albedo.len(),
        )
    }

    /// The mesh memory of [`Self::mesh_and_texture_bytes`] by part (bytes):
    /// vertex and index pages, instance pages, the GPU cull's buffers, the
    /// mega-instance pool.
    pub fn mesh_parts(&self) -> [u64; 4] {
        [
            self.arenas.geometry.reserved_bytes(),
            self.arenas.instances.reserved_bytes(),
            self.instance_cull.reserved_bytes(),
            self.mega_instances
                .as_ref()
                .map_or(0, |m| m.reserved_bytes()),
        ]
    }

    /// How full the geometry pages are, by kind of group.
    pub fn geometry_room(&self) -> [super::geometry::PageRoom; 3] {
        self.arenas.geometry.room()
    }

    /// What the driver says this program uses and may use (see
    /// [`super::vram`]); `None` where the driver doesn't say.
    pub fn vram(&self) -> Option<super::vram::VramBudget> {
        super::vram::query(&self.device)
    }

    /// What wgpu's driver layer holds, every resource of the program
    /// counted (not only the engine's own estimates): (buffers, buffer
    /// bytes, textures, texture bytes, device memory blocks).
    pub fn hal_memory(&self) -> (u64, u64, u64, u64, u64) {
        let c = self.device.get_internal_counters().hal;
        let n = |v: isize| v.max(0) as u64;
        (
            n(c.buffers.read()),
            n(c.buffer_memory.read()),
            n(c.textures.read()),
            n(c.texture_memory.read()),
            n(c.memory_allocations.read()),
        )
    }

    /// What the renderer holds now (see [`crate::census`]).
    pub fn gpu_census(&self, frame: u64) -> crate::census::GpuCensus {
        let (mesh_bytes, texture_bytes, _, _) = self.mesh_and_texture_bytes();
        let (people, people_maps, character_maps) = self.character_bytes();
        let [geometry, instances, cull, mega] = self.mesh_parts();
        let vram = self.vram().unwrap_or_default();
        let (_, hal_buffers, _, hal_textures, blocks) = self.hal_memory();
        crate::census::GpuCensus {
            memory_blocks: blocks,
            buffer_mib: hal_buffers >> 20,
            all_texture_mib: hal_textures >> 20,
            geometry_mib: geometry >> 20,
            pages_live_mib: wgpu_core::live_report::live_resources()
                .iter()
                .filter(|g| {
                    !g.texture && matches!(g.label.as_str(), "mesh-vertex-page" | "mesh-index-page")
                })
                .map(|g| g.bytes)
                .sum::<u64>()
                >> 20,
            instance_mib: (instances + cull + mega) >> 20,
            vram_used_mib: vram.used >> 20,
            vram_budget_mib: vram.budget >> 20,
            frame,
            meshes: self.gpu_meshes.len(),
            batches: self.gpu_instance_batches.len(),
            textures: self.gpu_textures.len(),
            materials: self.gpu_mesh_albedo.len(),
            table_slots: self.bindless.as_ref().map_or(0, |b| b.table.len()),
            skinned: self.gpu_skinned.len(),
            skinned_models: self.gpu_skinned_meshes.len(),
            character_maps,
            custom_materials: self.gpu_custom.len(),
            geometry_pages: self.arenas.geometry.page_count(),
            mesh_mib: mesh_bytes >> 20,
            texture_mib: texture_bytes >> 20,
            character_mib: (people + people_maps) >> 20,
            character_map_mib: people_maps >> 20,
            compact_models: self
                .gpu_skinned_meshes
                .values()
                .filter(|model| model.tier.level > 0)
                .count(),
            ground_layer_mib: (self.ground_paint.layer_bytes() + self.ground_paint.store_bytes())
                >> 20,
            allocated_mib: self
                .device
                .generate_allocator_report()
                .map_or(0, |a| a.total_allocated_bytes >> 20),
        }
    }

    /// Rough video memory held by characters (bytes): (vertex and index
    /// buffers of animated models and crowds, maps, map count). Maps are
    /// shared by content, so a garment worn by many counts once.
    pub fn character_bytes(&self) -> (u64, u64, usize) {
        let buffers: u64 = self
            .gpu_skinned_meshes
            .values()
            .map(GpuSkinnedModel::buffer_bytes)
            .sum::<u64>()
            + self
                .gpu_skinned
                .values()
                .map(GpuSkinnedEntity::deformed_bytes)
                .sum::<u64>()
            + self.crowd.buffer_bytes();
        let (n, maps) = self.skinned_maps.usage();
        (buffers, maps, n)
    }

    /// A character a pass may draw: one with posed copies on the card.
    pub(super) fn posed_skin(&self, id: &EntityId) -> Option<&GpuSkinnedEntity> {
        self.gpu_skinned.get(id).filter(|g| g.is_posed())
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn surface_format(&self) -> wgpu::TextureFormat {
        super::renderer_setup::seen_as(self.config.format)
    }

    /// The window's surface, for a loading screen's thread.
    pub(crate) fn shared_surface(&self) -> SharedSurface {
        std::sync::Arc::clone(&self.surface)
    }

    /// Whether frames reach the window (false while a loading screen's
    /// thread shows it).
    pub(crate) fn set_presenting(&mut self, on: bool) {
        self.presenting = on;
    }

    /// Ask the next `render_with` to keep the finished frame for
    /// `capture_png`: with the UI painted on it, without it, or both.
    pub fn request_capture(&mut self, ui: bool, bare: bool) {
        self.capture_next_frame |= ui;
        self.capture_bare_next |= bare;
    }

    /// Render the current world to a PNG (for demo QA / automation).
    pub fn capture_png(&mut self, path: impl AsRef<std::path::Path>) -> crate::EngineResult<()> {
        self.read_capture(true)?.save(path.as_ref())
    }

    /// Copy the kept frame (with the UI, or the world alone) off the GPU.
    /// The rows stay as the GPU wrote them: turning them into a PNG is
    /// [`crate::screenshot::Pixels::save`], which may run on another thread.
    pub(crate) fn read_capture(
        &mut self,
        ui: bool,
    ) -> crate::EngineResult<crate::screenshot::Pixels> {
        let width = self.config.width.max(1);
        let height = self.config.height.max(1);
        let format = self.config.format;

        let bpp = 4u32;
        let unpadded = width * bpp;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let buffer_size = (padded * height) as u64;
        let kept = if ui {
            &self.last_color
        } else {
            &self.last_bare
        };
        let Some(src) = kept.as_ref() else {
            return Err(crate::EngineError::Gpu(
                if self.config.usage.contains(wgpu::TextureUsages::COPY_SRC) {
                    "no frame to capture yet (request_capture comes before render_with)"
                } else {
                    "screenshots are off: this window surface cannot be copied"
                }
                .into(),
            ));
        };
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture-buf"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("capture-encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &output,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let data = super::read_back::now(&self.device, &output);
        Ok(crate::screenshot::Pixels {
            width,
            height,
            padded,
            data,
            bgra: matches!(
                format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            ),
        })
    }

    /// Copy the window's image into the kept frame: `ui` picks the one
    /// with the UI painted on it, otherwise the world alone.
    pub(super) fn store_composited(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        ui: bool,
    ) {
        if !self.config.usage.contains(wgpu::TextureUsages::COPY_SRC) {
            return;
        }
        let width = self.config.width.max(1);
        let height = self.config.height.max(1);
        let format = self.config.format;
        let kept = if ui {
            &mut self.last_color
        } else {
            &mut self.last_bare
        };
        let stale = kept.as_ref().is_none_or(|t| {
            let s = t.size();
            s.width != width || s.height != height || t.format() != format
        });
        if stale {
            *kept = Some(self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("last-color"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            }));
        }
        let dst = kept.as_ref().expect("last-color");
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: dst,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    pub(super) fn write_scene_uniforms(
        &mut self,
        vw: &View,
        camera: &Camera,
        clip_plane: Option<(glam::Vec3, glam::Vec3)>,
        target: SceneUniformTarget,
    ) -> usize {
        let ao_strength = match target {
            SceneUniformTarget::Main if self.ao_active => 1.0,
            _ => 0.0,
        };
        let gi_strength = match target {
            SceneUniformTarget::Main | SceneUniformTarget::Probe | SceneUniformTarget::Feed(_)
                if vw.global_illumination().is_some() =>
            {
                1.0
            }
            _ => 0.0,
        };
        let slot = self.next_scene_uniform_slot;
        self.next_scene_uniform_slot = self
            .next_scene_uniform_slot
            .checked_add(1)
            .expect("scene uniform slot counter overflow");
        let aspect = self
            .view_aspect
            .unwrap_or(self.config.width as f32 / self.config.height.max(1) as f32);
        let vp = match clip_plane {
            Some((point, normal)) => oblique_view_projection(camera, aspect, point, normal),
            None => camera.view_projection(aspect),
        };
        let vp = taa::jittered(vp, self.taa_jitter);
        self.frustum = Frustum::from_view_projection(vp).over(vw.land_curve(), camera.eye());
        self.view_eye = camera.eye();
        self.scene_view_proj = vp;
        if target == SceneUniformTarget::Main {
            // What one scene pixel spans per metre of distance, for the
            // characters' detail levels (Renderer::skin_level_of).
            self.skin_view = (
                camera.eye(),
                2.0 * (camera.fov_y_degrees().to_radians() * 0.5).tan()
                    / self.depth_texture.height().max(1) as f32,
            );
            self.occlusion_view_proj = vp;
        }
        let light_dir = vw.light().direction.normalize_or_zero();
        let eye = camera.eye();
        let shading = vw.debug_shading()
            | self
                .gpu_profiler
                .as_ref()
                .map_or(0, GpuProfiler::trial_flags);
        let haze = vw.screen_haze();
        let torch = vw.torch();
        let forward = (camera.target() - camera.eye()).normalize_or_zero();
        let right = forward.cross(camera.up()).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let sky_light = SkyLight::from_view(vw);
        let atmo_haze = vw.atmosphere_haze().unwrap_or([
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [8000.0, 1200.0, 1.1, 0.0],
            [0.0; 4],
        ]);
        let (snow_at, snow_map) = vw.snow_cover().map(SnowCover::uniform).unwrap_or_default();
        let uniforms = Uniforms {
            view_proj: vp.to_cols_array_2d(),
            light_dir: [light_dir.x, light_dir.y, light_dir.z],
            ambient: vw.light().ambient,
            light_color: vw.light().color.into(),
            wind: vw.wind(),
            eye: [eye.x, eye.y, eye.z],
            time: vw.time(),
            haze_color: haze
                .map(|h| h.color.to_vec3().into())
                .unwrap_or([1.0, 1.0, 1.0]),
            haze_density: haze.map(|h| h.density()).unwrap_or(0.0),
            haze_height_m: haze.map(|h| h.height_m.max(1.0)).unwrap_or(1.0),
            haze_base_y: haze.map(|h| h.base_y).unwrap_or(0.0),
            torch_radius_m: torch.map(|t| t.radius_m.max(0.0)).unwrap_or(0.0),
            torch_curve: torch.map(|t| t.curve.max(0.05)).unwrap_or(2.0),
            torch_color: torch
                .map(|t| {
                    let c = t.color.to_vec3();
                    [c.x, c.y, c.z, shading as f32]
                })
                .unwrap_or([0.0, 0.0, 0.0, shading as f32]),
            camera_right: right.into(),
            ao_strength,
            camera_up: up.into(),
            gi_strength,
            sky_up: sky_light.up,
            env_strength: 1.0,
            sky_horizon: sky_light.horizon,
            dither_frame: (self.taa_frame % 64) as f32,
            sky_down: sky_light.down,
            season: vw.season(),
            weather: [vw.wetness(), vw.puddles(), vw.rain_now(), vw.air_scatter()],
            weathering: {
                let w = vw.weathering();
                // z: how much the air scatters the sun or moon (shafts).
                // w: texture detail bias while TAA upscales the main view:
                // the scene's pixels are larger than the window's, so
                // textures pick a sharper mip (log2 of the render scale),
                // as the window's own pixels would, and TAA resolves it.
                let lod_bias = if target == SceneUniformTarget::Main
                    && self.taa.upscaling()
                    && vw.taa()
                    && taa_env_enabled()
                {
                    self.render_scale.max(0.1).log2()
                } else {
                    0.0
                };
                [w.edge_wear(), w.cavity_dirt(), vw.shaft_scatter(), lod_bias]
            },
            sky_side: [
                sky_light.side[0],
                sky_light.side[1],
                sky_light.side[2],
                match target {
                    SceneUniformTarget::Doorway(share) => share,
                    _ => 1.0,
                },
            ],
            atmo_sun: atmo_haze[0],
            atmo_scatter: atmo_haze[1],
            atmo_ambient: atmo_haze[2],
            atmo_shape: {
                let mut shape = atmo_haze[3];
                shape[3] = vw.lod_bias();
                shape
            },
            atmo_grey: {
                let [share, bright, _, w] = atmo_haze[4];
                let airless = vw.globe().is_some() && vw.atmosphere_haze().is_none();
                [share, bright, if airless { 1.0 } else { 0.0 }, w]
            },
            snow_at,
            snow_map,
            leaves_clear: {
                let clear = match target {
                    SceneUniformTarget::Main => vw.leaf_clearance(),
                    _ => None,
                };
                clear.map_or([0.0; 4], |(at, metres)| at.extend(metres).to_array())
            },
            land_curve: LandCurve::raw(vw.land_curve()),
            round: crate::round::Round::raw(vw.round()),
            glow: vw.glow_table(),
            lands: vw.lands(),
            fog: vw.fog_banks(),
        };
        // Destination and live views share one encoder. Queue writes land
        // before that encoder runs, so they cannot share a uniform buffer.
        let (uniform_buf, _) = self.pipelines.scene_uniforms.get(slot);
        self.queue
            .write_buffer(uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.scene_uniforms_written = uniforms;
        if target == SceneUniformTarget::Main {
            for clip in self
                .clipmap
                .iter()
                .chain(self.lands.iter().filter_map(|l| l.grass.as_ref()))
            {
                clip.write_air(&self.queue, &uniforms);
            }
        }
        if let Some(sky) = vw.sky() {
            let mut sky_u = SkyUniforms::from_scene(&sky, camera, vw.light(), aspect, vw.time());
            if let Some(physical) = vw.physical_sky() {
                sky_u = sky_u.with_physical(&physical, vw.moons(), camera, vw.time());
                if let Some(light) = vw.atmosphere_light() {
                    self.sky.upload_sky_view(&self.queue, light);
                    sky_u = sky_u.with_atmosphere(vw);
                }
                if vw.volumetric_clouds().is_some() {
                    self.sky
                        .ensure_cloud_noise(&self.device, &self.queue, &self.shadow.cloud_view);
                    let map = self.cloud_shadow.placed();
                    sky_u = sky_u.with_volumetric_clouds(vw, vw.time(), map);
                }
            }
            if vw.globe().is_some_and(|g| g.clouds.is_some()) {
                // The planet's own clouds are laid over the scene.
                sky_u = sky_u.without_clouds();
            }
            sky_u = sky_u.with_lightning(vw, camera);
            if let Some(space) = vw.space_sky() {
                // What a globe's own air shows, the sky leaves out.
                let own = vw.globe().map_or(0.0, |g| g.own_sky);
                sky_u = sky_u.with_space(space.air.min(1.0 - own));
            }
            self.queue
                .write_buffer(&self.sky.uniform_bufs[slot], 0, bytemuck::bytes_of(&sky_u));
        }
        if let (Some(f), Some(globe)) = (vw.globe(), self.globe.as_ref()) {
            let shade = self.cloud_shadow.placed();
            globe.write(
                &self.queue,
                slot,
                f,
                camera,
                (aspect, self.taa_jitter),
                vw.time(),
                shade,
                (vw.light(), &sky_light),
            );
        }
        if let Some(space) = vw.space_sky() {
            let high = match target {
                SceneUniformTarget::Probe => reflect::PROBE_SIZE,
                SceneUniformTarget::Feed(high) => high,
                _ => self.scene_size().1,
            };
            self.space_sky
                .get_or_insert_with(|| SpaceSkyGpu::new(&self.device, &self.queue, HDR_FORMAT))
                .write(
                    &self.device,
                    &self.queue,
                    slot,
                    space,
                    vw,
                    camera,
                    aspect,
                    high,
                );
        }
        slot
    }

    pub(super) fn write_shadows(&mut self, sc: Scene<'_>, vw: &View) {
        let camera = vw.scene_camera();
        let eye = camera.eye();
        let (sw, sh) = self.scene_size();
        let views = self.lamp_views(sc, vw, camera);
        (self.shadow_vp, self.shadow_draw) =
            self.shadow
                .prepare(&self.queue, sc, vw, eye, &views, [sw, sh], self.frame_no);
        self.gpu_stats.shadow_atlas = self.shadow.atlas_wrote();
    }

    /// Seconds between the last two swapchain acquires: how often frames
    /// actually reach the display (None before two frames).
    pub fn acquire_interval(&self) -> Option<f32> {
        self.acquire_interval
    }

    /// Milliseconds the last frame waited for the graphics card.
    pub(crate) fn acquire_wait_ms(&self) -> f32 {
        self.acquire_wait_ms
    }

    /// The last of the world's changes a frame takes: the voxel land is
    /// meshed where it changed or came into view. Call it after
    /// [`Self::sync_world`], in each frame that is drawn and only in those,
    /// right before [`Self::render_with`]. It begins the frame's encoder
    /// and records its part at the head of it, where the land's update
    /// always was, so the drawing code needs nothing of the land or the
    /// water in the world. (An encoder of its own for this part changes
    /// which threads of a software GPU mesh which piece of the land, and
    /// with it single pixels: the reference pictures then no longer match.)
    pub(crate) fn sync_land_and_water(&mut self, world: &World, vw: &View) {
        let mut t = crate::platform::time::Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame-encoder"),
            });
        self.frames_encoded += 1;
        self.mark_gpu(&mut encoder, Mark::Start);
        let voxel_eyes = land_eyes(world, vw);
        self.voxel.update(
            &self.device,
            &self.queue,
            &mut encoder,
            world.voxel_terrain(),
            &voxel_eyes,
        );
        for land in &mut self.lands {
            land.mesh(&self.device, &self.queue, &mut encoder, world, &voxel_eyes);
        }
        self.cpu_spans.mark("world.voxel", &mut t);
        self.ground_paint.paint_store(
            &self.queue,
            &mut encoder,
            self.pipelines.ground_store.as_ref(),
            [
                self.pipelines.scene_bind_group(0),
                &self.pipelines.white_albedo,
            ],
            vw,
        );
        self.mark_gpu(&mut encoder, Mark::VoxelDone);
        self.cpu_spans.mark("world.ground_store", &mut t);
        self.sync_water(&mut encoder, world, vw);
        self.cpu_spans.mark("sync.water", &mut t);
        self.frame_encoder = Some(encoder);
    }

    /// Whether the voxel land in view is still to be meshed, in all or in
    /// part ([`Self::sync_land_and_water`] does it over several frames).
    pub(crate) fn land_is_behind(&self, world: &World, vw: &View) -> bool {
        let eyes = land_eyes(world, vw);
        self.voxel.is_behind(world.voxel_terrain(), &eyes)
            || self.lands.len() != world.placed_lands().len()
            || self.lands.iter().any(|l| l.is_behind(world, &eyes))
    }

    /// The water's half of the sync phase: what the frame's water pass
    /// needs of the world, read here so the pass itself reads none of it.
    fn sync_water(&mut self, encoder: &mut wgpu::CommandEncoder, world: &World, vw: &View) {
        let still = world.still_waters();
        // Still water with no simulation is drawn through an empty one.
        if world.water().is_none() && !still.is_empty() && self.still_only_water.is_none() {
            self.still_only_water = Some(Box::new(water_gpu::still_only_water()));
        }
        let water = world.water().or(if still.is_empty() {
            None
        } else {
            self.still_only_water.as_deref()
        });
        let Some(water) = water else {
            self.water_gpu.sync_none();
            return;
        };
        let camera = vw.scene_camera();
        let (width, height) = (self.config.width.max(1), self.config.height.max(1));
        let aspect = width as f32 / height as f32;
        self.water_gpu.sync(
            &self.device,
            &self.queue,
            encoder,
            water,
            water_gpu::WaterSync {
                frustum: Frustum::from_view_projection(camera.view_projection(aspect))
                    .over(vw.land_curve(), camera.eye()),
                second: self.feed_frustum(vw),
                eye: camera.eye(),
                time: vw.time(),
                wind: vw.wind(),
                far: world.voxel_terrain().map(|t| t.far_tiles()),
                still,
                ends_m: match vw.globe() {
                    Some(g) if g.ground_reach > 0.0 => g.ground_reach,
                    Some(_) => -1.0,
                    None => 0.0,
                },
                planet_sea: vw.globe().filter(|g| g.sea).map(|g| g.water),
            },
        );
    }

    pub(super) fn encode_world(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        recorded: &mut Vec<wgpu::CommandBuffer>,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        sc: Scene<'_>,
        vw: &View,
    ) {
        let mut t = crate::platform::time::Instant::now();
        self.next_scene_uniform_slot = 0;
        self.portal_grass_used = false;
        self.screen_view_drawn = None;
        let scene_camera = vw.scene_camera();
        let ao = vw.ambient_occlusion();
        self.ao_active = ao.is_some();
        self.cloud_shadow
            .begin_frame(&self.device, vw, scene_camera.eye());
        let main_uniform_slot =
            self.write_scene_uniforms(vw, scene_camera, None, SceneUniformTarget::Main);
        self.main_uniform_slot = main_uniform_slot;
        let gi_placement = vw
            .global_illumination()
            .map(|gi| (gi.probe_spacing_m(), self.gi_scene_epoch()))
            .map(|(spacing, epoch)| {
                self.gi
                    .begin_frame(scene_camera.eye(), spacing, vw.riding(), epoch)
            });
        self.shadow.set_gi(gi_placement);
        self.shadow
            .set_cloud_map(self.cloud_shadow.placed().copied());
        self.write_shadows(sc, vw);
        // After the shadows are placed: the crowd picks its casters by this
        // frame's cascades.
        {
            let (device, queue, p) = (&self.device, &self.queue, &self.pipelines);
            self.crowd.prepare(
                super::uploads::GpuMaps {
                    cache: &mut self.skinned_maps,
                    device,
                    queue,
                },
                sc,
                &crowd::CrowdViews {
                    frustum: self.frustum,
                    // Crowds cast into the three near cascades only.
                    cascades: [0, 1, 2]
                        .map(|c| self.shadow.cascade_frustum(c, self.shadow_vp[c]).whole()),
                    eye: scene_camera.eye(),
                },
                &mut self.uploads,
                |maps, m, material, vertices| {
                    GpuSkinnedMesh::upload(
                        device,
                        queue,
                        &p.albedo_layout,
                        &p.material_sampler,
                        &p.neutral_maps,
                        maps,
                        m,
                        material,
                        vertices,
                        &[],
                    )
                },
            );
        }
        self.cpu_spans.mark("world.crowd", &mut t);
        self.begin_instance_cull_frame(vw);
        if self.shadow.encode_horizon(encoder) {
            self.gpu_stats.terrain_horizon_rebuilds += 1;
        }
        let own = vw.globe().is_some_and(|g| g.clouds.is_some());
        let (device, slot, many) = (
            &self.device,
            self.main_uniform_slot,
            self.depth_texture.sample_count() > 1,
        );
        let mut globe = self.globe.as_mut().filter(|_| own).map(|globe| {
            move |encoder: &mut wgpu::CommandEncoder, map: &wgpu::TextureView| {
                globe.draw_cloud_shadow(device, encoder, map, slot, many);
            }
        });
        self.cloud_shadow.encode(
            &self.device,
            &self.queue,
            encoder,
            self.sky.cloud_noise(),
            globe.as_mut().map(|g| g as cloud_shadow::GlobeMap<'_>),
            (&self.shadow.cloud_texture, &self.shadow.cloud_view),
        );
        self.cpu_spans.mark("world.shadow_setup", &mut t);
        self.encode_skinning(encoder, sc, vw);
        self.cpu_spans.mark("world.skinning", &mut t);
        self.encode_shadow_pass(encoder, recorded, sc, vw);
        self.mark_gpu(encoder, Mark::ShadowDone);
        self.cpu_spans.mark("world.shadows", &mut t);
        if gi_placement.is_some() {
            self.encode_gi(encoder, recorded, sc, vw, scene_camera);
        }
        self.mark_gpu(encoder, Mark::GiDone);
        self.cpu_spans.mark("world.gi", &mut t);
        self.capture_probes(encoder, sc, vw);
        let live = vw.living_in();
        // Finer spans inside world.collect_draws (their own clock).
        let mut td = crate::platform::time::Instant::now();
        self.mega_active = self.sync_mega_instances(sc, vw, live);
        if let Some(mega) = self.mega_instances.as_mut() {
            mega.begin_frame();
        }
        self.cpu_spans.mark("draws.mega", &mut td);
        self.encode_feed(encoder, sc, vw);
        self.mark_gpu(encoder, Mark::FeedDone);
        self.cpu_spans.mark("world.camera_feed", &mut t);
        let reflect_u = self.reflect.uniforms(
            vw.screen_space_reflections(),
            vw.render_origin(),
            sc.reflection_probes(),
        );
        self.queue.write_buffer(
            &self.shadow.reflect.uniform,
            0,
            bytemuck::bytes_of(&reflect_u),
        );
        self.particles
            .encode_compute(encoder, self.pipelines.scene_bind_group(main_uniform_slot));

        self.cpu_spans.mark("world.probes_fx", &mut t);
        td = crate::platform::time::Instant::now();
        let scene_rows = self.sync_gpu_scene(sc, live);
        self.cpu_spans.mark("draws.gpu_scene", &mut td);
        // (Its own spans: draws.opaque, draws.others, draws.transparent.)
        self.collect_draws(sc, live, true, scene_rows.is_some(), self.mega_active);
        td = crate::platform::time::Instant::now();
        self.find_main_lands(live == SpaceId::DEFAULT);
        self.cpu_spans.mark("draws.voxel", &mut td);
        self.cpu_spans.mark("world.collect_draws", &mut t);
        self.prepare_terrain_bundle();
        let frustum = self.frustum;
        if self.mega_active {
            self.dispatch_mega_instances(
                encoder,
                &frustum,
                None,
                self.occlusion_active,
                Detail::Main,
            );
        }
        let mut main_cull = self.select_main_culls(&frustum);
        self.dispatch_instance_cull(
            encoder,
            &frustum,
            &main_cull.ids,
            CullView::Main,
            None,
            main_cull.pack.as_ref().map(|p| &p.rows),
        );
        let occlusion_ids = if let Some(rows) = scene_rows {
            // The GPU scene: phase 1 draws what was seen last frame; without
            // occlusion culling the view test alone decides, right away.
            let slots = self.gpu_scene.as_ref().expect("synced above").slots.clone();
            main_cull.occlusion = Some(self.occlusion.scene_frame(slots));
            let vp = self.occlusion_view_proj;
            let (device, queue) = (&self.device, &self.queue);
            if self.occlusion_active {
                let counts = self.occlusion.counts();
                self.gpu_stats.occlusion_tested = counts.tested;
                self.gpu_stats.occlusion_hidden = counts.hidden;
                self.occlusion.encode_seed(device, queue, encoder, vp, rows);
            } else {
                self.occlusion
                    .encode_scene(device, queue, encoder, vp, rows, false);
            }
            Vec::new()
        } else if self.occlusion_active {
            let ids = self.occlusion_candidates(sc, live);
            main_cull.occlusion = Some(self.begin_occlusion(&ids));
            ids
        } else {
            Vec::new()
        };

        self.cpu_spans.mark("world.cull", &mut t);
        // Finer spans inside world.prepass_ao (its own clock).
        let mut tp = crate::platform::time::Instant::now();
        let depth = self.depth_view.clone();
        self.late_draws.reset();
        let occluding = self.occlusion_active;
        // A full prepass (the world pass then only tests depth) for AO; for
        // occlusion alone just the meshes it needs, which is far cheaper
        // than drawing voxel ground and props twice.
        self.prepass_done = ao.is_some();
        let phase = match (self.prepass_done, occluding) {
            (true, true) => Some(PrepassPhase::Seen),
            (true, false) => Some(PrepassPhase::All),
            (false, true) => Some(PrepassPhase::SeenOccluders),
            (false, false) => None,
        };
        if let Some(phase) = phase {
            if phase != PrepassPhase::SeenOccluders {
                self.prepare_opaque_bundles(
                    OpaqueTarget::Prepass(phase),
                    sc,
                    live,
                    &main_cull,
                    main_uniform_slot,
                );
                self.cpu_spans.mark("world.record_opaque", &mut t);
            }
            self.encode_depth_prepass(encoder, sc, live, &main_cull, main_uniform_slot, phase);
            self.cpu_spans.mark("prepass.first", &mut tp);
        }
        if occluding {
            match scene_rows {
                Some(rows) => self.occlusion.encode_scene(
                    &self.device,
                    &self.queue,
                    encoder,
                    self.occlusion_view_proj,
                    rows,
                    true,
                ),
                None => self.occlusion.encode(
                    &self.device,
                    &self.queue,
                    encoder,
                    self.occlusion_view_proj,
                    &occlusion_ids,
                ),
            }
            self.cpu_spans.mark("prepass.hiz_cull", &mut tp);
            // Instanced props: compact again, now also dropping the
            // instances hidden behind the pyramid, before the recovery pass.
            let frustum = self.frustum;
            if self.mega_active {
                let (test, pyramid) = self.occlusion.test_resources();
                let (test, pyramid) = (test.clone(), pyramid.clone());
                let (hiz, args, used, slots) = {
                    let mega = self.mega_instances.as_mut().expect("mega active");
                    let hiz = mega.hiz_bind(&self.device, &test, &pyramid);
                    let (args, used) = mega.args_in_use();
                    (hiz, args.clone(), used, mega.active_batch_slots())
                };
                self.mega_tally
                    .before(&self.device, encoder, &args, used, slots, 1);
                self.dispatch_mega_instances(encoder, &frustum, Some(&hiz), true, Detail::Main);
                {
                    let mega = self.mega_instances.as_ref().expect("mega active");
                    let (args, used) = mega.args_in_use();
                    let args = args.clone();
                    self.mega_tally.after(encoder, &args, used);
                }
            }
            let mut seen = HashSet::default();
            let batches: Vec<EntityId> = self
                .batch_opaque
                .iter()
                .chain(&self.batch_terrain)
                .chain(&self.batch_transparent)
                .copied()
                .filter(|id| seen.insert(*id))
                .collect();
            if !batches.is_empty() {
                let (test, pyramid) = self.occlusion.test_resources();
                let hiz = self.instance_cull.hiz_bind(&self.device, test, pyramid);
                // Exclude prototypes already tallied by `mega_tally` (mixed
                // opaque+translucent batches) so triangles are counted once.
                let tally_batches: Vec<EntityId> = if self.mega_active {
                    batches
                        .iter()
                        .copied()
                        .filter(|id| {
                            self.mega_instances
                                .as_ref()
                                .is_none_or(|m| !m.has_batch(*id))
                        })
                        .collect()
                } else {
                    batches.clone()
                };
                let slots = self.instance_cull.args_slots_of(&tally_batches);
                {
                    let (args, used) = self.instance_cull.args_in_use();
                    let args = args.clone();
                    self.instance_tally
                        .before(&self.device, encoder, &args, used, slots, 2);
                }
                self.dispatch_instance_cull(
                    encoder,
                    &frustum,
                    &batches,
                    CullView::Main,
                    Some(&hiz),
                    main_cull.pack.as_ref().map(|p| &p.rows),
                );
                {
                    let (args, used) = self.instance_cull.args_in_use();
                    let args = args.clone();
                    self.instance_tally.after(encoder, &args, used);
                }
                main_cull.compacted.extend(batches);
            }
            self.cpu_spans.mark("prepass.instances", &mut tp);
            self.test_late_draws(encoder, sc, live);
            self.crowd.cull(
                &self.device,
                &self.queue,
                encoder,
                self.occlusion.test_resources(),
            );
            self.encode_depth_prepass(
                encoder,
                sc,
                live,
                &main_cull,
                main_uniform_slot,
                PrepassPhase::Unseen,
            );
            self.cpu_spans.mark("prepass.unseen", &mut tp);
        }
        self.mark_gpu(encoder, Mark::PrepassDone);
        if let Some(ao) = ao {
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            self.ssao.prepare(
                &self.queue,
                ssao::AoFrame {
                    projection: scene_camera.projection_matrix(aspect),
                    fov_y_radians: scene_camera.fov_y_degrees().to_radians(),
                    radius_m: ao.radius_m(),
                    intensity: ao.intensity(),
                    edge_radius_m: if vw.weathering().edge_wear() > 0.0 {
                        vw.weathering().edge_width_m()
                    } else {
                        0.0
                    },
                    sun_view: scene_camera
                        .view_matrix()
                        .transform_vector3(vw.light().direction)
                        .normalize_or_zero(),
                    contact_m: if ssao::contact_env_enabled() {
                        ao.contact_shadows_m()
                    } else {
                        0.0
                    },
                },
            );
            self.ssao.encode(encoder);
            self.cpu_spans.mark("prepass.ssao", &mut tp);
        }
        self.mark_gpu(encoder, Mark::AoDone);
        self.cpu_spans.mark("world.prepass_ao", &mut t);
        self.prepare_opaque_bundles(OpaqueTarget::World, sc, live, &main_cull, main_uniform_slot);
        self.cpu_spans.mark("world.record_opaque", &mut t);
        if sc.space_draws_environment(live) {
            let grass = self.lands.iter_mut().filter_map(|l| l.grass.as_mut());
            for clip in self.clipmap.iter_mut().chain(grass) {
                clip.encode_grass_cull(
                    &self.device,
                    &self.queue,
                    encoder,
                    &self.frustum,
                    self.occlusion.test_resources(),
                    occluding,
                );
            }
        }
        // With a prepass the world pass keeps its depth: hidden fragments
        // then fail the depth test before any shading runs.
        let own_depth = vw.debug_shading() & 65536 != 0;
        let depth_load = if (self.prepass_done || occluding) && !own_depth {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(DEPTH_CLEAR)
        };

        let clear = vw.clear_color().to_vec3();
        // Ask which doorways show (their far sides are skipped once hidden).
        let portal_queries = self.portal_sight.begin_frame();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("world-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
                resolve_target: resolve,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: clear.x as f64,
                        g: clear.y as f64,
                        b: clear.z as f64,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: stencil::has_stencil().then_some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            occlusion_query_set: portal_queries.as_ref(),
            timestamp_writes: None,
        });

        self.render_portal_level(
            &mut pass,
            sc,
            vw,
            scene_camera,
            PortalLevel {
                space: live,
                depth: 0,
                view: PortalLevelView {
                    clip_plane: None,
                    draw_environment: sc.space_draws_environment(live),
                    use_cull: true,
                    feed: false,
                },
                entry: None,
            },
            &main_cull,
            Some(main_uniform_slot),
        );
        drop(pass);
        self.portal_sight.finish(encoder);
        self.opaque_prepass.frame = None;
        self.opaque_world.frame = None;
        self.opaque_feed.frame = None;
        self.cpu_spans.mark("world.main_pass", &mut t);
    }
}

/// Where the voxel ground is meshed finely: around the camera and around
/// the far side of open portals ([`World::far_views`]).
fn land_eyes(world: &World, vw: &View) -> Vec<glam::Vec3> {
    let mut eyes = vec![vw.scene_camera().eye()];
    if world.voxel_terrain().is_some() || !world.placed_lands().is_empty() {
        eyes.extend(
            world
                .far_views()
                .into_iter()
                .filter(|(_, space)| *space == SpaceId::DEFAULT)
                .map(|(p, _)| p),
        );
    }
    eyes
}
