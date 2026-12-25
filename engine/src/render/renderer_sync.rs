//! Copying the world into GPU buffers each frame: entity meshes, instance batches, materials.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::*;

type Replacement = (EntityId, Option<super::gpu_mesh::PackedMesh>);

impl BatchSourceState {
    fn from_world(world: &World, id: EntityId, entity: &Entity) -> Self {
        let prototype = entity.instance_of.unwrap_or(id);
        let prototype_entity = world.entity(prototype).unwrap_or_else(|_| {
            panic!("instanced entity {id} references missing prototype {prototype}")
        });
        if entity.material != prototype_entity.material
            || entity.albedo != prototype_entity.albedo
            || entity.casts_shadow != prototype_entity.casts_shadow
        {
            panic!("instanced entity {id} is not render-compatible with prototype {prototype}");
        }
        Self {
            id,
            prototype,
            xform_rev: entity.xform_rev,
            instance_count: entity.instances.len(),
            instance_reserve: entity.instance_reserve,
            material: entity.material,
            albedo: entity.albedo,
            casts_shadow: entity.casts_shadow,
            prototype_material: prototype_entity.material,
            prototype_albedo: prototype_entity.albedo,
            prototype_casts_shadow: prototype_entity.casts_shadow,
        }
    }
    fn build_source(&self) -> BatchBuildSource {
        BatchBuildSource {
            id: self.id,
            xform_rev: self.xform_rev,
            instance_count: self.instance_count,
            instance_reserve: self.instance_reserve,
        }
    }
}

/// Mutate only via admit. Always make forward progress, even after an
/// expensive preceding step. Uncovered frames have no time limit.
pub(super) struct UploadSlice {
    clock: Option<(
        crate::platform::time::Instant,
        crate::platform::time::Duration,
    )>,
    started: bool,
    /// A loading screen covers the window: frames may be long, and the
    /// upload budgets of play don't apply.
    covered: bool,
}

impl UploadSlice {
    fn new(budget: Option<crate::platform::time::Duration>) -> Self {
        Self {
            clock: budget.map(|limit| (crate::platform::time::Instant::now(), limit)),
            started: false,
            covered: false,
        }
    }

    /// Whether [`Self::admit`] may say no.
    pub(super) fn may_stop(&self) -> bool {
        self.clock.is_some()
    }

    pub(super) fn admit(&mut self) -> bool {
        let first = !std::mem::replace(&mut self.started, true);
        first || self.clock.is_none_or(|(t, limit)| t.elapsed() < limit)
    }
}

impl Renderer {
    /// Take the world's changes for the frame `vw` was taken for.
    pub fn sync_world(&mut self, world: &mut World, vw: &View) {
        self.sync_scene(world, vw, UploadSlice::new(None));
        self.shadow.surfaces.sync(&self.queue);
    }

    pub(crate) fn sync_covered(&mut self, world: &mut World, vw: &View) -> bool {
        let budget = world.loading.upload_budget;
        let mut slice = UploadSlice::new(budget);
        slice.covered = true;
        let done = self.sync_scene(world, vw, slice);
        self.shadow.surfaces.sync(&self.queue);
        if !done {
            // No world draw on a partial frame. Submit the staged writes
            // now so staging buffers do not accumulate behind the screen.
            self.queue.submit([]);
        }
        done
    }

    fn sync_scene(&mut self, world: &mut World, vw: &View, mut slice: UploadSlice) -> bool {
        let mut t = crate::platform::time::Instant::now();
        self.forget_world_if_reset(world);
        self.reupload_if_asked(world);
        self.rebuild_if_asked(world);
        self.apply_present_mode(vw.vsync());
        self.frame_no += 1;
        self.prepacked.extend(world.packed_ahead.drain());
        // Under a loading screen, and in verify runs (the same frames every
        // time), everything that is ready goes up at once.
        let steady = crate::verify::steady_frames() && !super::uploads::kept_in_verify();
        self.uploads = super::uploads::UploadBudget::for_frame(slice.covered || steady);
        self.rigid_moves.clear();
        if self.frame_no.is_multiple_of(512) {
            // Forget moves long settled (the entries only matter for a while).
            let frame = self.frame_no;
            self.moved_at
                .retain(|_, at| frame - *at <= STATIC_SHADOW_SETTLE);
        }
        if let Some((start, words)) = world.take_element_upload() {
            // Building elements fell: static shadows change.
            self.static_shadow_epoch += 1;
            let words = &words[..words.len().min(ELEMENT_STATE_WORDS.saturating_sub(start))];
            if !words.is_empty() {
                self.queue.write_buffer(
                    &self.shadow.element_states,
                    (start * 4) as u64,
                    bytemuck::cast_slice(words),
                );
            }
        }
        self.ribbons.sync(&self.queue, world.ribbon_frame());
        self.veiled.clear();
        self.veiled.extend(world.body_fx().veiled());
        self.sync_fx_volumes_and_lines(world, vw);
        // ENGINE_LOCAL_FOG=0 hides every local fog (a debug switch).
        if crate::lens::env_switch("ENGINE_LOCAL_FOG") == Some(false) {
            self.fx_volumes.sync_fog(std::iter::empty());
        } else {
            self.fx_volumes
                .sync_fog(world.local_fog().visible().map(|(_, f)| f));
        }
        let (particle_commands, particle_dt, particle_time) = world.particles_frame();
        self.particles
            .sync(&self.queue, particle_commands, particle_dt, particle_time);
        self.cpu_spans.mark("sync.effects", &mut t);
        self.gpu_stats = GpuFrameStats::default();
        self.gpu_stats.entities =
            u32::try_from(world.entity_count()).expect("entity count exceeds u32");
        self.gpu_stats.animated = u32::try_from(world.animated_entities().count())
            .expect("animated entity count exceeds u32");
        self.gpu_stats.instance_submit = vw.instance_submit();
        if self.synced_resource_epoch != world.resource_epoch()
            || self.terrain_origin != vw.render_origin()
        {
            if !self.sync_textures_and_materials(world, vw, &mut slice) {
                self.cpu_spans.mark("sync.materials", &mut t);
                return false;
            }
            self.synced_resource_epoch = world.resource_epoch();
            self.materials_synced += 1;
        }
        if slice.clock.is_some() {
            self.cpu_spans.mark("sync.loading_maps", &mut t);
            let ready = self.stage_loading_meshes(world, &mut slice);
            self.cpu_spans.mark("sync.loading_meshes", &mut t);
            if !ready {
                return false;
            }
        }
        // Pixels the game replaced (video frames): rewrite them in place.
        for tid in world.take_texture_updates() {
            if let (Some(gpu), Some(cpu)) =
                (self.gpu_textures.get(&tid), world.textures().get(&tid))
            {
                if gpu.width == cpu.width && gpu.height == cpu.height {
                    self.queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &gpu.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        &cpu.rgba.texels(),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(cpu.width * 4),
                            rows_per_image: Some(cpu.height),
                        },
                        wgpu::Extent3d {
                            width: cpu.width,
                            height: cpu.height,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }

        let custom = crate::platform::time::Instant::now();
        self.gpu_custom.sync(
            world,
            &self.device,
            &self.queue,
            [&self.pipelines.bind_layout, &self.pipelines.albedo_layout],
            self.wait_for_workers,
        );
        let custom_ms = custom.elapsed().as_secs_f32() * 1000.0;
        if custom_ms >= 0.2 {
            self.cpu_spans.note("materials.custom", custom_ms);
        }
        self.cpu_spans.mark("sync.materials", &mut t);
        // The sward: the ground beyond the grass blades wears their colour.
        let sward = world
            .voxel_terrain()
            .filter(|_| world.proc_terrain().is_none())
            .and_then(|t| t.grass().map(|g| (g, t.dry_ground())))
            .zip(world.ground_map())
            .map(|((g, dry), near)| {
                let d = dry.to_vec4();
                super::ground_paint::Sward {
                    near,
                    far: world.ground_map_far(),
                    dry: [d.x, d.y, d.z],
                    outer: grass::GrassUniform::reach(&g, vw.grass_scale()),
                }
            })
            .filter(|s| s.outer >= 2.0);
        self.ground_paint.sync(
            &self.device,
            &self.queue,
            &self.pipelines.ground_paint_layout,
            self.pipelines.ground_store.as_ref(),
            world.voxel_terrain().and_then(|t| t.ground_layers()),
            world.ground_paint(),
            sward,
            world,
            vw,
        );
        self.cpu_spans.mark("sync.ground_paint", &mut t);

        // Grass and GPU biome scatter on streamed ground run through the
        // clipmap renderer (with no land of its own).
        let ground_layers = world.voxel_terrain().and_then(|t| t.ground_layers());
        let has_scatter = ground_layers.is_some_and(|l| l.has_scatter());
        let streamed_grass = if world.proc_terrain().is_none() {
            world
                .voxel_terrain()
                .and_then(|t| {
                    let g = t.grass().or_else(|| {
                        has_scatter.then_some(crate::proc_terrain::Grass {
                            height: 0.0,
                            density: 0.0,
                            distance: 0.0,
                        })
                    })?;
                    Some((g, (t.dry_ground(), t.flowers())))
                })
                .zip(world.ground_map().cloned())
        } else {
            None
        };
        let grass_only_proc = streamed_grass.as_ref().map(|((g, _), _)| {
            crate::proc_terrain::ProcTerrain::gpu_clipmap(
                crate::terrain::TerrainRules::default(),
                crate::proc_terrain::ClipmapConfig {
                    rings: 1,
                    resolution: 8,
                    cell_size: 1.0,
                },
            )
            .with_layers(None)
            .with_grass(Some(*g))
        });
        if let Some(proc) = world.proc_terrain().or(grass_only_proc.as_ref()) {
            let format = HDR_FORMAT;
            let grass_only = streamed_grass.is_some();
            if self
                .clipmap
                .as_ref()
                .is_some_and(|c| c.is_grass_only() != grass_only)
            {
                self.clipmap = None;
            }
            match self.clipmap.as_mut() {
                Some(clip) => clip.ensure_config(&self.device, &self.queue, &proc.config),
                None => {
                    let pipes = match self.clipmap_pipelines.get() {
                        Some(pipes) => pipes.clone(),
                        None => std::sync::Arc::new(clipmap::ClipmapPipelines::new(
                            &self.device,
                            format,
                            &self.shadow.resource_layout,
                        )),
                    };
                    let clip =
                        ClipmapRenderer::new(&self.device, &self.queue, pipes, proc.config.clone());
                    self.clipmap = Some(if grass_only { clip.grass_only() } else { clip });
                }
            }
            if let Some(clip) = self.clipmap.as_mut() {
                clip.ensure_layers(&self.device, &self.queue, proc.layers);
                let map = match &streamed_grass {
                    Some(((_, (dry, flowers)), map)) => {
                        clip.ensure_ground_map(&self.device, &self.queue, map);
                        let d = dry.to_vec4();
                        Some(clipmap::GrassMap {
                            origin: [map.origin.x, map.origin.y],
                            cell: map.cell,
                            n: map.n,
                            dry: [d.x, d.y, d.z],
                            flowers: *flowers,
                            stones: ground_layers.is_some_and(|l| l.has_stones()),
                            round: vw.round(),
                        })
                    }
                    None => None,
                };
                clip.ensure_ground_bind(&self.device, &self.ground_paint);
                // Scatter knows flat ground only.
                clip.sync_scatter(&self.queue, ground_layers.filter(|_| vw.round().is_none()));
                let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
                let vp = taa::jittered(vw.camera().view_projection(aspect), self.taa_jitter);
                let light_dir = vw.light().direction.normalize_or_zero();
                let torch_color = vw.torch().map(|t| t.color.to_vec3()).unwrap_or_default();
                let torch_radius_m = vw.torch().map(|t| t.radius_m.max(0.0)).unwrap_or(0.0);
                let torch_curve = vw.torch().map(|t| t.curve.max(0.05)).unwrap_or(2.0);
                clip.prepare(
                    &self.queue,
                    vp,
                    light_dir,
                    vw.light().ambient,
                    vw.light().color,
                    vw.camera().eye(),
                    torch_color,
                    torch_radius_m,
                    torch_curve,
                    SkyLight::from_view(vw),
                    if vw.ambient_occlusion().is_some() {
                        1.0
                    } else {
                        0.0
                    },
                    vw.snow_cover(),
                    crate::land_curve::LandCurve::raw(vw.land_curve()),
                    crate::round::Round::raw(vw.round()),
                    proc,
                    clipmap::GrassFrame {
                        scale: vw.grass_scale(),
                        time: vw.time(),
                        wind: vw.wind(),
                        map,
                    },
                );
            }
        } else {
            self.clipmap = None;
        }
        // The grass seen through a portal grows on the ground map round the
        // first far view, lit like the main view's.
        let view_grass = match (&streamed_grass, world.ground_map_view()) {
            (Some(((g, (dry, flowers)), _)), Some(map)) => Some((*g, *dry, *flowers, map.clone())),
            _ => None,
        };
        match (view_grass, self.clipmap.as_ref()) {
            (Some((g, dry, flowers, map)), Some(clip)) => {
                let pg = self.portal_grass.get_or_insert_with(|| {
                    ClipmapRenderer::new(
                        &self.device,
                        &self.queue,
                        clip.pipelines(),
                        crate::proc_terrain::ClipmapConfig {
                            rings: 1,
                            resolution: 8,
                            cell_size: 1.0,
                        },
                    )
                    .for_portal()
                });
                pg.ensure_layers(&self.device, &self.queue, None);
                pg.ensure_ground_map(&self.device, &self.queue, &map);
                pg.ensure_ground_bind(&self.device, &self.ground_paint);
                pg.copy_frame_from(&self.queue, clip);
                let d = dry.to_vec4();
                self.portal_grass_input = Some((
                    g,
                    clipmap::GrassFrame {
                        scale: vw.grass_scale(),
                        time: vw.time(),
                        wind: vw.wind(),
                        map: Some(clipmap::GrassMap {
                            origin: [map.origin.x, map.origin.y],
                            cell: map.cell,
                            n: map.n,
                            dry: [d.x, d.y, d.z],
                            flowers,
                            stones: world
                                .voxel_terrain()
                                .and_then(|t| t.ground_layers())
                                .is_some_and(|l| l.has_stones()),
                            round: vw.round(),
                        }),
                    },
                ));
            }
            _ => {
                self.portal_grass = None;
                self.portal_grass_input = None;
            }
        }

        self.cpu_spans.mark("sync.terrain", &mut t);
        let mut touched = world.take_touched();
        touched.sort_unstable();
        touched.dedup();
        let (spawned, despawned) = world.take_members();
        let mut remeshed = world.take_remeshed();
        if self.cpu_spans.on {
            self.gpu_stats.changes = crate::scene_changes::SceneChanges::count(
                world,
                &touched,
                &spawned,
                &despawned,
                remeshed.len(),
            );
        }
        let mut full = self.synced_render_epoch != world.render_epoch();
        if !full && !self.sync_members(world, vw, &spawned, &despawned, &mut remeshed) {
            full = true;
            // What the world last changed in full is not it this time.
            self.note_full_sync(None);
        }
        self.gpu_stats.changes.full = full;
        if !full {
            // Only moves, new instance lists and plain meshes that came or
            // went: bring just those entities up to date (walking every
            // entity cost milliseconds a frame in a town where something
            // moves every frame and streams in every few).
            self.sync_touched(world, vw, &touched);
            if self.gpu_scene.is_some() {
                self.scene_touched.extend_from_slice(&touched);
            }
            if self.shadow_scene.is_some() {
                self.shadow_touched.extend_from_slice(&touched);
            }
            self.synced_instance_epoch = world.instance_epoch();
            if !spawned.is_empty() {
                let gpu = &self.gpu_meshes;
                world.release_uploaded(|id| gpu.contains_key(&id));
            }
            if super::renderer_gpu_sync::scene_check() {
                self.check_sources(world, vw);
                self.check_draw_records(world);
            }
            self.gpu_stats.instance_batches = u32::try_from(self.gpu_instance_batches.len())
                .expect("GPU instance batch count exceeds u32");
            self.cpu_spans.mark("sync.touched", &mut t);
        } else {
            if self.synced_render_epoch != world.render_epoch() {
                self.note_full_sync(world.render_bump_site);
            }
            self.full_syncs += 1;
            self.gpu_stats
                .rebuilds
                .note(crate::rebuilds::Table::FullSync);
            self.scene_gen += 1;
            self.scene_added.clear();
            self.scene_removed.clear();
            self.shadow_added.clear();
            self.shadow_removed.clear();
            self.gpu_meshes.retain(|id, _| world.contains_entity(*id));
            self.draw_records.retain(|id, _| world.contains_entity(*id));
            self.forget_remeshed(remeshed);

            // Prototypes first so like-entities can share their GPU vertex buffers.
            for (id, entity) in world.entities() {
                if entity.instance_of.is_none() {
                    self.sync_entity_mesh(world, id, entity);
                }
            }
            match vw.instance_submit() {
                InstanceSubmit::CpuIndexed => {
                    for (id, entity) in world.entities() {
                        if entity.instance_of.is_some() {
                            self.sync_entity_mesh(world, id, entity);
                        }
                    }
                }
                InstanceSubmit::GpuIndirect => {
                    self.cpu_spans.mark("sync.meshes", &mut t);
                    self.sync_gpu_instance_batches(world);
                    self.cpu_spans.mark("sync.batches", &mut t);
                }
            }
            self.synced_render_epoch = world.render_epoch();
            self.synced_instance_epoch = world.instance_epoch();
            self.prepacked.clear();
            if super::renderer_gpu_sync::scene_check() {
                self.check_draw_records(world);
            }
            self.cpu_spans.mark("sync.full", &mut t);
            // Meshes the world no longer needs in RAM go once they are here.
            let gpu = &self.gpu_meshes;
            world.release_uploaded(|id| gpu.contains_key(&id));
            self.cpu_spans.mark("sync.release", &mut t);
        }

        self.bring_sources_current(world, vw);
        self.cpu_spans.mark("sync.meshes", &mut t);
        self.gpu_skinned
            .retain(|id, _| world.contains_animated(*id));

        // Finalize any animated entities whose pose changed after `tick_animations`
        // (e.g. ragdolls or late mutations); already-finalized entities are O(1) skips.
        world.finalize_animated_poses();
        let animated: Vec<(&EntityId, &crate::world::AnimatedEntity)> =
            world.animated_entities().collect();
        // A shared rig gets the best detail needed by any instance, including
        // portal views. Measure in model units per screen pixel so zooming in
        // restores detail even without moving the player.
        let camera = vw.scene_camera();
        let pixel_scale = 2. * (camera.fov_y_degrees().to_radians() * 0.5).tan()
            / self.config.height.max(1) as f32;
        let mut views = world.far_views();
        // A screen view looks at its space from an eye of its own, through
        // a rectangle as fine as the screen: its characters are measured
        // from that eye too.
        if let Some(view) = world.screen_view() {
            views.push((view.eye, view.space));
        }
        let mut demand = HashMap::default();
        let mut incoming = 0u64;
        for (_, anim) in &animated {
            let model = anim.animator.model();
            let key = Arc::as_ptr(model) as usize;
            let pos = anim.transform.w_axis.truncate();
            let d = views
                .iter()
                .map(|(p, _)| pos.distance(*p))
                .fold(pos.distance(camera.eye()), f32::min);
            let scale = [
                anim.transform.x_axis,
                anim.transform.y_axis,
                anim.transform.z_axis,
            ]
            .iter()
            .map(|v| v.length())
            .fold(0.001, f32::max);
            let pixel = d * pixel_scale / scale;
            let entry = demand.entry(key).or_insert_with(|| {
                if let Some(gpu) = self.gpu_skinned_meshes.get(&key) {
                    return (pixel, gpu.source_size.0, gpu.source_size.1);
                }
                let (bytes, largest, vertices) = skinned::estimate_skin_bytes(model);
                incoming += bytes;
                (pixel, largest, vertices)
            });
            entry.0 = entry.0.min(pixel);
        }
        self.gpu_skinned_meshes
            .retain(|k, _| demand.contains_key(k));
        self.skinned_reach.retain(|k, _| demand.contains_key(k));
        let forecast = world.memory_budget.forecast(incoming);
        let mut targets = HashMap::default();
        for (key, (pixel, largest, vertices)) in demand {
            let old = self.gpu_skinned_meshes.get(&key).map(|m| m.tier);
            let tier = skinned::SkinTier::choose(
                pixel,
                forecast,
                vw.texture_mip_drop(),
                old,
                largest,
                vertices,
            );
            if Some(tier) != old {
                targets.insert(key, tier);
            }
        }
        self.skin_prep.retain(|(key, tier)| {
            let Some(desired) = targets.get_mut(key) else {
                return false;
            };
            // New characters must become visible even while the camera
            // crosses several thresholds. Finish the initial job first.
            if !self.gpu_skinned_meshes.contains_key(key) {
                *desired = *tier;
            }
            desired == tier
        });
        // Compute world bounds in parallel for models already uploaded whose
        // pose or transform actually changed since the last bounds update.
        let skinned_reach = &self.skinned_reach;
        let gpu_skinned = &self.gpu_skinned;
        let compute_bounds = |&(id, anim): &(&EntityId, &crate::world::AnimatedEntity)| {
            let key = Arc::as_ptr(anim.animator.model()) as usize;
            let pose_rev = anim.animator.pose_rev();
            if let Some(gpu) = gpu_skinned.get(id) {
                if gpu.model_key == key
                    && gpu.bounds_rev == pose_rev
                    && gpu.bounds_transform == anim.transform
                {
                    return Some(gpu.bounds);
                }
            }
            let joints = anim
                .animator
                .cached_skin_matrices()
                .expect("finalize_animated_poses populated skin matrices");
            skinned_reach
                .get(&key)
                .map(|reach| reach.bounds(joints, anim.transform))
        };
        let precomputed_bounds: Vec<Option<Bounds>> =
            if animated.len() >= crate::world::ANIM_PARALLEL_POSES {
                crate::parallel::frame_map(&animated, compute_bounds)
            } else {
                animated.iter().map(compute_bounds).collect()
            };
        self.cpu_spans.mark("sync.poses", &mut t);
        // Loose cloth: simulate only the top nearest visible characters inside
        // CLOTH_NEAR (frustum-culled, live space, not room-hidden), blending
        // smoothly over distance and activation time. Inactive / far / culled
        // characters skip CPU cloth and GPU uploads completely and do not bump
        // `cloth_rev`, preserving Wave 5's frozen-pose skip.
        self.cloths.retain(|id, _| world.contains_animated(*id));
        let live_space = vw.living_in();
        let cloth_cam = vw.scene_camera();
        let eye = cloth_cam.eye();
        let cloth_aspect = self
            .view_aspect
            .unwrap_or(self.config.width as f32 / self.config.height.max(1) as f32);
        let cloth_frustum = Frustum::from_view_projection(cloth_cam.view_projection(cloth_aspect))
            .over(vw.land_curve(), eye);

        let mut candidates: Vec<(usize, f32)> = Vec::new();
        let mut visible_flags: Vec<bool> = vec![false; animated.len()];
        let mut far_dists: Vec<f32> = vec![f32::MAX; animated.len()];
        for (i, (id, anim)) in animated.iter().enumerate() {
            let model = anim.animator.model();
            if model.cloth.is_none() {
                self.cloths.remove(*id);
                continue;
            }
            let key = Arc::as_ptr(model) as usize;
            if !self.gpu_skinned_meshes.contains_key(&key) {
                continue;
            }
            let pos = anim.transform.w_axis.truncate();
            let far = pos.distance(eye);
            far_dists[i] = far;
            let bounds = precomputed_bounds[i]
                .map(|b| Bounds {
                    centre: b.centre,
                    radius: b.radius + 0.5,
                })
                .unwrap_or(Bounds {
                    centre: pos + glam::Vec3::Y,
                    radius: 1.5,
                });
            let visible = anim.space() == live_space
                && !world.room_hidden(**id)
                && cloth_frustum.intersects(bounds);
            visible_flags[i] = visible;
            if !visible {
                continue;
            }
            let was_active = self
                .cloths
                .get(id)
                .is_some_and(|e| e.model_key == key && e.active);
            if far < CLOTH_NEAR || (was_active && far < CLOTH_NEAR + CLOTH_GRACE) {
                let rank_dist = if was_active {
                    far - CLOTH_RANK_HYSTERESIS
                } else {
                    far
                };
                candidates.push((i, rank_dist));
            }
        }
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
        candidates.truncate(CLOTH_MAX_ACTIVE);

        // Jobs for characters that need cloth simulation this frame:
        // (animated_idx, ClothEntry, needs_initial_follow)
        let mut cloth_jobs: Vec<(usize, ClothEntry, bool)> = Vec::new();
        let mut cloth_resets: HashSet<usize> = HashSet::default();
        for (i, (id, anim)) in animated.iter().enumerate() {
            let model = anim.animator.model();
            let Some(rig) = &model.cloth else {
                continue;
            };
            let key = Arc::as_ptr(model) as usize;
            if !self.gpu_skinned_meshes.contains_key(&key) {
                continue;
            }
            let is_winner = candidates.iter().any(|&(ci, _)| ci == i);
            let visible = visible_flags[i];
            let far = far_dists[i];
            let target_blend = if is_winner {
                cloth_distance_blend(far)
            } else {
                0.0
            };
            let existing = self.cloths.get(id).filter(|e| e.model_key == key);
            let cur_blend = existing.map_or(0.0, |e| e.blend);

            if !is_winner && (!visible || cur_blend <= 0.0) {
                // Offscreen/culled or already fully faded out: zero CPU work.
                if let Some(entry) = self.cloths.get_mut(id) {
                    if entry.model_key == key {
                        entry.active = false;
                        if entry.blend > 0.0 {
                            entry.blend = 0.0;
                            cloth_resets.insert(i);
                        }
                    } else {
                        self.cloths.remove(*id);
                        cloth_resets.insert(i);
                    }
                } else if self
                    .gpu_skinned
                    .get(id)
                    .is_some_and(|g| g.cloth_blend > 0.0)
                {
                    cloth_resets.insert(i);
                }
                continue;
            }

            let next_blend = step_cloth_blend(cur_blend, target_blend, particle_dt);
            if next_blend <= 0.0 {
                if let Some(entry) = self.cloths.get_mut(id) {
                    entry.active = false;
                    entry.blend = 0.0;
                }
                cloth_resets.insert(i);
                continue;
            }

            let (mut entry, needs_follow) = match self.cloths.remove(*id) {
                Some(e) if e.model_key == key => {
                    let reenter = !e.active && e.blend <= 0.0;
                    (e, reenter)
                }
                _ => (
                    ClothEntry {
                        model_key: key,
                        cloth: crate::cloth::Cloth::new(
                            Arc::clone(rig),
                            crate::cloth::ClothStyle::default(),
                        ),
                        active: false,
                        blend: 0.0,
                    },
                    true,
                ),
            };
            entry.active = is_winner;
            entry.blend = next_blend;
            cloth_jobs.push((i, entry, needs_follow));
        }

        if !cloth_jobs.is_empty() {
            let animated = &animated;
            let step = |_: &mut (), _: usize, job: &mut (usize, ClothEntry, bool)| {
                let anim = &animated[job.0].1.animator;
                let pose = anim
                    .cached_skin_matrices()
                    .expect("finalize_animated_poses populated skin matrices");
                if job.2 {
                    job.1.cloth.follow(anim.model(), pose);
                }
                job.1.cloth.step(anim.model(), pose, particle_dt);
            };
            if cloth_jobs.len() > 1 {
                crate::parallel::frame_each_mut(&mut cloth_jobs, || (), step);
            } else {
                step(&mut (), 0, &mut cloth_jobs[0]);
            }
        }
        let mut cloth_of: HashMap<usize, ClothEntry> = cloth_jobs
            .into_iter()
            .map(|(i, entry, _)| (i, entry))
            .collect();
        self.cpu_spans.mark("sync.cloth", &mut t);
        // A model's first drawing: its static/source vertices, solid tags,
        // morph table, reach and map hashes are made on a background thread
        // (SkinPrep); here only the GPU buffers and maps go up.
        let mut new_model_ms = 0.0_f32;
        // The part of it that was maps (found or put up inside a model's upload).
        let mut model_maps_ms = 0.0_f32;
        let mut charged = 0;
        let mut switched = false;
        self.bodies_behind.clear();

        for (i, (id, anim)) in animated.into_iter().enumerate() {
            let joints = anim
                .animator
                .cached_skin_matrices()
                .expect("finalize_animated_poses populated skin matrices");
            let key = Arc::as_ptr(anim.animator.model()) as usize;
            let resident = self.gpu_skinned_meshes.contains_key(&key);
            let job = targets.remove(&key).map(|tier| (key, tier));
            let ready = job.filter(|job| {
                // Commit only on the first instance, so a shared model
                // changes atomically. Keep drawing the previous buffers
                // until the new ones are ready. Bound speculative work.
                if resident
                    && (switched || (self.skin_prep.len() >= 2 && !self.skin_prep.contains(job)))
                {
                    return false;
                }
                let model = Arc::clone(anim.animator.model());
                let tier = job.1;
                if !self
                    .skin_prep
                    .ready(*job, move || skinned::SkinPrep::of(&model, tier))
                {
                    return false;
                }
                // A camp coming into view brings many new models whose
                // preparations finish together, each with a dozen maps at
                // half a millisecond a map: a frame brings up a few maps
                // (the frame's upload budget), and a model's buffers go up
                // in a frame of their own once its maps are there. The
                // rest stay ready and go on in the next frames.
                let prep = self.skin_prep.made(job).expect("made");
                let maps = prep.surfaces.iter().flat_map(|surface| {
                    material::map_slots(surface.albedo.as_ref(), &surface.maps)
                        .into_iter()
                        .flatten()
                });
                let mut store = super::uploads::GpuMaps {
                    cache: &mut self.skinned_maps,
                    device: &self.device,
                    queue: &self.queue,
                };
                let warm = self.skin_warm.entry(*job).or_default();
                warm.advance(maps, &mut store, &mut self.uploads) && self.uploads.admit_large()
            });
            if let Some(job) = ready {
                let prep = self.skin_prep.take(&job).expect("ready");
                let t = crate::platform::time::Instant::now();
                let maps_before = self.skinned_maps.hash_ms + self.skinned_maps.upload_ms;
                let model = anim.animator.model();
                let uploaded: Vec<GpuSkinnedMesh> = prep
                    .surfaces
                    .iter()
                    .enumerate()
                    .map(|(mi, m)| {
                        GpuSkinnedMesh::upload_static(
                            &self.device,
                            &self.queue,
                            &self.pipelines.albedo_layout,
                            &self.pipelines.material_sampler,
                            &self.pipelines.neutral_maps,
                            &mut self.skinned_maps,
                            m,
                            &prep.static_vertices[mi],
                            prep.vertex_offsets[mi],
                            prep.solid[mi],
                            &prep.lods[mi],
                        )
                    })
                    .collect();
                let source_buf = skinned::upload_skin_sources(&self.device, &prep.source_vertices);
                let morph_table = skinned::upload_morph_table(&self.device, &prep.morph_table);
                let cloth_binds = skinned::upload_cloth_binds(&self.device, &prep.cloth_binds);
                let total_vertices = u32::try_from(prep.source_vertices.len())
                    .expect("skinned model vertex count exceeds u32");
                self.uploads.charge(t);
                new_model_ms += t.elapsed().as_secs_f32() * 1000.0;
                model_maps_ms +=
                    self.skinned_maps.hash_ms + self.skinned_maps.upload_ms - maps_before;
                // The materials hold the maps now.
                self.skin_warm.remove(&job);
                if resident {
                    switched = true;
                    // The entity's bind groups reference the previous static
                    // buffers even if its model pointer has not changed.
                    self.gpu_skinned.retain(|_, g| g.model_key != key);
                }
                let (_, largest, vertices) = skinned::estimate_skin_bytes(model);
                let next = GpuSkinnedModel {
                    source_size: (largest, vertices),
                    tier: job.1,
                    _source: Arc::downgrade(model),
                    meshes: uploaded,
                    source_buf,
                    morph_table,
                    cloth_binds,
                    cloth_particles: prep.cloth_particles,
                    total_vertices,
                };
                let bytes = next.buffer_bytes();
                let previous = self.gpu_skinned_meshes.insert(key, next);
                charged += bytes.saturating_sub(previous.map_or(0, |p| p.buffer_bytes()));
                self.skinned_reach.insert(key, prep.reach);
                self.gpu_stats.skinned_model_uploads += 1;
            } else if !resident {
                if let Some(entry) = cloth_of.remove(&i) {
                    self.cloths.insert(*id, entry);
                }
                self.gpu_stats.skinned_waiting += 1;
                self.bodies_behind.push(*id);
                continue;
            }
            let bounds = precomputed_bounds[i].unwrap_or_else(|| {
                self.skinned_reach
                    .get(&key)
                    .expect("a model's reach comes with its meshes")
                    .bounds(joints, anim.transform)
            });
            let pose_rev = anim.animator.pose_rev();
            // A new model on the same character (an outfit change): new buffers.
            if self.gpu_skinned.get(id).is_some_and(|g| g.model_key != key) {
                self.gpu_skinned.remove(id);
            }
            match self.gpu_skinned.get_mut(id) {
                Some(gpu) => {
                    gpu.bounds = bounds;
                    gpu.bounds_rev = pose_rev;
                    gpu.bounds_transform = anim.transform;
                }
                None => {
                    let model = self.gpu_skinned_meshes.get(&key).expect("uploaded above");
                    self.gpu_stats.skinned_new += 1;
                    let mut gpu = GpuSkinnedEntity::from_model(
                        &self.device,
                        model,
                        anim.transform,
                        joints,
                        &anim.animator.shown_morph_weights(),
                    );
                    gpu.bounds = bounds;
                    gpu.bounds_rev = pose_rev;
                    gpu.bounds_transform = anim.transform;
                    if !resident {
                        charged += gpu.deformed_bytes();
                    }
                    gpu.model_key = key;
                    self.gpu_skinned.insert(*id, gpu);
                }
            }
            if let Some(entry) = cloth_of.remove(&i) {
                let gpu = self.gpu_skinned.get_mut(id).expect("made above");
                let prev_blend = gpu.cloth_blend;
                let mut places = std::mem::take(&mut self.cloth_places);
                entry.cloth.write_particles(&mut places);
                let byte_len = places.len() * 16;
                let uploaded = !places.is_empty() && byte_len <= gpu.cloth_buf.size() as usize;
                if uploaded {
                    self.queue
                        .write_buffer(&gpu.cloth_buf, 0, bytemuck::cast_slice(&places));
                }
                gpu.cloth_blend = entry.blend;
                apply_cloth_rev(prev_blend, entry.blend, uploaded, &mut gpu.cloth_rev);
                self.cloth_places = places;
                self.cloths.insert(*id, entry);
            } else if cloth_resets.contains(&i) {
                let gpu = self.gpu_skinned.get_mut(id).expect("made above");
                let prev_blend = gpu.cloth_blend;
                gpu.cloth_blend = 0.0;
                apply_cloth_rev(prev_blend, 0.0, false, &mut gpu.cloth_rev);
            }
        }
        self.gpu_stats.skinned_maps = std::mem::take(&mut self.skinned_maps.uploads);
        self.gpu_stats.skinned_map_kb =
            u32::try_from(self.skinned_maps.uploaded_bytes / 1024).unwrap_or(u32::MAX);
        charged += std::mem::take(&mut self.skinned_maps.uploaded_bytes);
        world.memory_budget.charge(charged);
        self.cpu_spans.mark("sync.skinned", &mut t);
        self.forget_dropped_pages();
        // Parts of sync.skinned when a model was drawn for the first time.
        let maps = &mut self.skinned_maps;
        let (hash_ms, upload_ms) = (
            std::mem::take(&mut maps.hash_ms),
            std::mem::take(&mut maps.upload_ms),
        );
        let skin_prep = &self.skin_prep;
        self.skin_warm.retain(|job, _| skin_prep.contains(job));
        let parts = [
            ("skinned.meshes", new_model_ms - model_maps_ms),
            ("skinned.map_hashes", hash_ms),
            ("skinned.map_uploads", upload_ms),
        ];
        let maps = super::uploads::cost::take();
        let maps = super::uploads::cost::NAMES.into_iter().zip(maps);
        for (name, ms) in parts.into_iter().chain(maps) {
            if ms >= 0.2 {
                self.cpu_spans.note(name, ms);
            }
        }
        true
    }

    /// Pre-fill only missing owners. Leave world changes queued until the
    /// regular sync can publish all copies, draw lists and shadows together.
    /// Each pack group is bounded, and the renderer retains no world borrows.
    fn stage_loading_meshes(&mut self, world: &World, slice: &mut UploadSlice) -> bool {
        let mut entities = world.entities();
        loop {
            let mut group = Vec::new();
            let mut vertices = 0;
            for (id, entity) in entities.by_ref() {
                if entity.instance_of.is_some() || self.gpu_meshes.contains_key(&id) {
                    continue;
                }
                if group.is_empty() && !slice.admit() {
                    return false;
                }
                group.push((id, entity.mesh()));
                vertices += entity.vertex_count();
                if vertices >= 192_000 || group.len() >= 128 {
                    break;
                }
            }
            if group.is_empty() {
                return true;
            }
            let ahead = &self.prepacked;
            let packed = crate::parallel::frame_map(&group, |&(id, mesh)| {
                let missing = !ahead.contains_key(&id);
                (id, missing.then(|| super::gpu_mesh::PackedMesh::new(mesh)))
            });
            for (id, mesh) in packed {
                self.prepacked.extend(mesh.map(|m| (id, m)));
                self.sync_entity_mesh(world, id, world.entity(id).expect("live owner"));
            }
        }
    }

    /// Single-pass GPU compute skinning for every character visible in the
    /// main view, any active sun/lamp shadow view, a portal view, or a
    /// reflection probe capture this frame. Culled and frozen-pose characters
    /// skip joint uploads and compute dispatches completely.
    pub(super) fn encode_skinning(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        sc: Scene<'_>,
        vw: &View,
    ) {
        if self.gpu_skinned.is_empty() {
            return;
        }
        let live = vw.living_in();
        let camera = vw.scene_camera();
        let look = camera.target() - camera.eye();
        // The views through doorways: a character that shows only in one
        // is posed too, and only then. None (doorways unreadable): all are.
        let doorways = if vw.portal_recursion() > 0 && look.length_squared() > 0.0 {
            self.doorway_sights(sc, vw, camera)
        } else {
            Some(Vec::new())
        };
        let probes = sc.reflection_probes();
        let probe_faces = self.reflect.capture_frustums(probes, vw.camera().far());

        let sun = vw.shadows().is_some();
        let [near, _, far] = vw
            .shadows()
            .map_or([12.0, 40.0, 120.0], |s| s.cascade_end_m);
        let focus = shadow::cascade_focus(vw.camera(), near);
        let view_focus = self.shadow.view_cascade_focus();
        let mut sun_frustums: Vec<(usize, Frustum)> = Vec::new();
        if sun {
            for c in 0..shadow::CASCADE_COUNT {
                if c != shadow::FAR_CASCADE && self.shadow_draw[c] {
                    sun_frustums.push((c, Frustum::from_view_projection(self.shadow_vp[c])));
                }
            }
        }
        let lamp_frustums: Vec<Frustum> = self
            .shadow
            .lamps
            .frame_views
            .iter()
            .enumerate()
            .filter(|(i, vp)| {
                self.shadow.lamps.needs_refresh(
                    *i,
                    **vp,
                    self.frame_no,
                    shadow::refresh_override().unwrap_or(vw.lamp_shadow_refresh()),
                )
            })
            .map(|(_, vp)| Frustum::from_view_projection(*vp))
            .collect();

        let mut dispatches: Vec<(EntityId, usize)> = Vec::new();
        for anim in sc.animated() {
            let id = &anim.id;
            let Some(gpu) = self.gpu_skinned.get_mut(id) else {
                continue;
            };
            let through_doorway = |(space, f): &(SpaceId, Frustum)| {
                *space == anim.space() && f.intersects(gpu.bounds)
            };
            let visible = if doorways
                .as_ref()
                .is_none_or(|d| d.iter().any(through_doorway))
                || (anim.space() == live && probe_faces.iter().any(|f| f.intersects(gpu.bounds)))
            {
                true
            } else if anim.space() != live || sc.room_hidden(*id) {
                false
            } else if self.frustum.intersects(gpu.bounds) {
                true
            } else {
                let t = anim.transform().w_axis.truncate();
                let in_sun = sun_frustums.iter().any(|&(c, frustum)| {
                    if !frustum.intersects(gpu.bounds) {
                        return false;
                    }
                    if c == shadow::VIEW_CASCADE {
                        view_focus.is_some_and(|v| t.distance(v) <= far + 16.0)
                    } else {
                        t.distance(focus) <= far + 16.0
                    }
                });
                in_sun || lamp_frustums.iter().any(|f| f.intersects(gpu.bounds))
            };
            let Some(pose) = sc.pose(anim) else {
                continue;
            };
            if let Some(slot) = gpu.prepare_frame(
                &self.device,
                &self.skinned.compute_skin_layout,
                &self.queue,
                visible,
                anim.transform(),
                // Cloth moves between poses too: a new place is a new pose.
                pose.rev ^ gpu.cloth_rev.rotate_left(32),
                pose.joints,
                pose.morph_weights,
            ) {
                dispatches.push((*id, slot));
                self.gpu_stats.skinned_pose_writes += 1;
                self.gpu_stats.changes.add_pose(pose.joints.len());
            }
        }
        if dispatches.is_empty() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("skinned-compute"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.skinned.compute_skin);
        for (id, slot) in dispatches {
            let gpu = &self.gpu_skinned[&id];
            pass.set_bind_group(0, gpu.skin_bind(slot), &[]);
            pass.dispatch_workgroups(gpu.total_vertices.div_ceil(skinned::SKIN_WORKGROUP), 1, 1);
        }
    }

    /// The material-table slot a mesh with `albedo` draws with (texture
    /// arrays), as `albedo_of` picks its bind group; `None` without a table
    /// or when the table is full.
    pub(super) fn material_slot(&self, albedo: Option<TextureId>) -> Option<u32> {
        let table = &self.bindless.as_ref()?.table;
        match albedo {
            Some(tid) if self.gpu_mesh_albedo.contains_key(&tid) => table.slot(Some(tid)),
            _ => table.slot(None),
        }
    }

    /// Wait for work on other threads (custom material compiles) instead of
    /// drawing without it: fixed-step runs want the same frames every time.
    pub fn set_wait_for_workers(&mut self, wait: bool) {
        self.wait_for_workers = wait;
    }

    /// Stream ordinary meshes and GPU batches. Validate the whole change before
    /// mutating any lists. Shared copies affect their owner's slots only.
    fn sync_members(
        &mut self,
        world: &World,
        vw: &View,
        spawned: &[EntityId],
        despawned: &[crate::world::Departure],
        remeshed: &mut Vec<Replacement>,
    ) -> bool {
        if spawned.is_empty() && despawned.is_empty() && remeshed.is_empty() {
            return true;
        }
        let gpu_batches = vw.instance_submit() == InstanceSubmit::GpuIndirect;
        let mut changed = HashMap::<EntityId, Vec<EntityId>>::default();
        let mut owners = Vec::new();
        for id in spawned.iter().copied().chain(remeshed.iter().map(|r| r.0)) {
            let Ok(entity) = world.entity(id) else {
                continue;
            };
            if world.is_portal_surface(id)
                || !matches!(entity.material, None | Some(SurfaceMaterialRef::Terrain(_)))
                || (entity.instanced && !gpu_batches)
            {
                return false;
            }
            if entity.instanced {
                let owner = entity.instance_of.unwrap_or(id);
                if owner == id {
                    owners.push(id);
                }
                changed.entry(owner).or_default().push(id);
            }
        }
        for departure in despawned {
            if let Some(owner) = departure.prototype {
                if world.contains_entity(owner) {
                    changed.entry(owner).or_default();
                }
            } else if let Some(batch) = self.gpu_instance_batches.get(&departure.id) {
                if batch
                    .slots
                    .iter()
                    .any(|slot| world.contains_entity(slot.id))
                {
                    return false;
                }
            }
        }
        // A prototype with surviving copies may never disappear. The full
        // validator diagnoses this even for a copy created in this sync.
        if changed.keys().any(|id| !world.contains_entity(*id)) {
            return false;
        }
        self.scene_gen += 1;
        owners.sort_unstable();
        owners.dedup();
        let mut gone = HashSet::default();
        let mut retired = HashSet::default();
        for departure in despawned {
            let id = departure.id;
            self.moved_at.remove(&id);
            self.draw_records.remove(&id);
            if self.gpu_meshes.remove(&id).is_some() {
                if self.remove_batch(id) {
                    retired.insert(id);
                } else {
                    gone.insert(id);
                }
            }
        }
        // A level can arrive already parked or change residency several times
        // before sync. Only the final packing belongs to the live mesh.
        for (id, packed) in remeshed.drain(..) {
            self.forget_level(id, packed);
            if self.remove_batch(id) {
                retired.insert(id);
            }
        }
        if !retired.is_empty() {
            let keep = |id: &EntityId| !retired.contains(id);
            self.batch_source_opaque.retain(keep);
            self.batch_source_terrain.retain(keep);
            self.batch_source_transparent.retain(keep);
            self.batch_source_water.retain(keep);
            self.source_custom
                .retain(|d| !matches!(d, TransparentDraw::Batch(id) if retired.contains(id)));
            self.gpu_batch_sources_stale = true;
        }
        if !gone.is_empty() {
            let keep = |id: &EntityId| !gone.contains(id);
            self.source_opaque.retain(keep);
            // Custom-material meshes too: a despawned one left here was drawn
            // after it was gone ("draw source is live" panic).
            self.source_custom
                .retain(|d| !matches!(d, TransparentDraw::Mesh(id) if gone.contains(id)));
            self.source_terrain.retain(keep);
            self.source_transparent.retain(keep);
            self.source_water.retain(keep);
            let casters = self.shadow_mesh_sources.len();
            self.shadow_mesh_sources.retain(keep);
            if self.shadow_scene.is_none() && casters != self.shadow_mesh_sources.len() {
                // The sun's cached static shadows may hold one of them.
                self.static_shadow_epoch += 1;
            }
            if self.gpu_scene.is_some() {
                self.scene_removed.extend(gone.iter().copied());
            }
            if self.shadow_scene.is_some() {
                self.shadow_removed.extend(gone.iter().copied());
            }
        }
        for &id in spawned {
            let Ok(entity) = world.entity(id) else {
                continue;
            };
            if entity.instanced {
                continue;
            }
            self.sync_entity_mesh(world, id, entity);
            self.add_draw_source(world, id, entity, false);
            let Some(gpu) = self.gpu_meshes.get(&id) else {
                continue;
            };
            if gpu.opaque_index_count > 0 && entity.material.is_none() && self.gpu_scene.is_some() {
                self.scene_added.push(id);
            }
            if super::renderer_gpu_sync::casts_from_mesh(world, vw, id, entity, gpu) {
                self.shadow_mesh_sources.push(id);
                if self.shadow_scene.is_some() {
                    self.shadow_added.push(id);
                }
            }
        }
        for &id in &owners {
            self.sync_entity_mesh(world, id, world.entity(id).expect("live level"));
        }
        let batches_changed = !changed.is_empty() || !retired.is_empty();
        // The batches whose instances this touches, for the casters' list.
        let mut touched_batches: Vec<EntityId> = changed.keys().copied().collect();
        touched_batches.extend(retired.iter().copied());
        if !changed.is_empty() {
            let builds = changed
                .into_iter()
                .map(|(owner, mut ids)| {
                    if let Some(batch) = self.gpu_instance_batches.get(&owner) {
                        ids.extend(batch.slots.iter().map(|s| s.id));
                    }
                    ids.sort_unstable();
                    ids.dedup();
                    let sources = ids
                        .into_iter()
                        .filter_map(|id| {
                            let entity = world.entity(id).ok()?;
                            Some(BatchSourceState::from_world(world, id, entity).build_source())
                        })
                        .collect();
                    (owner, BatchBuild { sources })
                })
                .collect();
            self.build_batches(world, builds);
            self.gpu_batch_sources_stale = true;
            for id in owners {
                self.add_draw_source(world, id, world.entity(id).expect("live level"), true);
            }
        }
        if batches_changed {
            self.drop_shadow_bundles();
            if self.shadow_source_epoch == self.full_syncs {
                self.update_shadow_batch_sources(world, &touched_batches);
            }
        }
        self.prepacked.clear();
        true
    }

    fn remove_batch(&mut self, id: EntityId) -> bool {
        if self.gpu_instance_batches.remove(&id).is_none() {
            return false;
        }
        if let Some(mega) = self.mega_instances.as_mut() {
            mega.remove_batch(id);
        }
        true
    }

    fn forget_level(&mut self, id: EntityId, packed: Option<super::gpu_mesh::PackedMesh>) {
        self.gpu_meshes.remove(&id);
        self.moved_at.remove(&id);
        if let Some(packed) = packed {
            self.prepacked.insert(id, packed);
        } else {
            self.prepacked.remove(&id);
        }
    }

    fn forget_remeshed(&mut self, remeshed: Vec<Replacement>) {
        if remeshed.is_empty() {
            return;
        }
        for (id, packed) in remeshed {
            self.forget_level(id, packed);
            self.remove_batch(id);
        }
        self.gpu_batch_sources_stale = true;
        self.invalidate_shadow_bundles();
    }

    /// Entity `id`'s mesh packed for upload: packed ahead on the frame's
    /// threads if it came back this sync, else now.
    fn packed_mesh(&mut self, id: EntityId, entity: &Entity) -> super::gpu_mesh::PackedMesh {
        self.prepacked
            .remove(&id)
            .unwrap_or_else(|| super::gpu_mesh::PackedMesh::new(entity.mesh()))
    }

    /// `ENGINE_SCENE_CHECK=1`: the draw and shadow source lists, kept up to
    /// date one entity at a time, must be what building them again gives.
    /// `ENGINE_SCENE_CHECK=1`: every draw record says what the world says,
    /// and every mesh on the GPU has one.
    fn check_draw_records(&self, world: &World) {
        for (&id, record) in &self.draw_records {
            let entity = world.entity(id).unwrap_or_else(|_| {
                panic!("ENGINE_SCENE_CHECK: a draw record is left of {id}, which is gone")
            });
            assert_eq!(
                *record,
                super::DrawRecord::of(entity),
                "ENGINE_SCENE_CHECK: the draw record of {id} differs from the world"
            );
        }
        for id in self.gpu_meshes.keys() {
            assert!(
                self.draw_records.contains_key(id),
                "ENGINE_SCENE_CHECK: {id} has a mesh on the GPU but no draw record"
            );
        }
    }

    fn check_sources(&mut self, world: &World, vw: &View) {
        // The check makes the lists anew to compare them: that is not the
        // frame's work, so the rebuild meter must not count it.
        let counted = self.gpu_stats.rebuilds;
        self.check_sources_uncounted(world, vw);
        self.gpu_stats.rebuilds = counted;
    }

    fn check_sources_uncounted(&mut self, world: &World, vw: &View) {
        if vw.instance_submit() == InstanceSubmit::GpuIndirect {
            // Each batch holds its entities' current places.
            let mut want: HashMap<EntityId, Vec<(EntityId, u64, usize)>> = HashMap::default();
            for (id, e) in world.entities() {
                if e.instanced {
                    want.entry(e.instance_of.unwrap_or(id)).or_default().push((
                        id,
                        e.xform_rev,
                        e.instances.len(),
                    ));
                }
            }
            assert_eq!(
                want.len(),
                self.gpu_instance_batches.len(),
                "ENGINE_SCENE_CHECK: instance batches differ from the world's"
            );
            for (prototype, mut want) in want {
                let batch = self
                    .gpu_instance_batches
                    .get(&prototype)
                    .unwrap_or_else(|| {
                        panic!("ENGINE_SCENE_CHECK: no instance batch for {prototype}")
                    });
                let mut held: Vec<_> = batch
                    .slots
                    .iter()
                    .map(|s| (s.id, s.xform_rev, s.active_count))
                    .collect();
                want.sort_unstable();
                held.sort_unstable();
                assert!(
                    want == held,
                    "ENGINE_SCENE_CHECK: instance batch {prototype} is out of date"
                );
            }
        }
        if self.draw_source_epoch == self.full_syncs {
            let held = (
                self.source_opaque.clone(),
                self.source_terrain.clone(),
                self.source_transparent.clone(),
                self.source_water.clone(),
                self.batch_source_opaque.clone(),
                self.batch_source_terrain.clone(),
                self.batch_source_transparent.clone(),
                self.batch_source_water.clone(),
                self.source_custom.clone(),
            );
            self.rebuild_draw_sources(world, vw);
            let built = (
                &self.source_opaque,
                &self.source_terrain,
                &self.source_transparent,
                &self.source_water,
                &self.batch_source_opaque,
                &self.batch_source_terrain,
                &self.batch_source_transparent,
                &self.batch_source_water,
                &self.source_custom,
            );
            assert!(
                (&held.0, &held.1, &held.2, &held.3, &held.4, &held.5, &held.6, &held.7, &held.8)
                    == built,
                "ENGINE_SCENE_CHECK: the draw source lists differ from a rebuild"
            );
        }
        if self.shadow_source_epoch == self.full_syncs {
            let held = self.shadow_mesh_sources.clone();
            let mut held_batches = self.shadow_batch_sources.clone();
            self.rebuild_shadow_sources(world, vw);
            held_batches.sort_unstable();
            let mut batches = self.shadow_batch_sources.clone();
            batches.sort_unstable();
            assert!(
                held == self.shadow_mesh_sources && held_batches == batches,
                "ENGINE_SCENE_CHECK: the shadow source lists differ from a rebuild"
            );
        }
    }

    /// `ENGINE_CPU_TRACE`: count a full sync by where the world asked for
    /// it (`None`: something the renderer could not add one by one), and
    /// list them every 120 full syncs.
    fn note_full_sync(&mut self, site: Option<&'static std::panic::Location<'static>>) {
        if !self.cpu_spans.print {
            return;
        }
        *self.full_sync_sites.entry(site).or_insert(0) += 1;
        let total: u32 = self.full_sync_sites.values().sum();
        if total >= 120 {
            let mut sites: Vec<_> = self.full_sync_sites.drain().collect();
            sites.sort_by_key(|s| std::cmp::Reverse(s.1));
            let list: Vec<String> = sites
                .iter()
                .map(|(at, n)| match at {
                    Some(at) => format!("{at} x{n}"),
                    None => format!("spawns the renderer cannot add alone x{n}"),
                })
                .collect();
            eprintln!(
                "full renderer syncs (frame {}): {}",
                self.frame_no,
                list.join(", ")
            );
        }
    }

    fn sync_touched(&mut self, world: &World, vw: &View, touched: &[EntityId]) {
        let gpu_batches = vw.instance_submit() == InstanceSubmit::GpuIndirect;
        let mut prototypes = Vec::new();
        for &id in touched {
            let Ok(entity) = world.entity(id) else {
                continue;
            };
            if entity.instance_of.is_none() || !gpu_batches {
                self.sync_entity_mesh(world, id, entity);
            }
            if gpu_batches && entity.instanced {
                prototypes.push(entity.instance_of.unwrap_or(id));
            }
        }
        prototypes.sort_unstable();
        prototypes.dedup();
        if !prototypes.is_empty() {
            let only_these = self.sync_touched_batches(world, &prototypes);
            if !only_these {
                self.sync_gpu_instance_batches(world);
            }
            if self.shadow_source_epoch == self.full_syncs {
                // A batch may have emptied or filled.
                let tables = world;
                if only_these {
                    self.update_shadow_batch_sources(tables, &prototypes);
                } else {
                    self.rebuild_shadow_batch_sources(tables);
                }
            }
        }
    }

    pub(super) fn sync_entity_mesh(&mut self, world: &World, id: EntityId, entity: &Entity) {
        let record = super::DrawRecord::of(entity);
        let before = self.draw_records.insert(id, record);
        if before.is_some_and(|before| before.space != record.space) {
            // A batch drawn in another space than before: other jobs.
            if let Some(mega) = self.mega_instances.as_mut().filter(|m| m.has_batch(id)) {
                mega.note(id, super::mega_instance::BatchChange::Ranges);
            }
        }
        if entity.instanced && entity.instances.is_empty() {
            if let Some(gpu) = self.gpu_meshes.get_mut(&id) {
                if gpu.xform_rev != entity.xform_rev {
                    gpu.clear_instances();
                    gpu.xform_rev = entity.xform_rev;
                }
            } else if entity.instance_of.is_none() {
                let packed = self.packed_mesh(id, entity);
                let group = mesh_group(world, id, entity, packed.centre());
                let mut gpu = GpuMesh::upload_packed(
                    &self.device,
                    &self.queue,
                    &self.arenas,
                    packed,
                    &[],
                    group,
                );
                gpu.xform_rev = entity.xform_rev;
                self.gpu_meshes.insert(id, gpu);
            }
            return;
        }

        let material = self.material_slot(entity.albedo);
        if let Some(gpu) = self.gpu_meshes.get(&id) {
            let same_mesh = entity.instance_of.is_some()
                || (gpu.vertex_count == entity.vertex_count()
                    && gpu.index_count == entity.index_count());
            if same_mesh && gpu.xform_rev == entity.xform_rev && gpu.material == material {
                return;
            }
        }

        self.instance_scratch.clear();
        if entity.instanced {
            self.instance_scratch.extend(
                entity
                    .instances
                    .iter()
                    .map(|inst| entity.raw_instance(entity.transform * inst.transform, inst.tint)),
            );
        } else {
            self.instance_scratch
                .push(entity.raw_instance(entity.transform, crate::color::Color::WHITE));
        }
        if let Some(slot) = material {
            for raw in &mut self.instance_scratch {
                raw.material = slot;
            }
        }

        // A single mesh's last transform, for its motion vectors.
        let single = !entity.instanced && self.instance_scratch.len() == 1;
        let last_model = self.gpu_meshes.get(&id).and_then(|g| g.last_model);
        let shadow_buffers_changed = match self.gpu_meshes.get_mut(&id) {
            Some(gpu) => {
                let buffers_changed = if entity.instance_of.is_none()
                    && (gpu.vertex_count != entity.vertex_count()
                        || gpu.index_count != entity.index_count())
                {
                    let packed = self
                        .prepacked
                        .remove(&id)
                        .unwrap_or_else(|| super::gpu_mesh::PackedMesh::new(entity.mesh()));
                    let group = mesh_group(world, id, entity, packed.centre());
                    *gpu = GpuMesh::upload_packed(
                        &self.device,
                        &self.queue,
                        &self.arenas,
                        packed,
                        &self.instance_scratch,
                        group,
                    );
                    self.gpu_stats.mesh_rebuild += 1;
                    true
                } else {
                    let reallocated = gpu.update_instances(
                        &self.device,
                        &self.queue,
                        &self.arenas,
                        &self.instance_scratch,
                    );
                    self.gpu_stats.instance_rewrites += 1;
                    reallocated
                };
                gpu.xform_rev = entity.xform_rev;
                gpu.material = material;
                buffers_changed
            }
            None => {
                let mut gpu = if let Some(proto) = entity.instance_of {
                    let proto_gpu = self.gpu_meshes.get(&proto).unwrap_or_else(|| {
                        panic!("instanced-like entity {id} has no GPU mesh for prototype {proto}")
                    });
                    GpuMesh::share_vertices(
                        &self.device,
                        &self.queue,
                        &self.arenas,
                        proto_gpu,
                        &self.instance_scratch,
                    )
                } else {
                    let packed = self.packed_mesh(id, entity);
                    let group = mesh_group(world, id, entity, packed.centre());
                    GpuMesh::upload_packed(
                        &self.device,
                        &self.queue,
                        &self.arenas,
                        packed,
                        &self.instance_scratch,
                        group,
                    )
                };
                gpu.xform_rev = entity.xform_rev;
                gpu.material = material;
                self.gpu_meshes.insert(id, gpu);
                self.gpu_stats.mesh_new += 1;
                false
            }
        };
        if let Some(gpu) = self.gpu_meshes.get_mut(&id) {
            gpu.last_model = single.then_some(entity.transform);
        }
        if let (true, Some(prev)) = (single, last_model) {
            if prev != entity.transform {
                self.rigid_moves
                    .entry(id)
                    .and_modify(|m| m.1 = entity.transform)
                    .or_insert((prev, entity.transform, entity.outside_curve));
            }
        }
        self.mark_moved(id);
        if shadow_buffers_changed {
            // New buffers, the same shadow or one that `mark_moved` above
            // already reported: the cached static shadows stay. A streamed
            // world brings such a mesh on most frames, and each used to
            // throw away all three cascades' static layers.
            self.drop_shadow_bundles();
        }
    }

    /// Entity `id` (a mesh or a batch prototype) changed on the GPU this
    /// frame: its shadow is not cached as static for a while.
    fn mark_moved(&mut self, id: EntityId) {
        self.moved_at.insert(id, self.frame_no);
        if self.shadow_scene.is_some() {
            if self.settling.len() >= SETTLING_LIMIT {
                // Not drained (the shadow scene was not synced for long):
                // build it again instead of keeping more.
                self.settling.clear();
                if let Some(scene) = self.shadow_scene.as_mut() {
                    scene.stamp = None;
                }
            }
            self.settling.push_back((self.frame_no, id));
        }
    }

    /// Release cached page handles once per sync, before any pass records
    /// fresh bindings. A skipped pass may otherwise pin retired pages.
    fn forget_dropped_pages(&mut self) {
        let (geometry, instances) = self.arenas.take_dropped_pages();
        if !geometry && instances.is_empty() {
            return;
        }
        self.instance_cull.forget_pages(&instances);
        self.drop_shadow_bundles();
        self.opaque_prepass = OpaqueBundles::default();
        self.opaque_world = OpaqueBundles::default();
        if let Some(scene) = self.gpu_scene.as_mut() {
            scene.forget_page_bindings();
        }
        if let Some(scene) = self.shadow_scene.as_mut() {
            scene.forget_page_bindings();
        }
        // Mega draws use their own instance buffers.
        if geometry {
            if let Some(mega) = self.mega_instances.as_mut() {
                mega.forget_page_bindings();
            }
        }
    }

    /// Mesh or instance buffers moved: record the bundles that bake them
    /// in anew (shadow views, and the terrain bundle, which is keyed by
    /// its entities only). The cached static shadow layers are pictures,
    /// not buffers, and stay: what is drawn into them changing is told
    /// apart per cascade (`mark_moved`, then the shadow scene's patch or
    /// the caster hash).
    pub(super) fn drop_shadow_bundles(&mut self) {
        for view in &mut self.shadow_bundles {
            *view = ShadowViewBundles::default();
        }
        self.terrain_bundle_ids.clear();
        self.terrain_bundle = [None, None];
    }

    /// As [`Self::drop_shadow_bundles`], and the static shadow layers are
    /// drawn again too: for changes that are not followed entity by entity
    /// (batches built again, everything uploaded anew).
    pub(super) fn invalidate_shadow_bundles(&mut self) {
        self.gpu_stats
            .rebuilds
            .note(crate::rebuilds::Table::StaticShadows);
        self.drop_shadow_bundles();
        self.static_shadow_epoch += 1;
    }

    /// Bring a batch up to date without a new buffer: keep the slots that
    /// still fit, free the ones whose entity is gone, place new or grown
    /// entities in free space. False when it no longer fits (rebuild it).
    pub(super) fn update_batch_in_place(
        &mut self,
        world: &World,
        prototype: EntityId,
        batch: &mut GpuInstanceBatch,
        build: &BatchBuild,
    ) -> bool {
        let unchanged = batch.slots.len() == build.sources.len()
            && batch
                .slots
                .iter()
                .zip(&build.sources)
                .all(|(slot, source)| {
                    slot.id == source.id
                        && slot.xform_rev == source.xform_rev
                        && slot.active_count == source.instance_count
                        && slot.capacity >= source.instance_reserve
                });
        if unchanged {
            return true;
        }
        let wanted: HashMap<EntityId, &BatchBuildSource> =
            build.sources.iter().map(|s| (s.id, s)).collect();
        // Plan first, so a batch that cannot fit is left untouched.
        let mut free = batch.free.clone();
        let mut used_end = batch.used_end;
        let mut kept: Vec<BatchSlot> = Vec::with_capacity(build.sources.len());
        let mut freed: Vec<std::ops::Range<usize>> = Vec::new();
        for slot in batch.slots.drain(..) {
            match wanted.get(&slot.id) {
                Some(source)
                    if source.instance_count <= slot.capacity
                        && source.instance_reserve <= slot.capacity =>
                {
                    kept.push(slot)
                }
                _ => freed.push(slot.start..slot.start + slot.capacity),
            }
        }
        for r in &freed {
            give_free(&mut free, r.clone());
        }
        let kept_ids: HashSet<EntityId> = kept.iter().map(|s| s.id).collect();
        let mut placed: Vec<BatchSlot> = Vec::new();
        for source in &build.sources {
            if kept_ids.contains(&source.id) {
                continue;
            }
            let capacity = batch_slot_capacity(source.instance_count.max(source.instance_reserve));
            let Some(start) = take_free(&mut free, capacity) else {
                // Put the kept slots back so the caller can rebuild cleanly.
                batch.slots = kept;
                return false;
            };
            used_end = used_end.max(start + capacity);
            placed.push(BatchSlot {
                id: source.id,
                xform_rev: u64::MAX,
                start,
                capacity,
                active_count: 0,
                bounds: None,
                solid_depth: true,
            });
        }
        // Shrink the used end past trailing free space.
        if let Some(last) = free.last() {
            if last.end >= batch.gpu.instance_capacity && last.start < used_end {
                used_end = last.start;
            }
        }
        batch.free = free;
        batch.used_end = used_end;
        // Freed ranges go dead so the merged ranges never draw stale data.
        for r in freed {
            let dead = vec![InstanceRaw::from_matrix(DEAD_INSTANCE); r.end - r.start];
            batch.gpu.write_instances_at(&self.queue, r.start, &dead);
            if let Some(mega) = self.mega_instances.as_mut() {
                mega.patch_instances(&self.queue, prototype, r.start, &dead);
            }
        }
        kept.extend(placed);
        // Keep the source order so the next frame's quick check matches.
        let order: HashMap<EntityId, usize> = build
            .sources
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id, i))
            .collect();
        kept.sort_by_key(|slot| order[&slot.id]);
        for (slot, source) in kept.iter_mut().zip(&build.sources) {
            if slot.xform_rev == source.xform_rev
                && slot.active_count == source.instance_count
                && slot.capacity >= source.instance_reserve
            {
                continue;
            }
            let entity = world
                .entity(source.id)
                .unwrap_or_else(|_| panic!("instance batch source {} disappeared", source.id));
            self.instance_scratch.clear();
            self.instance_scratch.extend(
                entity
                    .instances
                    .iter()
                    .map(|inst| entity.raw_instance(entity.transform * inst.transform, inst.tint)),
            );
            slot.solid_depth = self.instance_scratch.iter().all(|i| i.alpha() >= 0.999);
            slot.bounds = batch.gpu.bounds_for_instances(&self.instance_scratch);
            // Pad to the old count with dead entries so a shrink leaves no
            // stale instances behind.
            let n = self.instance_scratch.len();
            if slot.active_count > n {
                self.instance_scratch
                    .resize(slot.active_count, InstanceRaw::from_matrix(DEAD_INSTANCE));
            }
            batch
                .gpu
                .write_instances_at(&self.queue, slot.start, &self.instance_scratch);
            if let Some(mega) = self.mega_instances.as_mut() {
                mega.patch_instances(&self.queue, prototype, slot.start, &self.instance_scratch);
            }
            slot.xform_rev = source.xform_rev;
            slot.active_count = source.instance_count;
            self.gpu_stats.batch_partial_writes += 1;
        }
        let prev_solid = batch.gpu.instances_solid_depth;
        let prev_ranges = std::mem::take(&mut batch.active_ranges);
        batch.slots = kept;
        batch.rebuild_active_ranges();
        batch.gpu.instances_solid_depth = batch.slots.iter().all(|slot| slot.solid_depth);
        batch.gpu.bounds = batch
            .slots
            .iter()
            .filter_map(|slot| slot.bounds)
            .reduce(|combined, bounds| combined.union(bounds));
        if let Some(mega) = self.mega_instances.as_mut() {
            if mega.has_batch(prototype) {
                // Same ranges: the instances moved in place (patched
                // above), and the mega buffer's jobs still hold.
                mega.note(
                    prototype,
                    super::mega_instance::batch_change(
                        (prev_solid, batch.gpu.instances_solid_depth),
                        &prev_ranges,
                        &batch.active_ranges,
                    ),
                );
            }
        }
        true
    }

    pub(super) fn sync_gpu_instance_batches(&mut self, world: &World) {
        self.gpu_batch_source_scratch.clear();
        for (id, entity) in world.entities() {
            if !entity.instanced {
                continue;
            }
            self.gpu_batch_source_scratch
                .push(BatchSourceState::from_world(world, id, entity));
        }

        if !self.gpu_batch_sources_stale && self.gpu_batch_source_scratch == self.gpu_batch_sources
        {
            self.gpu_stats.instance_batches = u32::try_from(self.gpu_instance_batches.len())
                .expect("GPU instance batch count exceeds u32");
            return;
        }

        self.gpu_stats
            .rebuilds
            .note(crate::rebuilds::Table::BatchSlots);
        let mut builds: HashMap<EntityId, BatchBuild> = HashMap::default();
        for source in &self.gpu_batch_source_scratch {
            builds
                .entry(source.prototype)
                .or_default()
                .sources
                .push(source.build_source());
        }

        let batch_count_before = self.gpu_instance_batches.len();
        self.gpu_instance_batches
            .retain(|prototype, _| builds.contains_key(prototype));
        let removed = self.gpu_instance_batches.len() != batch_count_before;
        if removed {
            if let Some(mega) = self.mega_instances.as_mut() {
                let live: HashSet<EntityId> = self.gpu_instance_batches.keys().copied().collect();
                mega.retain_batches(&live);
            }
        }
        if self.build_batches(world, builds) || removed {
            self.invalidate_shadow_bundles();
        }
        std::mem::swap(
            &mut self.gpu_batch_sources,
            &mut self.gpu_batch_source_scratch,
        );
        self.gpu_batch_sources_stale = false;
        self.gpu_stats.instance_batches = u32::try_from(self.gpu_instance_batches.len())
            .expect("GPU instance batch count exceeds u32");
    }

    /// Brings just the batches of `prototypes` up to date (their entities'
    /// places or instance lists changed, which entities they hold did not:
    /// that is a full sync). False when one has no batch yet: then
    /// [`Self::sync_gpu_instance_batches`] must run.
    fn sync_touched_batches(&mut self, world: &World, prototypes: &[EntityId]) -> bool {
        let mut builds: HashMap<EntityId, BatchBuild> = HashMap::default();
        for prototype in prototypes {
            let Some(batch) = self.gpu_instance_batches.get(prototype) else {
                return false;
            };
            let mut build = BatchBuild::default();
            for slot in &batch.slots {
                let Ok(entity) = world.entity(slot.id) else {
                    return false;
                };
                build.sources.push(BatchBuildSource {
                    id: slot.id,
                    xform_rev: entity.xform_rev,
                    instance_count: entity.instances.len(),
                    instance_reserve: entity.instance_reserve,
                });
            }
            builds.insert(*prototype, build);
        }
        if self.build_batches(world, builds) {
            self.invalidate_shadow_bundles();
        }
        // The list a full sync compares with is out of date now. (Emptying
        // it would not do: a world that then lost every instanced entity
        // also gives an empty list, and its batches would never be dropped.)
        self.gpu_batch_sources_stale = true;
        true
    }

    /// Updates (in place where they fit) or builds again the batches of
    /// `builds`; true when a batch got new buffers.
    fn build_batches(&mut self, world: &World, builds: HashMap<EntityId, BatchBuild>) -> bool {
        let mut shadow_buffers_changed = false;
        for (prototype, build) in builds {
            if let Some(mut batch) = self.gpu_instance_batches.remove(&prototype) {
                let (writes, slots) = (self.gpu_stats.batch_partial_writes, batch.slots.len());
                if self.update_batch_in_place(world, prototype, &mut batch, &build) {
                    if writes != self.gpu_stats.batch_partial_writes || slots != batch.slots.len() {
                        self.mark_moved(prototype);
                    }
                    self.gpu_instance_batches.insert(prototype, batch);
                    continue;
                }
            }
            self.mark_moved(prototype);

            let prototype_gpu = self.gpu_meshes.get(&prototype).unwrap_or_else(|| {
                panic!("instance batch has no GPU mesh for prototype {prototype}")
            });
            self.instance_scratch.clear();
            let mut slots = Vec::with_capacity(build.sources.len());
            for source in build.sources {
                let entity = world
                    .entity(source.id)
                    .unwrap_or_else(|_| panic!("instance batch source {} disappeared", source.id));
                let start = self.instance_scratch.len();
                self.instance_scratch.extend(
                    entity.instances.iter().map(|inst| {
                        entity.raw_instance(entity.transform * inst.transform, inst.tint)
                    }),
                );
                let solid_depth = self.instance_scratch[start..]
                    .iter()
                    .all(|i| i.alpha() >= 0.999);
                let bounds = prototype_gpu.bounds_for_instances(&self.instance_scratch[start..]);
                let capacity =
                    batch_slot_capacity(source.instance_count.max(source.instance_reserve));
                self.instance_scratch
                    .resize(start + capacity, InstanceRaw::from_matrix(DEAD_INSTANCE));
                slots.push(BatchSlot {
                    id: source.id,
                    xform_rev: source.xform_rev,
                    start,
                    capacity,
                    active_count: source.instance_count,
                    bounds,
                    solid_depth,
                });
            }
            // Room to grow, so streamed tiles coming and going reuse this
            // buffer instead of rebuilding it.
            let used = self.instance_scratch.len();
            let headroom = (used / 2).max(64);
            self.instance_scratch
                .resize(used + headroom, InstanceRaw::from_matrix(DEAD_INSTANCE));
            let mut gpu = GpuMesh::share_vertices(
                &self.device,
                &self.queue,
                &self.arenas,
                prototype_gpu,
                &self.instance_scratch,
            );
            gpu.instances_solid_depth = slots.iter().all(|slot| slot.solid_depth);
            gpu.bounds = slots
                .iter()
                .filter_map(|slot| slot.bounds)
                .reduce(|combined, bounds| combined.union(bounds));
            let mega_eligible = gpu.opaque_index_count > 0
                && world.entity(prototype).is_ok_and(|e| e.material.is_none());
            if mega_eligible {
                if let Some(mega) = self.mega_instances.as_mut() {
                    mega.upsert_batch_full(
                        &self.device,
                        &self.queue,
                        prototype,
                        gpu.instance_capacity,
                        &self.instance_scratch,
                    );
                }
            }
            self.gpu_instance_batches.insert(
                prototype,
                GpuInstanceBatch {
                    gpu,
                    slots,
                    free: std::iter::once(used..used + headroom).collect(),
                    used_end: used,
                    active_ranges: Vec::new(),
                },
            );
            self.gpu_instance_batches
                .get_mut(&prototype)
                .expect("instance batch was just inserted")
                .rebuild_active_ranges();
            self.gpu_stats.batch_rewrites += 1;
            shadow_buffers_changed = true;
        }
        shadow_buffers_changed
    }
}

/// How near the camera (metres) a character's loose cloth is simulated;
/// further away it rides purely on GPU bone skinning with zero CPU/GPU cost.
const CLOTH_NEAR: f32 = 12.0;
/// Distance (metres) where simulated cloth begins fading smoothly toward bone skinning.
const CLOTH_FADE_START: f32 = 10.0;
/// Hysteresis grace (metres) for active characters finishing their fade-out.
const CLOTH_GRACE: f32 = 2.0;
/// Maximum number of nearest visible characters simulating cloth at once.
const CLOTH_MAX_ACTIVE: usize = 6;
/// Smooth activation / fade-out duration (seconds) for `cloth_blend`.
const CLOTH_BLEND_TIME: f32 = 0.25;
/// Small ranking hysteresis (metres) preventing slot-boundary thrashing.
const CLOTH_RANK_HYSTERESIS: f32 = 0.5;

/// Smooth distance factor in `[0.0, 1.0]`: `1.0` inside `CLOTH_FADE_START`
/// (10 m), ramping linearly down to `0.0` at `CLOTH_NEAR` (12 m).
fn cloth_distance_blend(dist: f32) -> f32 {
    ((CLOTH_NEAR - dist) / (CLOTH_NEAR - CLOTH_FADE_START)).clamp(0.0, 1.0)
}

/// Steps `cur` toward `target` at rate `dt / CLOTH_BLEND_TIME`.
fn step_cloth_blend(cur: f32, target: f32, dt: f32) -> f32 {
    let target = target.clamp(0.0, 1.0);
    if dt <= 0.0 || CLOTH_BLEND_TIME <= 0.0 {
        return cur.clamp(0.0, 1.0);
    }
    let step = (dt / CLOTH_BLEND_TIME).min(1.0);
    if target > cur {
        (cur + step).min(target)
    } else {
        (cur - step).max(target)
    }
}

/// Updates `rev` only when simulated cloth is active (`next_blend > 0`) or
/// transitions back to `0.0` from `> 0.0`. Staying at `cloth_blend == 0.0`
/// never bumps `rev`, preserving Wave 5's frozen-pose skip.
fn apply_cloth_rev(prev_blend: f32, next_blend: f32, uploaded: bool, rev: &mut u64) -> bool {
    if next_blend > 0.0 {
        if uploaded || (next_blend - prev_blend).abs() > 1e-6 {
            *rev = rev.wrapping_add(1);
            return true;
        }
        false
    } else if prev_blend > 0.0 {
        *rev = rev.wrapping_add(1);
        true
    } else {
        false
    }
}

/// Which arena pages a mesh goes in (see [`super::geometry`]): a mesh drawn
/// within one square kilometre (a single entity, or a LOD set or instanced
/// mesh whose places lie close together, such as a town's buildings) joins
/// the meshes around it, so they leave together; one drawn across a wider
/// area is shared.
fn mesh_group(world: &World, id: EntityId, entity: &Entity, middle: Option<glam::Vec3>) -> u64 {
    use super::geometry::{detail_group, place_group, PLACE_CELL_M, SHARED_GROUP};
    let Some(middle) = middle else {
        return SHARED_GROUP;
    };
    let mut at = Vec::new();
    if let Some(places) = world.lod_places_of(id) {
        at.extend(places.iter().map(|p| p.transform));
    } else if entity.instanced {
        at.extend(entity.instances.iter().map(|p| p.transform));
    } else {
        at.push(entity.transform);
    }
    if at.is_empty() {
        return SHARED_GROUP;
    }
    let (lo, hi) = at.iter().fold(
        (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN)),
        |(lo, hi), t| {
            let p = t.transform_point3(middle);
            (lo.min(p), hi.max(p))
        },
    );
    let size = hi - lo;
    if size.x > PLACE_CELL_M || size.z > PLACE_CELL_M {
        return SHARED_GROUP;
    }
    if let Some(distance) = world.lod_level_may_park(id) {
        return detail_group((lo + hi) * 0.5, distance);
    }
    place_group((lo + hi) * 0.5)
}

#[test]
fn covered_uploads_always_advance_and_uncovered_frames_finish() {
    let mut slice = UploadSlice::new(Some(crate::platform::time::Duration::ZERO));
    assert!(slice.admit());
    assert!(!slice.admit());
    let mut open = UploadSlice::new(None);
    assert!(open.admit() && open.admit());
}

#[test]
fn many_ready_skinned_models_go_up_over_several_frames() {
    use super::uploads::{UploadBudget, LIMIT_MS};
    // The first model of a frame always goes up; after one that took its
    // milliseconds, the rest wait. Small ones share a frame.
    let mut frame = UploadBudget::for_frame(false);
    assert!(frame.admit_large());
    frame.charge_ms(0.4);
    assert!(frame.admit_large());
    frame.charge_ms(LIMIT_MS);
    assert!(!frame.admit_large() && !frame.admit());
    frame.charge_ms(42.0);
    assert!(!frame.admit_large());
}

#[cfg(test)]
mod cloth_sync_tests {
    use super::*;

    #[test]
    fn inactive_cloth_blend_zero_preserves_frozen_pose_rev() {
        let mut rev = 7u64;
        // Repeated inactive frames (`cloth_blend == 0.0`) must never bump `cloth_rev`.
        for _ in 0..10 {
            assert!(!apply_cloth_rev(0.0, 0.0, false, &mut rev));
            assert_eq!(rev, 7);
        }
        // Active upload bumps `cloth_rev`.
        assert!(apply_cloth_rev(0.0, 0.25, true, &mut rev));
        assert_eq!(rev, 8);
        assert!(apply_cloth_rev(0.25, 0.5, true, &mut rev));
        assert_eq!(rev, 9);
        // Transitioning back to `0.0` bumps `cloth_rev` once to restore bone skinning.
        assert!(apply_cloth_rev(0.5, 0.0, false, &mut rev));
        assert_eq!(rev, 10);
        // Subsequent `0.0` frames stay frozen (zero bumps).
        assert!(!apply_cloth_rev(0.0, 0.0, false, &mut rev));
        assert_eq!(rev, 10);
    }

    #[test]
    fn cloth_blend_ramps_smoothly_over_distance_and_time() {
        assert_eq!(cloth_distance_blend(5.0), 1.0);
        assert_eq!(cloth_distance_blend(10.0), 1.0);
        assert!((cloth_distance_blend(11.0) - 0.5).abs() < 1e-6);
        assert_eq!(cloth_distance_blend(12.0), 0.0);
        assert_eq!(cloth_distance_blend(20.0), 0.0);

        // Temporal ramp takes 0.25 s from 0 -> 1.
        let mut b = 0.0;
        for _ in 0..5 {
            b = step_cloth_blend(b, 1.0, 0.05);
        }
        assert!((b - 1.0).abs() < 1e-5, "expected 1.0 after 0.25s, got {b}");
        let mid = step_cloth_blend(0.0, 1.0, 0.125);
        assert!(
            (mid - 0.5).abs() < 1e-5,
            "expected 0.5 at half ramp, got {mid}"
        );
    }
}
