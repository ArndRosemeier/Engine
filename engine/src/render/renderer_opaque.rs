//! Opaque mesh draws: bundles, multi-draw planning and the depth prepass.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::*;

impl Renderer {
    /// Get the top-level view's opaque mesh draws for one pass ready as
    /// render bundles, in chunks. The draws are exactly the ones that pass
    /// would make itself (same list, order, culling and occlusion choices).
    /// Chunks whose draws are unchanged are kept; the others are recorded on
    /// the frame's threads, reading only renderer state that nothing changes
    /// meanwhile. The chunks stay in draw order and are executed in that
    /// order, so the result matches drawing one by one. With too few draws
    /// for bundles to pay off there are none, and the pass draws directly.
    pub(super) fn prepare_opaque_bundles(
        &mut self,
        target: OpaqueTarget,
        sc: Scene<'_>,
        space: SpaceId,
        main_cull: &MainCullSelection,
        uniform_slot: usize,
    ) {
        let albedo_of = |entity: DrawRecord| {
            entity
                .albedo
                .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                .unwrap_or(&self.pipelines.white_albedo)
        };
        let albedo_key_of = |entity: DrawRecord| {
            entity
                .albedo
                .filter(|tid| self.gpu_mesh_albedo.contains_key(tid))
                .map_or(0, |tid| tid.0 + 1)
        };
        let non_opaque_albedo_of = |entity: DrawRecord| {
            entity
                .albedo
                .is_some_and(|tid| self.non_opaque_albedo.contains(&tid))
        };
        // The GPU scene's rows go out as whole groups of its draw regions.
        let scene_region = self
            .gpu_scene
            .as_ref()
            .is_some_and(|s| !s.groups.is_empty() && main_cull.occlusion.is_some())
            .then_some(target)
            .and_then(|target| match target {
                OpaqueTarget::Prepass(PrepassPhase::Seen) => Some(occlusion::ArgsRegion::Phase1),
                OpaqueTarget::Prepass(PrepassPhase::All) | OpaqueTarget::World => {
                    Some(occlusion::ArgsRegion::Shown)
                }
                OpaqueTarget::Prepass(_) | OpaqueTarget::Feed => None,
            });
        let mut draws: Vec<OpaqueDraw<'_>> = Vec::new();
        for &id in &self.draw_opaque {
            if !entity_in_space(&self.draw_records, sc, id, space) {
                continue;
            }
            let occlusion = main_cull.occlusion_slot(id);
            if scene_region.is_some() && occlusion.is_some() {
                continue;
            }
            let submit = match target {
                // Candidates not seen lately wait for the occlusion test.
                OpaqueTarget::Prepass(PrepassPhase::Seen)
                    if occlusion.is_some()
                        && !main_cull
                            .occlusion
                            .as_ref()
                            .is_some_and(|f| f.first.contains(&id)) =>
                {
                    continue;
                }
                OpaqueTarget::World if occlusion.is_some() => {
                    let (args, slot) = occlusion.expect("checked");
                    OpaqueSubmit::Occluded(args, slot)
                }
                _ => OpaqueSubmit::Mesh(mesh_submit(&main_cull.compacted, id)),
            };
            let entity = self.record(id);
            let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
            draws.push(OpaqueDraw {
                albedo: albedo_of(entity),
                albedo_key: albedo_key_of(entity),
                material: gpu
                    .material
                    .filter(|&m| Some(m) == self.material_slot(entity.albedo)),
                solid_depth: gpu.is_solid_depth(non_opaque_albedo_of(entity)),
                gpu,
                submit,
                packed: None,
            });
        }
        for &prototype in &self.batch_opaque {
            if !entity_in_space(&self.draw_records, sc, prototype, space) {
                continue;
            }
            let entity = self.record(prototype);
            let batch = self
                .gpu_instance_batches
                .get(&prototype)
                .expect("batch draw is synced");
            draws.push(OpaqueDraw {
                albedo: albedo_of(entity),
                albedo_key: albedo_key_of(entity),
                material: None,
                solid_depth: batch.gpu.is_solid_depth(non_opaque_albedo_of(entity)),
                gpu: &batch.gpu,
                submit: OpaqueSubmit::Mesh(mesh_submit(&main_cull.compacted, prototype)),
                packed: main_cull
                    .pack
                    .as_ref()
                    .filter(|_| main_cull.compacted.contains(&prototype))
                    .and_then(|p| p.rows.get(&prototype).copied()),
            });
        }
        let cache = match target {
            OpaqueTarget::Prepass(_) => &self.opaque_prepass,
            OpaqueTarget::World => &self.opaque_world,
            OpaqueTarget::Feed => &self.opaque_feed,
        };
        let has_mega = self.mega_active
            && self
                .mega_instances
                .as_ref()
                .is_some_and(|m| m.has_active_groups());
        let use_multi = self.multi_draw
            && (draws.len() >= OPAQUE_MULTI_MIN_DRAWS || scene_region.is_some() || has_mega);
        if draws.len() < OPAQUE_BUNDLE_MIN_DRAWS && !use_multi {
            let empty = OpaqueBundles::default();
            match target {
                OpaqueTarget::Prepass(_) => self.opaque_prepass = empty,
                OpaqueTarget::World => self.opaque_world = empty,
                OpaqueTarget::Feed => self.opaque_feed = empty,
            }
            return;
        }
        let nowrite = self.prepass_done && sc.view().debug_shading() & (16384 | 65536) == 0;
        let scene_bind = self.pipelines.scene_bind_group(uniform_slot);
        let pipeline = match target {
            OpaqueTarget::Prepass(_) => &self.pipelines.depth_prepass,
            OpaqueTarget::World if nowrite => &self.pipelines.opaque_nowrite,
            OpaqueTarget::World | OpaqueTarget::Feed => &self.pipelines.opaque,
        };
        let world_pass = !matches!(target, OpaqueTarget::Prepass(_));
        let solid_prepass = !world_pass && sc.view().debug_shading() & 8192 == 0;
        let samples = stencil::scene_samples();
        if use_multi {
            let plan = self.plan_multi_draw(
                &draws,
                main_cull,
                scene_region,
                scene_bind,
                pipeline,
                world_pass,
                solid_prepass,
                samples,
            );
            if has_mega {
                if let Some(mega) = self.mega_instances.as_ref() {
                    if world_pass {
                        self.gpu_stats.mega_draws = mega.world_draw_count();
                    } else {
                        self.gpu_stats.mega_prepass_draws = mega.prepass_draw_count(solid_prepass);
                    }
                }
            }
            let pipeline = pipeline.clone();
            drop(draws);
            let cache = match target {
                OpaqueTarget::Prepass(_) => &mut self.opaque_prepass,
                OpaqueTarget::World => &mut self.opaque_world,
                OpaqueTarget::Feed => &mut self.opaque_feed,
            };
            // Bundled chunks are not kept alongside.
            cache.chunks.clear();
            cache.shared = None;
            let multi = &mut cache.multi;
            if multi.written != plan.args {
                let bytes =
                    (plan.args.len().max(1) * std::mem::size_of::<DrawIndexedArgs>()) as u64;
                if multi.args.as_ref().is_none_or(|b| b.size() < bytes) {
                    multi.args = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("opaque-multi-draw-args"),
                        size: bytes.next_power_of_two(),
                        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                }
                if !plan.args.is_empty() {
                    self.queue.write_buffer(
                        multi.args.as_ref().expect("made above"),
                        0,
                        bytemuck::cast_slice(&plan.args),
                    );
                }
                multi.written = plan.args;
            }
            multi.pipeline = Some(pipeline);
            multi.bindless_pipeline = self.bindless.as_ref().map(|b| {
                match target {
                    OpaqueTarget::Prepass(_) => &b.pipes.depth_prepass,
                    OpaqueTarget::World if nowrite => &b.pipes.opaque_nowrite,
                    OpaqueTarget::World | OpaqueTarget::Feed => &b.pipes.opaque,
                }
                .clone()
            });
            multi.solid_prepass_pipeline =
                solid_prepass.then(|| self.pipelines.depth_prepass_solid.clone());
            multi.groups = plan.groups;
            multi.occlusion_args = plan.occlusion_args;
            multi.culled_args = plan.culled_args;
            multi.mega_args = plan.mega_args;
            multi.draw_counts = plan.draw_counts;
            multi.rest = plan.rest;
            cache.frame = Some(OpaqueFrame {
                target,
                space,
                uniform_slot,
                chunks: 0,
                indirect_draws: plan.indirect_draws,
                multi: true,
            });
            return;
        }
        let shared_same = cache
            .shared
            .as_ref()
            .is_some_and(|(bind, pipe, n)| bind == scene_bind && pipe == pipeline && *n == samples);
        let chunks: Vec<&[OpaqueDraw<'_>]> = draws.chunks(OPAQUE_BUNDLE_CHUNK).collect();
        // A chunk is kept when every draw in it is the same as last time.
        let keep: Vec<bool> = chunks
            .iter()
            .enumerate()
            .map(|(i, chunk)| {
                shared_same
                    && cache.chunks.get(i).is_some_and(|c| {
                        c.keys.len() == chunk.len()
                            && c.keys.iter().zip(chunk.iter()).all(|(k, d)| k.matches(d))
                    })
            })
            .collect();
        let device = &self.device;
        let record = |chunk: &[OpaqueDraw<'_>]| {
            let color = [Some(HDR_FORMAT)];
            let mut bundle =
                device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                    label: Some("opaque-meshes"),
                    color_formats: if world_pass { &color } else { &[] },
                    depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                        format: depth_format(),
                        depth_read_only: false,
                        stencil_read_only: true,
                    }),
                    sample_count: samples,
                    multiview: None,
                });
            bundle.set_bind_group(0, scene_bind, &[]);
            bundle.set_pipeline(pipeline);
            for d in chunk {
                d.record(&mut bundle);
            }
            bundle.finish(&wgpu::RenderBundleDescriptor {
                label: Some("opaque-meshes"),
            })
        };
        let jobs: Vec<usize> = (0..chunks.len()).filter(|&i| !keep[i]).collect();
        let recorded: Vec<wgpu::RenderBundle> =
            crate::parallel::gpu::map(&jobs, |&i| record(chunks[i]));
        let indirect_draws = draws
            .iter()
            .filter(|d| matches!(d.submit, OpaqueSubmit::Mesh(MeshSubmit::Compacted)))
            .count() as u32;
        let mut fresh: Vec<Option<OpaqueChunk>> = (0..chunks.len()).map(|_| None).collect();
        for (i, bundle) in jobs.into_iter().zip(recorded) {
            fresh[i] = Some(OpaqueChunk {
                keys: chunks[i].iter().map(OpaqueKey::of).collect(),
                bundle,
            });
        }
        let shared = (scene_bind.clone(), pipeline.clone(), samples);
        let n = chunks.len();
        drop(chunks);
        drop(draws);
        let cache = match target {
            OpaqueTarget::Prepass(_) => &mut self.opaque_prepass,
            OpaqueTarget::World => &mut self.opaque_world,
            OpaqueTarget::Feed => &mut self.opaque_feed,
        };
        let mut old = std::mem::take(&mut cache.chunks).into_iter();
        for (i, f) in fresh.into_iter().enumerate() {
            let kept = old.next();
            cache.chunks.push(f.unwrap_or_else(|| {
                kept.unwrap_or_else(|| panic!("opaque chunk {i} kept but not cached"))
            }));
        }
        cache.shared = Some(shared);
        cache.frame = Some(OpaqueFrame {
            target,
            space,
            uniform_slot,
            chunks: n,
            indirect_draws,
            multi: false,
        });
        cache.multi = MultiDraw::default();
    }

    /// Sort a pass's opaque draws into multi-draws: groups by texture and
    /// buffers in order of first appearance, each group's direct draws in
    /// one call and its occlusion-tested draws in runs of their packed rows.
    /// In the solid depth prepass (`solid_prepass`), solid draws across all
    /// materials collapse into one `MultiPipe::SolidPrepass` group per
    /// `(geometry, instance)` arena page.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_multi_draw(
        &self,
        draws: &[OpaqueDraw<'_>],
        main_cull: &MainCullSelection,
        scene_region: Option<occlusion::ArgsRegion>,
        scene_bind: &wgpu::BindGroup,
        pipeline: &wgpu::RenderPipeline,
        world_pass: bool,
        solid_prepass: bool,
        samples: u32,
    ) -> MultiPlan {
        // Lightweight integer keys: (pipeline kind, bind group id, geometry page, instance page).
        type Key = (MultiPipe, u64, u32, u32);
        struct GroupBinds {
            albedo: Option<wgpu::BindGroup>,
            pipe: MultiPipe,
            vertex: wgpu::Buffer,
            extras: wgpu::Buffer,
            index: wgpu::Buffer,
            index_format: wgpu::IndexFormat,
            instances: wgpu::Buffer,
        }
        let table = self.bindless.as_ref().map(|b| &b.table);
        let mut index: HashMap<Key, usize> = HashMap::default();
        let mut binds: Vec<GroupBinds> = Vec::new();
        let mut direct: Vec<Vec<DrawIndexedArgs>> = Vec::new();
        let mut occluded: Vec<Vec<u32>> = Vec::new();
        let mut rest: Vec<&OpaqueDraw<'_>> = Vec::new();
        // Compacted batches with a packed row: grouped like the rest, each
        // group's rows in runs (the cull packed them in this order).
        let mut culled_index: HashMap<Key, usize> = HashMap::default();
        let mut culled_binds: Vec<GroupBinds> = Vec::new();
        let mut culled_rows: Vec<Vec<u32>> = Vec::new();
        for d in draws {
            if matches!(d.submit, OpaqueSubmit::Mesh(MeshSubmit::Compacted)) {
                match (d.packed, d.gpu.cull_target.as_ref()) {
                    (Some(row), Some(target)) if main_cull.pack.is_some() => {
                        let (pipe, bind_key, albedo) = if solid_prepass && d.solid_depth {
                            (MultiPipe::SolidPrepass, 0, None)
                        } else {
                            (MultiPipe::Plain, d.albedo_key, Some(d.albedo))
                        };
                        let key: Key = (pipe, bind_key, d.gpu.geometry.draw_page(), target.page());
                        let at = *culled_index.entry(key).or_insert_with(|| {
                            culled_binds.push(GroupBinds {
                                albedo: albedo.cloned(),
                                pipe,
                                vertex: d.gpu.vertex_buf.clone(),
                                extras: d.gpu.extras_buf.clone(),
                                index: d.gpu.index_buf.clone(),
                                index_format: d.gpu.index_format,
                                instances: target.compact_at().0.clone(),
                            });
                            culled_rows.push(Vec::new());
                            culled_binds.len() - 1
                        });
                        culled_rows[at].push(row);
                    }
                    _ => rest.push(d),
                }
                continue;
            }
            let g = d.gpu;
            let (pipe, bind_key, albedo) = if solid_prepass && d.solid_depth {
                (MultiPipe::SolidPrepass, 0, None)
            } else if let Some(tb) = d.material.and_then(|_| table.and_then(|t| t.bind())) {
                // Texture arrays: every material in one group.
                (MultiPipe::Bindless, 0, Some(tb))
            } else {
                (MultiPipe::Plain, d.albedo_key, Some(d.albedo))
            };
            let key: Key = (pipe, bind_key, g.geometry.draw_page(), g.instance_page());
            let at = *index.entry(key).or_insert_with(|| {
                binds.push(GroupBinds {
                    albedo: albedo.cloned(),
                    pipe,
                    vertex: g.vertex_buf.clone(),
                    extras: g.extras_buf.clone(),
                    index: g.index_buf.clone(),
                    index_format: g.index_format,
                    instances: g.instance_buf.clone(),
                });
                direct.push(Vec::new());
                occluded.push(Vec::new());
                binds.len() - 1
            });
            match d.submit {
                OpaqueSubmit::Occluded(_, slot) => occluded[at].push(slot),
                _ => direct[at].push(DrawIndexedArgs {
                    index_count: g.opaque_index_count as u32,
                    instance_count: g.instance_count as u32,
                    first_index: g.first_index,
                    base_vertex: g.base_vertex,
                    first_instance: g.first_instance,
                }),
            }
        }
        let occlusion = main_cull.occlusion.as_ref();
        let stride = std::mem::size_of::<DrawIndexedArgs>() as u64;
        let mut args = Vec::new();
        let mut groups = Vec::new();
        for ((b, own), mut slots) in binds.into_iter().zip(direct).zip(occluded) {
            let group = |source, offset, count| MultiGroup {
                albedo: b.albedo.clone(),
                pipe: b.pipe,
                vertex: b.vertex.clone(),
                extras: b.extras.clone(),
                index: b.index.clone(),
                index_format: b.index_format,
                instances: b.instances.clone(),
                source,
                offset,
                count,
                draw_count: None,
            };
            if !own.is_empty() {
                groups.push(group(
                    GroupArgs::Own,
                    args.len() as u64 * stride,
                    own.len() as u32,
                ));
                args.extend(own);
            }
            if let Some(frame) = occlusion.filter(|_| !slots.is_empty()) {
                slots.sort_unstable();
                for run in slots.chunk_by(|a, b| b == &(a + 1)) {
                    groups.push(group(
                        GroupArgs::Occlusion,
                        frame.packed_offset(run[0]),
                        run.len() as u32,
                    ));
                }
            }
        }
        let mut culled_draws = 0u32;
        let mut culled_groups = Vec::new();
        for (b, mut rows) in culled_binds.into_iter().zip(culled_rows) {
            rows.sort_unstable();
            for run in rows.chunk_by(|a, b| *b == a + 1) {
                culled_draws += 1;
                culled_groups.push(MultiGroup {
                    albedo: b.albedo.clone(),
                    pipe: b.pipe,
                    vertex: b.vertex.clone(),
                    extras: b.extras.clone(),
                    index: b.index.clone(),
                    index_format: b.index_format,
                    instances: b.instances.clone(),
                    source: GroupArgs::Culled,
                    offset: u64::from(run[0]) * stride,
                    count: run.len() as u32,
                    draw_count: None,
                });
            }
        }
        if let (Some(region), Some(scene), Some(frame)) =
            (scene_region, self.gpu_scene.as_ref(), occlusion)
        {
            groups.extend(scene_groups(scene, frame, region, solid_prepass));
        }
        let mut mega_draws = 0u32;
        let mega_args = if self.mega_active {
            if let Some(mega) = self.mega_instances.as_ref() {
                let mg = mega.groups(world_pass, solid_prepass);
                if !mg.is_empty() {
                    mega_draws = mg.len() as u32;
                    if world_pass {
                        groups.extend(mg.iter().cloned());
                    } else {
                        groups.extend(mega.depth_groups(solid_prepass));
                    }
                    Some(mega.args_buf().clone())
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        // Group by pipeline: SolidPrepass, then Plain, then Bindless.
        groups.sort_by_key(|g| g.pipe);
        culled_groups.sort_by_key(|g| g.pipe);
        // GPU-culled batches last, where their own draws used to go.
        groups.extend(culled_groups);
        let indirect_draws = rest.len() as u32 + culled_draws + mega_draws;
        let rest = (!rest.is_empty()).then(|| {
            let color = [Some(HDR_FORMAT)];
            let mut bundle =
                self.device
                    .create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                        label: Some("opaque-multi-rest"),
                        color_formats: if world_pass { &color } else { &[] },
                        depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                            format: depth_format(),
                            depth_read_only: false,
                            stencil_read_only: true,
                        }),
                        sample_count: samples,
                        multiview: None,
                    });
            bundle.set_bind_group(0, scene_bind, &[]);
            bundle.set_pipeline(pipeline);
            for d in &rest {
                d.record(&mut bundle);
            }
            bundle.finish(&wgpu::RenderBundleDescriptor {
                label: Some("opaque-multi-rest"),
            })
        });
        MultiPlan {
            groups,
            args,
            occlusion_args: occlusion.map(|f| f.args.clone()),
            culled_args: main_cull.pack.as_ref().map(|p| p.args.clone()),
            mega_args,
            draw_counts: occlusion
                .filter(|_| scene_region.is_some())
                .and_then(|f| f.draw_counts.clone()),
            rest,
            indirect_draws,
        }
    }

    /// Lay the live view's opaque depth before shading, for SSAO and so the
    /// world pass shades each pixel once. Foliage cutouts and see-through
    /// surfaces stay out; they still draw, and test, in the world pass.
    pub(super) fn encode_depth_prepass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        sc: Scene<'_>,
        space: SpaceId,
        main_cull: &MainCullSelection,
        slot: usize,
        phase: PrepassPhase,
    ) {
        let depth = &self.depth_view.clone();
        let unseen = phase == PrepassPhase::Unseen;
        let solid_prepass = sc.view().debug_shading() & 8192 == 0;
        let depth_load = if unseen {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(DEPTH_CLEAR)
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(if unseen {
                "depth-prepass-unseen"
            } else {
                "depth-prepass"
            }),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: stencil::has_stencil().then_some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        // Prepass draws are not counted in the frame stats.
        let mut indirect_draws = 0;
        let scene_bind = self.pipelines.scene_bind_group(slot);
        pass.set_bind_group(0, scene_bind, &[]);
        // AO uses the regular opaque bundle for phase one. Without AO
        // seed the same town geometry here. Phase two recovers batches
        // omitted from the seed, using this frame's compacted transforms.
        if self.mega_active
            && (phase == PrepassPhase::SeenOccluders || (unseen && self.prepass_done))
        {
            let mega = self.mega_instances.as_ref().expect("mega active");
            MultiDraw {
                pipeline: Some(self.pipelines.depth_prepass.clone()),
                bindless_pipeline: self
                    .bindless
                    .as_ref()
                    .map(|b| b.pipes.depth_prepass.clone()),
                solid_prepass_pipeline: solid_prepass
                    .then(|| self.pipelines.depth_prepass_solid.clone()),
                groups: mega.depth_groups(solid_prepass).collect(),
                mega_args: Some(mega.args_buf().clone()),
                ..MultiDraw::default()
            }
            .encode(&mut pass, scene_bind);
        }
        if unseen {
            if self.prepass_done {
                self.skin_depth(&mut pass, sc, space);
                pass.set_bind_group(0, scene_bind, &[]);
            }
            // Phase 2: candidates not drawn in phase 1, each through its
            // occlusion draw (zero instances when hidden).
            if let Some(multi) = self.scene_prepass(sc, main_cull, occlusion::ArgsRegion::Phase2) {
                multi.encode(&mut pass, scene_bind);
                return;
            }
            let frame = main_cull
                .occlusion
                .as_ref()
                .expect("the unseen prepass runs only with occlusion culling");
            let mut bound_solid: Option<bool> = None;
            for &id in &self.draw_opaque {
                if frame.first.contains(&id) {
                    continue;
                }
                let Some(&cslot) = frame.slots.get(&id) else {
                    continue;
                };
                let entity = self.record(id);
                let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
                let solid = solid_prepass
                    && gpu.is_solid_depth(
                        entity
                            .albedo
                            .is_some_and(|tid| self.non_opaque_albedo.contains(&tid)),
                    );
                if bound_solid != Some(solid) {
                    pass.set_pipeline(if solid {
                        &self.pipelines.depth_prepass_solid
                    } else {
                        &self.pipelines.depth_prepass
                    });
                    bound_solid = Some(solid);
                }
                if !solid {
                    let albedo = entity
                        .albedo
                        .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                        .unwrap_or(&self.pipelines.white_albedo);
                    pass.set_bind_group(1, albedo, &[]);
                }
                submit_occluded_draw(&mut pass, gpu, &frame.args, cslot, OPAQUE_INDIRECT_OFFSET);
            }
            return;
        }
        if phase == PrepassPhase::SeenOccluders {
            let frame = main_cull
                .occlusion
                .as_ref()
                .expect("the occluder prepass runs only with occlusion culling");
            // Ground hides things too (hills, voxel cliffs): its depth goes
            // into the pyramid with the meshes seen lately.
            if sc.space_draws_environment(space) {
                if let Some(clip) = self.clipmap.as_ref() {
                    clip.draw_land_depth(&mut pass, self.shadow.resource_bind());
                    pass.set_bind_group(0, scene_bind, &[]);
                }
            }
            if space == SpaceId::DEFAULT && self.land_is_drawn() {
                pass.set_pipeline(&self.pipelines.voxel_depth_prepass);
                self.draw_lands(&mut pass, &self.main_land_draws, false);
            }
            if let Some(multi) = self.scene_prepass(sc, main_cull, occlusion::ArgsRegion::Phase1) {
                multi.encode(&mut pass, scene_bind);
                return;
            }
            let mut bound_solid: Option<bool> = None;
            for &id in &self.draw_opaque {
                if !frame.first.contains(&id) {
                    continue;
                }
                let entity = self.record(id);
                let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
                let solid = solid_prepass
                    && gpu.is_solid_depth(
                        entity
                            .albedo
                            .is_some_and(|tid| self.non_opaque_albedo.contains(&tid)),
                    );
                if bound_solid != Some(solid) {
                    pass.set_pipeline(if solid {
                        &self.pipelines.depth_prepass_solid
                    } else {
                        &self.pipelines.depth_prepass
                    });
                    bound_solid = Some(solid);
                }
                if !solid {
                    let albedo = entity
                        .albedo
                        .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                        .unwrap_or(&self.pipelines.white_albedo);
                    pass.set_bind_group(1, albedo, &[]);
                }
                submit_mesh_draw(
                    &mut pass,
                    gpu,
                    MeshSubmit::Direct,
                    0..gpu.opaque_index_count as u32,
                    OPAQUE_INDIRECT_OFFSET,
                    &mut indirect_draws,
                );
            }
            return;
        }
        if sc.space_draws_environment(space) {
            if let Some(clip) = self.clipmap.as_ref() {
                clip.draw_land_depth(&mut pass, self.shadow.resource_bind());
                pass.set_bind_group(0, scene_bind, &[]);
            }
        }

        if space == SpaceId::DEFAULT && self.land_is_drawn() {
            pass.set_pipeline(&self.pipelines.voxel_depth_prepass);
            self.draw_lands(&mut pass, &self.main_land_draws, false);
        }

        let bundles = self.opaque_prepass.frame.as_ref().filter(|f| {
            f.target == OpaqueTarget::Prepass(phase) && f.space == space && f.uniform_slot == slot
        });
        if let Some(frame) = bundles {
            if frame.multi {
                self.opaque_prepass.multi.encode(&mut pass, scene_bind);
            } else {
                pass.execute_bundles(
                    self.opaque_prepass.chunks[..frame.chunks]
                        .iter()
                        .map(|c| &c.bundle),
                );
            }
            // Bundles leave the pass with nothing bound.
            pass.set_bind_group(0, scene_bind, &[]);
        }
        self.custom_depth(&mut pass, sc, space, solid_prepass);
        let mut bound_solid: Option<bool> = None;
        for &id in self.draw_opaque.iter().filter(|_| bundles.is_none()) {
            if !entity_in_space(&self.draw_records, sc, id, space) {
                continue;
            }
            if phase == PrepassPhase::Seen
                && main_cull.occlusion_slot(id).is_some()
                && !main_cull
                    .occlusion
                    .as_ref()
                    .is_some_and(|f| f.first.contains(&id))
            {
                // Waits for phase 2 and the occlusion test.
                continue;
            }
            let entity = self.record(id);
            let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
            let solid = solid_prepass
                && gpu.is_solid_depth(
                    entity
                        .albedo
                        .is_some_and(|tid| self.non_opaque_albedo.contains(&tid)),
                );
            if bound_solid != Some(solid) {
                pass.set_pipeline(if solid {
                    &self.pipelines.depth_prepass_solid
                } else {
                    &self.pipelines.depth_prepass
                });
                bound_solid = Some(solid);
            }
            if !solid {
                let albedo = entity
                    .albedo
                    .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                    .unwrap_or(&self.pipelines.white_albedo);
                pass.set_bind_group(1, albedo, &[]);
            }
            submit_mesh_draw(
                &mut pass,
                gpu,
                mesh_submit(&main_cull.compacted, id),
                0..gpu.opaque_index_count as u32,
                OPAQUE_INDIRECT_OFFSET,
                &mut indirect_draws,
            );
        }
        for &prototype in self.batch_opaque.iter().filter(|_| bundles.is_none()) {
            if !entity_in_space(&self.draw_records, sc, prototype, space) {
                continue;
            }
            let entity = self.record(prototype);
            let batch = self
                .gpu_instance_batches
                .get(&prototype)
                .expect("batch draw is synced");
            let solid = solid_prepass
                && batch.gpu.is_solid_depth(
                    entity
                        .albedo
                        .is_some_and(|tid| self.non_opaque_albedo.contains(&tid)),
                );
            if bound_solid != Some(solid) {
                pass.set_pipeline(if solid {
                    &self.pipelines.depth_prepass_solid
                } else {
                    &self.pipelines.depth_prepass
                });
                bound_solid = Some(solid);
            }
            if !solid {
                let albedo = entity
                    .albedo
                    .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                    .unwrap_or(&self.pipelines.white_albedo);
                pass.set_bind_group(1, albedo, &[]);
            }
            submit_batch_draw(
                &mut pass,
                batch,
                Some(mesh_submit(&main_cull.compacted, prototype)),
                0..batch.gpu.opaque_index_count as u32,
                OPAQUE_INDIRECT_OFFSET,
                &mut indirect_draws,
            );
        }

        pass.set_pipeline(&self.terrain.depth_prepass);
        // The same set the terrain bundle draws.
        for &id in &self.draw_terrain {
            let entity = self.record(id);
            let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
            let Some(SurfaceMaterialRef::Terrain(mid)) = entity.material else {
                panic!("terrain entity {id} lost its terrain material");
            };
            let mat = self
                .gpu_materials
                .get(&mid)
                .unwrap_or_else(|| panic!("terrain entity {id} material is not synced"));
            pass.set_bind_group(1, &mat.bind_group, &[]);
            submit_mesh_draw(
                &mut pass,
                gpu,
                MeshSubmit::Direct,
                0..gpu.opaque_index_count as u32,
                OPAQUE_INDIRECT_OFFSET,
                &mut indirect_draws,
            );
        }
        for &prototype in &self.batch_terrain {
            if !entity_in_space(&self.draw_records, sc, prototype, space) {
                continue;
            }
            let entity = self.record(prototype);
            let batch = self
                .gpu_instance_batches
                .get(&prototype)
                .expect("batch draw is synced");
            let Some(SurfaceMaterialRef::Terrain(mid)) = entity.material else {
                panic!("terrain batch {prototype} lost its terrain material");
            };
            let mat = self
                .gpu_materials
                .get(&mid)
                .unwrap_or_else(|| panic!("terrain batch {prototype} material is not synced"));
            pass.set_bind_group(1, &mat.bind_group, &[]);
            submit_batch_draw(
                &mut pass,
                batch,
                Some(mesh_submit(&main_cull.compacted, prototype)),
                0..batch.gpu.opaque_index_count as u32,
                OPAQUE_INDIRECT_OFFSET,
                &mut indirect_draws,
            );
        }

        if phase == PrepassPhase::All {
            self.skin_depth(&mut pass, sc, space);
        }
    }

    pub(super) fn test_late_draws(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        sc: Scene<'_>,
        space: SpaceId,
    ) {
        for anim in sc.animated() {
            let id = anim.id;
            if anim.space() != space || sc.not_drawn(id) || self.veiled.contains(&id) {
                continue;
            }
            let Some(gpu) = self.gpu_skinned.get(&id).filter(|g| g.is_posed()) else {
                continue;
            };
            let b = gpu.bounds;
            if !self.frustum.intersects(b) || b.radius > 1e6 {
                continue;
            }
            let level = self.skin_level_of(b);
            let start = self.late_draws.len();
            self.late_draws.skins.insert(id, start);
            let r = glam::Vec3::splat(b.radius);
            for mesh in &gpu.meshes {
                self.late_draws
                    .add(b.centre - r, b.centre + r, mesh.level(level), false);
            }
            self.late_draws.group_skin(start);
        }
        self.water_gpu.queue_sheets(&mut self.late_draws);
        self.late_draws.encode(
            &self.device,
            &self.queue,
            encoder,
            self.occlusion.test_resources(),
        );
    }

    /// The depth of solid meshes with a game's custom material. Without it
    /// the occlusion and the contact shadows see what lies behind them, and a
    /// stripe painted on such a floor throws a shadow as if it hung in the air.
    fn custom_depth(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        sc: Scene<'_>,
        space: SpaceId,
        solid_prepass: bool,
    ) {
        // Prepass draws are not counted in the frame stats.
        let mut uncounted = 0;
        for &draw in &self.draw_custom {
            let (TransparentDraw::Mesh(id) | TransparentDraw::Batch(id)) = draw else {
                continue;
            };
            if !entity_in_space(&self.draw_records, sc, id, space) {
                continue;
            }
            let entity = self.record(id);
            let Some(SurfaceMaterialRef::Custom(material)) = entity.material else {
                continue;
            };
            // What the world pass does not draw yet must hide nothing.
            if !self
                .gpu_custom
                .get(&material)
                .is_some_and(|m| m.pipelines.whole)
            {
                continue;
            }
            let batch = self.gpu_instance_batches.get(&id);
            let gpu = match (draw, batch) {
                (TransparentDraw::Batch(_), Some(batch)) => &batch.gpu,
                _ => self.gpu_meshes.get(&id).expect("draw list is synced"),
            };
            let cut = entity
                .albedo
                .is_some_and(|tid| self.non_opaque_albedo.contains(&tid));
            if solid_prepass && gpu.is_solid_depth(cut) {
                pass.set_pipeline(&self.pipelines.depth_prepass_solid);
            } else {
                pass.set_pipeline(&self.pipelines.depth_prepass);
                let albedo = entity
                    .albedo
                    .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                    .unwrap_or(&self.pipelines.white_albedo);
                pass.set_bind_group(1, albedo, &[]);
            }
            let all = 0..gpu.index_count as u32;
            match (draw, batch) {
                (TransparentDraw::Batch(_), Some(batch)) => {
                    submit_batch_draw(pass, batch, None, all, 0, &mut uncounted);
                }
                _ => submit_mesh_draw(pass, gpu, MeshSubmit::Direct, all, 0, &mut uncounted),
            }
        }
    }

    fn skin_depth(&self, pass: &mut wgpu::RenderPass<'_>, sc: Scene<'_>, space: SpaceId) {
        // Cutouts write depth exactly once in the shaded pass. Keep the
        // fragment-less prepass for solid surfaces, including the face.
        pass.set_pipeline(&self.skinned.depth_prepass_solid);
        for anim in sc.animated() {
            let id = &anim.id;
            if anim.space() != space || sc.not_drawn(*id) || self.veiled.contains(id) {
                continue;
            }
            let Some(gpu) = self.posed_skin(id) else {
                continue;
            };
            // The same test as the world pass, which only tests this depth.
            if !self.frustum.intersects(gpu.bounds) {
                continue;
            }
            let level = self.skin_level_of(gpu.bounds);
            pass.set_vertex_buffer(1, gpu.instance_buf.slice(..));
            for (i, mesh) in gpu.meshes.iter().enumerate() {
                if !skinned::prepassed(mesh.solid, true) {
                    continue;
                }
                pass.set_vertex_buffer(0, gpu.deformed_cur_slice(mesh));
                pass.set_index_buffer(mesh.index_buf.slice(..), mesh.index_format);
                self.late_draws.draw_skin(pass, *id, i, mesh.level(level));
            }
        }
    }
}
