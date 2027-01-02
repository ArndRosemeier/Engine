//! Drawing one space (the main world or a portal pocket) into the scene pass.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::*;

impl Renderer {
    // Both the world and the view, until the draw lists hold what the
    // passes still look up in the world.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_space_scene(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        sc: Scene<'_>,
        vw: &View,
        space: SpaceId,
        main_cull: &MainCullSelection,
        view: PortalLevelView,
        scene: ScenePass,
    ) {
        let ScenePass {
            portal_mask,
            uniform_slot,
        } = scene;
        let PortalLevelView {
            clip_plane: _,
            draw_environment,
            use_cull,
            feed,
        } = view;
        // Profile only the top-level view (portal views reuse this code).
        let stamp = !portal_mask && use_cull && !feed;
        // After a depth prepass the opaque draws only test depth: with depth
        // writes on, shaders that can discard (LOD dither, leaves) lose early
        // depth testing and shade every hidden fragment (2.4 -> 1.2 ms for
        // lod_forest on an RTX 5070). Leaf edges the prepass left out still
        // draw, they just don't occlude each other.
        let nowrite = stamp && self.prepass_done && vw.debug_shading() & (16384 | 65536) == 0;
        let timed = view.timed(portal_mask);
        self.mark_scene(pass, timed, SceneMark::Begin);
        pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);

        let globe = (vw.globe().is_some() && space == SpaceId::DEFAULT && draw_environment)
            .then_some(())
            .and(self.globe.as_ref());
        if let Some(globe) = globe.filter(|_| nowrite) {
            globe.draw_ground(pass, uniform_slot, portal_mask);
        }
        if nowrite && draw_environment && vw.has_backdrop() {
            self.draw_sky_and_air(pass, vw, portal_mask, uniform_slot);
        }

        self.mark_scene(pass, timed, SceneMark::Sky);
        if draw_environment {
            if let Some(clip) = self.clipmap.as_ref() {
                clip.draw_land(pass, self.shadow.resource_bind(), portal_mask);
            }
        }
        // Every stamp is written each frame: the readback waits for all.
        self.mark_scene(pass, timed, SceneMark::Land);
        if draw_environment {
            if let Some(clip) = self.clipmap.as_ref() {
                if feed {
                    // The blades are aimed at the main view.
                } else if !portal_mask {
                    clip.draw_grass(pass, self.shadow.resource_bind());
                } else if self.portal_grass_live {
                    if let Some(pg) = self.portal_grass.as_ref() {
                        pg.draw_grass(pass, self.shadow.resource_bind());
                    }
                }
                // The clipmap owns group 0 while it draws; give it back.
                pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
            }
            if !portal_mask && !feed {
                self.draw_land_grass(pass, uniform_slot);
            }
        }

        self.mark_scene(pass, timed, SceneMark::Grass);
        // A feed has no depth prepass: there the land comes after what stands
        // on it, whose depth then keeps its dear shading off the hidden part.
        if !feed {
            self.draw_voxel_land(pass, space, portal_mask, stamp, nowrite);
        }

        self.mark_scene(pass, timed, SceneMark::Voxel);
        // The top-level view's opaque meshes, when recorded on the frame's
        // threads for exactly this space, uniform slot and pipeline.
        let pipeline = if portal_mask {
            &self.pipelines.opaque_portal
        } else if nowrite {
            &self.pipelines.opaque_nowrite
        } else {
            &self.pipelines.opaque
        };
        let (recorded, target) = if feed {
            (&self.opaque_feed, OpaqueTarget::Feed)
        } else {
            (&self.opaque_world, OpaqueTarget::World)
        };
        let bundles = recorded
            .frame
            .as_ref()
            .filter(|f| {
                (stamp || feed)
                    && f.target == target
                    && f.space == space
                    && f.uniform_slot == uniform_slot
                    && if f.multi {
                        recorded.multi.pipeline.as_ref() == Some(pipeline)
                    } else {
                        recorded
                            .shared
                            .as_ref()
                            .is_some_and(|(_, p, _)| p == pipeline)
                    }
            })
            .map(|f| (f.chunks, f.indirect_draws, f.multi));
        if let Some((chunks, indirect_draws, multi)) = bundles {
            if multi {
                let scene_bind = self.pipelines.scene_bind_group(uniform_slot);
                self.gpu_stats.multi_draws += recorded.multi.encode(pass, scene_bind);
            } else {
                pass.execute_bundles(recorded.chunks[..chunks].iter().map(|c| &c.bundle));
            }
            self.gpu_stats.indirect_draws += indirect_draws;
            pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
        }
        let direct = bundles.is_none();
        pass.set_pipeline(if portal_mask {
            &self.pipelines.opaque_portal
        } else if nowrite {
            &self.pipelines.opaque_nowrite
        } else {
            &self.pipelines.opaque
        });
        for &id in self.draw_opaque.iter().filter(|_| direct) {
            if !entity_in_space(&self.draw_records, sc, id, space) {
                continue;
            }
            let entity = self.record(id);
            let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
            let albedo = entity
                .albedo
                .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                .unwrap_or(&self.pipelines.white_albedo);
            pass.set_bind_group(1, albedo, &[]);
            if let Some((args, cslot)) = stamp.then(|| main_cull.occlusion_slot(id)).flatten() {
                submit_occluded_draw(pass, gpu, args, cslot, OPAQUE_INDIRECT_OFFSET);
                continue;
            }
            submit_mesh_draw(
                pass,
                gpu,
                if use_cull {
                    mesh_submit(&main_cull.compacted, id)
                } else {
                    MeshSubmit::Direct
                },
                0..gpu.opaque_index_count as u32,
                OPAQUE_INDIRECT_OFFSET,
                &mut self.gpu_stats.indirect_draws,
            );
        }
        self.mark_scene(pass, timed, SceneMark::Meshes);
        for &prototype in self.batch_opaque.iter().filter(|_| direct) {
            if !entity_in_space(&self.draw_records, sc, prototype, space) {
                continue;
            }
            let entity = self.record(prototype);
            let batch = self
                .gpu_instance_batches
                .get(&prototype)
                .expect("batch draw is synced");
            let gpu = &batch.gpu;
            let albedo = entity
                .albedo
                .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                .unwrap_or(&self.pipelines.white_albedo);
            pass.set_bind_group(1, albedo, &[]);
            submit_batch_draw(
                pass,
                batch,
                use_cull.then(|| mesh_submit(&main_cull.compacted, prototype)),
                0..gpu.opaque_index_count as u32,
                OPAQUE_INDIRECT_OFFSET,
                &mut self.gpu_stats.indirect_draws,
            );
        }

        if feed {
            self.draw_voxel_land(pass, space, portal_mask, stamp, nowrite);
        }
        self.mark_scene(pass, timed, SceneMark::Batches);
        if stamp {
            if let Some(bundle) = self.terrain_bundle[self.gi.phase()].as_ref() {
                pass.execute_bundles(std::iter::once(bundle));
            }
        }
        pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
        pass.set_pipeline(if portal_mask {
            &self.terrain.opaque_portal
        } else {
            &self.terrain.opaque
        });
        if !stamp {
            for &id in &self.draw_terrain {
                if !entity_in_space(&self.draw_records, sc, id, space) {
                    continue;
                }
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
                    pass,
                    gpu,
                    MeshSubmit::Direct,
                    0..gpu.opaque_index_count as u32,
                    OPAQUE_INDIRECT_OFFSET,
                    &mut self.gpu_stats.indirect_draws,
                );
            }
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
            let gpu = &batch.gpu;
            let Some(SurfaceMaterialRef::Terrain(mid)) = entity.material else {
                panic!("terrain batch {prototype} lost its terrain material");
            };
            let mat = self
                .gpu_materials
                .get(&mid)
                .unwrap_or_else(|| panic!("terrain batch {prototype} material is not synced"));
            pass.set_bind_group(1, &mat.bind_group, &[]);
            submit_batch_draw(
                pass,
                batch,
                use_cull.then(|| mesh_submit(&main_cull.compacted, prototype)),
                0..gpu.opaque_index_count as u32,
                OPAQUE_INDIRECT_OFFSET,
                &mut self.gpu_stats.indirect_draws,
            );
        }

        self.mark_scene(pass, timed, SceneMark::Terrain);
        let mut bound_read_only = None;
        for anim in sc.animated() {
            let id = &anim.id;
            if anim.space() != space || sc.not_drawn(*id) || self.veiled.contains(id) {
                continue;
            }
            let Some(gpu) = self.posed_skin(id) else {
                continue;
            };
            // Main and probe draws both have their own current frustum.
            if !portal_mask && !self.frustum.intersects(gpu.bounds) {
                continue;
            }
            // Views through portals draw every triangle.
            let level = if stamp || feed {
                self.skin_level_of(gpu.bounds)
            } else {
                0
            };
            pass.set_vertex_buffer(2, gpu.instance_buf.slice(..));
            for (i, mesh) in gpu.meshes.iter().enumerate() {
                let read_only = skinned::prepassed(mesh.solid, nowrite);
                if bound_read_only != Some(read_only) {
                    pass.set_pipeline(if portal_mask {
                        &self.skinned.opaque_portal
                    } else if read_only {
                        &self.skinned.opaque_nowrite
                    } else {
                        &self.skinned.opaque
                    });
                    bound_read_only = Some(read_only);
                }
                gpu.draw_mesh(
                    pass,
                    mesh,
                    level,
                    if stamp {
                        self.late_draws.skin(*id, i)
                    } else {
                        None
                    },
                );
            }
        }
        if space == SpaceId::DEFAULT {
            self.crowd.draw(pass, portal_mask, stamp);
        }
        pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);

        self.mark_scene(pass, timed, SceneMark::Skinned);

        // Solid meshes with a game's custom material: each with its own
        // pipeline and params, the whole mesh; in portal views the
        // stencil-masked twin, so a pocket space behind a rift keeps its looks.
        {
            for i in 0..self.draw_custom.len() {
                let draw = self.draw_custom[i];
                let (TransparentDraw::Mesh(id) | TransparentDraw::Batch(id)) = draw else {
                    unreachable!("custom materials are static meshes")
                };
                if !entity_in_space(&self.draw_records, sc, id, space) {
                    continue;
                }
                let entity = self.record(id);
                let Some(SurfaceMaterialRef::Custom(mid)) = entity.material else {
                    continue;
                };
                let Some(custom) = self.gpu_custom.get(&mid) else {
                    continue;
                };
                let albedo = entity
                    .albedo
                    .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                    .unwrap_or(&self.pipelines.white_albedo);
                pass.set_pipeline(if portal_mask {
                    &custom.pipelines.opaque_portal
                } else {
                    &custom.pipelines.opaque
                });
                pass.set_bind_group(1, albedo, &[]);
                pass.set_bind_group(2, &custom.bind, &[]);
                match draw {
                    TransparentDraw::Strands(_) => unreachable!(),
                    TransparentDraw::Mesh(_) => {
                        let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
                        submit_mesh_draw(
                            pass,
                            gpu,
                            MeshSubmit::Direct,
                            0..gpu.index_count as u32,
                            0,
                            &mut self.gpu_stats.indirect_draws,
                        );
                    }
                    TransparentDraw::Batch(_) => {
                        let batch = self
                            .gpu_instance_batches
                            .get(&id)
                            .expect("batch draw is synced");
                        submit_batch_draw(
                            pass,
                            batch,
                            None,
                            0..batch.gpu.index_count as u32,
                            0,
                            &mut self.gpu_stats.indirect_draws,
                        );
                    }
                }
            }
        }
        self.mark_scene(pass, timed, SceneMark::Custom);
        // Without a depth prepass (including every portal view), draw the sky
        // and air scatter after opaque geometry so early-Z skips every covered
        // pixel.
        if let Some(globe) = self.globe.as_ref().filter(|_| {
            !nowrite && vw.globe().is_some() && space == SpaceId::DEFAULT && draw_environment
        }) {
            globe.draw_ground(pass, uniform_slot, portal_mask);
        }
        if !nowrite && draw_environment && vw.has_backdrop() {
            self.draw_sky_and_air(pass, vw, portal_mask, uniform_slot);
        }
        self.mark_scene(pass, timed, SceneMark::SkyLate);
    }

    fn draw_sky_and_air(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        vw: &View,
        portal_mask: bool,
        uniform_slot: usize,
    ) {
        if vw.sky().is_some() {
            pass.set_pipeline(if portal_mask {
                &self.sky.pipeline_portal
            } else {
                &self.sky.pipeline
            });
            pass.set_bind_group(0, self.sky.bind_group(uniform_slot), &[]);
            pass.draw(0..3, 0..1);
        }
        if let (Some(_), Some(space)) = (vw.space_sky(), self.space_sky.as_ref()) {
            space.draw(pass, uniform_slot, portal_mask, true);
        }
        if let (Some(f), Some(globe)) = (vw.globe(), self.globe.as_ref()) {
            if f.own_sky > 0.0 && f.air.is_some() {
                globe.draw_sky(pass, uniform_slot, portal_mask);
            }
        }
        pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
        // Lamplight in the air in front of the sky (a torch's glow
        // against the night); surfaces add their own as they draw.
        if vw.lamps_light_the_air() || vw.shaft_scatter() > 0.0 {
            pass.set_pipeline(if portal_mask {
                &self.pipelines.air_sky_portal
            } else {
                &self.pipelines.air_sky
            });
            pass.draw(0..3, 0..1);
        }
    }

    /// The see-through part of a space's scene: glass, see-through custom
    /// materials, water, ribbons. Drawn after the views through this
    /// level's portals, so a portal's rim or a pane in front of a doorway
    /// shows over the view instead of under it.
    pub(super) fn draw_space_see_through(
        &mut self,
        pass: &mut wgpu::RenderPass<'_>,
        sc: Scene<'_>,
        space: SpaceId,
        main_cull: &MainCullSelection,
        view: PortalLevelView,
        scene: ScenePass,
    ) {
        let ScenePass {
            portal_mask,
            uniform_slot,
        } = scene;
        let PortalLevelView {
            clip_plane: _,
            draw_environment,
            use_cull,
            feed,
        } = view;
        let stamp = !portal_mask && use_cull && !feed;
        let timed = view.timed(portal_mask);
        pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
        let transparent_pipeline = if portal_mask {
            &self.pipelines.transparent_portal
        } else {
            &self.pipelines.transparent
        };
        pass.set_pipeline(transparent_pipeline);
        // Far to near, single meshes and instanced batches together.
        for i in 0..self.transparent_order.len() {
            match self.transparent_order[i] {
                TransparentDraw::Strands(id) => {
                    let gpu = &self.gpu_skinned[&id];
                    let level = if stamp || feed {
                        self.skin_level_of(gpu.bounds)
                    } else {
                        0
                    };
                    pass.set_pipeline(if portal_mask {
                        &self.skinned.fringe_portal
                    } else {
                        &self.skinned.fringe
                    });
                    pass.set_vertex_buffer(2, gpu.instance_buf.slice(..));
                    for (i, mesh) in gpu.meshes.iter().enumerate().filter(|(_, m)| m.fringe) {
                        gpu.draw_mesh(
                            pass,
                            mesh,
                            level,
                            if stamp {
                                self.late_draws.skin(id, i)
                            } else {
                                None
                            },
                        );
                    }
                    pass.set_pipeline(transparent_pipeline);
                }
                TransparentDraw::Mesh(id) => {
                    if !entity_in_space(&self.draw_records, sc, id, space) {
                        continue;
                    }
                    let entity = self.record(id);
                    let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
                    let albedo = entity
                        .albedo
                        .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                        .unwrap_or(&self.pipelines.white_albedo);
                    pass.set_bind_group(1, albedo, &[]);
                    if let Some(SurfaceMaterialRef::Custom(mid)) = entity.material {
                        // A see-through custom material: its own pipeline, whole mesh.
                        if let Some(custom) = self.gpu_custom.get(&mid) {
                            pass.set_pipeline(if portal_mask {
                                &custom.pipelines.blend_portal
                            } else {
                                &custom.pipelines.blend
                            });
                            pass.set_bind_group(2, &custom.bind, &[]);
                            submit_mesh_draw(
                                pass,
                                gpu,
                                MeshSubmit::Direct,
                                0..gpu.index_count as u32,
                                0,
                                &mut self.gpu_stats.indirect_draws,
                            );
                            pass.set_pipeline(transparent_pipeline);
                        }
                        continue;
                    }
                    if let Some((args, cslot)) =
                        stamp.then(|| main_cull.occlusion_slot(id)).flatten()
                    {
                        submit_occluded_draw(pass, gpu, args, cslot, TRANSLUCENT_INDIRECT_OFFSET);
                        continue;
                    }
                    submit_mesh_draw(
                        pass,
                        gpu,
                        if use_cull {
                            mesh_submit(&main_cull.compacted, id)
                        } else {
                            MeshSubmit::Direct
                        },
                        gpu.opaque_index_count as u32..gpu.index_count as u32,
                        TRANSLUCENT_INDIRECT_OFFSET,
                        &mut self.gpu_stats.indirect_draws,
                    );
                }
                TransparentDraw::Batch(prototype) => {
                    if !entity_in_space(&self.draw_records, sc, prototype, space) {
                        continue;
                    }
                    let entity = self.record(prototype);
                    let batch = self
                        .gpu_instance_batches
                        .get(&prototype)
                        .expect("batch draw is synced");
                    let gpu = &batch.gpu;
                    let albedo = entity
                        .albedo
                        .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                        .unwrap_or(&self.pipelines.white_albedo);
                    pass.set_bind_group(1, albedo, &[]);
                    if let Some(SurfaceMaterialRef::Custom(mid)) = entity.material {
                        if let Some(custom) = self.gpu_custom.get(&mid) {
                            pass.set_pipeline(if portal_mask {
                                &custom.pipelines.blend_portal
                            } else {
                                &custom.pipelines.blend
                            });
                            pass.set_bind_group(2, &custom.bind, &[]);
                            submit_batch_draw(
                                pass,
                                batch,
                                None,
                                0..gpu.index_count as u32,
                                0,
                                &mut self.gpu_stats.indirect_draws,
                            );
                            pass.set_pipeline(transparent_pipeline);
                        }
                        continue;
                    }
                    submit_batch_draw(
                        pass,
                        batch,
                        use_cull.then(|| mesh_submit(&main_cull.compacted, prototype)),
                        gpu.opaque_index_count as u32..gpu.index_count as u32,
                        TRANSLUCENT_INDIRECT_OFFSET,
                        &mut self.gpu_stats.indirect_draws,
                    );
                }
            }
        }

        pass.set_pipeline(if portal_mask {
            &self.water.blend_portal
        } else {
            &self.water.blend
        });
        for &id in &self.draw_water {
            if !entity_in_space(&self.draw_records, sc, id, space) {
                continue;
            }
            let entity = self.record(id);
            let gpu = self.gpu_meshes.get(&id).expect("draw list is synced");
            let Some(SurfaceMaterialRef::Water(mid)) = entity.material else {
                continue;
            };
            let Some(mat) = self.gpu_water_materials.get(&mid) else {
                continue;
            };
            pass.set_bind_group(1, &mat.bind_group, &[]);
            submit_mesh_draw(
                pass,
                gpu,
                if use_cull {
                    mesh_submit(&main_cull.compacted, id)
                } else {
                    MeshSubmit::Direct
                },
                gpu.opaque_index_count as u32..gpu.index_count as u32,
                TRANSLUCENT_INDIRECT_OFFSET,
                &mut self.gpu_stats.indirect_draws,
            );
        }
        for &prototype in &self.batch_water {
            if !entity_in_space(&self.draw_records, sc, prototype, space) {
                continue;
            }
            let entity = self.record(prototype);
            let batch = self
                .gpu_instance_batches
                .get(&prototype)
                .expect("batch draw is synced");
            let gpu = &batch.gpu;
            let Some(SurfaceMaterialRef::Water(mid)) = entity.material else {
                panic!("water batch {prototype} lost its water material");
            };
            let mat = self
                .gpu_water_materials
                .get(&mid)
                .unwrap_or_else(|| panic!("water batch {prototype} material is not synced"));
            pass.set_bind_group(1, &mat.bind_group, &[]);
            submit_batch_draw(
                pass,
                batch,
                use_cull.then(|| mesh_submit(&main_cull.compacted, prototype)),
                gpu.opaque_index_count as u32..gpu.index_count as u32,
                TRANSLUCENT_INDIRECT_OFFSET,
                &mut self.gpu_stats.indirect_draws,
            );
        }

        self.mark_scene(pass, timed, SceneMark::Transparent);
        self.ribbons
            .draw(pass, self.pipelines.scene_bind_group(uniform_slot));

        if draw_environment {
            if let Some(clip) = self.clipmap.as_ref() {
                clip.draw_water(pass, self.shadow.resource_bind(), portal_mask);
            }
        }
        self.mark_scene(pass, timed, SceneMark::End);
    }

    /// The voxel ground (a streamed world's land), also through portals:
    /// the frustum is then the view through the opening.
    fn draw_voxel_land(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        space: SpaceId,
        portal_mask: bool,
        stamp: bool,
        nowrite: bool,
    ) {
        if space == SpaceId::DEFAULT && self.land_is_drawn() {
            pass.set_pipeline(if portal_mask {
                &self.pipelines.voxel_portal
            } else if nowrite {
                &self.pipelines.voxel_nowrite
            } else {
                &self.pipelines.voxel_opaque
            });
            pass.set_bind_group(1, &self.pipelines.white_albedo, &[]);
            if stamp {
                self.draw_lands(pass, &self.main_land_draws, true);
            } else {
                let draws = self.land_draws(|b, _| self.frustum.intersects(b));
                self.draw_lands(pass, &draws, true);
            }
        }
    }
}
