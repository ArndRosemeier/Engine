//! Reflection probes, portals (stencil and recursive views), GI voxelization.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::gi::VoxelStep;
use super::*;
use crate::portal::{PortalPlane, VisiblePortal};

impl Renderer {
    /// Draw this frame's reflection probe faces (see `reflect.rs`).
    pub(super) fn capture_probes(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        sc: Scene<'_>,
        vw: &View,
    ) {
        let jobs = self.reflect.plan(sc.reflection_probes());
        if jobs.is_empty() {
            return;
        }
        let saved_frustum = self.frustum;
        let saved_eye = self.view_eye;
        let saved_jitter = std::mem::replace(&mut self.taa_jitter, glam::Vec2::ZERO);
        self.view_aspect = Some(1.0);
        // A probe sees every room, not just the ones the camera does.
        let sc = sc.every_room();
        let live = vw.living_in();
        let no_cull = MainCullSelection::none();
        let clear = vw.clear_color().to_vec3();
        let (color, resolve, depth) = {
            let (c, r, d) = self.reflect.face_targets();
            (c.clone(), r.cloned(), d.clone())
        };
        for job in jobs {
            let camera = job.camera(vw.camera().far());
            let slot = self.write_scene_uniforms(vw, &camera, None, SceneUniformTarget::Probe);
            self.collect_draws(sc, live, true, false, false);
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("probe-face"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color,
                        resolve_target: resolve.as_ref(),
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
                            load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: stencil::has_stencil().then_some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0),
                            store: wgpu::StoreOp::Discard,
                        }),
                    }),
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });
                let view = PortalLevelView {
                    clip_plane: None,
                    draw_environment: false,
                    use_cull: false,
                };
                let scene = ScenePass {
                    portal_mask: false,
                    uniform_slot: slot,
                };
                self.draw_space_scene(&mut pass, sc, vw, live, &no_cull, view, scene);
                if vw.sky().is_some() {
                    pass.set_pipeline(&self.sky.pipeline);
                    pass.set_bind_group(0, self.sky.bind_group(slot), &[]);
                    pass.draw(0..3, 0..1);
                }
                // Stars are finer than a probe's texels.
                if let (Some(_), Some(space)) = (vw.space_sky(), self.space_sky.as_ref()) {
                    space.draw(&mut pass, slot, false, false);
                }
                self.draw_space_see_through(&mut pass, sc, live, &no_cull, view, scene);
            }
            self.reflect.store_face(&self.device, encoder, job);
        }
        self.view_aspect = None;
        self.taa_jitter = saved_jitter;
        self.frustum = saved_frustum;
        self.view_eye = saved_eye;
    }

    // Both the world and the view, until the draw lists hold what the
    // passes still look up in the world.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_portal_level<'a>(
        &mut self,
        pass: &mut wgpu::RenderPass<'a>,
        sc: Scene<'_>,
        vw: &View,
        camera: &Camera,
        level: PortalLevel,
        main_cull: &MainCullSelection,
        level_slot: Option<usize>,
    ) {
        let PortalLevel {
            space,
            depth,
            view:
                PortalLevelView {
                    clip_plane,
                    draw_environment,
                    use_cull,
                },
            entry,
        } = level;
        let level = depth;
        let look = camera.target() - camera.eye();
        if look.length_squared() <= 0.0 {
            return;
        }
        let portals = sc
            .visible_portals_past(camera.eye(), look, space, entry)
            .expect("portal visibility invariants must hold while rendering");
        // The live view reuses the main uniform slot, which the depth prepass
        // and the terrain bundle were drawn with: their depths must match.
        let uniform_slot = match level_slot {
            Some(slot) => slot,
            None => {
                let scene_camera = if let Some(visible) = portals.first() {
                    let plane = sc
                        .portal_plane(visible.src)
                        .expect("visible portal source must retain its validated plane");
                    portal_render_camera(camera, plane)
                } else {
                    camera.clone()
                };
                let slot = self.write_scene_uniforms(
                    vw,
                    &scene_camera,
                    clip_plane,
                    SceneUniformTarget::Portal,
                );
                // Grass in the first view through a portal into the main
                // space this frame, aimed from this view's eye.
                if level == 1
                    && space == SpaceId::DEFAULT
                    && draw_environment
                    && !self.portal_grass_used
                {
                    if let (Some(pg), Some((g, f))) =
                        (self.portal_grass.as_mut(), self.portal_grass_input)
                    {
                        self.portal_grass_live = pg.retarget_grass(
                            &self.queue,
                            self.scene_view_proj,
                            self.view_eye,
                            &g,
                            f,
                        );
                        pg.write_air(&self.queue, &self.scene_uniforms_written);
                        self.portal_grass_used = self.portal_grass_live;
                    }
                }
                slot
            }
        };
        pass.set_stencil_reference(u32::from(level));

        let view = PortalLevelView {
            clip_plane,
            draw_environment,
            use_cull,
        };
        let scene = ScenePass {
            portal_mask: level > 0,
            uniform_slot,
        };
        self.draw_space_scene(pass, sc, vw, space, main_cull, view, scene);
        self.portal_grass_live = false;

        // Looking through portals needs the stencil to keep the far space
        // inside the doorway. Without one (a GPU without Depth32FloatStencil8,
        // or ENGINE_DEPTH_FORMAT=d32) doorways show nothing beyond them.
        let looks_through = level < vw.portal_recursion() && stencil::has_stencil();
        // The main view asks the GPU which doorways show at all, and skips
        // the far side of one that rock or a wall has hidden lately.
        let main_view = level == 0 && use_cull;
        // How much of each doorway's far side is drawn: all of it, less as
        // it nears the portal view distance, none past it or where this
        // level cannot look through. The rest shows the opening's colour.
        let doorways: Vec<_> = portals
            .into_iter()
            .filter(|v| self.portal_in_frustum(sc, v.src, camera.eye()))
            .map(|v| {
                let share = if looks_through {
                    self.doorway_share(sc, vw, v.src, camera.eye(), level)
                } else {
                    0.0
                };
                (v, share)
            })
            .collect();
        let count = doorways.iter().filter(|(_, share)| *share > 0.0).count();
        let mut views_done = 0;
        for (visible, mut share) in doorways {
            let src_plane = sc
                .portal_plane(visible.src)
                .expect("visible portal has a plane");
            let render_cam = portal_render_camera(camera, src_plane);
            // The doorway's own slot: its stencil, and its stand-in after.
            let mut doorway_slot = None;
            if share > 0.0 {
                // A view through a doorway takes three scene uniform slots
                // (its stencil, its far side, the way back) and its own
                // doorways more; a frame has SCENE_UNIFORM_SLOTS. The views
                // still to come at this level keep three each, so near
                // doorways show before the ones seen through them. Past the
                // budget a doorway shows its colour this frame (counted in
                // `portal_views_over_budget`) instead of a panic.
                let later = 3 * (count - 1 - views_done);
                views_done += 1;
                if doorway_fits(
                    self.next_scene_uniform_slot,
                    self.scene_slots_reserved,
                    later,
                ) {
                    let slot = self.write_scene_uniforms(
                        vw,
                        &render_cam,
                        clip_plane,
                        SceneUniformTarget::Doorway(share),
                    );
                    doorway_slot = Some(slot);
                    let shown = self.draw_doorway_view(
                        pass,
                        sc,
                        vw,
                        camera,
                        DoorwayView {
                            visible,
                            src_plane,
                            render_cam: &render_cam,
                            stencil_slot: slot,
                            level,
                            space,
                            clip_plane,
                            main_view,
                            later,
                        },
                        main_cull,
                    );
                    if !shown {
                        // Hidden by rock or a wall lately: no stand-in either.
                        continue;
                    }
                } else {
                    self.gpu_stats.portal_views_over_budget += 1;
                    share = 0.0;
                }
            }
            if share < 1.0 {
                let later = 3 * (count - views_done);
                self.draw_doorway_stand_in(
                    pass,
                    vw,
                    StandIn {
                        id: visible.src,
                        render_cam: &render_cam,
                        clip_plane,
                        level,
                        share,
                        slot: doorway_slot,
                        later,
                    },
                );
            }
        }

        // The views through this level's doorways, timed on their own.
        self.mark_scene(
            pass,
            !scene.portal_mask && view.use_cull,
            SceneMark::Portals,
        );

        // See-through things last, over the views (a portal's rim, glass in
        // front of a doorway): drawn into them they were painted over. Each
        // view above put this level's draw lists back when it was done.
        pass.set_stencil_reference(u32::from(level));
        self.draw_space_see_through(pass, sc, space, main_cull, view, scene);

        // Particles of a space seen through an opening (a pocket world's
        // motes and embers): drawn here, inside the opening, with this
        // view's camera. The main space's own particles draw after the scene.
        if level > 0 && space != vw.living_in() && self.particles.is_active() {
            let aspect = self
                .view_aspect
                .unwrap_or(self.config.width as f32 / self.config.height.max(1) as f32);
            let view_proj = taa::jittered(camera.view_projection(aspect), self.taa_jitter);
            pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
            if self
                .particles
                .draw_in_portal(&self.queue, pass, view_proj, camera.eye(), space)
            {
                self.gpu_stats.portal_particle_views += 1;
            }
        }
    }

    /// The frustum of `virt` (the camera through a portal) narrowed to the
    /// rectangle the opening `src` covers on the screen of `render_cam`
    /// (both share the screen). The whole frustum when the opening is not
    /// all in front of the camera.
    /// A screen view's opening covers its rectangle, whatever its mesh's
    /// bounds say (the mesh hangs at the near plane, where a sphere round it
    /// reaches behind the camera).
    fn through_frustum(
        &self,
        vw: &View,
        render_cam: &Camera,
        virt: &Camera,
        src: EntityId,
    ) -> Frustum {
        let aspect = self
            .view_aspect
            .unwrap_or(self.config.width as f32 / self.config.height.max(1) as f32);
        let vp_virt = virt.view_projection(aspect);
        let of = |vp| Frustum::from_view_projection(vp).over(vw.land_curve(), virt.eye());
        let whole = of(vp_virt);
        if let Some(view) = vw.screen_view().filter(|v| v.opening == src) {
            return of(rect_matrix(share_rect(view.rect)) * vp_virt);
        }
        let Some(b) = self.gpu_meshes.get(&src).and_then(|g| g.bounds) else {
            return whole;
        };
        let Some(rect) = screen_rect(render_cam.view_projection(aspect), b) else {
            return whole;
        };
        of(rect_matrix(rect) * vp_virt)
    }

    /// The views that decide which lamps are uploaded: the camera's own,
    /// and the view through each opening it sees into the same space (the
    /// lamp grid is world space, so a lamp in a room behind a doorway must
    /// be on the list to light that room). Openings into other spaces are
    /// left out: their lamps are not in the live space's grid.
    pub(super) fn lamp_views(&self, sc: Scene<'_>, vw: &View, camera: &Camera) -> Vec<Frustum> {
        let mut views = vec![self.frustum];
        let look = camera.target() - camera.eye();
        if look.length_squared() <= 0.0 {
            return views;
        }
        let live = vw.living_in();
        let portals = sc
            .visible_portals_past(camera.eye(), look, live, None)
            .expect("portal visibility invariants must hold while rendering");
        for p in portals {
            if p.dest_space != live
                || !self.portal_in_frustum(sc, p.src, camera.eye())
                || self.doorway_share(sc, vw, p.src, camera.eye(), 0) <= 0.0
            {
                continue;
            }
            let virt = crate::portal::teleport_camera(camera, p.src_transform, p.dst_transform);
            views.push(self.through_frustum(vw, camera, &virt, p.src));
        }
        views
    }

    /// Mark one doorway, draw the scene through it and put this level
    /// back. False when the main view's sight test says rock or a wall has
    /// hidden the doorway lately: then nothing beyond it is drawn.
    fn draw_doorway_view<'a>(
        &mut self,
        pass: &mut wgpu::RenderPass<'a>,
        sc: Scene<'_>,
        vw: &View,
        camera: &Camera,
        d: DoorwayView<'_>,
        main_cull: &MainCullSelection,
    ) -> bool {
        let DoorwayView {
            visible,
            src_plane,
            render_cam,
            stencil_slot,
            level,
            space,
            clip_plane,
            main_view,
            later,
        } = d;
        let query = if main_view {
            self.portal_sight.ask(visible.src)
        } else {
            None
        };
        if let Some(index) = query {
            pass.begin_occlusion_query(index);
        }
        self.draw_portal_stencil_incr(pass, visible.src, level, stencil_slot);
        if query.is_some() {
            pass.end_occlusion_query();
        }
        if main_view {
            self.gpu_stats.portal_views += 1;
            let close =
                src_plane.signed_distance(camera.eye()) < crate::portal::PORTAL_CLOSE_VIEW_DIST;
            if !self.portal_sight.shows(visible.src, close) {
                // Hidden: put the stencil back (and the opening's depth,
                // as after a drawn view) without drawing the far side.
                self.gpu_stats.portal_views_hidden += 1;
                self.draw_portal_stencil_decr(pass, visible.src, level + 1, stencil_slot);
                return false;
            }
        }
        pass.set_pipeline(&self.portal.depth_clear);
        pass.set_stencil_reference(u32::from(level + 1));
        pass.draw(0..3, 0..1);

        let virt = portal_view_camera(render_cam, &visible, src_plane);
        let dest_clip = portal_destination_clip(render_cam, &visible, src_plane);
        let dest_env = sc.space_draws_environment(visible.dest_space);
        if level == 0 && vw.screen_view().is_some_and(|v| v.opening == visible.src) {
            self.screen_view_drawn = Some((virt.clone(), dest_clip));
        }
        // Cull destination draws to what can be seen through the opening:
        // the virtual camera's normal frustum (oblique clipping is applied
        // when the pass draws; culling with it dropped whole yards at
        // doorways), narrowed to the opening's rectangle on the screen.
        // Drawing the whole space unculled cost a big city 4x its frame.
        self.frustum = self.through_frustum(vw, render_cam, &virt, visible.src);
        self.collect_draws(sc, visible.dest_space, true, false, false);

        // The way back from this view and this level's later doorways.
        self.scene_slots_reserved += 1 + later;
        self.render_portal_level(
            pass,
            sc,
            vw,
            &virt,
            PortalLevel {
                space: visible.dest_space,
                depth: level + 1,
                view: PortalLevelView {
                    clip_plane: dest_clip,
                    draw_environment: dest_env,
                    use_cull: false,
                },
                entry: Some((visible.dst_center, visible.dst_normal)),
            },
            main_cull,
            None,
        );
        self.scene_slots_reserved -= 1 + later;
        let restore_uniform_slot =
            self.write_scene_uniforms(vw, camera, clip_plane, SceneUniformTarget::Portal);
        self.collect_draws(
            sc,
            space,
            true,
            level == 0 && self.gpu_scene.is_some(),
            level == 0 && self.mega_active,
        );
        if level == 0 && vw.screen_view().is_some_and(|v| v.opening == visible.src) {
            // A screen view keeps its far side's depth: its effects are
            // drawn against it after this pass, and then the opening's
            // depth goes back (`renderer_screen_view.rs`).
            pass.set_pipeline(&self.portal.stencil_decr_keep_depth);
            pass.set_bind_group(
                0,
                self.pipelines.scene_bind_group(restore_uniform_slot),
                &[],
            );
            pass.set_stencil_reference(u32::from(level + 1));
            self.draw_portal_mesh(pass, visible.src);
        } else {
            self.draw_portal_stencil_decr(pass, visible.src, level + 1, restore_uniform_slot);
        }
        true
    }

    /// The opening's own colour over the share of it whose far side is not
    /// drawn. Uses the doorway's slot when its view was drawn; otherwise a
    /// slot of its own, if the budget leaves one after the views still to
    /// come (`later` slots), with this level's frustum and eye put back.
    fn draw_doorway_stand_in<'a>(
        &mut self,
        pass: &mut wgpu::RenderPass<'a>,
        vw: &View,
        s: StandIn<'_>,
    ) {
        let slot = match s.slot {
            Some(slot) => slot,
            None => {
                let next = self.next_scene_uniform_slot;
                if next + 1 + s.later + self.scene_slots_reserved > pipeline::SCENE_UNIFORM_SLOTS {
                    return;
                }
                let kept = (self.frustum, self.view_eye, self.scene_view_proj);
                let slot = self.write_scene_uniforms(
                    vw,
                    s.render_cam,
                    s.clip_plane,
                    SceneUniformTarget::Doorway(s.share),
                );
                (self.frustum, self.view_eye, self.scene_view_proj) = kept;
                slot
            }
        };
        self.gpu_stats.portal_stand_ins += 1;
        pass.set_pipeline(&self.portal.stand_in);
        pass.set_bind_group(0, self.pipelines.scene_bind_group(slot), &[]);
        pass.set_stencil_reference(u32::from(s.level));
        self.draw_portal_mesh(pass, s.id);
    }

    /// How much of the far side of opening `src` is drawn from `eye` at
    /// this portal level (see `World::set_portal_view_distance`). The live
    /// view measures from the game's point when it set one.
    fn doorway_share(
        &self,
        sc: Scene<'_>,
        vw: &View,
        src: EntityId,
        eye: glam::Vec3,
        level: u8,
    ) -> f32 {
        let Some(reach) = vw.portal_view_distance() else {
            return 1.0;
        };
        // A screen view is a window of the UI, not a doorway one walks to.
        if level == 0 && vw.screen_view().is_some_and(|v| v.opening == src) {
            return 1.0;
        }
        let plane = sc.portal_plane(src).expect("portal surface has a plane");
        let from = match (level, vw.portal_view_from()) {
            (0, Some(p)) => p,
            _ => eye,
        };
        crate::portal::portal_view_share(plane.distance_to(from), Some(reach))
    }

    pub(super) fn portal_in_frustum(&self, sc: Scene<'_>, id: EntityId, eye: glam::Vec3) -> bool {
        portal_in(&self.frustum, sc, id, eye)
    }

    /// The views through doorways whose far side is drawn this frame, at
    /// every level the portal recursion reaches, each as the space it shows
    /// and the frustum its draws are culled to: the walk
    /// `render_portal_level` and `draw_doorway_view` make, without drawing.
    /// Characters that only show through a doorway are posed for these
    /// views (`encode_skinning`). None when the doorways cannot be read:
    /// then every character is posed.
    pub(super) fn doorway_sights(
        &self,
        sc: Scene<'_>,
        vw: &View,
        camera: &Camera,
    ) -> Option<Vec<(SpaceId, Frustum)>> {
        let mut out = Vec::new();
        if !stencil::has_stencil() {
            return Some(out);
        }
        let main = DoorwaySight {
            camera: camera.clone(),
            space: vw.living_in(),
            level: 0,
            entry: None,
            frustum: self.frustum,
        };
        self.doorway_sights_from(sc, vw, main, &mut out)
            .then_some(out)
    }

    /// One level of [`Self::doorway_sights`]; false when a doorway's
    /// visibility could not be read.
    fn doorway_sights_from(
        &self,
        sc: Scene<'_>,
        vw: &View,
        at: DoorwaySight,
        out: &mut Vec<(SpaceId, Frustum)>,
    ) -> bool {
        // As `looks_through` in render_portal_level.
        if at.level >= vw.portal_recursion() {
            return true;
        }
        let eye = at.camera.eye();
        let look = at.camera.target() - eye;
        if look.length_squared() <= 0.0 {
            return true;
        }
        let Ok(portals) = sc.visible_portals_past(eye, look, at.space, at.entry) else {
            return false;
        };
        for visible in portals {
            if !portal_in(&at.frustum, sc, visible.src, eye)
                || self.doorway_share(sc, vw, visible.src, eye, at.level) <= 0.0
            {
                continue;
            }
            let Ok(src_plane) = sc.portal_plane(visible.src) else {
                return false;
            };
            let render_cam = portal_render_camera(&at.camera, src_plane);
            let virt = portal_view_camera(&render_cam, &visible, src_plane);
            let frustum = self.through_frustum(vw, &render_cam, &virt, visible.src);
            out.push((visible.dest_space, frustum));
            let next = DoorwaySight {
                camera: virt,
                space: visible.dest_space,
                level: at.level + 1,
                entry: Some((visible.dst_center, visible.dst_normal)),
                frustum,
            };
            if !self.doorway_sights_from(sc, vw, next, out) {
                return false;
            }
        }
        true
    }

    pub(super) fn draw_portal_stencil_incr<'a>(
        &mut self,
        pass: &mut wgpu::RenderPass<'a>,
        id: EntityId,
        level: u8,
        uniform_slot: usize,
    ) {
        pass.set_pipeline(&self.portal.stencil_incr);
        pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
        pass.set_stencil_reference(u32::from(level));
        self.draw_portal_mesh(pass, id);
    }

    pub(super) fn draw_portal_stencil_decr<'a>(
        &mut self,
        pass: &mut wgpu::RenderPass<'a>,
        id: EntityId,
        level: u8,
        uniform_slot: usize,
    ) {
        pass.set_pipeline(&self.portal.stencil_decr);
        pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
        pass.set_stencil_reference(u32::from(level));
        self.draw_portal_mesh(pass, id);
    }

    pub(super) fn draw_portal_mesh(&mut self, pass: &mut wgpu::RenderPass<'_>, id: EntityId) {
        let gpu = self.gpu_meshes.get(&id).expect("portal mesh is synced");
        submit_mesh_draw(
            pass,
            gpu,
            MeshSubmit::Direct,
            0..gpu.index_count as u32,
            OPAQUE_INDIRECT_OFFSET,
            &mut self.gpu_stats.indirect_draws,
        );
    }

    /// Rebuild the GI voxels when needed and update the light probes.
    pub(super) fn encode_gi(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        recorded: &mut Vec<wgpu::CommandBuffer>,
        sc: Scene<'_>,
        vw: &View,
        camera: &Camera,
    ) {
        let light_color: [f32; 3] = vw.light().color.into();
        let frame = gi::GiFrame {
            eye: camera.eye(),
            light_dir: vw.light().direction,
            light_color: glam::Vec3::from(light_color),
            ambient: vw.light().ambient,
            sky: SkyLight::from_view(vw),
            lamp_bounce: vw
                .global_illumination()
                .map_or(0.0, |g| g.lamp_bounce() * gi::lamps_env_scale()),
            round: vw.round(),
            lands: vw.lands(),
        };
        let steps = self.gi.prepare(&self.queue, &frame);
        for (level, (step, placement)) in steps.into_iter().enumerate() {
            if matches!(step, VoxelStep::All | VoxelStep::Leaves) {
                (self.gi).encode_fill(encoder, self.shadow.resource_bind(), level);
            }
            if step != VoxelStep::Nothing {
                self.voxelize_scene(encoder, recorded, sc, vw, (level, step, placement));
            }
        }
        self.gi.end_voxelize();
        let next_phase = self.gi.encode_update(encoder, self.shadow.resource_bind());
        self.shadow.set_gi_phase(next_phase);
        self.pipelines.set_gi_phase(next_phase);
    }

    /// Counts the changes to what the voxels hold.
    pub(super) fn gi_scene_epoch(&self) -> u64 {
        self.scene_gen
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(self.land_epoch())
    }

    /// Rasterise the opaque meshes inside a GI box into its voxels: this
    /// frame's `step` of box `level`, which stands at `placement`.
    ///
    /// In a town that is thousands of draws, so they go into command
    /// buffers of their own, recorded side by side on the frame's threads.
    /// `encoder` so far is closed into `recorded` first, then the buffers
    /// follow in the passes' order, and `encoder` is a new one after them.
    pub(super) fn voxelize_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        recorded: &mut Vec<wgpu::CommandBuffer>,
        sc: Scene<'_>,
        vw: &View,
        (level, step, placement): (usize, VoxelStep, gi::GiPlacement),
    ) {
        /// Draws in one command buffer.
        const PART: usize = 512;
        self.sources_are_current();
        let space = vw.living_in();
        let half = placement.dims.as_vec3() * placement.spacing * 0.5;
        let box_centre = placement.origin + half;
        let near_box = |bounds: Option<Bounds>| {
            bounds.is_none_or(|b| {
                let d = (b.centre - box_centre).abs() - half;
                // Two voxels per probe interval; omit details with
                // diameter below a quarter of one voxel.
                b.radius >= placement.spacing / 16. && d.max(glam::Vec3::ZERO).length() <= b.radius
            })
        };
        // A step may draw a part of what is solid. A thing keeps its part
        // while others come and go between the steps, so none is left out.
        let (part, parts) = match step {
            VoxelStep::Solid { part, parts, .. } => (part, parts),
            _ => (0, 1),
        };
        let in_part = |id: EntityId| id.raw() % parts as u64 == part as u64;
        let meshes = (self.source_opaque.iter().chain(&self.source_terrain))
            .filter(|&&id| in_part(id) && entity_in_space(&self.draw_records, sc, id, space))
            .filter_map(|id| self.gpu_meshes.get(id))
            .filter(|g| near_box(g.bounds))
            .map(VoxelDraw::Mesh);
        let batches = (self.batch_source_opaque.iter())
            .chain(&self.batch_source_terrain)
            .filter(|&&id| in_part(id) && entity_in_space(&self.draw_records, sc, id, space))
            .filter_map(|id| self.gpu_instance_batches.get(id))
            .filter(|b| near_box(b.gpu.bounds))
            .map(VoxelDraw::Batch);
        let solid: Vec<VoxelDraw<'_>> = meshes.chain(batches).collect();
        let leaves: Vec<VoxelDraw<'_>> = solid.iter().copied().filter(|d| d.sways()).collect();
        let voxel_draws = if space == SpaceId::DEFAULT && part == 0 {
            self.land_draws(|b| near_box(Some(b)))
        } else {
            LandDraws::default()
        };
        let new_encoder = |label| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let this = &*self;
        let record = |&(leaves, axis, land, part): &VoxelPass<'_>| -> wgpu::CommandBuffer {
            let mut encoder = new_encoder("gi-voxelize");
            let mut draws = 0;
            let mut pass = this.gi.begin_voxelize(&mut encoder, level, axis);
            if leaves {
                this.gi.use_leaf_voxelizer(&mut pass);
            }
            if land {
                this.gi.use_terrain_voxelizer(&mut pass);
                this.draw_lands(&mut pass, &voxel_draws, false);
                this.gi.use_mesh_voxelizer(&mut pass);
            }
            for draw in part {
                match *draw {
                    VoxelDraw::Mesh(gpu) => submit_mesh_draw(
                        &mut pass,
                        gpu,
                        MeshSubmit::Direct,
                        0..gpu.opaque_index_count as u32,
                        OPAQUE_INDIRECT_OFFSET,
                        &mut draws,
                    ),
                    VoxelDraw::Batch(batch) => submit_batch_draw(
                        &mut pass,
                        batch,
                        None,
                        0..batch.gpu.opaque_index_count as u32,
                        OPAQUE_INDIRECT_OFFSET,
                        &mut draws,
                    ),
                }
            }
            drop(pass);
            encoder.finish()
        };
        // Leaves first, what is solid over them (see `use_leaf_voxelizer`).
        let mut passes: Vec<VoxelPass<'_>> = Vec::new();
        if matches!(step, VoxelStep::Leaves | VoxelStep::All) {
            for axis in 0..3 {
                passes.extend(leaves.chunks(PART).map(|part| (true, axis, false, part)));
            }
        }
        let due = |a: usize| match step {
            VoxelStep::All => true,
            VoxelStep::Solid { axis, .. } => axis == a,
            VoxelStep::Leaves | VoxelStep::Nothing => false,
        };
        for axis in (0..3).filter(|&a| due(a)) {
            if !voxel_draws.is_empty() {
                passes.push((false, axis, true, &[]));
            }
            passes.extend(solid.chunks(PART).map(|part| (false, axis, false, part)));
        }
        let buffers = crate::parallel::gpu::map(&passes, record);
        let before = std::mem::replace(encoder, new_encoder("after-gi-voxelize"));
        recorded.push(before.finish());
        recorded.extend(buffers);
    }
}

/// Something the bounce light's voxels take in.
#[derive(Clone, Copy)]
enum VoxelDraw<'a> {
    Mesh(&'a GpuMesh),
    Batch(&'a GpuInstanceBatch),
}

impl VoxelDraw<'_> {
    fn sways(&self) -> bool {
        match self {
            Self::Mesh(gpu) => gpu.sways,
            Self::Batch(batch) => batch.gpu.sways,
        }
    }
}

/// A pass into the voxels: leaves or solid, its axis, whether the voxel
/// ground is in it, and its draws.
type VoxelPass<'a> = (bool, usize, bool, &'a [VoxelDraw<'a>]);

/// The rectangle (NDC: x0, y0, x1, y1) that `bounds` covers on the screen
/// of `vp`, inside the screen; None when part of it is behind the camera or
/// it covers nothing.
/// A view [`Renderer::doorway_sights`] walks from: its camera, the space
/// it shows, its portal level, the opening it came out of and its frustum.
struct DoorwaySight {
    camera: Camera,
    space: SpaceId,
    level: u8,
    entry: Option<(glam::Vec3, glam::Vec3)>,
    frustum: Frustum,
}

/// Whether the opening of portal `id` lies in `frustum`, or the eye is so
/// close to it that it fills the view.
fn portal_in(frustum: &Frustum, sc: Scene<'_>, id: EntityId, eye: glam::Vec3) -> bool {
    let plane = sc.portal_plane(id).expect("portal surface has a plane");
    if plane.signed_distance(eye) < crate::portal::PORTAL_CLOSE_VIEW_DIST {
        return true;
    }
    let radius =
        (plane.half_width * plane.half_width + plane.half_height * plane.half_height).sqrt();
    frustum.intersects(Bounds {
        centre: plane.center,
        radius,
    })
}

fn screen_rect(vp: glam::Mat4, b: Bounds) -> Option<[f32; 4]> {
    let (lo, hi) = (
        b.centre - glam::Vec3::splat(b.radius),
        b.centre + glam::Vec3::splat(b.radius),
    );
    let mut r = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for i in 0..8 {
        let p = glam::Vec3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        );
        let c = vp * p.extend(1.0);
        if c.w <= 1e-4 {
            return None;
        }
        let (x, y) = (c.x / c.w, c.y / c.w);
        r = [r[0].min(x), r[1].min(y), r[2].max(x), r[3].max(y)];
    }
    let r = [r[0].max(-1.0), r[1].max(-1.0), r[2].min(1.0), r[3].min(1.0)];
    (r[2] > r[0] && r[3] > r[1]).then_some(r)
}

/// A rectangle in shares of the window (x, y from the top left, width,
/// height) as an NDC rectangle (x0, y0, x1, y1).
fn share_rect(r: [f32; 4]) -> [f32; 4] {
    let [x, y, w, h] = r;
    [
        2.0 * x - 1.0,
        1.0 - 2.0 * (y + h),
        2.0 * (x + w) - 1.0,
        1.0 - 2.0 * y,
    ]
}

/// Maps the NDC rectangle `r` onto the whole screen (applied after a
/// view-projection: its frustum is the rectangle's).
fn rect_matrix(r: [f32; 4]) -> glam::Mat4 {
    let (cx, cy) = ((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5);
    let (hx, hy) = ((r[2] - r[0]) * 0.5, (r[3] - r[1]) * 0.5);
    glam::Mat4::from_cols(
        glam::Vec4::new(1.0 / hx, 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, 1.0 / hy, 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, 1.0, 0.0),
        glam::Vec4::new(-cx / hx, -cy / hy, 0.0, 1.0),
    )
}

#[cfg(test)]
mod through_tests {
    use super::*;

    /// A screen view's rectangle (shares of the window from the top left)
    /// narrows its view to the same part of the screen: a character in the
    /// middle of a dialog's pane is seen, one off to the side is not.
    #[test]
    fn a_screen_view_is_culled_to_its_rectangle() {
        assert_eq!(share_rect([0.0, 0.0, 1.0, 1.0]), [-1.0, -1.0, 1.0, 1.0]);
        assert_eq!(share_rect([0.0, 0.0, 0.5, 0.5]), [-1.0, 0.0, 0.0, 1.0]);
        let cam = Camera::look_at((0.0, 1.6, -10.0), (0.0, 1.6, 0.0));
        let vp = cam.view_projection(16.0 / 9.0);
        // The right half of the window, as the dojo's pane in a dialog.
        let f = Frustum::from_view_projection(rect_matrix(share_rect([0.5, 0.1, 0.4, 0.8])) * vp);
        let at = |x: f32| Bounds {
            centre: glam::Vec3::new(x, 1.6, 0.0),
            radius: 0.5,
        };
        let on_screen_x = |x: f32| vp.project_point3(glam::Vec3::new(x, 1.6, 0.0)).x;
        let (right, left) = if on_screen_x(4.0) > 0.0 {
            (4.0, -4.0)
        } else {
            (-4.0, 4.0)
        };
        assert!(f.intersects(at(right)));
        assert!(!f.intersects(at(left)));
    }

    #[test]
    fn a_doorway_view_is_culled_to_the_doorway() {
        let cam = Camera::look_at((0.0, 1.6, -10.0), (0.0, 1.6, 0.0));
        let vp = cam.view_projection(16.0 / 9.0);
        // A 2 x 3 m doorway 10 m ahead covers a small part of the screen.
        let door = Bounds {
            centre: glam::Vec3::new(0.0, 1.5, 0.0),
            radius: 1.8,
        };
        let r = screen_rect(vp, door).expect("in front");
        assert!(r[2] - r[0] < 0.6 && r[3] - r[1] < 0.9, "{r:?}");
        let f = Frustum::from_view_projection(rect_matrix(r) * vp);
        // Straight through it: seen. Off to the side, though in the whole
        // frustum: not.
        let ahead = Bounds {
            centre: glam::Vec3::new(0.0, 1.5, 30.0),
            radius: 0.5,
        };
        let aside = Bounds {
            centre: glam::Vec3::new(14.0, 1.5, 30.0),
            radius: 0.5,
        };
        assert!(Frustum::from_view_projection(vp).intersects(aside));
        assert!(f.intersects(ahead));
        assert!(!f.intersects(aside));
        // Behind the camera: no narrowing.
        let behind = Bounds {
            centre: glam::Vec3::new(0.0, 1.5, -12.0),
            radius: 1.0,
        };
        assert!(screen_rect(vp, behind).is_none());
    }
}

/// Whether one more view through a doorway fits this frame's scene uniform
/// slots: its own three, `later` kept for this level's doorways still to
/// come and `reserved` for the views around it.
/// One doorway whose far side is drawn (see `draw_doorway_view`).
struct DoorwayView<'c> {
    visible: VisiblePortal,
    src_plane: PortalPlane,
    render_cam: &'c Camera,
    stencil_slot: usize,
    level: u8,
    space: SpaceId,
    clip_plane: Option<(glam::Vec3, glam::Vec3)>,
    main_view: bool,
    later: usize,
}

/// One doorway's stand-in (see `draw_doorway_stand_in`).
struct StandIn<'c> {
    id: EntityId,
    render_cam: &'c Camera,
    clip_plane: Option<(glam::Vec3, glam::Vec3)>,
    level: u8,
    share: f32,
    slot: Option<usize>,
    later: usize,
}

pub(super) fn doorway_fits(next_slot: usize, reserved: usize, later: usize) -> bool {
    next_slot + 3 + later + reserved <= pipeline::SCENE_UNIFORM_SLOTS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hall full of doorways seen through doorways: every view takes its
    /// slots in drawing order, the budget is never passed (passing it
    /// panicked), and the near doorways all show before deeper ones.
    #[test]
    fn doorway_views_stay_within_the_slot_budget() {
        fn level(next: &mut usize, reserved: &mut usize, depth: u32, shown: &mut Vec<u32>) {
            *next += 1; // this level's own view
            if depth == 3 {
                return;
            }
            let count = 11;
            for i in 0..count {
                let later = 3 * (count - 1 - i);
                if !doorway_fits(*next, *reserved, later) {
                    continue;
                }
                *next += 1; // stencil
                shown.push(depth + 1);
                *reserved += 1 + later;
                level(next, reserved, depth + 1, shown);
                *reserved -= 1 + later;
                *next += 1; // the way back
                assert!(*next <= pipeline::SCENE_UNIFORM_SLOTS);
            }
        }
        let (mut next, mut reserved, mut shown) = (0, 0, Vec::new());
        level(&mut next, &mut reserved, 0, &mut shown);
        assert!(next <= pipeline::SCENE_UNIFORM_SLOTS);
        assert_eq!(
            shown.iter().filter(|&&d| d == 1).count(),
            11,
            "every near doorway shows"
        );
    }
}
