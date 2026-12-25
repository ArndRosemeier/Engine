//! Spell effects of a screen view's space (`World::set_screen_view`): their
//! volumes, lines and body looks drawn with the view's camera, inside its rectangle.
//!
//! The view's meshes, bodies and particles come through its doorway like
//! any far side; volumes and lines are passes of their own after the
//! scene, so a screen view keeps a second set of them, fed with the effects
//! of its space and drawn after the main ones with the view's camera, cut
//! to the rectangle. The main set then leaves that space's effects out.

use super::*;

/// The second set of effect passes, made when a screen view first shows.
pub(super) struct ScreenViewFx {
    volumes: fx_volumes_gpu::FxVolumeGpu,
    lines: fx_lines_gpu::FxLinesGpu,
}

impl Renderer {
    /// Take this frame's volumes, lines and liquids from the world: the
    /// screen view's space to the view's set, every other to the main one.
    pub(super) fn sync_fx_volumes_and_lines(&mut self, world: &World, vw: &View) {
        let shown = vw.screen_view().map(|v| v.space);
        // A screen view of the live space draws its effects in both.
        let apart = shown.filter(|s| *s != vw.living_in());
        let main = move |s: SpaceId| Some(s) != apart;
        self.fx_lines.sync(world.fx_lines().visible(main));
        self.fx_volumes.sync(
            world
                .fx_volumes()
                .visible(main)
                .map(|(id, v)| (id.raw(), *v)),
            vw.time(),
        );
        self.fx_volumes
            .sync_liquids(world.fx_liquids().visible(main));
        self.fx_volumes.sync_plumes(plumes_of(world, main));
        let Some(space) = shown else {
            if let Some(fx) = self.screen_view_fx.as_mut() {
                fx.lines.sync(std::iter::empty());
                fx.volumes.sync(std::iter::empty(), vw.time());
                fx.volumes.sync_liquids(std::iter::empty());
                fx.volumes.sync_plumes(std::iter::empty());
            }
            return;
        };
        if self.screen_view_fx.is_none() {
            self.screen_view_fx = Some(ScreenViewFx {
                volumes: fx_volumes_gpu::FxVolumeGpu::new(
                    &self.device,
                    HDR_FORMAT,
                    &self.pipelines.bind_layout,
                    &self.pipelines.albedo_layout,
                    &self.depth_texture,
                ),
                lines: fx_lines_gpu::FxLinesGpu::new(
                    &self.device,
                    HDR_FORMAT,
                    &self.pipelines.bind_layout,
                    &self.depth_texture,
                    self.fx_lines.seals.clone(),
                ),
            });
        }
        let fx = self.screen_view_fx.as_mut().expect("made above");
        let only = move |s: SpaceId| s == space;
        fx.lines.sync(world.fx_lines().visible(only));
        fx.volumes.sync(
            world
                .fx_volumes()
                .visible(only)
                .map(|(id, v)| (id.raw(), *v)),
            vw.time(),
        );
        fx.volumes.sync_liquids(world.fx_liquids().visible(only));
        fx.volumes.sync_plumes(plumes_of(world, only));
    }

    /// The scene's targets changed size: the view's set reads the new depth.
    pub(super) fn screen_view_fx_depth(&mut self) {
        if let Some(fx) = self.screen_view_fx.as_mut() {
            fx.volumes.set_depth(&self.depth_texture);
            fx.lines.set_depth(&self.depth_texture);
        }
    }

    /// Draw the screen view's volumes and lines with its camera, inside its
    /// rectangle of the scene target. True when anything was drawn.
    pub(super) fn encode_screen_view_fx(
        &mut self,
        sc: Scene<'_>,
        vw: &View,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        scene_texture: &wgpu::Texture,
    ) -> bool {
        let Some(rect) = vw.screen_view().map(|v| v.rect) else {
            return false;
        };
        // Drawn as its far side was, oblique near plane and all: the depth
        // the effects test against is that pass's.
        let Some((camera, clip)) = self.screen_view_drawn.take() else {
            return false;
        };
        let aspect = self
            .view_aspect
            .unwrap_or(self.config.width as f32 / self.config.height.max(1) as f32);
        let projected = match clip {
            Some((point, normal)) => {
                crate::portal::oblique_view_projection(&camera, aspect, point, normal)
            }
            None => camera.view_projection(aspect),
        };
        let view_proj = taa::jittered(projected, self.taa_jitter);
        // Body looks on the bodies the view sees.
        let seen = Frustum::from_view_projection(view_proj).over(vw.land_curve(), camera.eye());
        let looks: Vec<_> = sc
            .body_fx()
            .iter()
            .filter(|fx| {
                let gpu = self.gpu_skinned.get(&fx.entity).filter(|g| g.is_posed());
                gpu.is_some_and(|g| seen.intersects(g.bounds))
            })
            .map(|fx| (fx.entity, fx_volumes_gpu::BodyRaw::of(fx)))
            .collect();
        let busy = self
            .screen_view_fx
            .as_ref()
            .is_some_and(|fx| fx.volumes.active() || fx.lines.has_rows());
        if (!busy && looks.is_empty())
            || self.next_scene_uniform_slot >= pipeline::SCENE_UNIFORM_SLOTS
        {
            return false;
        }
        let (w, h) = (scene_texture.width(), scene_texture.height());
        let Some(scissor) = scissor_of(rect, w, h) else {
            return false;
        };
        // The view's own scene uniforms; the frame's culling state stays
        // the main camera's.
        let kept = (self.frustum, self.view_eye, self.scene_view_proj);
        let slot = self.write_scene_uniforms(vw, &camera, clip, SceneUniformTarget::Portal);
        (self.frustum, self.view_eye, self.scene_view_proj) = kept;
        let projection = camera.projection_matrix(aspect);
        let eye = camera.eye();
        let scene = self.pipelines.scene_bind_group(slot);
        let reactive = self.taa.reactive_view();
        let bodies: Vec<_> = looks
            .iter()
            .filter_map(|(e, raw)| Some((self.gpu_skinned.get(e)?, *raw)))
            .collect();
        let Some(fx) = self.screen_view_fx.as_mut() else {
            return false;
        };
        fx.volumes.scissor = Some(scissor);
        fx.lines.scissor = Some(scissor);
        let drew_bodies = fx.volumes.encode_bodies(
            &self.device,
            &self.queue,
            encoder,
            scene_view,
            scene_texture,
            scene,
            reactive,
            view_proj,
            eye,
            &bodies,
        );
        let drew_volumes = fx.volumes.encode(
            &self.device,
            &self.queue,
            encoder,
            scene_view,
            scene_texture,
            reactive,
            scene,
            view_proj,
            eye,
        );
        let drew_lines = fx.lines.encode(
            &self.device,
            &self.queue,
            encoder,
            scene_view,
            reactive,
            scene,
            (w, h),
            view_proj,
            projection,
            eye,
        );
        drew_bodies || drew_volumes || drew_lines
    }
}

impl Renderer {
    /// Right after the world pass: the screen view's effects against its far
    /// side's depth (kept by `stencil_decr_keep_depth`), then the opening's
    /// own depth written back, so what is drawn later in the live space
    /// (water, its effects) stays behind the window. True when an effect
    /// was drawn.
    pub(super) fn encode_screen_view(
        &mut self,
        sc: Scene<'_>,
        vw: &View,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        let Some(opening) = vw.screen_view().map(|v| v.opening) else {
            return false;
        };
        if !self.gpu_meshes.contains_key(&opening) {
            return false;
        }
        let (scene_view, scene_texture) = self.postprocess.scene_target();
        let (scene_view, scene_texture) = (scene_view.clone(), scene_texture.clone());
        let drew = self.encode_screen_view_fx(sc, vw, encoder, &scene_view, &scene_texture);
        let (color, _) = self.postprocess.scene_attachment();
        let depth = self.depth_view.clone();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("screen-view-depth-back"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: stencil::has_stencil().then_some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.portal.depth_back);
        pass.set_bind_group(
            0,
            self.pipelines.scene_bind_group(self.main_uniform_slot),
            &[],
        );
        self.draw_portal_mesh(&mut pass, opening);
        drop(pass);
        drew
    }
}

/// A rectangle in shares of the window as pixels of a `w` x `h` target,
/// clamped to it; `None` when nothing of it is left.
fn scissor_of(rect: [f32; 4], w: u32, h: u32) -> Option<[u32; 4]> {
    let (fw, fh) = (w as f32, h as f32);
    let x0 = (rect[0] * fw).floor().clamp(0.0, fw) as u32;
    let y0 = (rect[1] * fh).floor().clamp(0.0, fh) as u32;
    let x1 = ((rect[0] + rect[2]) * fw).ceil().clamp(0.0, fw) as u32;
    let y1 = ((rect[1] + rect[3]) * fh).ceil().clamp(0.0, fh) as u32;
    (x1 > x0 && y1 > y0).then(|| [x0, y0, x1 - x0, y1 - y0])
}

/// The plumes in the spaces `show` accepts.
fn plumes_of(
    world: &World,
    show: impl Fn(SpaceId) -> bool + 'static,
) -> impl Iterator<Item = (u64, crate::plumes::Plume)> + '_ {
    (world.plumes_shown())
        .filter(move |(_, _, s)| show(*s))
        .map(|(id, p, _)| (id.raw(), p))
}

#[cfg(test)]
mod tests {
    use super::scissor_of;

    #[test]
    fn a_screen_views_rectangle_becomes_pixels_within_the_target() {
        assert_eq!(
            scissor_of([0.5, 0.25, 0.5, 0.5], 200, 100),
            Some([100, 25, 100, 50])
        );
        assert_eq!(
            scissor_of([0.9, 0.0, 0.5, 1.0], 100, 100),
            Some([90, 0, 10, 100])
        );
        assert_eq!(scissor_of([1.0, 0.0, 0.0, 1.0], 100, 100), None);
    }
}
