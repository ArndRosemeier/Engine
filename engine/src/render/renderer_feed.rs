//! The live picture of a camera feed (`World::set_camera_feed`): a second
//! view of the world into a texture, drawn before the main view.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::mega_instance::Detail;
use super::*;
use crate::changed_texels;
use crate::world::CameraFeed;

/// Less than this from its middle to its edge, in pixels of the picture, and
/// a thing is left out: the picture is small.
const SPECK_PX: f32 = 1.5;
/// How many times finer the main view must be for a feed to draw the next
/// coarser level of everything that has one.
const COARSER_FROM: f32 = 1.5;

/// How many pixels a small angle in the middle of a picture covers.
fn px_per_rad(height: u32, fov_y_deg: f32) -> f32 {
    height as f32 * 0.5 / (fov_y_deg.to_radians() * 0.5).tan()
}

/// What a feed draws into before its finished picture goes to the texture
/// that things in the world show (one of them may be in the feed's view).
pub(super) struct FeedTargets {
    size: [u32; 2],
    /// Multisampled when the scene is; then `scene` is what it resolves to.
    many: Option<wgpu::TextureView>,
    scene: wgpu::Texture,
    scene_view: wgpu::TextureView,
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    /// Of a smooth feed: what makes its picture out of the larger scene.
    shrink: Option<feed_smooth::FeedShrink>,
}

fn target(
    device: &wgpu::Device,
    label: &str,
    [width, height]: [u32; 2],
    format: wgpu::TextureFormat,
    samples: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

/// The texture a feed's picture ends in: the scene's own light, black first.
pub(super) fn feed_texture(device: &wgpu::Device, size: [u32; 2]) -> terrain_pipeline::GpuTexture {
    // wgpu hands out textures cleared to 0.
    let usage = wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT;
    let texture = target(device, "feed-picture", size, HDR_FORMAT, 1, usage);
    terrain_pipeline::GpuTexture {
        view: texture.create_view(&Default::default()),
        texture,
        width: size[0],
        height: size[1],
    }
}

impl FeedTargets {
    fn new(device: &wgpu::Device, size: [u32; 2], smooth: bool) -> Self {
        let samples = stencil::scene_samples();
        let drawn = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let copied = drawn | wgpu::TextureUsages::COPY_SRC;
        let scene = target(device, "feed-scene", size, HDR_FORMAT, 1, copied);
        let depth = target(device, "feed-depth", size, depth_format(), samples, drawn);
        let many = (samples > 1)
            .then(|| target(device, "feed-scene-many", size, HDR_FORMAT, samples, drawn));
        Self {
            size,
            many: many.map(|t| t.create_view(&Default::default())),
            scene_view: scene.create_view(&Default::default()),
            scene,
            depth_view: depth.create_view(&Default::default()),
            depth,
            shrink: smooth.then(|| feed_smooth::FeedShrink::new(device)),
        }
    }
}

impl Renderer {
    /// What the frame's feed sees, for what the sync phase decides by sight
    /// (which water there is to draw).
    pub(super) fn feed_frustum(&self, vw: &View) -> Option<Frustum> {
        let feed = vw.camera_feed()?;
        let picture = self.gpu_textures.get(&feed.picture)?;
        let camera = feed.camera(vw.scene_camera().far());
        let aspect = picture.width as f32 / picture.height as f32;
        let seen = Frustum::from_view_projection(camera.view_projection(aspect));
        Some(seen.over(vw.land_curve(), camera.eye()))
    }

    /// Something that shows the feed's picture is in the main view.
    fn feed_is_seen(&self, sc: Scene<'_>, feed: &CameraFeed) -> bool {
        let shows = |(id, record): (&EntityId, &DrawRecord)| {
            record.albedo == Some(feed.picture)
                && !sc.not_drawn(*id)
                && (self.gpu_meshes.get(id))
                    .and_then(|g| g.bounds)
                    .is_some_and(|b| {
                        let near = b.centre.distance(self.view_eye) < 500.0;
                        self.frustum.intersects(b)
                            && (!near || self.frustum.shows_box_near(b.space))
                    })
        };
        self.draw_records.iter().any(shows)
    }

    /// Draw this frame's feed, before the main view collects what it draws.
    pub(super) fn encode_feed(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        sc: Scene<'_>,
        vw: &View,
    ) {
        let Some(feed) = vw.camera_feed().copied() else {
            self.feed_targets = None;
            return;
        };
        let due = self.frame_no.is_multiple_of(u64::from(feed.every));
        if !due || !self.feed_is_seen(sc, &feed) {
            return;
        }
        let Some(picture) = self.gpu_textures.get(&feed.picture) else {
            return; // not on the card yet
        };
        let times = if feed.smooth { 2 } else { 1 };
        let size = [picture.width * times, picture.height * times];
        let (picture, picture_view) = (picture.texture.clone(), picture.view.clone());
        let targets = self
            .feed_targets
            .take()
            .filter(|t| t.size == size && t.shrink.is_some() == feed.smooth)
            .unwrap_or_else(|| FeedTargets::new(&self.device, size, feed.smooth));

        let saved = (self.frustum, self.view_eye, self.scene_view_proj);
        let saved_jitter = std::mem::replace(&mut self.taa_jitter, glam::Vec2::ZERO);
        let aspect = size[0] as f32 / size[1] as f32;
        self.view_aspect = Some(aspect);
        let camera = feed.camera(vw.scene_camera().far());
        let slot = self.write_scene_uniforms(vw, &camera, None, SceneUniformTarget::Feed(size[1]));
        let px_per_rad_main = px_per_rad(self.scene_size().1, vw.scene_camera().fov_y_degrees());
        let px_per_rad = px_per_rad(size[1], feed.fov_y_deg);
        // The levels of detail were chosen for the main view. A picture of
        // far fewer pixels shows no difference from the next ones, which
        // take a small part of the triangles.
        let detail = if px_per_rad / times as f32 * COARSER_FROM < px_per_rad_main {
            Detail::Coarser
        } else {
            Detail::Main
        };
        self.frustum =
            (self.frustum).without_specks(camera.eye(), SPECK_PX * times as f32 / px_per_rad);
        let live = vw.living_in();
        self.collect_draws(sc, live, true, false, self.mega_active);
        let frustum = self.frustum;
        // Instanced props in a few multi-draws, as in the main view: a town
        // has thousands of kinds, and a draw each costs more than the rest.
        if let Some(mega) = self.mega_instances.as_mut().filter(|_| self.mega_active) {
            mega.put_aside(&self.device, encoder);
            self.dispatch_mega_instances(encoder, &frustum, None, false, detail);
        }
        let cull = self.select_culls(&frustum);
        self.dispatch_instance_cull(encoder, &frustum, &cull.ids, CullView::Main, None, None);
        self.prepare_opaque_bundles(OpaqueTarget::Feed, sc, live, &cull, slot);

        let clear = vw.clear_color().to_vec3().as_dvec3();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("camera-feed"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: targets.many.as_ref().unwrap_or(&targets.scene_view),
                    resolve_target: targets.many.as_ref().map(|_| &targets.scene_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: clear.x,
                            g: clear.y,
                            b: clear.z,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(DEPTH_CLEAR),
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
            let view = PortalLevelView {
                clip_plane: None,
                draw_environment: sc.space_draws_environment(live),
                use_cull: true,
                feed: true,
            };
            let scene = ScenePass {
                portal_mask: false,
                uniform_slot: slot,
            };
            self.draw_space_scene(&mut pass, sc, vw, live, &cull, view, scene);
            self.mark_scene(&mut pass, Timed::Feed, SceneMark::Portals);
            self.draw_space_see_through(&mut pass, sc, live, &cull, view, scene);
        }
        self.water_gpu.encode(
            &self.device,
            &self.queue,
            encoder,
            &targets.depth,
            water_gpu::WaterFrame {
                scene_view: &targets.scene_view,
                scene_texture: &targets.scene,
                late: None,
                scene_bind: self.pipelines.scene_bind_group(slot),
                view_proj: self.scene_view_proj,
                second: Some(frustum),
            },
        );
        if let Some(globe) = self.globe.as_mut().filter(|_| vw.globe().is_some()) {
            let (scene, depth) = (&targets.scene_view, &targets.depth);
            globe.draw_clouds(&self.device, encoder, scene, depth, slot);
        }
        match &targets.shrink {
            Some(shrink) => {
                shrink.encode(&self.device, encoder, &targets.scene_view, &picture_view)
            }
            None => encoder.copy_texture_to_texture(
                targets.scene.as_image_copy(),
                picture.as_image_copy(),
                picture.size(),
            ),
        }
        if let Some(mega) = self.mega_instances.as_ref().filter(|_| self.mega_active) {
            mega.give_back(encoder);
        }
        // What the smoothing over time kept of the last picture is old.
        self.new_pictures.insert(feed.picture, changed_texels::ALL);
        self.feed_targets = Some(targets);
        self.view_aspect = None;
        self.taa_jitter = saved_jitter;
        (self.frustum, self.view_eye, self.scene_view_proj) = saved;
    }
}
