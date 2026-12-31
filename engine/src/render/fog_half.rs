//! Local fog, marched at half the picture's width and height.
//!
//! A step through fog looks at drifting patches, the shadow maps, the hills'
//! shadow, clouds and lamps, up to 32 times a pixel: a thin haze over the
//! whole of a 4K picture cost more than everything solid in it. Fog has no
//! edges of its own, so a quarter of the pixels is enough. Its only sharp
//! edges are those of what stands in front of it. The scene's depth is
//! therefore thinned out first (`fs_half_depth`), and when the fog is laid
//! over the picture (`fs_fog_over`) each pixel takes the fog of the
//! neighbours that lie as far away as it does.
use super::fx_volumes_gpu::VolumeRaw;
use super::gpu_kit as kit;
use glam::{Mat4, Quat, Vec3, Vec4};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const COLOUR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Both halves of the work: `fs_fog` itself is with the other volumes.
pub(super) const FOG_HALF_WGSL: &str = r#"
// ---- Local fog at half size (render/fog_half.rs) ----
@group(3) @binding(0) var half_fog: texture_2d<f32>;

@vertex fn vs_whole(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
// One depth for four pixels: the nearest and the farthest in turn, like a
// chessboard, so both sides of an edge are found close by.
@fragment fn fs_half_depth(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
  let p = vec2<i32>(at.xy);
  let last = vec2<i32>(view.size) - vec2<i32>(1);
  var near = 0.0;
  var far = 1e9;
  for (var k = 0; k < 4; k++) {
    let d = textureLoad(depth_tex, min(p * 2 + vec2<i32>(k & 1, k >> 1u), last), 0);
    near = max(near, d);
    far = min(far, d);
  }
  return vec4<f32>(select(far, near, ((p.x + p.y) & 1) == 0), 0.0, 0.0, 0.0);
}
@fragment fn fs_fog_over(@builtin(position) at: vec4<f32>) -> FxOut {
  let d = textureLoad(depth_tex, vec2<i32>(at.xy), 0);
  let h = at.xy * 0.5 - vec2<f32>(0.5);
  let base = floor(h);
  let f = h - base;
  let last = vec2<i32>(textureDimensions(half_fog)) - vec2<i32>(1);
  var sum = vec4<f32>(0.0);
  var weights = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2<i32>(k & 1, k >> 1u);
    let p = clamp(vec2<i32>(base) + o, vec2<i32>(0), last);
    let there = textureLoad(half_depth, p, 0).r;
    // Depth is one over the distance: this is the share they lie apart.
    let apart = (there - d) / max(max(there, d), 1e-9);
    let blend = mix(vec2<f32>(1.0) - f, f, vec2<f32>(o));
    let w = blend.x * blend.y / (1e-3 + apart * apart);
    sum += textureLoad(half_fog, p, 0) * w;
    weights += w;
  }
  let fog = sum / weights;
  if (fog.a <= 1e-4) { discard; }
  // Still fog keeps the TAA history (which smooths the march's noise).
  return FxOut(fog, vec4<f32>(0.0));
}
"#;

/// What `FogHalf` draws into, for a picture of `size`.
struct Targets {
    size: (u32, u32),
    depth: wgpu::TextureView,
    colour: wgpu::TextureView,
    depth_bind: wgpu::BindGroup,
    colour_bind: wgpu::BindGroup,
}

/// The half-size buffers and the passes round them.
pub(super) struct FogHalf {
    layout: wgpu::BindGroupLayout,
    depth_pipeline: wgpu::RenderPipeline,
    fog_pipeline: wgpu::RenderPipeline,
    over_pipeline: wgpu::RenderPipeline,
    targets: Option<Targets>,
}

impl FogHalf {
    /// `module` has every volume shader, `over` is what the picture takes.
    pub fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        scene: &wgpu::BindGroupLayout,
        volumes: &wgpu::BindGroupLayout,
        over: &[Option<wgpu::ColorTargetState>],
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("half-fog-layout"),
            entries: &[kit::texture_of(
                0,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::TextureSampleType::Float { filterable: false },
                wgpu::TextureViewDimension::D2,
            )],
        });
        let pipeline = |label, (vs, fs), groups: &[&wgpu::BindGroupLayout], targets: &[_], cull| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let target = |format, blend| {
            Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let laid = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        Self {
            depth_pipeline: pipeline(
                "half-fog-depth",
                ("vs_whole", "fs_half_depth"),
                &[scene, volumes],
                &[target(DEPTH_FORMAT, None)],
                None,
            ),
            // The box's far side: still there with the eye inside.
            fog_pipeline: pipeline(
                "local-fog",
                ("vs_fog", "fs_fog"),
                &[scene, volumes, &layout],
                &[target(COLOUR_FORMAT, laid)],
                Some(wgpu::Face::Front),
            ),
            over_pipeline: pipeline(
                "local-fog-over",
                ("vs_whole", "fs_fog_over"),
                &[scene, volumes, &layout, &layout],
                over,
                None,
            ),
            layout,
            targets: None,
        }
    }

    /// The same for another view: buffers of its own, pipelines shared.
    pub fn beside(&self) -> Self {
        Self {
            layout: self.layout.clone(),
            depth_pipeline: self.depth_pipeline.clone(),
            fog_pipeline: self.fog_pipeline.clone(),
            over_pipeline: self.over_pipeline.clone(),
            targets: None,
        }
    }

    /// Buffers for a picture of `size`, made anew when it changes.
    fn ensure_targets(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            let make = |label, format| {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size.0.div_ceil(2),
                        height: size.1.div_ceil(2),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    }],
                });
                (view, bind)
            };
            let (depth, depth_bind) = make("half-fog-depth", DEPTH_FORMAT);
            let (colour, colour_bind) = make("half-fog", COLOUR_FORMAT);
            self.targets = Some(Targets {
                size,
                depth,
                colour,
                depth_bind,
                colour_bind,
            });
        }
    }

    /// March the first `fogs` rows, inside `rect` of a picture of `size`.
    pub fn march(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        groups: [&wgpu::BindGroup; 2],
        size: (u32, u32),
        rect: [u32; 4],
        fogs: u32,
    ) {
        self.ensure_targets(device, size);
        let targets = self.targets.as_ref().expect("targets made");
        // One pixel more all round: the picture's edge pixels read it.
        let [x, y, w, h] = rect;
        let (left, top) = ((x / 2).saturating_sub(1), (y / 2).saturating_sub(1));
        let right = ((x + w).div_ceil(2) + 1).min(size.0.div_ceil(2));
        let bottom = ((y + h).div_ceil(2) + 1).min(size.1.div_ceil(2));
        let mut pass = |label, view, pipeline, depth: Option<&wgpu::BindGroup>, draw| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            // Exactly half, also of an odd size, so pixels lie where they
            // should.
            let (wide, high) = (size.0 as f32 * 0.5, size.1 as f32 * 0.5);
            pass.set_viewport(0.0, 0.0, wide, high, 0.0, 1.0);
            pass.set_scissor_rect(left, top, right - left, bottom - top);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, groups[0], &[]);
            pass.set_bind_group(1, groups[1], &[]);
            if depth.is_some() {
                pass.set_bind_group(2, depth, &[]);
            }
            let (corners, rows): (u32, u32) = draw;
            pass.draw(0..corners, 0..rows);
        };
        let depth = &self.depth_pipeline;
        pass("half-fog-depth", &targets.depth, depth, None, (3, 1));
        let (fog, there) = (&self.fog_pipeline, Some(&targets.depth_bind));
        pass("local-fog", &targets.colour, fog, there, (36, fogs));
    }

    /// Lay what was marched over the picture. The pass has the volumes'
    /// groups 0 and 1 bound.
    pub fn lay_over(&self, pass: &mut wgpu::RenderPass<'_>) {
        let targets = self.targets.as_ref().expect("fog marched first");
        pass.set_pipeline(&self.over_pipeline);
        pass.set_bind_group(2, &targets.depth_bind, &[]);
        pass.set_bind_group(3, &targets.colour_bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// The pixels of a picture of `size` that any of the fogs may cover, as
/// x, y, width and height. None: no fog is in view.
pub(super) fn covered(fogs: &[VolumeRaw], view_proj: Mat4, size: (u32, u32)) -> Option<[u32; 4]> {
    let (mut low, mut high) = ([f32::MAX; 2], [f32::MIN; 2]);
    let full = [size.0 as f32, size.1 as f32];
    for fog in fogs {
        let [x, y, z, yaw] = fog.center_radius;
        let half = Vec3::from_slice(&fog.axis_half) * 1.02;
        let turn = Quat::from_rotation_y(yaw);
        let corners: [_; 8] = std::array::from_fn(|k| {
            let sign = |bit: usize| if k >> bit & 1 == 1 { 1.0 } else { -1.0 };
            let corner = Vec3::new(sign(0), sign(1), sign(2)) * half;
            view_proj * (Vec3::new(x, y, z) + turn * corner).extend(1.0)
        });
        // All of it past one side of the view, or behind the eye.
        let past = |side: fn(&Vec4) -> bool| corners.iter().all(side);
        if past(|c| c.w <= 0.0)
            || past(|c| c.x > c.w)
            || past(|c| c.x < -c.w)
            || past(|c| c.y > c.w)
            || past(|c| c.y < -c.w)
        {
            continue;
        }
        if corners.iter().any(|c| c.w <= 0.01) {
            return Some([0, 0, size.0, size.1]);
        }
        let mut own = ([f32::MAX; 2], [f32::MIN; 2]);
        for c in corners {
            let at = [
                (c.x / c.w * 0.5 + 0.5) * full[0],
                (0.5 - c.y / c.w * 0.5) * full[1],
            ];
            for i in 0..2 {
                own.0[i] = own.0[i].min(at[i].clamp(0.0, full[i]));
                own.1[i] = own.1[i].max(at[i].clamp(0.0, full[i]));
            }
        }
        if (0..2).all(|i| own.1[i] > own.0[i]) {
            for i in 0..2 {
                low[i] = low[i].min(own.0[i]);
                high[i] = high[i].max(own.1[i]);
            }
        }
    }
    let [x, y] = low.map(|v| v.floor() as u32);
    let [right, bottom] = high.map(|v| v.ceil() as u32);
    (high[0] > low[0]).then(|| [x, y, right - x, bottom - y])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local_fog::LocalFog;
    use crate::render::fx_volumes_gpu::fog_raw;
    use glam::camera::rh::view::look_at_mat4;

    #[test]
    fn only_the_pixels_a_fog_covers_are_marched() {
        let size = (1000, 500);
        let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 2.0, 0.1);
        let look = |at: Vec3| proj * look_at_mat4(Vec3::ZERO, at, Vec3::Y);
        let fog = fog_raw(
            &LocalFog::haze((0.0, 0.0, 50.0), (10.0, 10.0, 10.0)).yaw(45.0),
            0.0,
        );
        let ahead = covered(&[fog], look(Vec3::Z), size).unwrap();
        let [x, y, w, h] = ahead;
        assert!(
            x > 350 && x + w < 650 && y > 150 && y + h < 350,
            "{ahead:?}"
        );
        assert!(x < 450 && x + w > 550, "it is turned, so wider: {ahead:?}");
        assert_eq!(covered(&[fog], look(Vec3::NEG_Z), size), None, "behind");
        assert_eq!(covered(&[fog], look(Vec3::X), size), None, "to the side");
        let round = fog_raw(&LocalFog::haze(Vec3::ZERO, (40.0, 9.0, 40.0)), 0.0);
        let inside = covered(&[fog, round], look(Vec3::Z), size);
        assert_eq!(inside, Some([0, 0, 1000, 500]), "the eye stands in it");
    }
}
