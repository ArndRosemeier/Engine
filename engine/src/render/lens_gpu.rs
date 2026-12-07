//! Depth of field and motion blur on the GPU (see `crate::lens`): full-screen
//! passes on the finished HDR frame after TAA, reading the scene depth and
//! the motion vectors. Each effect reads one target and writes the other;
//! when only one runs, its result is copied back into the frame.

use glam::{Mat4, Vec3};

use super::postprocess::HDR_FORMAT;
use crate::lens::{DepthOfField, MotionBlur};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LensUniform {
    inv_vp: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
    eye: [f32; 4],
    /// Focus (m; < 0 = the screen centre), sharp range, falloff, max blur px.
    dof: [f32; 4],
    /// Near side blurs (1/0).
    dof2: [f32; 4],
    /// Shutter, max streak px, camera blur (1/0), own motion vectors (1/0).
    blur: [f32; 4],
}

const SHADER: &str = r#"
struct Lens {
    inv_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    eye: vec4<f32>,
    dof: vec4<f32>,
    dof2: vec4<f32>,
    blur: vec4<f32>,
};
@group(0) @binding(0) var color_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: DEPTH_TYPE;
@group(0) @binding(2) var motion_tex: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<uniform> l: Lens;

struct VOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VOut {
    let pos = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut;
    o.clip = vec4(pos[i], 0.0, 1.0);
    o.uv = pos[i] * vec2(0.5, -0.5) + vec2(0.5);
    return o;
}

fn scene_px(uv: vec2<f32>) -> vec2<i32> {
    let size = vec2<i32>(textureDimensions(depth_tex));
    return clamp(vec2<i32>(uv * vec2<f32>(size)), vec2<i32>(0), size - 1);
}

fn ndc_of(uv: vec2<f32>) -> vec2<f32> {
    return (uv - vec2<f32>(0.5)) * vec2<f32>(2.0, -2.0);
}

// Distance from the eye to the surface seen at `uv` (sky: very far).
fn distance_at(uv: vec2<f32>) -> f32 {
    let d = textureLoad(depth_tex, scene_px(uv), 0);
    let w = l.inv_vp * vec4<f32>(ndc_of(uv), d, 1.0);
    if d <= 0.0 || abs(w.w) < 1e-7 {
        return 1e6;
    }
    return length(w.xyz / w.w - l.eye.xyz);
}

fn focus_m() -> f32 {
    if l.dof.x > 0.0 {
        return l.dof.x;
    }
    return distance_at(vec2<f32>(0.5));
}

// Blur radius in pixels of a surface at distance `d`.
fn coc(d: f32, focus: f32) -> f32 {
    if l.dof2.x < 0.5 && d < focus {
        return 0.0;
    }
    let past = abs(d - focus) - l.dof.y;
    return clamp(past / l.dof.z, 0.0, 1.0) * l.dof.w;
}

const TAPS: i32 = 32;

@fragment
fn fs_dof(i: VOut) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(color_tex));
    let uv = i.clip.xy / size;
    let focus = focus_m();
    let d0 = distance_at(uv);
    let c0 = coc(d0, focus);
    var sum = textureSampleLevel(color_tex, lin, uv, 0.0).rgb;
    var wsum = 1.0;
    // A golden-angle disk out to the largest blur: a tap counts where its
    // own blur reaches this pixel. Behind this pixel a tap reaches no
    // farther than this pixel's blur, so a soft background never spills
    // over a sharp thing in front of it.
    for (var k = 0; k < TAPS; k++) {
        let r = sqrt((f32(k) + 0.5) / f32(TAPS)) * l.dof.w;
        let a = f32(k) * 2.39996323;
        let o = vec2<f32>(cos(a), sin(a)) * r;
        let tuv = uv + o / size;
        let d = distance_at(tuv);
        var reach = coc(d, focus);
        if d > d0 {
            reach = min(reach, c0);
        }
        let w = clamp(reach - r + 1.0, 0.0, 1.0);
        sum += textureSampleLevel(color_tex, lin, tuv, 0.0).rgb * w;
        wsum += w;
    }
    return vec4<f32>(sum / wsum, 1.0);
}

@fragment
fn fs_blur(i: VOut) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(color_tex));
    let uv = i.clip.xy / size;
    let center = textureSampleLevel(color_tex, lin, uv, 0.0);
    // How far this pixel's surface moved on screen since the last frame.
    var v = vec2<f32>(0.0);
    let m = textureLoad(motion_tex, scene_px(uv), 0).xy;
    if l.blur.w > 0.5 && m.x < 500.0 {
        v = m;
    } else if l.blur.z > 0.5 {
        let d = textureLoad(depth_tex, scene_px(uv), 0);
        let prev = l.prev_vp * (l.inv_vp * vec4<f32>(ndc_of(uv), d, 1.0));
        if abs(prev.w) > 1e-7 {
            v = uv - ((prev.xy / prev.w) * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5));
        }
    }
    var px = v * size * l.blur.x;
    let len = length(px);
    if len < 0.5 {
        return center;
    }
    if len > l.blur.y {
        px *= l.blur.y / len;
    }
    let step = px / size;
    var sum = vec3<f32>(0.0);
    let n = 12;
    for (var k = 0; k < n; k++) {
        let t = (f32(k) + 0.5) / f32(n) - 0.5;
        sum += textureSampleLevel(color_tex, lin, uv - step * t, 0.0).rgb;
    }
    return vec4<f32>(sum / f32(n), 1.0);
}
"#;

fn source(multisampled: bool) -> String {
    SHADER.replace(
        "DEPTH_TYPE",
        if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        },
    )
}

pub struct LensGpu {
    layout: wgpu::BindGroupLayout,
    dof: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    /// The second target, the frame's size.
    spare: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// Last frame's unjittered view-projection, for the camera's blur.
    prev_vp: Option<Mat4>,
}

impl LensGpu {
    pub fn new(device: &wgpu::Device, depth_samples: u32) -> Self {
        let multisampled = depth_samples > 1;
        let texture = |binding, sample_type, multisampled| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lens-layout"),
            entries: &[
                texture(
                    0,
                    wgpu::TextureSampleType::Float { filterable: true },
                    false,
                ),
                texture(1, wgpu::TextureSampleType::Depth, multisampled),
                texture(
                    2,
                    wgpu::TextureSampleType::Float { filterable: false },
                    false,
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lens"),
            source: wgpu::ShaderSource::Wgsl(source(multisampled).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lens-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let make = |label: &str, entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lens-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens-uniform"),
            size: std::mem::size_of::<LensUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            layout,
            dof: make("lens-dof", "fs_dof"),
            blur: make("lens-blur", "fs_blur"),
            sampler,
            uniform,
            spare: None,
            prev_vp: None,
        }
    }

    /// Neither effect is on: forget the last camera.
    pub fn idle(&mut self) {
        self.prev_vp = None;
    }

    /// Blur `frame` (the HDR frame after TAA) in place. `vp` is this frame's
    /// unjittered view-projection, `eye` the camera; `own_motion`: the
    /// motion target holds this frame's motion vectors (TAA on).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Texture,
        depth: &wgpu::Texture,
        motion: &wgpu::TextureView,
        (vp, eye): (Mat4, Vec3),
        (dof, blur): (Option<DepthOfField>, Option<MotionBlur>),
        own_motion: bool,
    ) {
        let prev_vp = self.prev_vp.replace(vp).unwrap_or(vp);
        let (w, h) = (frame.width(), frame.height());
        let scale = h as f32 / 1080.0;
        let dof_v = dof.unwrap_or_default();
        let blur_v = blur.unwrap_or_default();
        let params = LensUniform {
            inv_vp: vp.inverse().to_cols_array_2d(),
            prev_vp: prev_vp.to_cols_array_2d(),
            eye: [eye.x, eye.y, eye.z, 0.0],
            dof: [
                dof_v.focus_m.unwrap_or(-1.0),
                dof_v.range_m,
                dof_v.falloff_m,
                (dof_v.max_blur_px * scale).min(48.0),
            ],
            dof2: [dof_v.near as u32 as f32, 0.0, 0.0, 0.0],
            blur: [
                blur_v.shutter,
                blur_v.max_px * scale,
                blur_v.camera as u32 as f32,
                own_motion as u32 as f32,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        if self
            .spare
            .as_ref()
            .is_none_or(|(t, _)| t.width() != w || t.height() != h)
        {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("lens-spare"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            self.spare = Some((texture, view));
        }
        let Some((spare_tex, spare)) = &self.spare else {
            return;
        };
        let frame_view = frame.create_view(&Default::default());
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor {
            label: Some("lens-depth"),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let bind = |source: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lens-bind"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(motion),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.uniform.as_entire_binding(),
                    },
                ],
            })
        };
        let run = |encoder: &mut wgpu::CommandEncoder,
                   pipeline: &wgpu::RenderPipeline,
                   from: &wgpu::TextureView,
                   to: &wgpu::TextureView| {
            let group = bind(from);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lens-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: to,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        };
        match (dof.is_some(), blur.is_some()) {
            (true, true) => {
                run(encoder, &self.dof, &frame_view, spare);
                run(encoder, &self.blur, spare, &frame_view);
            }
            (one_dof, one_blur) if one_dof || one_blur => {
                let pipeline = if one_dof { &self.dof } else { &self.blur };
                run(encoder, pipeline, &frame_view, spare);
                encoder.copy_texture_to_texture(
                    spare_tex.as_image_copy(),
                    frame.as_image_copy(),
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "full"]
    fn the_lens_shader_is_valid_wgsl() {
        for ms in [false, true] {
            crate::render::assert_valid_wgsl(&super::source(ms));
        }
    }
}
