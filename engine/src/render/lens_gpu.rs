//! Depth of field and motion blur on the GPU (see `crate::lens`): full-screen
//! passes on the finished HDR frame after TAA, reading the scene depth and
//! the motion vectors. Each effect reads one target and writes the other;
//! when only one runs, its result is copied back into the frame.

use crate::render::gpu_kit as kit;
use glam::{Mat4, Vec3};

use super::postprocess::HDR_FORMAT;
use crate::lens::{DepthOfField, MotionBlur, Painted};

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
    /// Amount, stroke (share of the height), wash share.
    painted: [f32; 4],
    wash: [f32; 4],
}

const SHADER: &str = r#"
struct Lens {
    inv_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    eye: vec4<f32>,
    dof: vec4<f32>,
    dof2: vec4<f32>,
    blur: vec4<f32>,
    painted: vec4<f32>,
    wash: vec4<f32>,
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

// The motif of the brush is the frame itself, in heights of the view.
fn brush_source(p: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(color_tex));
    let c = textureSampleLevel(color_tex, lin, p * vec2<f32>(size.y / size.x, 1.0), 0.0).rgb;
    // One spark must not become a stroke of fire.
    return min(c, vec3<f32>(12.0));
}

@fragment
fn fs_painted(i: VOut) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(color_tex));
    let bare = textureSampleLevel(color_tex, lin, i.clip.xy / size, 0.0).rgb;
    let paint = brush(i.clip.xy / size.y, l.painted.y, 0.0, 0.0);
    let shine = dot(paint.lean, normalize(vec2<f32>(-0.5, -0.8)));
    var c = paint.color * (1.0 + 0.22 * shine);
    let toned = l.wash.rgb * (brush_luma(c) / max(brush_luma(l.wash.rgb), 1e-4));
    c = mix(c, toned, l.painted.z);
    // A stroke goes as a whole.
    let left = smoothstep(paint.id - 0.06, paint.id, l.painted.x * 1.06 - 0.06);
    return vec4<f32>(mix(bare, max(c, vec3<f32>(0.0)), select(left, 1.0, l.painted.x >= 1.0)), 1.0);
}
"#;

fn source(multisampled: bool) -> String {
    [crate::brush::BRUSH_WGSL, SHADER].concat().replace(
        "DEPTH_TYPE",
        if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        },
    )
}

/// Which HDR texture `LensGpu::encode` reads from (used as a cache key for
/// its bind groups, cleared on resize).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LensSource {
    Scene,
    TaaHistory(usize),
    Spare(usize),
}

pub struct LensGpu {
    layout: wgpu::BindGroupLayout,
    dof: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    painted: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    /// Two lazy window-sized targets: `spare[0]` for a single pass (or pass 1
    /// of DOF+blur), `spare[1]` for pass 2 (or standalone RCAS input before
    /// lens). Returning the finished spare view avoids copying back to the
    /// TAA history or scene target.
    spare: [Option<(wgpu::Texture, wgpu::TextureView)>; 2],
    spare_size: (u32, u32),
    /// Cached depth-only view of the scene depth texture (cleared on resize).
    depth_view: Option<wgpu::TextureView>,
    /// Cached bind groups keyed by [`LensSource`] (cleared on resize).
    binds: crate::fast_map::HashMap<LensSource, wgpu::BindGroup>,
    /// Generation bumped whenever `spare` textures are recreated or dropped.
    generation: u64,
    /// Last frame's unjittered view-projection, for the camera's blur.
    prev_vp: Option<Mat4>,
    /// This frame's world in the last one's.
    carried: Mat4,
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
                kit::sampler(
                    3,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::SamplerBindingType::Filtering,
                ),
                kit::uniform(4, wgpu::ShaderStages::FRAGMENT),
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
            painted: make("lens-painted", "fs_painted"),
            sampler,
            uniform,
            spare: [None, None],
            spare_size: (0, 0),
            depth_view: None,
            binds: crate::fast_map::HashMap::default(),
            generation: 0,
            prev_vp: None,
            carried: Mat4::IDENTITY,
        }
    }

    /// Drop cached views, bind groups and spare targets after a resize.
    pub fn resize(&mut self) {
        self.spare = [None, None];
        self.spare_size = (0, 0);
        self.depth_view = None;
        self.binds.clear();
        self.generation = self.generation.wrapping_add(1);
    }

    /// Monotonic generation bumped whenever spare textures change.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Ensure spare target `slot` (`0` or `1`) exists at `(w, h)` and return
    /// its texture view.
    pub fn ensure_spare(
        &mut self,
        device: &wgpu::Device,
        slot: usize,
        w: u32,
        h: u32,
    ) -> &wgpu::TextureView {
        let w = w.max(1);
        let h = h.max(1);
        if self.spare_size != (w, h) {
            self.spare = [None, None];
            self.spare_size = (w, h);
            self.binds.clear();
            self.generation = self.generation.wrapping_add(1);
        }
        if self.spare[slot].is_none() {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(if slot == 0 {
                    "lens-spare-0"
                } else {
                    "lens-spare-1"
                }),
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
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            self.spare[slot] = Some((texture, view));
            self.binds.remove(&LensSource::Spare(slot));
            self.generation = self.generation.wrapping_add(1);
        }
        &self.spare[slot].as_ref().expect("spare created").1
    }

    /// View of spare target `slot` (`0` or `1`) produced by [`Self::encode`].
    pub fn spare_view(&self, slot: usize) -> &wgpu::TextureView {
        &self.spare[slot].as_ref().expect("lens spare allocated").1
    }

    /// The world's middle moved (`World::carry_view`).
    pub fn carry(&mut self, old_to_new: Mat4) {
        self.carried = old_to_new.inverse();
    }

    /// Neither effect is on: forget the last camera.
    pub fn idle(&mut self) {
        self.prev_vp = None;
    }

    /// Apply DOF and/or motion blur, or the painted view instead of both, reading from `source_view` (without
    /// mutating it or copying back to it) and return the spare slot (`0` or
    /// `1`) holding the result.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source_key: LensSource,
        source_view: Option<&wgpu::TextureView>,
        size: (u32, u32),
        depth: &wgpu::Texture,
        motion: &wgpu::TextureView,
        (vp, eye): (Mat4, Vec3),
        (dof, blur, painted): (Option<DepthOfField>, Option<MotionBlur>, Option<Painted>),
        own_motion: bool,
    ) -> usize {
        let carried = std::mem::replace(&mut self.carried, Mat4::IDENTITY);
        let prev_vp = self.prev_vp.replace(vp).map_or(vp, |p| p * carried);
        let (w, h) = (size.0.max(1), size.1.max(1));
        let scale = h as f32 / 1080.0;
        let dof_v = dof.unwrap_or_default();
        let blur_v = blur.unwrap_or_default();
        let painted_v = painted.unwrap_or_default();
        let [r, g, b] = painted_v.wash;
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
            painted: [
                painted_v.amount,
                painted_v.stroke,
                painted_v.wash_share.min(1.0),
                0.0,
            ],
            wash: [r, g, b, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        if self.depth_view.is_none() {
            self.depth_view = Some(depth.create_view(&wgpu::TextureViewDescriptor {
                label: Some("lens-depth"),
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            }));
        }
        let two_pass = painted.is_none() && dof.is_some() && blur.is_some();
        let _ = self.ensure_spare(device, 0, w, h);
        if two_pass {
            let _ = self.ensure_spare(device, 1, w, h);
        }

        let ensure_bind = |binds: &mut crate::fast_map::HashMap<LensSource, wgpu::BindGroup>,
                           key: LensSource,
                           view: &wgpu::TextureView,
                           layout: &wgpu::BindGroupLayout,
                           depth_view: &wgpu::TextureView,
                           sampler: &wgpu::Sampler,
                           uniform: &wgpu::Buffer| {
            binds.entry(key).or_insert_with(|| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lens-bind"),
                    layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(motion),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: uniform.as_entire_binding(),
                        },
                    ],
                })
            });
        };

        let depth_view = self.depth_view.as_ref().expect("lens depth view");
        let input_view = match source_key {
            LensSource::Spare(slot) => &self.spare[slot].as_ref().expect("input spare").1,
            _ => source_view.expect("external source view"),
        };
        ensure_bind(
            &mut self.binds,
            source_key,
            input_view,
            &self.layout,
            depth_view,
            &self.sampler,
            &self.uniform,
        );
        if two_pass {
            let spare0_view = &self.spare[0].as_ref().expect("spare 0").1;
            ensure_bind(
                &mut self.binds,
                LensSource::Spare(0),
                spare0_view,
                &self.layout,
                depth_view,
                &self.sampler,
                &self.uniform,
            );
        }

        let run = |encoder: &mut wgpu::CommandEncoder,
                   pipeline: &wgpu::RenderPipeline,
                   group: &wgpu::BindGroup,
                   to: &wgpu::TextureView| {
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
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };

        match (dof.is_some(), blur.is_some()) {
            _ if painted.is_some() => {
                let to0 = &self.spare[0].as_ref().expect("spare 0").1;
                run(encoder, &self.painted, &self.binds[&source_key], to0);
                0
            }
            (true, true) => {
                let to0 = &self.spare[0].as_ref().expect("spare 0").1;
                let to1 = &self.spare[1].as_ref().expect("spare 1").1;
                run(encoder, &self.dof, &self.binds[&source_key], to0);
                run(encoder, &self.blur, &self.binds[&LensSource::Spare(0)], to1);
                1
            }
            (one_dof, _) => {
                let pipeline = if one_dof { &self.dof } else { &self.blur };
                let to0 = &self.spare[0].as_ref().expect("spare 0").1;
                run(encoder, pipeline, &self.binds[&source_key], to0);
                0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_lens_shader_is_valid_wgsl() {
        for ms in [false, true] {
            crate::render::assert_valid_wgsl(&super::source(ms));
        }
    }
}
