//! Temporal anti-aliasing.
//!
//! The camera is nudged by a sub-pixel amount every frame (a Halton 2/3
//! sequence), and this pass blends each new frame into a history buffer that
//! is reprojected from the depth buffer. The history is clamped to the new
//! frame's local colour range, so moving things do not smear. Edges converge
//! to many samples per pixel, and the dithered LOD cross-fade, whose pattern
//! also shifts every frame, averages into a smooth fade.
//!
//! Pixels of things that move on their own (animated characters) carry
//! motion vectors (see `super::motion`) and fetch their history where the
//! surface really was; all others reproject by the camera. The motion is
//! read at the nearest pixel of the 3x3 neighbourhood, so a moving edge
//! takes its motion from the foreground.
//!
//! With a render scale below 1 the scene is drawn smaller than the window
//! and this pass also upscales (like FSR 2 or Unreal's TSR): the history is
//! window-sized, and each frame's few, jittered samples are splatted into it
//! with a small Gaussian at the spot each one really covers. Over the jitter
//! sequence every window pixel gathers samples close to its own centre, so
//! the picture converges to nearly full detail when the view is still.

use crate::lands::{LandMove, MAX_LANDS};
use crate::render::gpu_kit as kit;
use glam::{Mat4, Vec2};

use super::postprocess::HDR_FORMAT;

/// Share of the new frame in each blend; the rest comes from history.
const BLEND: f32 = 0.1;
/// Jitter positions before the sequence repeats.
const JITTER_PERIOD: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TaaUniform {
    /// `prev_vp * inv_vp`: reprojects unjittered `(ndc.x, ndc.y, depth, 1)`
    /// straight into last frame's clip space in one matrix multiply.
    reproj: [[f32; 4]; 4],
    /// This frame's jitter in NDC.
    jitter: [f32; 2],
    reset: f32,
    blend: f32,
    /// `1.0` when any reactive FX wrote to `reactive_tex` this frame, else `0.0`.
    has_reactive: f32,
    /// How many of [`Self::land_reach`] and the rows after it are set.
    lands: f32,
    _pad: [f32; 2],
    /// `(ndc.x, ndc.y, depth, 1)` to the world.
    inv_vp: [[f32; 4]; 4],
    /// The middle and reach of each land that moves.
    land_reach: [[f32; 4]; MAX_LANDS],
    /// [`Self::reproj`] for what is on that land.
    land_reproj: [[[f32; 4]; 4]; MAX_LANDS],
}

/// Sharpening after an upscale: robust contrast-adaptive sharpening (the
/// RCAS of AMD's FSR) between the history and the frame the post passes
/// read, never fed back into the history. 0 is none, 1 the strongest.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SharpenUniform {
    amount: f32,
    _pad: [f32; 3],
}

/// How much an upscale of `scale` (scene size over window size) is
/// sharpened: none at full size, growing as fewer scene pixels feed each
/// window pixel. `ENGINE_SHARPEN=<0..1>` sets it, to compare.
pub fn sharpen_for(scale: f32) -> f32 {
    if let Some(v) = crate::env::number::<f32>("ENGINE_SHARPEN").filter(|v| v.is_finite()) {
        return v.clamp(0.0, 1.0);
    }
    ((1.0 - scale) * 2.5).clamp(0.0, 1.0)
}

const RCAS_SHADER: &str = r#"
struct Sharpen { amount: f32, p0: f32, p1: f32, p2: f32 };
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> sharpen: Sharpen;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let pos = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(pos[i], 0.0, 1.0);
}

fn squash(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + max(c.r, max(c.g, c.b)));
}
fn unsquash(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4);
}

// FSR 1's RCAS on the tone-squashed colour: the cross of four neighbours
// sharpens the centre only as far as it can without leaving their range,
// so edges get crisper and nothing rings or clips.
@fragment
fn fs_rcas(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(src));
    let px = vec2<i32>(at.xy);
    let e = squash(max(textureLoad(src, px, 0).rgb, vec3<f32>(0.0)));
    if sharpen.amount <= 0.0 {
        return vec4(unsquash(e), 1.0);
    }
    let b = squash(max(textureLoad(src, clamp(px + vec2(0, -1), vec2(0), size - 1), 0).rgb, vec3<f32>(0.0)));
    let d = squash(max(textureLoad(src, clamp(px + vec2(-1, 0), vec2(0), size - 1), 0).rgb, vec3<f32>(0.0)));
    let f = squash(max(textureLoad(src, clamp(px + vec2(1, 0), vec2(0), size - 1), 0).rgb, vec3<f32>(0.0)));
    let h = squash(max(textureLoad(src, clamp(px + vec2(0, 1), vec2(0), size - 1), 0).rgb, vec3<f32>(0.0)));
    let mn = min(min(b, d), min(f, h));
    let mx = max(max(b, d), max(f, h));
    let hit_min = mn / max(4.0 * mx, vec3<f32>(1e-5));
    let hit_max = (1.0 - mx) / min(4.0 * mn - 4.0, vec3<f32>(-1e-5));
    let lobe3 = max(-hit_min, hit_max);
    let lobe = max(-0.1875, min(max(lobe3.r, max(lobe3.g, lobe3.b)), 0.0)) * sharpen.amount;
    let out = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
    return vec4(unsquash(clamp(out, vec3<f32>(0.0), vec3<f32>(0.999))), 1.0);
}
"#;

/// Lowest render scale: below half the window a 3x3 neighbourhood of
/// samples no longer covers a window pixel's footprint.
pub const MIN_RENDER_SCALE: f32 = 0.5;

/// The scene's size for a window size and render scale (at least 1 x 1).
pub fn scaled_size(width: u32, height: u32, scale: f32) -> (u32, u32) {
    let s = scale.clamp(MIN_RENDER_SCALE, 1.0);
    if s >= 1.0 {
        return (width.max(1), height.max(1));
    }
    let f = |n: u32| ((n as f32 * s).round() as u32).clamp(1, n.max(1));
    (f(width), f(height))
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0;
    let mut r = 0.0;
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// Sub-pixel offset for `frame`, in pixels within (-0.5, 0.5).
pub fn jitter_pixels(frame: u32) -> Vec2 {
    let i = frame % JITTER_PERIOD + 1;
    Vec2::new(halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

/// Shift a view-projection by `jitter` (NDC units) after projection.
pub fn jittered(vp: Mat4, jitter: Vec2) -> Mat4 {
    Mat4::from_translation(glam::Vec3::new(jitter.x, jitter.y, 0.0)) * vp
}

struct History {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// The scene-sized motion target (see `super::motion`).
fn motion_target(device: &wgpu::Device, depth: &wgpu::Texture) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("motion-target"),
            size: wgpu::Extent3d {
                width: depth.width(),
                height: depth.height(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: super::motion::MOTION_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

pub struct Taa {
    /// Standalone RCAS sharpening pass (used only when lens DOF/motion blur is
    /// active while upscaling; otherwise RCAS is fused into postprocess composite).
    rcas: wgpu::RenderPipeline,
    rcas_layout: wgpu::BindGroupLayout,
    rcas_uniform: wgpu::Buffer,
    /// Per history: its standalone sharpening bind group.
    rcas_binds: Option<[wgpu::BindGroup; 2]>,
    /// The plain resolve (scene as big as the window), as a compute pass.
    resolve: wgpu::ComputePipeline,
    /// The upscaling resolve (scene smaller than the window), as a compute pass.
    upscale: wgpu::ComputePipeline,
    compute_layout: wgpu::BindGroupLayout,
    /// Compute bind groups reading history `i` and writing `1 - i`.
    compute_binds: Option<[wgpu::BindGroup; 2]>,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    history: [History; 2],
    /// History buffer that holds the last result.
    current: usize,
    /// Whether `history[current]` holds a usable frame.
    valid: bool,
    prev_vp: Option<Mat4>,
    /// Depth-only view of the scene depth (stencil cannot be bound).
    depth_view: wgpu::TextureView,
    /// The lands that moved since the last frame.
    pub land_moves: Vec<LandMove>,
    /// This frame's world in the last one's.
    carried: Mat4,
    /// Motion vectors, scene-sized (see `super::motion`).
    motion_view: wgpu::TextureView,
    /// Window (output and history) size.
    width: u32,
    height: u32,
    /// Whether the scene is drawn smaller than the window.
    upscaling: bool,
    /// Scene width over window width.
    scene_scale: f32,
    /// Scene-sized mask of pixels whose content moves on its own (spell
    /// volumes, heat haze): there the history counts for little, so fast
    /// effects do not smear. Effects write it, the resolve reads and clears it.
    reactive: History,
    /// Whether any reactive FX wrote into `reactive` since the last clear.
    reactive_dirty: bool,
}

impl Taa {
    /// `depth` is the scene's depth (scene-sized); `width` x `height` is the
    /// window, the size the result and its history have.
    pub fn new(device: &wgpu::Device, depth: &wgpu::Texture, width: u32, height: u32) -> Self {
        let multisampled = depth.sample_count() > 1;
        let depth_type = if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taa-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.replace("DEPTH_TYPE", depth_type).into()),
        });
        let stages = wgpu::ShaderStages::COMPUTE;
        let tex = |binding| kit::texture(binding, stages, wgpu::TextureViewDimension::D2);
        let compute_entries = [
            tex(0),
            tex(1),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: stages,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled,
                },
                count: None,
            },
            kit::sampler(3, stages, wgpu::SamplerBindingType::Filtering),
            kit::uniform(4, stages),
            tex(5),
            tex(6),
            kit::storage_texture(
                7,
                stages,
                wgpu::StorageTextureAccess::WriteOnly,
                HDR_FORMAT,
                wgpu::TextureViewDimension::D2,
            ),
        ];
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa-compute-layout"),
            entries: &compute_entries,
        });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("taa-compute-pipeline-layout"),
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
        let make_compute = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&compute_pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let resolve = make_compute("taa-resolve-compute", "cs_taa");
        let upscale = make_compute("taa-upscale-compute", "cs_taau");
        let rcas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa-rcas-layout"),
            entries: &[
                kit::texture(
                    0,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureViewDimension::D2,
                ),
                kit::uniform(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let rcas_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taa-rcas-shader"),
            source: wgpu::ShaderSource::Wgsl(RCAS_SHADER.into()),
        });
        let rcas = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("taa-rcas"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("taa-rcas-pipeline-layout"),
                    bind_group_layouts: &[&rcas_layout],
                    push_constant_ranges: &[],
                }),
            ),
            vertex: wgpu::VertexState {
                module: &rcas_module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &rcas_module,
                entry_point: Some("fs_rcas"),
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
        });
        let rcas_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa-rcas-uniform"),
            size: std::mem::size_of::<SharpenUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = kit::bilinear_sampler(device, "taa-sampler");
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("taa-uniform"),
            size: std::mem::size_of::<TaaUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let upscaling = depth.width() != width.max(1) || depth.height() != height.max(1);
        Self {
            rcas,
            rcas_layout,
            rcas_uniform,
            rcas_binds: None,
            resolve,
            upscale,
            compute_layout,
            compute_binds: None,
            sampler,
            uniform,
            history: [
                history(device, width, height),
                history(device, width, height),
            ],
            current: 0,
            valid: false,
            prev_vp: None,
            depth_view: depth_only(depth),
            land_moves: Vec::new(),
            carried: Mat4::IDENTITY,
            motion_view: motion_target(device, depth),
            width,
            height,
            upscaling,
            scene_scale: depth.width() as f32 / width.max(1) as f32,
            reactive: reactive_mask(device, depth),
            reactive_dirty: false,
        }
    }

    /// The mask effects mark their moving pixels in (R8, scene-sized).
    pub fn reactive_view(&self) -> &wgpu::TextureView {
        &self.reactive.view
    }

    /// Note that at least one effect wrote into [`Self::reactive_view`] this frame.
    pub fn mark_reactive_dirty(&mut self) {
        self.reactive_dirty = true;
    }

    /// Both ping-pong history views so downstream passes (postprocess, lens)
    /// can cache bind groups and read directly from the finished history
    /// without a 4K copy.
    pub fn history_views(&self) -> [&wgpu::TextureView; 2] {
        [&self.history[0].view, &self.history[1].view]
    }

    /// View of the history buffer holding the most recent resolve.
    pub fn current_history_view(&self) -> &wgpu::TextureView {
        &self.history[self.current].view
    }

    /// RCAS sharpening strength for the current render scale (`0.0` at 1:1).
    pub fn sharpen_amount(&self) -> f32 {
        if self.upscaling {
            sharpen_for(self.scene_scale)
        } else {
            0.0
        }
    }

    /// New window size: fresh history (bind groups follow in `encode`).
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        depth: &wgpu::Texture,
        width: u32,
        height: u32,
    ) {
        self.depth_view = depth_only(depth);
        self.motion_view = motion_target(device, depth);
        self.reactive = reactive_mask(device, depth);
        self.reactive_dirty = false;
        self.history = [
            history(device, width, height),
            history(device, width, height),
        ];
        self.compute_binds = None;
        self.rcas_binds = None;
        self.valid = false;
        self.width = width;
        self.height = height;
        self.upscaling = depth.width() != width.max(1) || depth.height() != height.max(1);
        self.scene_scale = depth.width() as f32 / width.max(1) as f32;
    }

    /// Whether the scene is smaller than the window, so this pass must run
    /// every frame (with TAA off too) to bring it up to the window's size.
    pub fn upscaling(&self) -> bool {
        self.upscaling
    }

    /// The motion target the motion pass draws into before [`Self::encode`].
    pub fn motion_view(&self) -> &wgpu::TextureView {
        &self.motion_view
    }

    /// Last frame's unjittered view-projection (this one's after a reset).
    pub fn prev_view_projection(&self, vp: Mat4) -> Mat4 {
        self.prev_vp.unwrap_or(vp)
    }

    /// The world's middle moved ([`crate::world::World::carry_view`]).
    pub fn carry(&mut self, old_to_new: Mat4) {
        self.carried = old_to_new.inverse();
    }

    /// Forget the history (camera cut, TAA switched off).
    pub fn reset(&mut self) {
        self.valid = false;
        self.prev_vp = None;
    }

    /// Resolve `scene` into the next ping-pong history buffer (`history[write]`)
    /// with zero copy, flip `current = write`, and return `write`.
    /// `vp` is this frame's unjittered view-projection. With `temporal`
    /// off (TAA switched off while upscaling) no history is used or kept:
    /// the frame is only filtered up to the window's size.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        vp: Mat4,
        jitter_ndc: Vec2,
        temporal: bool,
    ) -> usize {
        if self.compute_binds.is_none() {
            let make_compute = |read: usize| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("taa-compute-bind"),
                    layout: &self.compute_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(scene_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.history[read].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&self.depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&self.reactive.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&self.motion_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(
                                &self.history[1 - read].view,
                            ),
                        },
                    ],
                })
            };
            self.compute_binds = Some([make_compute(0), make_compute(1)]);
        }
        let carried = std::mem::replace(&mut self.carried, Mat4::IDENTITY);
        let prev_vp = self.prev_vp.map_or(vp, |p| p * carried);
        let inv_vp = vp.inverse();
        let reproj = prev_vp * inv_vp;
        let reset = !temporal
            || !self.valid
            || !mat_finite(vp)
            || !mat_finite(inv_vp)
            || !mat_finite(reproj);
        let moves = &self.land_moves;
        let params = TaaUniform {
            reproj: reproj.to_cols_array_2d(),
            jitter: jitter_ndc.into(),
            reset: if reset { 1.0 } else { 0.0 },
            blend: BLEND,
            has_reactive: if self.reactive_dirty { 1.0 } else { 0.0 },
            lands: moves.len().min(MAX_LANDS) as f32,
            _pad: [0.0; 2],
            inv_vp: inv_vp.to_cols_array_2d(),
            land_reach: std::array::from_fn(|i| {
                moves.get(i).map_or([0.0; 4], |m| m.reach.to_array())
            }),
            land_reproj: std::array::from_fn(|i| {
                (moves
                    .get(i)
                    .map_or(Mat4::ZERO, |m| prev_vp * m.back * inv_vp))
                .to_cols_array_2d()
            }),
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        let read = self.current;
        let write = 1 - read;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(if self.upscaling {
                    "taa-upscale-compute"
                } else {
                    "taa-resolve-compute"
                }),
                timestamp_writes: None,
            });
            pass.set_pipeline(if self.upscaling {
                &self.upscale
            } else {
                &self.resolve
            });
            let binds = self.compute_binds.as_ref().expect("taa compute binds");
            pass.set_bind_group(0, &binds[read], &[]);
            pass.dispatch_workgroups(self.width.div_ceil(16), self.height.div_ceil(16), 1);
        }
        // Only clear the reactive mask when at least one effect wrote into it.
        if self.reactive_dirty {
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("taa-reactive-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.reactive.view,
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
            self.reactive_dirty = false;
        }
        self.current = write;
        self.valid = temporal;
        self.prev_vp = temporal.then_some(vp);
        write
    }

    /// Run standalone RCAS from `history[current]` into `dst_view`. Used only
    /// when lens effects (DOF/motion blur) run after upscaling; otherwise
    /// `postprocess::fs_composite` fuses RCAS directly and skips this pass.
    pub fn encode_rcas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
    ) {
        let sharpen = self.sharpen_amount();
        if sharpen <= 0.0 {
            return;
        }
        queue.write_buffer(
            &self.rcas_uniform,
            0,
            bytemuck::bytes_of(&SharpenUniform {
                amount: sharpen,
                _pad: [0.0; 3],
            }),
        );
        if self.rcas_binds.is_none() {
            let make = |i: usize| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("taa-rcas-bind"),
                    layout: &self.rcas_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&self.history[i].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.rcas_uniform.as_entire_binding(),
                        },
                    ],
                })
            };
            self.rcas_binds = Some([make(0), make(1)]);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("taa-sharpen"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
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
        pass.set_pipeline(&self.rcas);
        let binds = self.rcas_binds.as_ref().expect("taa rcas binds");
        pass.set_bind_group(0, &binds[self.current], &[]);
        pass.draw(0..3, 0..1);
    }
}

fn depth_only(depth: &wgpu::Texture) -> wgpu::TextureView {
    depth.create_view(&wgpu::TextureViewDescriptor {
        label: Some("taa-depth"),
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    })
}

fn mat_finite(m: Mat4) -> bool {
    m.to_cols_array().iter().all(|v| v.is_finite())
}

/// Format of the reactive mask.
pub const REACTIVE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

fn reactive_mask(device: &wgpu::Device, depth: &wgpu::Texture) -> History {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("taa-reactive"),
        size: wgpu::Extent3d {
            width: depth.width().max(1),
            height: depth.height().max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: REACTIVE_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    History {
        _texture: texture,
        view,
    }
}

fn history(device: &wgpu::Device, width: u32, height: u32) -> History {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("taa-history"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    History {
        _texture: texture,
        view,
    }
}

/// CPU mirror of the shader's pre-multiplied reprojection, for tests.
#[cfg(test)]
fn reproject(inv_vp: Mat4, prev_vp: Mat4, ndc: Vec2, depth: f32) -> Option<Vec2> {
    let reproj = prev_vp * inv_vp;
    let prev = reproj * glam::Vec4::new(ndc.x, ndc.y, depth, 1.0);
    (prev.w.abs() > 1e-8).then(|| Vec2::new(prev.x, prev.y) / prev.w)
}

// As long as the shader's arrays.
const _: () = assert!(MAX_LANDS == 8);

const SHADER: &str = r#"
struct Taa {
    reproj: mat4x4<f32>,
    jitter: vec2<f32>,
    reset: f32,
    blend: f32,
    has_reactive: f32,
    lands: f32,
    pad1: f32,
    pad2: f32,
    inv_vp: mat4x4<f32>,
    land_reach: array<vec4<f32>, 8>,
    land_reproj: array<mat4x4<f32>, 8>,
};
@group(0) @binding(0) var cur_tex: texture_2d<f32>;
@group(0) @binding(1) var hist_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: DEPTH_TYPE;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var<uniform> t: Taa;
// Pixels of moving effects (spell volumes): little history there.
@group(0) @binding(5) var reactive_tex: texture_2d<f32>;
@group(0) @binding(6) var motion_tex: texture_2d<f32>;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba16float, write>;

// Reproject using a motion vector already loaded (`m`), else by camera depth
// through the pre-multiplied `reproj = prev_vp * inv_vp`.
// Returns where it was, whether that is known, and how deep it lay there.
fn history_uv_with_motion(ndc: vec2<f32>, m: vec2<f32>, depth: f32) -> vec4<f32> {
    if m.x < 500.0 {
        let uv = ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
        return vec4<f32>(uv - m, 1.0, depth);
    }
    var prev = t.reproj * vec4<f32>(ndc, depth, 1.0);
    // What lies on a land that moves was where the land was; the sky (depth
    // 0) stays.
    if t.lands > 0.0 && depth > 0.0 {
        let world = t.inv_vp * vec4<f32>(ndc, depth, 1.0);
        let p = world.xyz / world.w;
        var nearest = 1.0;
        for (var i = 0; i < i32(t.lands); i++) {
            let reach = t.land_reach[i];
            let off = distance(p, reach.xyz) / reach.w;
            if off < nearest {
                nearest = off;
                prev = t.land_reproj[i] * vec4<f32>(ndc, depth, 1.0);
            }
        }
    }
    // Behind the last frame's camera (a turn of more than half the view) the
    // point projects too, mirrored: that is some other thing's colour.
    if prev.w < 1e-8 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>((prev.xy / prev.w) * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5), 1.0, prev.z / prev.w);
}

// Whether something much nearer covered that place a frame ago: somebody who
// walked past the eye, a door. Its colour is no history of what shows now, and
// where leaves stand against the sky the colours around are too many kinds for
// the clamp to tell. The history keeps each pixel's depth in its alpha. All
// five must be nearer, so the fine edges of leaves keep their history.
fn was_covered(uv: vec2<f32>, depth: f32) -> bool {
    let size = vec2<i32>(textureDimensions(hist_tex));
    let at = vec2<i32>(uv * vec2<f32>(size));
    var far = textureLoad(hist_tex, clamp(at, vec2<i32>(0), size - 1), 0).a;
    // Reversed Z: larger is nearer. Most places stop here.
    if far <= depth * COVERED + 1e-6 {
        return false;
    }
    for (var i = 0; i < 4; i++) {
        let to = vec2<i32>(i & 1, i >> 1u) * 4 - 2;
        far = min(far, textureLoad(hist_tex, clamp(at + to, vec2<i32>(0), size - 1), 0).a);
    }
    return far > depth * COVERED + 1e-6;
}
// So many times nearer.
const COVERED: f32 = 1.6;

fn history_uv(ndc: vec2<f32>, q: vec2<i32>, depth: f32) -> vec4<f32> {
    let m = textureLoad(motion_tex, q, 0).xy;
    return history_uv_with_motion(ndc, m, depth);
}

// A colour with a NaN or infinite channel (a broken shader input upstream)
// becomes black, so the history never keeps it and the neighbourhood range
// never spreads it to the pixels around. Tested on the bits: a compiler
// may assume floats are finite and drop an `x != x` test.
fn finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}
fn clean(c: vec3<f32>) -> vec3<f32> {
    if finite(c.r) && finite(c.g) && finite(c.b) {
        return c;
    }
    return vec3<f32>(0.0);
}

// Blend in a tone-mapped space so one hot pixel cannot dominate the history.
fn squash(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + max(c.r, max(c.g, c.b)));
}
fn unsquash(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4);
}

// Bicubic Catmull-Rom history fetch in five bilinear taps (Jimenez 2016):
// keeps the history sharp where plain bilinear would blur it every frame.
fn sample_history(uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(hist_tex));
    let pos = uv * size;
    let c1 = floor(pos - 0.5) + 0.5;
    let f = pos - c1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let tc12 = (c1 + w2 / w12) / size;
    let tc0 = (c1 - 1.0) / size;
    let tc3 = (c1 + 2.0) / size;
    var c = textureSampleLevel(hist_tex, lin, vec2(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y)
        + textureSampleLevel(hist_tex, lin, vec2(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y)
        + textureSampleLevel(hist_tex, lin, tc12, 0.0).rgb * (w12.x * w12.y)
        + textureSampleLevel(hist_tex, lin, vec2(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y)
        + textureSampleLevel(hist_tex, lin, vec2(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);
    let wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(clean(c / wsum), vec3<f32>(0.0));
}

// Shared LDS tile storage for both `cs_taa` (18x18) and `cs_taau` (up to 20x20).
// Storing `squash(clean(cur))` runs `squash()` once per loaded texel instead of
// nine times per output pixel.
const TILE: i32 = 16;
const APRON_1X: u32 = 18u;
const APRON_UP: u32 = 20u;
var<workgroup> s_col: array<vec3<f32>, 400>;
var<workgroup> s_dep: array<f32, 400>;
var<workgroup> s_mot: array<vec2<f32>, 400>;

@compute @workgroup_size(16, 16)
fn cs_taa(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let size = vec2<i32>(textureDimensions(cur_tex));
    let origin = vec2<i32>(wg.xy) * TILE - vec2<i32>(1);
    for (var k = li; k < APRON_1X * APRON_1X; k += 256u) {
        let q = clamp(origin + vec2<i32>(i32(k % APRON_1X), i32(k / APRON_1X)), vec2<i32>(0), size - 1);
        s_col[k] = squash(clean(textureLoad(cur_tex, q, 0).rgb));
        s_dep[k] = textureLoad(depth_tex, q, 0);
    }
    workgroupBarrier();
    let local = vec2<i32>(i32(li % 16u), i32(li / 16u));
    let px = vec2<i32>(wg.xy) * TILE + local;
    if any(px >= size) {
        return;
    }
    let centre = u32(local.y + 1) * APRON_1X + u32(local.x + 1);
    if t.reset > 0.5 {
        textureStore(out_tex, px, vec4(clean(textureLoad(cur_tex, px, 0).rgb), s_dep[centre]));
        return;
    }
    let cur = s_col[centre];
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var depth = -1.0;
    var near_q = px;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let k = u32(local.y + 1 + y) * APRON_1X + u32(local.x + 1 + x);
            let c = s_col[k];
            m1 += c;
            m2 += c * c;
            // Reversed Z: larger is nearer.
            let d = s_dep[k];
            if d > depth {
                depth = d;
                near_q = clamp(px + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            }
        }
    }
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    let lo = mean - sigma * 1.25;
    let hi = mean + sigma * 1.25;

    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(size);
    // This pixel's own unjittered centre, as in `cs_taau`: with the frame's
    // jitter taken off, the history itself would move by it every frame and
    // the whole picture sway.
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let found = history_uv(ndc, near_q, depth);
    let prev_uv = found.xy;
    if found.z < 0.5 || any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0)) || was_covered(prev_uv, found.w) {
        textureStore(out_tex, px, vec4(clean(textureLoad(cur_tex, px, 0).rgb), s_dep[centre]));
        return;
    }
    let hist = clamp(squash(sample_history(prev_uv)), lo, hi);
    var react = 0.0;
    if t.has_reactive > 0.5 {
        react = textureLoad(reactive_tex, px, 0).r;
    }
    let out = mix(hist, cur, mix(t.blend, 0.85, react));
    textureStore(out_tex, px, vec4(unsquash(out), s_dep[centre]));
}

// Upscaling resolve as compute with LDS tile caching: a 16x16 output workgroup
// cooperatively loads the covering scene-res tile of squashed colour, depth
// and motion once into workgroup memory instead of every pixel loading 3x3
// neighbours from three textures.
@compute @workgroup_size(16, 16)
fn cs_taau(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let size = vec2<i32>(textureDimensions(cur_tex));
    let out_size = vec2<i32>(textureDimensions(out_tex));
    let in_size = vec2<f32>(size);
    let out_f = vec2<f32>(out_size);
    // Jitter in scene pixels, y down like the texture.
    let jit = t.jitter * vec2<f32>(0.5, -0.5) * in_size;

    let px_min = vec2<i32>(wg.xy) * TILE;
    let px_max = min(px_min + vec2<i32>(TILE - 1), out_size - vec2<i32>(1));
    let p_min = (vec2<f32>(px_min) + 0.5) / out_f * in_size;
    let p_max = (vec2<f32>(px_max) + 0.5) / out_f * in_size;
    let min_q = vec2<i32>(floor(p_min + jit)) - vec2<i32>(1);
    let max_q = vec2<i32>(floor(p_max + jit)) + vec2<i32>(1);
    let span = clamp(max_q - min_q + vec2<i32>(1), vec2<i32>(1), vec2<i32>(i32(APRON_UP)));
    let total = u32(span.x * span.y);
    for (var k = li; k < total; k += 256u) {
        let lx = i32(k % u32(span.x));
        let ly = i32(k / u32(span.x));
        let q = clamp(min_q + vec2<i32>(lx, ly), vec2<i32>(0), size - 1);
        let idx = u32(ly) * APRON_UP + u32(lx);
        s_col[idx] = squash(clean(textureLoad(cur_tex, q, 0).rgb));
        s_dep[idx] = textureLoad(depth_tex, q, 0);
        s_mot[idx] = textureLoad(motion_tex, q, 0).xy;
    }
    workgroupBarrier();

    let local = vec2<i32>(i32(li % 16u), i32(li / 16u));
    let px = px_min + local;
    if any(px >= out_size) {
        return;
    }
    let uv = (vec2<f32>(px) + 0.5) / out_f;
    let p = uv * in_size;
    let q0 = vec2<i32>(floor(p + jit));
    let base_l = clamp(q0 - min_q, vec2<i32>(1), max(span - vec2<i32>(2), vec2<i32>(1)));

    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    var wmax = 0.0;
    var depth = -1.0;
    let own_depth = s_dep[u32(base_l.y) * APRON_UP + u32(base_l.x)];
    let mc = s_mot[u32(base_l.y) * APRON_UP + u32(base_l.x)];
    var near_m = mc;
    var edge = false;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let idx = u32(base_l.y + y) * APRON_UP + u32(base_l.x + x);
            let mq = s_mot[idx];
            if (mq.x < 500.0 || mc.x < 500.0) && (mq.x >= 500.0 || mc.x >= 500.0 || length((mq - mc) * in_size) > 0.5) {
                edge = true;
            }
            let c = s_col[idx];
            let q = clamp(q0 + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            let d = vec2<f32>(q) + 0.5 - jit - p;
            let w = exp(-2.29 * dot(d, d));
            sum += c * w;
            wsum += w;
            wmax = max(wmax, w);
            m1 += c;
            m2 += c * c;
            let dq = s_dep[idx];
            if dq > depth {
                depth = dq;
                near_m = mq;
            }
        }
    }
    let cur = sum / max(wsum, 1e-5);
    if t.reset > 0.5 {
        textureStore(out_tex, px, vec4(unsquash(cur), own_depth));
        return;
    }
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    let k = select(1.25, 0.75, edge);
    let lo = min(mean - sigma * k, cur);
    let hi = max(mean + sigma * k, cur);
    // This pixel's own unjittered centre.
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let found = history_uv_with_motion(ndc, near_m, depth);
    let prev_uv = found.xy;
    if found.z < 0.5 || any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0)) || was_covered(prev_uv, found.w) {
        textureStore(out_tex, px, vec4(unsquash(cur), own_depth));
        return;
    }
    let hist = clamp(squash(sample_history(prev_uv)), lo, hi);
    var react = 0.0;
    if t.has_reactive > 0.5 {
        react = textureLoad(reactive_tex, clamp(q0, vec2<i32>(0), size - 1), 0).r;
    }
    var alpha = mix(clamp(t.blend * mix(0.3, 1.5, wmax), 0.02, 0.5), 0.85, react);
    if edge {
        alpha = max(alpha, 0.3);
    }
    textureStore(out_tex, px, vec4(unsquash(mix(hist, cur, alpha)), own_depth));
}
"#;

#[cfg(test)]
mod tests {
    #[test]
    fn the_resolve_shader_is_valid_wgsl() {
        for depth in ["texture_depth_2d", "texture_depth_multisampled_2d"] {
            crate::render::assert_valid_wgsl(&super::SHADER.replace("DEPTH_TYPE", depth));
        }
        crate::render::assert_valid_wgsl(super::RCAS_SHADER);
    }
    use super::*;
    use glam::{Vec3, Vec4};

    #[test]
    fn scaled_sizes_round_and_clamp() {
        assert_eq!(scaled_size(1920, 1080, 1.0), (1920, 1080));
        assert_eq!(scaled_size(1920, 1080, 2.0), (1920, 1080));
        assert_eq!(scaled_size(3840, 2160, 0.5), (1920, 1080));
        assert_eq!(scaled_size(3840, 2160, 0.1), (1920, 1080));
        assert_eq!(scaled_size(2560, 1440, 0.75), (1920, 1080));
        assert_eq!(scaled_size(1, 1, 0.5), (1, 1));
    }

    /// Both resolves ask the history for the pixel's own centre. With the
    /// jitter taken off it, the finished picture sways by it (0.612 to 0.703).
    #[test]
    fn the_history_is_read_where_the_pixel_stands() {
        let centre = "let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);";
        assert_eq!(SHADER.matches(centre).count(), 2);
    }

    #[test]
    fn jitter_stays_inside_the_pixel_and_covers_it() {
        let pts: Vec<Vec2> = (0..JITTER_PERIOD).map(jitter_pixels).collect();
        assert!(pts.iter().all(|p| p.x.abs() < 0.5 && p.y.abs() < 0.5));
        let mean = pts.iter().copied().sum::<Vec2>() / pts.len() as f32;
        assert!(mean.length() < 0.1, "jitter is centred: {mean}");
        assert_ne!(jitter_pixels(0), jitter_pixels(1));
        assert_eq!(jitter_pixels(3), jitter_pixels(3 + JITTER_PERIOD));
    }

    #[test]
    fn reprojection_follows_the_camera() {
        let proj =
            glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 16.0 / 9.0, 0.1);
        let view_a = glam::camera::rh::view::look_at_mat4(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, -10.0),
            Vec3::Y,
        );
        let view_b = glam::camera::rh::view::look_at_mat4(
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(1.0, 2.0, -10.0),
            Vec3::Y,
        );
        let (a, b) = (proj * view_a, proj * view_b);
        let p = Vec3::new(0.5, 1.5, -6.0);
        let clip = b * p.extend(1.0);
        let ndc = Vec2::new(clip.x, clip.y) / clip.w;
        let depth = clip.z / clip.w;
        let then = a * p.extend(1.0);
        let want = Vec2::new(then.x, then.y) / then.w;
        let got = reproject(b.inverse(), a, ndc, depth).expect("reprojects");
        assert!((got - want).length() < 1e-4, "{got} vs {want}");
        // The sky (depth 0) reprojects by rotation alone.
        assert!(reproject(b.inverse(), a, Vec2::ZERO, 0.0).is_some());
    }

    #[test]
    fn jitter_shifts_by_whole_ndc_offset() {
        let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.0, 0.1);
        let j = Vec2::new(0.01, -0.02);
        let p = Vec4::new(0.3, -0.2, -5.0, 1.0);
        let (c0, c1) = (proj * p, jittered(proj, j) * p);
        let d = Vec2::new(c1.x / c1.w - c0.x / c0.w, c1.y / c1.w - c0.y / c0.w);
        assert!((d - j).length() < 1e-5);
    }
}
