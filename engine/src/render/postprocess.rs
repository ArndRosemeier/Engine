//! HDR scene post-processing: wide bloom from a mip chain, then filmic tone
//! mapping (AgX by default, ACES on request).
//!
//! Bloom follows the "next generation post processing" recipe from Call of
//! Duty: Advanced Warfare: the bright part of the scene is filtered down a
//! chain of half-size images (13-tap filter, Karis-weighted on the first step
//! so single hot pixels do not flicker), then added back up with a tent
//! filter. Each level spreads the light twice as far, so the sum is a soft,
//! wide glow instead of one tight halo.

use crate::grading::ColorGrade;
use crate::world::{BloomSettings, EyeAdaptation, ToneMap};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Most bloom levels below the half-size first level. Six levels reach about
/// a sixtieth of the screen, a wide enough glow without washing the image.
const MAX_BLOOM_LEVELS: u32 = 6;

/// The light meter: the scene's log brightness on a coarse grid.
const METER_W: u32 = 64;
const METER_H: u32 = 36;
const METER_GROUPS_X: u32 = METER_W.div_ceil(16);
const METER_GROUPS_Y: u32 = METER_H.div_ceil(16);
const METER_GROUPS: u32 = METER_GROUPS_X * METER_GROUPS_Y;
/// log2 of the mean luminance (after the base exposure) of a view the eye
/// leaves as it is: what the engine's own daylight scenes meter at.
const EYE_KEY_LOG2: f32 = -3.3;

/// Which HDR texture [`Postprocess::encode`] reads from this frame without
/// copying it back into `scene`.
pub enum PostSource<'a> {
    /// The scene target itself (TAA and lens both off).
    Scene,
    /// Ping-pong TAA history slot (`0` or `1`), bound via cached bind groups
    /// registered with [`Postprocess::set_taa_views`].
    TaaHistory(usize),
    /// An external window-sized HDR target (e.g. lens spare `slot`), cached
    /// per `(slot, generation)`.
    External {
        slot: usize,
        generation: u64,
        view: &'a wgpu::TextureView,
    },
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostprocessUniform {
    threshold: f32,
    knee: f32,
    intensity: f32,
    exposure: f32,
    /// One texel of the image this pass reads.
    texel_size: [f32; 2],
    /// 0 = ACES, 1 = AgX.
    tone_map: f32,
    /// Fused RCAS sharpening strength (0 = off, >0 = 5-tap RCAS in composite).
    sharpen: f32,
    /// White balance multiplier (from temperature and tint).
    balance: [f32; 3],
    contrast: f32,
    shadows: [f32; 3],
    saturation: f32,
    highlights: [f32; 3],
    vignette: f32,
    /// Colour mixer strengths (ranges 0..6, the last two of the second
    /// vec4 unused).
    mix_sat: [[f32; 4]; 2],
    /// Colour mixer hue shifts in radians; `mix_hue[1][3]` is 1 when the
    /// mixer is on.
    mix_hue: [[f32; 4]; 2],
}

/// The colour mixer's uniform values: strengths and hue shifts (radians),
/// with the "on" flag in the last slot.
fn mix_uniform(m: &crate::grading::ColorMix) -> ([[f32; 4]; 2], [[f32; 4]; 2]) {
    let s = m.saturation;
    let h = m.hue_deg.map(f32::to_radians);
    let on = if m.is_neutral() { 0.0 } else { 1.0 };
    (
        [[s[0], s[1], s[2], s[3]], [s[4], s[5], 1.0, 1.0]],
        [[h[0], h[1], h[2], h[3]], [h[4], h[5], 0.0, on]],
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct EyeUniform {
    exposure: f32,
    texel_x: f32,
    texel_y: f32,
    _pad: f32,
}

struct Target {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Target {
    fn with_samples(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        samples: u32,
    ) -> Self {
        let usage = if samples > 1 {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        } else {
            // Copy source: water and shimmers copy the scene to refract it.
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            _texture: texture,
            view,
        }
    }
}

/// The bloom mip chain: level 0 is half the window, each next level half again.
struct BloomChain {
    _texture: wgpu::Texture,
    views: Vec<wgpu::TextureView>,
    sizes: Vec<(u32, u32)>,
}

impl BloomChain {
    fn new(device: &wgpu::Device, width: u32, height: u32, format: wgpu::TextureFormat) -> Self {
        let sizes = bloom_sizes(width, height);
        let (w0, h0) = sizes[0];
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom-chain"),
            size: wgpu::Extent3d {
                width: w0,
                height: h0,
                depth_or_array_layers: 1,
            },
            mip_level_count: sizes.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let views = (0..sizes.len() as u32)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("bloom-level"),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        Self {
            _texture: texture,
            views,
            sizes,
        }
    }

    fn levels(&self) -> usize {
        self.views.len()
    }
}

/// Sizes of the bloom levels: half the window, then halving while both sides
/// keep at least 4 pixels (always at least one level).
fn bloom_sizes(width: u32, height: u32) -> Vec<(u32, u32)> {
    let mut w = (width / 2).max(1);
    let mut h = (height / 2).max(1);
    let mut sizes = vec![(w, h)];
    while sizes.len() < MAX_BLOOM_LEVELS as usize && w >= 8 && h >= 8 {
        w /= 2;
        h /= 2;
        sizes.push((w, h));
    }
    sizes
}

/// Cached bind groups for one HDR input view (`prefilter`, `composite`, and
/// `eye_meter` are the only passes that bind the HDR source).
struct SourceBinds {
    prefilter: wgpu::BindGroup,
    composite: wgpu::BindGroup,
    eye_meter: wgpu::BindGroup,
}

struct Pass {
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

/// Parallel compute eye adaptation: a 16x16 workgroup pass samples the 64x36
/// meter grid with 4x4 taps per cell and reduces each workgroup in LDS to 12
/// partial `(weighted_sum, weight_sum)` pairs; a 16-thread finish pass reduces
/// those 12 pairs into one float copied to the CPU readback buffer.
struct Metering {
    uniform: wgpu::Buffer,
    partials: wgpu::Buffer,
    result: wgpu::Buffer,
    readback: wgpu::Buffer,
    meter_layout: wgpu::BindGroupLayout,
    meter_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,
    reduce_bind: wgpu::BindGroup,
    /// A copy into `readback` was recorded this frame.
    copied: bool,
    /// The read-back buffer is mapping: 0 pending, 1 done, 2 failed.
    mapping: Option<Arc<AtomicU8>>,
    /// The last metered log2 brightness.
    measured: Option<f32>,
    /// The correction now, in stops.
    stops: f32,
    /// Take the next measurement as it is (first frame, after a reset).
    snap: bool,
    last_time: Option<f32>,
    epoch: u64,
}

impl Metering {
    fn new(device: &wgpu::Device) -> Self {
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("eye-meter-uniform"),
            contents: bytemuck::bytes_of(&EyeUniform {
                exposure: 1.0,
                texel_x: 1.0 / METER_W as f32,
                texel_y: 1.0 / METER_H as f32,
                _pad: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let partials = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eye-meter-partials"),
            size: (METER_GROUPS as u64) * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let result = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eye-meter-result"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eye-meter-readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let meter_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eye-meter-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let reduce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eye-reduce-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eye-adaptation-shader"),
            source: wgpu::ShaderSource::Wgsl(EYE_SHADER.into()),
        });
        let meter_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eye-meter-compute"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("eye-meter-pipeline-layout"),
                    bind_group_layouts: &[&meter_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &shader,
            entry_point: Some("cs_eye_meter"),
            compilation_options: Default::default(),
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });
        let reduce_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eye-reduce-compute"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("eye-reduce-pipeline-layout"),
                    bind_group_layouts: &[&reduce_layout],
                    push_constant_ranges: &[],
                }),
            ),
            module: &shader,
            entry_point: Some("cs_eye_reduce"),
            compilation_options: Default::default(),
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });
        let reduce_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eye-reduce-bind"),
            layout: &reduce_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: partials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: result.as_entire_binding(),
                },
            ],
        });
        Self {
            uniform,
            partials,
            result,
            readback,
            meter_layout,
            meter_pipeline,
            reduce_pipeline,
            reduce_bind,
            copied: false,
            mapping: None,
            measured: None,
            stops: 0.0,
            snap: true,
            last_time: None,
            epoch: 0,
        }
    }

    fn make_meter_bind(
        &self,
        device: &wgpu::Device,
        sampler: &wgpu::Sampler,
        source: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eye-meter-bind"),
            layout: &self.meter_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.partials.as_entire_binding(),
                },
            ],
        })
    }

    /// Pick up a finished read-back. In a verify run it was waited for.
    fn collect(&mut self, device: &wgpu::Device) {
        let Some(flag) = self.mapping.as_ref() else {
            return;
        };
        if flag.load(Ordering::Acquire) == 0 {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        match flag.load(Ordering::Acquire) {
            0 => {}
            1 => {
                let value = {
                    let bytes = self.readback.slice(..16).get_mapped_range();
                    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                };
                self.readback.unmap();
                self.mapping = None;
                if value.is_finite() {
                    self.measured = Some(value);
                }
            }
            _ => self.mapping = None,
        }
    }

    /// The correction in stops for this frame.
    fn adapt(&mut self, eye: Option<EyeAdaptation>, time: f32, epoch: u64) -> f32 {
        let dt = self
            .last_time
            .map_or(0.0, |last| (time - last).clamp(0.0, 0.25));
        self.last_time = Some(time);
        let Some(eye) = eye else {
            self.stops = 0.0;
            self.snap = true;
            self.measured = None;
            return 0.0;
        };
        if epoch != self.epoch {
            self.epoch = epoch;
            self.snap = true;
            self.measured = None;
        }
        if let Some(measured) = self.measured {
            let target = eye.target_stops(measured, EYE_KEY_LOG2);
            self.stops = if std::mem::take(&mut self.snap) {
                target
            } else {
                eye.step(self.stops, target, dt)
            };
        }
        self.stops
    }

    /// Record the parallel compute meter + reduce passes, and copy the result
    /// to the readback buffer when free.
    fn encode(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        meter_bind: &wgpu::BindGroup,
        exposure: f32,
    ) {
        let params = EyeUniform {
            exposure,
            texel_x: 1.0 / METER_W as f32,
            texel_y: 1.0 / METER_H as f32,
            _pad: 0.0,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eye-meter-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.meter_pipeline);
            pass.set_bind_group(0, meter_bind, &[]);
            pass.dispatch_workgroups(METER_GROUPS_X, METER_GROUPS_Y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eye-reduce-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reduce_pipeline);
            pass.set_bind_group(0, &self.reduce_bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if self.mapping.is_none() {
            encoder.copy_buffer_to_buffer(&self.result, 0, &self.readback, 0, 16);
            self.copied = true;
        }
    }

    fn after_submit(&mut self, device: &wgpu::Device) {
        if !std::mem::take(&mut self.copied) {
            return;
        }
        let flag = Arc::new(AtomicU8::new(0));
        let done = flag.clone();
        self.readback
            .slice(..16)
            .map_async(wgpu::MapMode::Read, move |result| {
                done.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
            });
        self.mapping = Some(flag);
        if crate::verify::steady_frames() {
            let _ = device.poll(wgpu::PollType::Wait);
            self.collect(device);
        }
    }
}

pub struct Postprocess {
    /// The world pass's colour, at the scene's (possibly scaled) size.
    scene: Target,
    /// Multisampled world-pass colour, resolved into `scene`. None without MSAA.
    scene_msaa: Option<Target>,
    bloom_format: wgpu::TextureFormat,
    bloom: BloomChain,
    sampler: wgpu::Sampler,
    layout: wgpu::BindGroupLayout,
    /// Uniform buffer for level 0 prefilter (shared across source bind groups).
    prefilter_uniform: wgpu::Buffer,
    /// Passes for bloom down levels `1..levels` and up steps `0..levels - 1`.
    bloom_passes: Vec<Pass>,
    /// Uniform buffer for composite (shared across source bind groups).
    composite_uniform: wgpu::Buffer,
    /// Cached source bind groups for `scene` itself.
    scene_binds: SourceBinds,
    /// Cached source bind groups for TAA ping-pong history `[0, 1]`.
    taa_binds: Option<[SourceBinds; 2]>,
    /// Cached source bind groups for external targets (lens spares `0` and `1`),
    /// keyed by the external owner's generation counter.
    external_binds: [Option<(u64, SourceBinds)>; 2],
    prefilter: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    /// Eye adaptation: the light meter and the exposure it settles on.
    eye: Metering,
    /// Window size (bloom and tone mapping).
    width: u32,
    height: u32,
    /// Scene size.
    scene_size: (u32, u32),
}

impl Postprocess {
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let bloom_format = if device
            .features()
            .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            HDR_FORMAT
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("postprocess-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("postprocess-layout"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
            label: Some("postprocess-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let make = |label: &str,
                    entry: &str,
                    format: wgpu::TextureFormat,
                    blend: Option<wgpu::BlendState>| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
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
                        format,
                        blend,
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
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let prefilter = make("bloom-prefilter", "fs_prefilter", bloom_format, None);
        let down = make("bloom-down", "fs_down", bloom_format, None);
        let up = make("bloom-up", "fs_up", bloom_format, Some(additive));
        let composite = make("tone-map-composite", "fs_composite", surface_format, None);
        let scene = Target::with_samples(device, "hdr-scene-color", width, height, 1);
        let bloom = BloomChain::new(device, width, height, bloom_format);
        let prefilter_uniform = make_uniform(device, "bloom-prefilter-uniform");
        let composite_uniform = make_uniform(device, "tone-map-composite-uniform");
        let bloom_passes = create_bloom_passes(device, &layout, &sampler, &bloom);
        let eye = Metering::new(device);
        let scene_binds = make_source_binds(
            device,
            &layout,
            &sampler,
            &eye,
            &prefilter_uniform,
            &composite_uniform,
            &scene.view,
            &bloom.views[0],
        );
        Self {
            scene,
            scene_msaa: create_msaa_target(device, width, height),
            bloom_format,
            bloom,
            sampler,
            layout,
            prefilter_uniform,
            bloom_passes,
            composite_uniform,
            scene_binds,
            taa_binds: None,
            external_binds: [None, None],
            prefilter,
            down,
            up,
            composite,
            eye,
            width: width.max(1),
            height: height.max(1),
            scene_size: (width.max(1), height.max(1)),
        }
    }

    /// Cache bind groups for both TAA ping-pong history views so postprocess
    /// reads directly from TAA history with zero copy.
    pub fn set_taa_views(&mut self, device: &wgpu::Device, views: [&wgpu::TextureView; 2]) {
        self.taa_binds = Some(std::array::from_fn(|i| {
            make_source_binds(
                device,
                &self.layout,
                &self.sampler,
                &self.eye,
                &self.prefilter_uniform,
                &self.composite_uniform,
                views[i],
                &self.bloom.views[0],
            )
        }));
    }

    /// New sizes: the scene's (`scene`) and the window's. Call
    /// [`Self::set_taa_views`] after resizing TAA.
    pub fn resize(&mut self, device: &wgpu::Device, scene: (u32, u32), width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        let scene = (scene.0.max(1), scene.1.max(1));
        if self.width == width && self.height == height && self.scene_size == scene {
            return;
        }
        self.scene = Target::with_samples(device, "hdr-scene-color", scene.0, scene.1, 1);
        self.scene_msaa = create_msaa_target(device, scene.0, scene.1);
        self.bloom = BloomChain::new(device, width, height, self.bloom_format);
        self.bloom_passes = create_bloom_passes(device, &self.layout, &self.sampler, &self.bloom);
        self.scene_binds = make_source_binds(
            device,
            &self.layout,
            &self.sampler,
            &self.eye,
            &self.prefilter_uniform,
            &self.composite_uniform,
            &self.scene.view,
            &self.bloom.views[0],
        );
        self.taa_binds = None;
        self.external_binds = [None, None];
        self.width = width;
        self.height = height;
        self.scene_size = scene;
    }

    /// The resolved HDR scene colour.
    pub fn scene_target(&self) -> (&wgpu::TextureView, &wgpu::Texture) {
        (&self.scene.view, &self.scene._texture)
    }

    /// Colour attachment for the world pass: `(view, resolve_target)`.
    pub fn scene_attachment(&self) -> (wgpu::TextureView, Option<wgpu::TextureView>) {
        match &self.scene_msaa {
            Some(msaa) => (msaa.view.clone(), Some(self.scene.view.clone())),
            None => (self.scene.view.clone(), None),
        }
    }

    /// After the frame's commands are submitted: start reading the light
    /// meter back.
    pub fn after_submit(&mut self, device: &wgpu::Device) {
        self.eye.after_submit(device);
    }

    /// The eye's correction this frame, in stops (0 with adaptation off).
    pub fn eye_stops(&self) -> f32 {
        self.eye.stops
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source: PostSource<'_>,
        output: &wgpu::TextureView,
        sharpen: f32,
        settings: BloomSettings,
        grade: ColorGrade,
        tone_map: ToneMap,
        eye: (Option<EyeAdaptation>, f32, u64),
    ) {
        let levels = self.bloom.levels();
        let bloom_on = settings.enabled() && settings.intensity() > 0.0;
        let texel = |(w, h): (u32, u32)| [1.0 / w as f32, 1.0 / h as f32];
        let base_exposure = settings.exposure() * grade.exposure.exp2();
        let (mix_sat, mix_hue) = mix_uniform(&grade.colors);
        let base = PostprocessUniform {
            threshold: settings.threshold(),
            knee: settings.soft_knee(),
            // The upsampled chain is the sum of every level; dividing keeps
            // the overall strength independent of the level count.
            intensity: if bloom_on {
                settings.intensity() / levels as f32
            } else {
                0.0
            },
            exposure: base_exposure,
            texel_size: [0.0, 0.0],
            tone_map: match tone_map {
                ToneMap::Aces => 0.0,
                ToneMap::Agx => 1.0,
            },
            sharpen: sharpen.clamp(0.0, 1.0),
            balance: white_balance(grade.temperature, grade.tint).to_array(),
            contrast: grade.contrast,
            shadows: grade.shadows.to_array(),
            saturation: grade.saturation,
            highlights: grade.highlights.to_array(),
            vignette: grade.vignette,
            mix_sat,
            mix_hue,
        };
        if let PostSource::External {
            slot,
            generation,
            view,
        } = source
        {
            if self.external_binds[slot]
                .as_ref()
                .is_none_or(|(g, _)| *g != generation)
            {
                let binds = make_source_binds(
                    device,
                    &self.layout,
                    &self.sampler,
                    &self.eye,
                    &self.prefilter_uniform,
                    &self.composite_uniform,
                    view,
                    &self.bloom.views[0],
                );
                self.external_binds[slot] = Some((generation, binds));
            }
        }
        let (eye_settings, time, epoch) = eye;
        self.eye.collect(device);
        let stops = self.eye.adapt(eye_settings, time, epoch);
        let src_binds: &SourceBinds = match source {
            PostSource::Scene => &self.scene_binds,
            PostSource::TaaHistory(i) => &self.taa_binds.as_ref().expect("taa views registered")[i],
            PostSource::External { slot, .. } => {
                &self.external_binds[slot]
                    .as_ref()
                    .expect("external binds cached")
                    .1
            }
        };
        if eye_settings.is_some() {
            self.eye
                .encode(queue, encoder, &src_binds.eye_meter, base_exposure);
        }
        let base = PostprocessUniform {
            exposure: base.exposure * stops.exp2(),
            ..base
        };
        let write_buf = |buf: &wgpu::Buffer, texel_size: [f32; 2]| {
            let uniform = PostprocessUniform { texel_size, ..base };
            queue.write_buffer(buf, 0, bytemuck::bytes_of(&uniform));
        };
        if bloom_on {
            // Down level 0 (scene/taa/lens -> bloom[0]) via cached source bind.
            write_buf(&self.prefilter_uniform, texel((self.width, self.height)));
            draw_fullscreen(
                encoder,
                "bloom-down-pass",
                &self.bloom.views[0],
                &self.prefilter,
                &src_binds.prefilter,
                true,
            );
            // Down levels 1..levels.
            for level in 1..levels {
                let pass = &self.bloom_passes[level - 1];
                write_buf(&pass.uniform, texel(self.bloom.sizes[level - 1]));
                draw_fullscreen(
                    encoder,
                    "bloom-down-pass",
                    &self.bloom.views[level],
                    &self.down,
                    &pass.bind,
                    true,
                );
            }
            // Up: add each smaller level onto the next larger one.
            for step in 0..levels - 1 {
                let target = levels - 2 - step;
                let pass = &self.bloom_passes[(levels - 1) + step];
                write_buf(&pass.uniform, texel(self.bloom.sizes[target + 1]));
                draw_fullscreen(
                    encoder,
                    "bloom-up-pass",
                    &self.bloom.views[target],
                    &self.up,
                    &pass.bind,
                    false,
                );
            }
        }
        write_buf(&self.composite_uniform, texel((self.width, self.height)));
        draw_fullscreen(
            encoder,
            "tone-map-composite-pass",
            output,
            &self.composite,
            &src_binds.composite,
            true,
        );
    }
}

/// A colour multiplier for white balance: temperature warms (red up, blue
/// down) or cools, tint greens or magentas; overall brightness is kept.
pub(crate) fn white_balance(temperature: f32, tint: f32) -> glam::Vec3 {
    let c = glam::Vec3::new(
        1.0 + 0.22 * temperature - 0.08 * tint,
        1.0 + 0.16 * tint,
        1.0 - 0.22 * temperature - 0.08 * tint,
    )
    .max(glam::Vec3::splat(0.05));
    let luma = c.dot(glam::Vec3::new(0.2126, 0.7152, 0.0722));
    c / luma
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_msaa_target(device: &wgpu::Device, width: u32, height: u32) -> Option<Target> {
    let samples = super::stencil::scene_samples();
    (samples > 1)
        .then(|| Target::with_samples(device, "hdr-scene-color-msaa", width, height, samples))
}

fn make_uniform(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(&PostprocessUniform {
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.0,
            exposure: 1.0,
            texel_size: [1.0, 1.0],
            tone_map: 1.0,
            sharpen: 0.0,
            balance: [1.0; 3],
            contrast: 1.0,
            shadows: [1.0; 3],
            saturation: 1.0,
            highlights: [1.0; 3],
            vignette: 0.0,
            mix_sat: [[1.0; 4]; 2],
            mix_hue: [[0.0; 4]; 2],
        }),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

fn make_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    label: &str,
    first: &wgpu::TextureView,
    second: &wgpu::TextureView,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(first),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(second),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: uniform.as_entire_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_source_binds(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    eye: &Metering,
    prefilter_uniform: &wgpu::Buffer,
    composite_uniform: &wgpu::Buffer,
    source: &wgpu::TextureView,
    bloom0: &wgpu::TextureView,
) -> SourceBinds {
    SourceBinds {
        prefilter: make_bind(
            device,
            layout,
            sampler,
            "bloom-prefilter-bind",
            source,
            source,
            prefilter_uniform,
        ),
        composite: make_bind(
            device,
            layout,
            sampler,
            "tone-map-composite-bind",
            source,
            bloom0,
            composite_uniform,
        ),
        eye_meter: eye.make_meter_bind(device, sampler, source),
    }
}

/// Uniforms and bind groups for bloom down levels `1..levels` and up steps.
fn create_bloom_passes(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    bloom: &BloomChain,
) -> Vec<Pass> {
    let levels = bloom.levels();
    let mut passes = Vec::with_capacity((levels - 1) * 2);
    for level in 1..levels {
        let uniform = make_uniform(device, "bloom-down");
        let source = &bloom.views[level - 1];
        let bind = make_bind(
            device,
            layout,
            sampler,
            "bloom-down",
            source,
            source,
            &uniform,
        );
        passes.push(Pass { uniform, bind });
    }
    for step in 0..levels - 1 {
        let uniform = make_uniform(device, "bloom-up");
        let source = &bloom.views[levels - 1 - step];
        let bind = make_bind(
            device, layout, sampler, "bloom-up", source, source, &uniform,
        );
        passes.push(Pass { uniform, bind });
    }
    passes
}

fn draw_fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    output: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind: &wgpu::BindGroup,
    clear: bool,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: output,
            resolve_target: None,
            ops: wgpu::Operations {
                load: if clear {
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                } else {
                    wgpu::LoadOp::Load
                },
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.draw(0..3, 0..1);
}

#[cfg(test)]
/// CPU copy of the shader's ACES curve (Narkowicz fit), for tests and tools.
pub(crate) fn aces_tone_map(color: glam::Vec3, exposure: f32) -> glam::Vec3 {
    let x = color * exposure;
    ((x * (2.51 * x + glam::Vec3::splat(0.03)))
        / (x * (2.43 * x + glam::Vec3::splat(0.59)) + glam::Vec3::splat(0.14)))
    .clamp(glam::Vec3::ZERO, glam::Vec3::ONE)
}

#[cfg(test)]
/// AgX keeps bright colours from turning into flat cyan, yellow or magenta
/// blobs: they fade towards white the way film does. Without a correction it
/// is a little darker and greyer than ACES in mid tones, so the engine adds
/// this much exposure and a gentle "punchy" look on top.
const AGX_EXPOSURE: f32 = 1.25;

#[cfg(test)]
/// CPU copy of the shader's AgX curve, for tests and tools. Returns linear
/// display colour.
pub(crate) fn agx_tone_map(color: glam::Vec3, exposure: f32) -> glam::Vec3 {
    use glam::{Mat3, Vec3};
    // Inset into the AgX working space (columns, as in the shader).
    let inset = Mat3::from_cols(
        Vec3::new(0.842_479_06, 0.042_328_24, 0.042_375_655),
        Vec3::new(0.078_433_6, 0.878_468_64, 0.078_433_6),
        Vec3::new(0.079_223_745, 0.079_166_13, 0.879_143),
    );
    let outset = Mat3::from_cols(
        Vec3::new(1.196_879, -0.052_896_85, -0.052_971_635),
        Vec3::new(-0.098_020_88, 1.151_903_1, -0.098_043_45),
        Vec3::new(-0.099_029_74, -0.098_961_18, 1.151_073_7),
    );
    let (min_ev, max_ev) = (-12.473_93_f32, 4.026_069_f32);
    let v = inset * (color * exposure * AGX_EXPOSURE);
    let curve = |x: f32| {
        let x = ((x.max(1e-10).log2().clamp(min_ev, max_ev)) - min_ev) / (max_ev - min_ev);
        let x2 = x * x;
        let x4 = x2 * x2;
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
            - 0.00232
    };
    let v = Vec3::new(curve(v.x), curve(v.y), curve(v.z));
    let v = agx_look(v);
    let v = outset * v;
    Vec3::new(
        v.x.max(0.0).powf(2.2),
        v.y.max(0.0).powf(2.2),
        v.z.max(0.0).powf(2.2),
    )
    .clamp(Vec3::ZERO, Vec3::ONE)
}

#[cfg(test)]
/// The look applied in AgX's display space: a touch more contrast and
/// saturation than the neutral base (between Blender's "Base" and "Punchy").
fn agx_look(v: glam::Vec3) -> glam::Vec3 {
    let luma = v.dot(glam::Vec3::new(0.2126, 0.7152, 0.0722));
    let v = glam::Vec3::new(
        v.x.max(0.0).powf(1.12),
        v.y.max(0.0).powf(1.12),
        v.z.max(0.0).powf(1.12),
    );
    let luma_c = luma.max(0.0).powf(1.12);
    glam::Vec3::splat(luma_c) + (v - glam::Vec3::splat(luma_c)) * 1.15
}

const EYE_SHADER: &str = r#"
struct EyeParams { exposure: f32, texel_x: f32, texel_y: f32, pad: f32 };
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lin_samp: sampler;
@group(0) @binding(2) var<uniform> ep: EyeParams;
@group(0) @binding(3) var<storage, read_write> partials: array<vec2<f32>, 12>;

fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn clean(c: vec3<f32>) -> vec3<f32> {
    if finite(c.r) && finite(c.g) && finite(c.b) { return c; }
    return vec3<f32>(0.0);
}
fn luma(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

var<workgroup> s_sum: array<vec2<f32>, 256>;

// 16x16 workgroup covering the 64x36 meter grid (4x3 = 12 workgroups): each
// thread takes 4x4 taps, applies the centre Gaussian weight, and tree-reduces
// in LDS to one `(weighted_sum, weight_sum)` pair per workgroup.
@compute @workgroup_size(16, 16)
fn cs_eye_meter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    var acc = vec2<f32>(0.0);
    if gid.x < 64u && gid.y < 36u {
        let texel = vec2<f32>(ep.texel_x, ep.texel_y);
        let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) * texel;
        var s = 0.0;
        for (var j = 0; j < 4; j++) {
            for (var i = 0; i < 4; i++) {
                let o = (vec2<f32>(f32(i), f32(j)) + 0.5) * 0.25 - 0.5;
                let c = clean(textureSampleLevel(src_tex, lin_samp, uv + o * texel, 0.0).rgb);
                s += clamp(log2(max(luma(c) * ep.exposure, 1e-6)), -14.0, -1.0);
            }
        }
        let cell = s / 16.0;
        let d = uv - 0.5;
        let w = 0.35 + exp(-dot(d, d) * 8.0);
        acc = vec2<f32>(cell * w, w);
    }
    s_sum[li] = acc;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if li < stride {
            s_sum[li] += s_sum[li + stride];
        }
        workgroupBarrier();
    }
    if li == 0u {
        partials[wg.y * 4u + wg.x] = s_sum[0];
    }
}

@group(0) @binding(0) var<storage, read> reduce_in: array<vec2<f32>, 12>;
@group(0) @binding(1) var<storage, read_write> reduce_out: array<vec4<f32>, 1>;
var<workgroup> r_sum: array<vec2<f32>, 16>;

@compute @workgroup_size(16)
fn cs_eye_reduce(@builtin(local_invocation_index) li: u32) {
    r_sum[li] = select(vec2<f32>(0.0), reduce_in[min(li, 11u)], li < 12u);
    workgroupBarrier();
    for (var stride = 8u; stride > 0u; stride >>= 1u) {
        if li < stride {
            r_sum[li] += r_sum[li + stride];
        }
        workgroupBarrier();
    }
    if li == 0u {
        let mean = r_sum[0].x / max(r_sum[0].y, 1e-6);
        reduce_out[0] = vec4<f32>(mean, 0.0, 0.0, 1.0);
    }
}
"#;

const SHADER: &str = r#"
const AGX_EXPOSURE:f32=1.25;
struct Params { threshold:f32, knee:f32, intensity:f32, exposure:f32, texel_size:vec2<f32>, tone_map:f32, sharpen:f32,
    balance:vec3<f32>, contrast:f32, shadows:vec3<f32>, saturation:f32, highlights:vec3<f32>, vignette:f32,
    mix_sat:array<vec4<f32>,2>, mix_hue:array<vec4<f32>,2> };
@group(0) @binding(0) var primary_tex:texture_2d<f32>;
@group(0) @binding(1) var secondary_tex:texture_2d<f32>;
@group(0) @binding(2) var linear_sampler:sampler;
@group(0) @binding(3) var<uniform> p:Params;
struct VOut { @builtin(position) clip:vec4<f32>, @location(0) uv:vec2<f32> };
@vertex fn vs_main(@builtin(vertex_index) i:u32)->VOut {
    let pos=array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0));
    var o:VOut; o.clip=vec4(pos[i],0.0,1.0); o.uv=pos[i]*vec2(0.5,-0.5)+vec2(0.5); return o;
}

// NaN or infinite channels (tested on the bits) read as black, so one
// broken pixel cannot blow a bloom level up across the screen.
fn finite(x:f32)->bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn clean(c:vec3<f32>)->vec3<f32> {
    if finite(c.r) && finite(c.g) && finite(c.b) { return c; }
    return vec3(0.0);
}
fn tap(uv:vec2<f32>, x:f32, y:f32)->vec3<f32> {
    return max(clean(textureSampleLevel(primary_tex, linear_sampler, uv + vec2(x, y) * p.texel_size, 0.0).rgb), vec3(0.0));
}
fn luma(c:vec3<f32>)->f32 { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
// Karis average weight: hot pixels count less, so they cannot flicker.
fn karis(c:vec3<f32>)->f32 { return 1.0 / (1.0 + luma(c)); }

// 13 taps in five overlapping 2x2 boxes (Jimenez 2014).
struct Taps { a:vec3<f32>, b:vec3<f32>, c:vec3<f32>, d:vec3<f32>, e:vec3<f32>, f:vec3<f32>, g:vec3<f32>,
              h:vec3<f32>, i:vec3<f32>, j:vec3<f32>, k:vec3<f32>, l:vec3<f32>, m:vec3<f32> };
fn taps13(uv:vec2<f32>)->Taps {
    var t:Taps;
    t.a=tap(uv,-2.0,-2.0); t.b=tap(uv,0.0,-2.0); t.c=tap(uv,2.0,-2.0);
    t.d=tap(uv,-2.0,0.0);  t.e=tap(uv,0.0,0.0);  t.f=tap(uv,2.0,0.0);
    t.g=tap(uv,-2.0,2.0);  t.h=tap(uv,0.0,2.0);  t.i=tap(uv,2.0,2.0);
    t.j=tap(uv,-1.0,-1.0); t.k=tap(uv,1.0,-1.0); t.l=tap(uv,-1.0,1.0); t.m=tap(uv,1.0,1.0);
    return t;
}

// First step: threshold the scene with a soft knee, Karis-weighted.
@fragment fn fs_prefilter(v:VOut)->@location(0) vec4<f32> {
    let t=taps13(v.uv);
    let g0=(t.j+t.k+t.l+t.m)*0.25;
    let g1=(t.a+t.b+t.d+t.e)*0.25;
    let g2=(t.b+t.c+t.e+t.f)*0.25;
    let g3=(t.d+t.e+t.g+t.h)*0.25;
    let g4=(t.e+t.f+t.h+t.i)*0.25;
    let w0=karis(g0)*0.5; let w1=karis(g1)*0.125; let w2=karis(g2)*0.125; let w3=karis(g3)*0.125; let w4=karis(g4)*0.125;
    var c=(g0*w0+g1*w1+g2*w2+g3*w3+g4*w4)/max(w0+w1+w2+w3+w4, 1e-5);
    c=clamp(c, vec3(0.0), vec3(64.0));
    let brightness=max(c.r,max(c.g,c.b));
    let knee=max(p.knee*p.threshold,1e-4);
    let soft=clamp(brightness-p.threshold+knee,0.0,2.0*knee);
    let contribution=max(brightness-p.threshold, soft*soft/(4.0*knee));
    return vec4(max(c*(contribution/max(brightness,1e-4)), vec3(0.0)),1.0);
}

@fragment fn fs_down(v:VOut)->@location(0) vec4<f32> {
    let t=taps13(v.uv);
    let c=t.e*0.125+(t.a+t.c+t.g+t.i)*0.03125+(t.b+t.d+t.f+t.h)*0.0625+(t.j+t.k+t.l+t.m)*0.125;
    return vec4(max(c, vec3(0.0)),1.0);
}

// 3x3 tent from the smaller level, added onto the larger one by blending.
@fragment fn fs_up(v:VOut)->@location(0) vec4<f32> {
    var c=tap(v.uv,0.0,0.0)*4.0;
    c+=(tap(v.uv,-1.0,0.0)+tap(v.uv,1.0,0.0)+tap(v.uv,0.0,-1.0)+tap(v.uv,0.0,1.0))*2.0;
    c+=tap(v.uv,-1.0,-1.0)+tap(v.uv,1.0,-1.0)+tap(v.uv,-1.0,1.0)+tap(v.uv,1.0,1.0);
    return vec4(max(c/16.0, vec3(0.0)),1.0);
}

fn squash(c:vec3<f32>)->vec3<f32> {
    return c / (1.0 + max(c.r, max(c.g, c.b)));
}
fn unsquash(c:vec3<f32>)->vec3<f32> {
    return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4);
}
// Fused 5-tap FSR 1 RCAS on the tone-squashed HDR scene (identical to taa::fs_rcas).
fn rcas_scene(at:vec2<f32>, amount:f32)->vec3<f32> {
    let size=vec2<i32>(textureDimensions(primary_tex));
    let px=clamp(vec2<i32>(at), vec2<i32>(0), size - 1);
    let e=squash(max(clean(textureLoad(primary_tex, px, 0).rgb), vec3<f32>(0.0)));
    let b=squash(max(clean(textureLoad(primary_tex, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), size - 1), 0).rgb), vec3<f32>(0.0)));
    let d=squash(max(clean(textureLoad(primary_tex, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), size - 1), 0).rgb), vec3<f32>(0.0)));
    let f=squash(max(clean(textureLoad(primary_tex, clamp(px + vec2<i32>(1, 0), vec2<i32>(0), size - 1), 0).rgb), vec3<f32>(0.0)));
    let h=squash(max(clean(textureLoad(primary_tex, clamp(px + vec2<i32>(0, 1), vec2<i32>(0), size - 1), 0).rgb), vec3<f32>(0.0)));
    let mn=min(min(b, d), min(f, h));
    let mx=max(max(b, d), max(f, h));
    let hit_min=mn / max(4.0 * mx, vec3<f32>(1e-5));
    let hit_max=(1.0 - mx) / min(4.0 * mn - 4.0, vec3<f32>(-1e-5));
    let lobe3=max(-hit_min, hit_max);
    let lobe=max(-0.1875, min(max(lobe3.r, max(lobe3.g, lobe3.b)), 0.0)) * amount;
    let out=(lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
    return unsquash(clamp(out, vec3<f32>(0.0), vec3<f32>(0.999)));
}

fn aces(x:vec3<f32>)->vec3<f32>{return clamp((x*(2.51*x+vec3(0.03)))/(x*(2.43*x+vec3(0.59))+vec3(0.14)),vec3(0.0),vec3(1.0));}

// AgX (Troy Sobotka), with the polynomial fit by Benjamin Wrensch.
fn agx_curve(x:vec3<f32>)->vec3<f32> {
    let x2=x*x; let x4=x2*x2;
    return 15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+0.4298*x2+0.1191*x-0.00232;
}
fn agx(color:vec3<f32>)->vec3<f32> {
    let inset=mat3x3<f32>(
        vec3(0.842479062253094,0.0423282422610123,0.0423756549057051),
        vec3(0.0784335999999992,0.878468636469772,0.0784336),
        vec3(0.0792237451477643,0.0791661274605434,0.879142973793104));
    let outset=mat3x3<f32>(
        vec3(1.19687900512017,-0.0528968517574562,-0.0529716355144438),
        vec3(-0.0980208811401368,1.15190312990417,-0.0980434501171241),
        vec3(-0.0990297440797205,-0.0989611768448433,1.15107367264116));
    let min_ev=-12.47393; let max_ev=4.026069;
    var v=inset*color;
    v=(clamp(log2(max(v,vec3(1e-10))),vec3(min_ev),vec3(max_ev))-min_ev)/(max_ev-min_ev);
    v=agx_curve(v);
    // Look: a touch more contrast and saturation than the neutral base.
    let l=pow(max(luma(v),0.0),1.12);
    v=vec3(l)+(pow(max(v,vec3(0.0)),vec3(1.12))-vec3(l))*1.15;
    v=outset*v;
    // AgX ends in display encoding; the surface wants linear.
    return clamp(pow(max(v,vec3(0.0)),vec3(2.2)),vec3(0.0),vec3(1.0));
}

@fragment fn fs_composite(v:VOut)->@location(0) vec4<f32> {
    var scene:vec3<f32>;
    if p.sharpen > 0.0 {
        scene=rcas_scene(v.clip.xy, p.sharpen);
    } else {
        scene=clean(textureSampleLevel(primary_tex,linear_sampler,v.uv,0.0).rgb);
    }
    var hdr=scene;
    if p.intensity > 0.0 {
        let bloom=textureSampleLevel(secondary_tex,linear_sampler,v.uv,0.0).rgb;
        hdr+=bloom*p.intensity;
    }
    hdr=hdr*p.exposure*p.balance;
    var c:vec3<f32>;
    if p.tone_map>0.5 { c=agx(hdr*AGX_EXPOSURE); } else { c=aces(hdr); }
    return vec4(grade(c,v.uv),1.0);
}
// The colour mixer (ColorMix::at): chroma and hue per hue range, in Oklab.
fn color_mix(c:vec3<f32>)->vec3<f32> {
    let lms=pow(max(mat3x3<f32>(vec3(0.4122214708,0.2119034982,0.0883024619),vec3(0.5363325363,0.6806995451,0.2817188376),
        vec3(0.0514459929,0.1073969566,0.6299787005))*c,vec3(0.0)),vec3(1.0/3.0));
    let lab=mat3x3<f32>(vec3(0.2104542553,1.9779984951,0.0259040371),vec3(0.7936177850,-2.4285922050,0.7827717662),
        vec3(-0.0040720468,0.4505937099,-0.8086757660))*lms;
    let chroma=length(lab.yz);
    if chroma < 1e-5 { return c; }
    let hue=atan2(lab.z,lab.y);
    let centres=array<f32,6>(0.5235988,1.3089969,1.9198622,2.5307274,3.4906585,4.5378561);
    var sum=0.0; var s=0.0; var h=0.0;
    for (var i=0; i<6; i++) {
        let d=atan2(sin(hue-centres[i]),cos(hue-centres[i]));
        let x=clamp(d/0.9599311,-1.0,1.0);
        let w=pow(cos(x*1.5707963),2.0);
        sum+=w; s+=w*(p.mix_sat[i/4][i%4]-1.0); h+=w*p.mix_hue[i/4][i%4];
    }
    let n=max(sum,1.0);
    let c2=chroma*max(1.0+s/n,0.0); let h2=hue+h/n;
    let lab2=vec3(lab.x,c2*cos(h2),c2*sin(h2));
    let lms2=mat3x3<f32>(vec3(1.0,1.0,1.0),vec3(0.3963377774,-0.1055613458,-0.0894841775),
        vec3(0.2158037573,-0.0638541728,-1.2914855480))*lab2;
    let l3=lms2*lms2*lms2;
    return max(mat3x3<f32>(vec3(4.0767416621,-1.2684380046,-0.0041960863),vec3(-3.3077115913,2.6097574011,-0.7034186147),
        vec3(0.2309699292,-0.3413193965,1.7076147010))*l3,vec3(0.0));
}
// The look after tone mapping (linear 0..1): contrast around mid grey,
// saturation, shadow and highlight tints, vignette. Neutral leaves c as is.
fn grade(c_in:vec3<f32>, uv:vec2<f32>)->vec3<f32> {
    var c=max(c_in,vec3(0.0));
    if abs(p.contrast - 1.0) > 1e-4 {
        c=0.18*pow(c/0.18,vec3(p.contrast));
    }
    let l=dot(c,vec3(0.2126,0.7152,0.0722));
    c=max(mix(vec3(l),c,p.saturation),vec3(0.0));
    if p.mix_hue[1].w > 0.5 { c=color_mix(c); }
    let w=smoothstep(0.05,0.6,l);
    c=c*mix(p.shadows,p.highlights,w);
    if p.vignette > 0.0 {
        let d=length((uv-0.5)*vec2(1.0,0.75))*1.6;
        c=c*(1.0-p.vignette*smoothstep(0.35,1.0,d));
    }
    return clamp(c,vec3(0.0),vec3(1.0));
}
"#;

#[cfg(test)]
mod tests {
    #[test]
    fn the_post_shader_is_valid_wgsl() {
        crate::render::assert_valid_wgsl(super::SHADER);
        crate::render::assert_valid_wgsl(super::EYE_SHADER);
    }
    use super::*;

    fn bounded_and_monotonic(curve: fn(glam::Vec3, f32) -> glam::Vec3) {
        let black = curve(glam::Vec3::ZERO, 1.0);
        let grey = curve(glam::Vec3::splat(0.18), 1.0);
        let middle = curve(glam::Vec3::splat(1.0), 1.0);
        let hot = curve(glam::Vec3::splat(16.0), 1.0);
        assert!(black.cmple(glam::Vec3::splat(1e-3)).all(), "{black}");
        assert!(grey.cmpgt(black).all());
        assert!(middle.cmpgt(grey).all());
        assert!(hot.cmpgt(middle).all());
        assert!(hot.cmple(glam::Vec3::ONE).all());
    }

    #[test]
    fn aces_is_bounded_and_monotonic() {
        bounded_and_monotonic(aces_tone_map);
        assert_eq!(aces_tone_map(glam::Vec3::ZERO, 1.0), glam::Vec3::ZERO);
    }

    #[test]
    fn shader_and_cpu_agx_share_the_exposure() {
        assert!(SHADER.contains(&format!("const AGX_EXPOSURE:f32={AGX_EXPOSURE};")));
    }

    #[test]
    fn agx_is_bounded_and_monotonic() {
        bounded_and_monotonic(agx_tone_map);
    }

    #[test]
    fn agx_fades_saturated_highlights_towards_white() {
        // A very bright pure red ends up less saturated than a dim one.
        let sat = |c: glam::Vec3| (c.max_element() - c.min_element()) / c.max_element().max(1e-5);
        let dim = agx_tone_map(glam::Vec3::new(0.3, 0.0, 0.0), 1.0);
        let hot = agx_tone_map(glam::Vec3::new(40.0, 0.0, 0.0), 1.0);
        assert!(sat(hot) < sat(dim) * 0.8, "dim {dim} hot {hot}");
    }

    #[test]
    fn bloom_levels_halve_down_to_a_few_pixels() {
        let sizes = bloom_sizes(1920, 1080);
        assert_eq!(sizes[0], (960, 540));
        assert_eq!(sizes.len(), MAX_BLOOM_LEVELS as usize);
        assert_eq!(sizes[1], (480, 270));
        assert_eq!(bloom_sizes(3, 3), vec![(1, 1)]);
        assert_eq!(bloom_sizes(20, 20).len(), 2);
    }
}

#[cfg(test)]
mod grade_tests {
    #[test]
    fn white_balance_is_neutral_at_zero_and_keeps_brightness() {
        let n = super::white_balance(0.0, 0.0);
        assert!((n - glam::Vec3::ONE).length() < 1e-5);
        let warm = super::white_balance(0.8, 0.2);
        assert!(warm.x > warm.z);
        let luma = warm.dot(glam::Vec3::new(0.2126, 0.7152, 0.0722));
        assert!((luma - 1.0).abs() < 1e-5);
        assert_eq!(std::mem::size_of::<super::PostprocessUniform>(), 144);
    }
}
