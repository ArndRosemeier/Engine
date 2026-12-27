//! Draws [`crate::fx_lines`]: each segment a camera-facing soft ribbon,
//! added to the HDR scene, hidden behind what is nearer (the depth buffer,
//! with a soft fade where a line meets a surface). A painted seal is one
//! row too: a flat disc, or a box in which the drawing is laid on whatever
//! surface the depth buffer shows there.

use crate::fx_lines::{FxLine, SealArt, MAX_FX_LINE_SEGMENTS};
use crate::render::gpu_kit as kit;
use glam::{Mat4, Vec3};
use std::mem::size_of;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SegmentRaw {
    /// xyz start, w width.
    a: [f32; 4],
    /// xyz end, w glow.
    b: [f32; 4],
    /// rgb linear colour, a opacity.
    color: [f32; 4],
    /// A seal's (`a` its middle, `b` one half axis): xyz the other half axis,
    /// w its art + 1 (0: a line). `a`'s w is then its drape.
    seal: [f32; 4],
}

/// The seals' drawings on the card, shared by the main view's lines and a
/// screen view's.
#[derive(Clone)]
pub struct SealArts {
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

/// A drawing's side in texels.
const SEAL_SIDE: u32 = 512;
/// Drawings side by side in the packed picture.
const SEAL_COLUMNS: u32 = 4;

/// The drawings of [`SealArt::ALL`], one after another, each with its mips.
fn seal_texels() -> Vec<u8> {
    use image::imageops::{crop_imm, resize, FilterType};
    let sheet = image::load_from_memory(include_bytes!("seals.webp"))
        .expect("the seals ship with the engine")
        .into_luma8();
    let mut out = Vec::new();
    for i in 0..SealArt::ALL.len() as u32 {
        let (x, y) = (i % SEAL_COLUMNS * SEAL_SIDE, i / SEAL_COLUMNS * SEAL_SIDE);
        let mut level = crop_imm(&sheet, x, y, SEAL_SIDE, SEAL_SIDE).to_image();
        loop {
            out.extend_from_slice(level.as_raw());
            if level.width() == 1 {
                break;
            }
            let half = level.width() / 2;
            level = resize(&level, half, half, FilterType::Triangle);
        }
    }
    out
}

impl SealArts {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        use wgpu::util::DeviceExt;
        let texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("fx seals"),
                size: wgpu::Extent3d {
                    width: SEAL_SIDE,
                    height: SEAL_SIDE,
                    depth_or_array_layers: SealArt::ALL.len() as u32,
                },
                mip_level_count: SEAL_SIDE.ilog2() + 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &seal_texels(),
        );
        Self {
            view: texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            }),
            sampler: kit::linear_sampler(device, "fx seals", wgpu::AddressMode::ClampToEdge, 1),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LineView {
    inv_vp: [[f32; 4]; 4],
    eye: [f32; 3],
    /// Height of the view in pixels.
    height: f32,
    size: [f32; 2],
    /// Pixels per metre at 1 m from the eye.
    px_per_m: f32,
    _pad: f32,
}

pub struct FxLinesGpu {
    segments: wgpu::Buffer,
    view: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    depth_view: wgpu::TextureView,
    bind: Option<wgpu::BindGroup>,
    pub(crate) seals: SealArts,
    rows: Vec<SegmentRaw>,
    /// Draw only inside this rectangle of the target (x, y, w, h pixels):
    /// a screen view's.
    pub(crate) scissor: Option<[u32; 4]>,
}

/// The buffers one view's set writes each frame: the lines and the view.
fn rows(device: &wgpu::Device) -> (wgpu::Buffer, wgpu::Buffer) {
    let segments = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fx-lines"),
        size: (MAX_FX_LINE_SEGMENTS * size_of::<SegmentRaw>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let view = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fx-lines-view"),
        size: size_of::<LineView>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (segments, view)
}

impl FxLinesGpu {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        scene: &wgpu::BindGroupLayout,
        depth: &wgpu::Texture,
        seals: SealArts,
    ) -> Self {
        let multisampled = depth.sample_count() > 1;
        let (segments, view) = rows(device);
        let vs_fs = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fx-lines-layout"),
            entries: &[
                kit::storage(0, vs_fs, true),
                kit::uniform(1, vs_fs),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
                kit::texture(
                    3,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureViewDimension::D2Array,
                ),
                kit::sampler(
                    4,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::SamplerBindingType::Filtering,
                ),
            ],
        });
        let depth_type = if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        };
        let src = format!(
            "{}{}{LINES_WGSL}",
            super::pipeline::LIGHTING_WGSL,
            super::pipeline::SCENE_UNIFORMS_WGSL,
        )
        .replace("DEPTH_TYPE", depth_type)
        .replace("SEAL_SIDE", &format!("{SEAL_SIDE}.0"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fx-lines"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fx-lines-pipeline-layout"),
            bind_group_layouts: &[scene, &layout],
            push_constant_ranges: &[],
        });
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fx-lines"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_line"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_line"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(additive),
                        write_mask: wgpu::ColorWrites::COLOR,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: super::taa::REACTIVE_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Max,
                            },
                            alpha: wgpu::BlendComponent::REPLACE,
                        }),
                        write_mask: wgpu::ColorWrites::RED,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });
        Self {
            segments,
            view,
            layout,
            pipeline,
            depth_view: depth.create_view(&wgpu::TextureViewDescriptor {
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            }),
            bind: None,
            seals,
            rows: Vec::new(),
            scissor: None,
        }
    }

    /// Another set for another view: lines of its own, the pipeline shared.
    pub fn beside(&self, device: &wgpu::Device) -> Self {
        let (segments, view) = rows(device);
        Self {
            segments,
            view,
            layout: self.layout.clone(),
            pipeline: self.pipeline.clone(),
            depth_view: self.depth_view.clone(),
            bind: None,
            seals: self.seals.clone(),
            rows: Vec::new(),
            scissor: None,
        }
    }

    /// The depth buffer was recreated (window resize).
    pub fn set_depth(&mut self, depth: &wgpu::Texture) {
        self.depth_view = depth.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        self.bind = None;
    }

    pub fn sync<'a>(&mut self, lines: impl Iterator<Item = &'a FxLine>) {
        self.rows.clear();
        for line in lines {
            let c = line.color;
            if let Some(seal) = line.seal {
                if self.rows.len() >= MAX_FX_LINE_SEGMENTS {
                    return;
                }
                let [m, a, b] = [0, 1, 2].map(|i| line.points[i]);
                let (a, b) = (a - m, b - m);
                self.rows.push(SegmentRaw {
                    a: [m.x, m.y, m.z, seal.drape],
                    b: [a.x, a.y, a.z, line.glow],
                    color: [c.r, c.g, c.b, line.opacity],
                    seal: [b.x, b.y, b.z, seal.art as u32 as f32 + 1.0],
                });
                continue;
            }
            for (a, b) in line.segments() {
                if self.rows.len() >= MAX_FX_LINE_SEGMENTS {
                    return;
                }
                self.rows.push(SegmentRaw {
                    a: [a.x, a.y, a.z, line.width],
                    b: [b.x, b.y, b.z, line.glow],
                    color: [c.r, c.g, c.b, line.opacity],
                    seal: [0.0; 4],
                });
            }
        }
    }

    /// Whether any line is to be drawn this frame.
    pub fn has_rows(&self) -> bool {
        !self.rows.is_empty()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        reactive: &wgpu::TextureView,
        scene: &wgpu::BindGroup,
        size: (u32, u32),
        view_proj: Mat4,
        projection: Mat4,
        eye: Vec3,
    ) -> bool {
        if self.rows.is_empty() {
            return false;
        }
        queue.write_buffer(&self.segments, 0, bytemuck::cast_slice(&self.rows));
        queue.write_buffer(
            &self.view,
            0,
            bytemuck::bytes_of(&LineView {
                inv_vp: view_proj.inverse().to_cols_array_2d(),
                eye: eye.into(),
                height: size.1 as f32,
                size: [size.0 as f32, size.1 as f32],
                // y scale of the projection: pixels per metre at 1 m.
                px_per_m: projection.y_axis.y * size.1 as f32 * 0.5,
                _pad: 0.0,
            }),
        );
        if self.bind.is_none() {
            self.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fx-lines-bind"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.segments.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.view.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.seals.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.seals.sampler),
                    },
                ],
            }));
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fx-lines"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: reactive,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        if let Some([x, y, w, h]) = self.scissor {
            pass.set_scissor_rect(x, y, w, h);
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, self.bind.as_ref().expect("bind made"), &[]);
        // A line is a quad (the first 6), a seal a box.
        pass.draw(0..VERTICES, 0..self.rows.len() as u32);
        true
    }
}

/// A box's corners; a line uses the first six.
const VERTICES: u32 = 36;

const LINES_WGSL: &str = r#"
struct Seg { a: vec4<f32>, b: vec4<f32>, color: vec4<f32>, seal: vec4<f32> };
struct LineView {
  inv_vp: mat4x4<f32>, eye: vec3<f32>, height: f32, size: vec2<f32>, px_per_m: f32, pad: f32,
};
@group(1) @binding(0) var<storage, read> segs: array<Seg>;
@group(1) @binding(1) var<uniform> lv: LineView;
@group(1) @binding(2) var depth_tex: DEPTH_TYPE;
@group(1) @binding(3) var seal_tex: texture_2d_array<f32>;
@group(1) @binding(4) var seal_samp: sampler;

struct LineOut {
  @builtin(position) clip: vec4<f32>,
  // x: across the line, -1..1; y: brightness scale (thin lines widen
  // to a pixel and a half and dim to keep their light).
  @location(0) across: vec2<f32>,
  @location(1) world: vec3<f32>,
  @location(2) @interpolate(flat) id: u32,
};

// A seal's own box, seen from within as well: only the faces turned away
// from the eye are drawn, so each pixel is shaded once.
fn seal_corner(s: Seg, vi: u32, ii: u32) -> LineOut {
  var o: LineOut;
  let n = normalize(cross(s.b.xyz, s.seal.xyz));
  let face = vi / 6u;
  let q = array<vec2<f32>, 6>(
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
    vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0))[vi % 6u];
  let side = select(-1.0, 1.0, face % 2u == 1u);
  let axis = face / 2u;
  var c = vec3<f32>(q.x, q.y, side);
  if (axis == 1u) { c = vec3<f32>(side, q.x, q.y); }
  if (axis == 2u) { c = vec3<f32>(q.x, side, q.y); }
  // A flat one is a thin box: its plane is found per pixel all the same.
  let high = max(s.a.w, 0.01);
  let p = s.a.xyz + s.b.xyz * c.x + s.seal.xyz * c.y + n * high * c.z;
  let out = array<vec3<f32>, 3>(n, normalize(s.b.xyz), normalize(s.seal.xyz))[axis] * side;
  o.clip = on_screen(vec4<f32>(p, 1.0));
  if (dot(out, p - lv.eye) <= 0.0) { o.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0); }
  o.world = p;
  o.id = ii;
  return o;
}

@vertex fn vs_line(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LineOut {
  let s = segs[ii];
  if (s.seal.w > 0.0) { return seal_corner(s, vi, ii); }
  if (vi >= 6u) { var none: LineOut; none.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0); return none; }
  let a = s.a.xyz;
  let b = s.b.xyz;
  let corner = array<vec2<f32>, 6>(
    vec2(0.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
    vec2(0.0, -1.0), vec2(1.0, 1.0), vec2(0.0, 1.0));
  let c = corner[vi % 6u];
  let p0 = mix(a, b, c.x);
  let along = normalize(b - a + vec3<f32>(1e-6, 0.0, 0.0));
  let to_eye = normalize(lv.eye - p0);
  let side = normalize(cross(along, to_eye) + vec3<f32>(0.0, 1e-6, 0.0));
  // Never thinner than 1.5 pixels: a thinner line flickers between pixels.
  let dist = max(distance(lv.eye, p0), 0.05);
  let min_w = 1.5 * dist / lv.px_per_m;
  let w = max(s.a.w, min_w);
  let half_w = w * 0.5;
  // Caps: stretch the ends out by half a width.
  let cap = along * half_w * (c.x * 2.0 - 1.0);
  let p = p0 + side * half_w * c.y + cap;
  var o: LineOut;
  o.clip = on_screen(vec4<f32>(p, 1.0));
  o.across = vec2<f32>(c.y, s.a.w / w);
  o.world = p;
  o.id = ii;
  return o;
}

struct LineFrag { @location(0) color: vec4<f32>, @location(1) reactive: vec4<f32> };

// The surface seen at this pixel (w 0: the sky).
fn scene_at(frag: vec2<f32>) -> vec4<f32> {
  let d = textureLoad(depth_tex, vec2<i32>(frag), 0);
  if (d <= 0.0) { return vec4<f32>(0.0); }
  let ndc = vec2<f32>(frag.x / lv.size.x * 2.0 - 1.0, 1.0 - frag.y / lv.size.y * 2.0);
  let h = lv.inv_vp * vec4<f32>(ndc, d, 1.0);
  return vec4<f32>(land_unbend(h.xyz / h.w, u.eye, u.land_curve), 1.0);
}

fn seal_light(s: Seg, in: LineOut) -> LineFrag {
  let r2 = dot(s.b.xyz, s.b.xyz);
  let n = normalize(cross(s.b.xyz, s.seal.xyz));
  let scene = scene_at(in.clip.xy);
  let ray = normalize(in.world - lv.eye);
  let slant = dot(ray, n);
  let steep = select(slant, 1e-4, abs(slant) < 1e-4);
  let on_plane = lv.eye + ray * clamp(dot(s.a.xyz - lv.eye, n) / steep, 0.0, 1e4);
  var p = on_plane;
  var vis = 1.0;
  if (s.a.w > 0.0) {
    p = scene.xyz;
    let off = abs(dot(p - s.a.xyz, n)) / s.a.w;
    // Laid on what lies as the seal does: not up the legs of who stands on it.
    let across = scene_at(in.clip.xy + vec2<f32>(1.0, 0.0)).xyz - p;
    let down = scene_at(in.clip.xy + vec2<f32>(0.0, 1.0)).xyz - p;
    let faces = abs(dot(normalize(cross(across, down) + vec3<f32>(0.0, 1e-9, 0.0)), n));
    vis = scene.w * (1.0 - smoothstep(0.3, 1.0, off)) * smoothstep(0.45, 0.75, faces);
  } else if (scene.w > 0.0) {
    vis = clamp((distance(scene.xyz, lv.eye) - distance(p, lv.eye)) / 0.05 + 0.5, 0.0, 1.0);
  }
  let q = vec2<f32>(dot(p - s.a.xyz, s.b.xyz), dot(p - s.a.xyz, s.seal.xyz)) / r2;
  let r = length(q);
  // A pixel's size on the drawing (derivatives jump where the depth does).
  let texels = distance(p, lv.eye) / lv.px_per_m / sqrt(max(abs(slant), 0.05)) * SEAL_SIDE / (2.0 * sqrt(r2));
  let ink = textureSampleLevel(seal_tex, seal_samp, q * 0.5 + 0.5, i32(s.seal.w) - 1, log2(max(texels, 1.0))).r;
  // It draws itself on round the rim, the middle last, and goes the same way.
  let round = fract(atan2(q.y, q.x) / 6.2831853 + r * 0.35);
  let order = round * 0.7 + (1.0 - r) * 0.3;
  let on = smoothstep(order - 0.12, order + 0.03, s.color.a * 1.15);
  // Light runs round the lines.
  let run = 0.72 + 0.28 * sin(round * 12.566371 - u.time * 1.7 + r * 5.0);
  let edge = 1.0 - smoothstep(0.04, 0.16, abs(order - s.color.a * 1.15));
  let k = vis * on * select(0.0, 1.0, r < 1.0);
  let tint = s.color.rgb;
  let hot = ink * ink * ink;
  // Faint washes between the lines stay faint, so the drawing reads.
  let line = ink * mix(ink, 1.0, 0.25);
  let lit = (tint * line * run + mix(tint, vec3<f32>(1.0), 0.35) * hot * (0.55 + edge)) * s.b.w;
  return LineFrag(vec4<f32>(lit * k, 0.0), vec4<f32>(clamp(ink * 2.0, 0.0, 1.0) * k * 0.8, 0.0, 0.0, 0.0));
}

@fragment fn fs_line(in: LineOut) -> LineFrag {
  let s = segs[in.id];
  if (s.seal.w > 0.0) { return seal_light(s, in); }
  // Behind something nearer: gone, fading out over a few centimetres.
  var vis = 1.0;
  let scene = scene_at(in.clip.xy);
  if (scene.w > 0.0) {
    vis = clamp((distance(scene.xyz, lv.eye) - distance(in.world, lv.eye)) / 0.05 + 0.5, 0.0, 1.0);
  }
  let x = abs(in.across.x);
  let body = 1.0 - smoothstep(0.35, 1.0, x);
  let core = 1.0 - smoothstep(0.0, 0.35, x);
  let tint = s.color.rgb;
  // A hot near-white core inside a coloured glow.
  let rgb = (tint * body + mix(tint, vec3<f32>(1.0), 0.6) * core * 0.8) * s.b.w;
  let k = vis * s.color.a * in.across.y;
  return LineFrag(vec4<f32>(rgb * k, 0.0), vec4<f32>(body * vis * 0.8, 0.0, 0.0, 0.0));
}
"#;
