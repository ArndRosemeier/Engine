//! Screen-space ambient occlusion from the depth prepass.
//!
//! Half-resolution, in three full-screen passes:
//! 1. `fs_ao` reads the scene depth (sample 0 when multisampled), rebuilds the
//!    view-space position and normal, and checks a rotated spiral of
//!    neighbours inside `radius` metres for geometry above the surface. It
//!    writes occlusion and linear depth.
//! 2. and 3. a separable bilateral blur that only mixes pixels at similar
//!    depth, so contact shadows do not bleed across silhouettes.
//!
//! The result multiplies sky and ambient light only (see `pbr_shade`), never
//! the sun, which has its own shadows.
//!
//! The same pass measures edges for weathering ([`crate::world::Weathering`]):
//! how far the surface falls away within a few centimetres, so a block's
//! outside corners read as convex. Blue holds that, lightly blurred.
//!
//! And contact shadows: from each pixel a short march toward the sun through
//! the depth buffer finds the small casters the sun's shadow maps are too
//! coarse for. Alpha holds the sun's visibility; `screen_contact` in the lit
//! shaders multiplies the sun by it.

use crate::render::gpu_kit as kit;
use bytemuck::Zeroable;
use wgpu::util::DeviceExt;

/// Intermediate occlusion + linear depth + edge + contact, before final vertical blur.
const AO_WORK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Final blurred occlusion (R), edge convexity (B) and contact shadow (A);
/// half the bandwidth of Rgba16Float for every lit shader sampling `ao_tex`.
const AO_FINAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SAMPLE_COUNT: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AoParams {
    inv_proj: [[f32; 4]; 4],
    full_size: [f32; 2],
    half_size: [f32; 2],
    /// Full-resolution pixels covered by one metre at one metre depth.
    proj_scale: f32,
    radius: f32,
    intensity: f32,
    /// Metres a neighbour must rise above the surface to occlude it, against
    /// depth noise on flat surfaces.
    bias: f32,
    /// Metres across which an outside corner counts as an edge; 0 measures
    /// no edges.
    edge_radius: f32,
    _pad: [f32; 3],
    /// Toward the sun in view space; `w` the contact-shadow length (0: off).
    sun_view: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<AoParams>() == 128);

/// `ENGINE_CONTACT_SHADOWS=0` turns contact shadows off, to compare.
pub fn contact_env_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::flag("ENGINE_CONTACT_SHADOWS", true))
}

/// What the occlusion should look like, from [`crate::world::AmbientOcclusion`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AoFrame {
    pub projection: glam::Mat4,
    pub fov_y_radians: f32,
    pub radius_m: f32,
    pub intensity: f32,
    /// Edge band width for weathering, 0 when no edges are wanted.
    pub edge_radius_m: f32,
    /// Toward the sun, in view space.
    pub sun_view: glam::Vec3,
    /// Contact-shadow length in metres, 0 for none.
    pub contact_m: f32,
}

struct Targets {
    /// Raw occlusion (`Rgba16Float`), horizontal blur (`Rgba16Float`), and final blurred output (`Rgba8Unorm`).
    a_view: wgpu::TextureView,
    b_view: wgpu::TextureView,
    out_view: wgpu::TextureView,
    ao_bind: wgpu::BindGroup,
    blur_h_bind: wgpu::BindGroup,
    blur_v_bind: wgpu::BindGroup,
    full: [u32; 2],
    half: [u32; 2],
}

pub struct Ssao {
    ao_pipeline: wgpu::RenderPipeline,
    blur_h: wgpu::RenderPipeline,
    blur_v: wgpu::RenderPipeline,
    ao_layout: wgpu::BindGroupLayout,
    blur_layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    targets: Targets,
}

impl Ssao {
    pub fn new(device: &wgpu::Device, depth: &wgpu::Texture, width: u32, height: u32) -> Self {
        let multisampled = depth.sample_count() > 1;
        let ao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao-shader"),
            source: wgpu::ShaderSource::Wgsl(ao_source(multisampled).into()),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao-blur-shader"),
            source: wgpu::ShaderSource::Wgsl(blur_source().into()),
        });
        let uniform_entry = kit::uniform(0, wgpu::ShaderStages::FRAGMENT);
        let ao_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao-layout"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
            ],
        });
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao-blur-layout"),
            entries: &[
                uniform_entry,
                kit::texture(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureViewDimension::D2,
                ),
            ],
        });
        let make = |label: &str,
                    shader: &wgpu::ShaderModule,
                    layout: &wgpu::BindGroupLayout,
                    entry: &str,
                    format: wgpu::TextureFormat| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_full"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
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
        let ao_pipeline = make("ssao", &ao_shader, &ao_layout, "fs_ao", AO_WORK_FORMAT);
        let blur_h = make(
            "ssao-blur-h",
            &blur_shader,
            &blur_layout,
            "fs_blur_h",
            AO_WORK_FORMAT,
        );
        let blur_v = make(
            "ssao-blur-v",
            &blur_shader,
            &blur_layout,
            "fs_blur_v",
            AO_FINAL_FORMAT,
        );
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssao-params"),
            contents: bytemuck::bytes_of(&AoParams::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let targets = create_targets(
            device,
            &ao_layout,
            &blur_layout,
            &params,
            depth,
            width,
            height,
        );
        Self {
            ao_pipeline,
            blur_h,
            blur_v,
            ao_layout,
            blur_layout,
            params,
            targets,
        }
    }

    /// Follow the scene depth texture after a resize.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        depth: &wgpu::Texture,
        width: u32,
        height: u32,
    ) {
        self.targets = create_targets(
            device,
            &self.ao_layout,
            &self.blur_layout,
            &self.params,
            depth,
            width,
            height,
        );
    }

    /// The blurred occlusion (R), edge (B) and contact shadow (A) the lit shaders sample.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.targets.out_view
    }

    pub fn prepare(&self, queue: &wgpu::Queue, frame: AoFrame) {
        let [w, h] = self.targets.full;
        let [hw, hh] = self.targets.half;
        let params = AoParams {
            inv_proj: frame.projection.inverse().to_cols_array_2d(),
            full_size: [w as f32, h as f32],
            half_size: [hw as f32, hh as f32],
            proj_scale: h as f32 / (2.0 * (frame.fov_y_radians * 0.5).tan()),
            radius: frame.radius_m,
            intensity: frame.intensity,
            bias: 0.01,
            edge_radius: frame.edge_radius_m,
            _pad: [0.0; 3],
            sun_view: frame.sun_view.extend(frame.contact_m).into(),
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let t = &self.targets;
        let passes: [(
            &str,
            &wgpu::RenderPipeline,
            &wgpu::BindGroup,
            &wgpu::TextureView,
        ); 3] = [
            ("ssao", &self.ao_pipeline, &t.ao_bind, &t.a_view),
            ("ssao-blur-h", &self.blur_h, &t.blur_h_bind, &t.b_view),
            ("ssao-blur-v", &self.blur_v, &t.blur_v_bind, &t.out_view),
        ];
        for (label, pipeline, bind, target) in passes {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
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
    }
}

fn ao_source(multisampled: bool) -> String {
    let depth_type = if multisampled {
        "texture_depth_multisampled_2d"
    } else {
        "texture_depth_2d"
    };
    format!("{COMMON_WGSL}{AO_WGSL}")
        .replace("DEPTH_TYPE", depth_type)
        .replace("SAMPLE_COUNT", &format!("{SAMPLE_COUNT}"))
}

fn blur_source() -> String {
    format!("{COMMON_WGSL}{BLUR_WGSL}")
}

fn create_targets(
    device: &wgpu::Device,
    ao_layout: &wgpu::BindGroupLayout,
    blur_layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    depth: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Targets {
    let half = [width.div_ceil(2).max(1), height.div_ceil(2).max(1)];
    let make = |label: &str, format: wgpu::TextureFormat| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: half[0],
                height: half[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let a = make("ssao-a", AO_WORK_FORMAT);
    let b = make("ssao-b", AO_WORK_FORMAT);
    let out = make("ssao-out", AO_FINAL_FORMAT);
    let a_view = a.create_view(&wgpu::TextureViewDescriptor::default());
    let b_view = b.create_view(&wgpu::TextureViewDescriptor::default());
    let out_view = out.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor {
        label: Some("ssao-depth"),
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    });
    let bind = |label: &str, layout: &wgpu::BindGroupLayout, view: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view),
                },
            ],
        })
    };
    Targets {
        ao_bind: bind("ssao-bind", ao_layout, &depth_view),
        blur_h_bind: bind("ssao-blur-h-bind", blur_layout, &a_view),
        blur_v_bind: bind("ssao-blur-v-bind", blur_layout, &b_view),
        a_view,
        b_view,
        out_view,
        full: [width, height],
        half,
    }
}

const COMMON_WGSL: &str = r#"
struct AoParams {
    inv_proj: mat4x4<f32>,
    full_size: vec2<f32>,
    half_size: vec2<f32>,
    proj_scale: f32,
    radius: f32,
    intensity: f32,
    bias: f32,
    edge_radius: f32,
    sun_view: vec4<f32>,
};

@group(0) @binding(0) var<uniform> p: AoParams;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// Linear depth stored for the sky, beyond any surface.
const FAR_DEPTH: f32 = 60000.0;
"#;

const AO_WGSL: &str = r#"
@group(0) @binding(1) var depth_tex: DEPTH_TYPE;

fn load_depth(px: vec2<i32>) -> f32 {
    let c = clamp(px, vec2<i32>(0), vec2<i32>(p.full_size) - vec2<i32>(1));
    return textureLoad(depth_tex, c, 0);
}

fn view_z(d: f32) -> f32 {
    return p.inv_proj[3][2] / (d * p.inv_proj[2][3] + p.inv_proj[3][3]);
}

fn view_pos(px: vec2<i32>, d: f32) -> vec3<f32> {
    let inv_w = 1.0 / (d * p.inv_proj[2][3] + p.inv_proj[3][3]);
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / p.full_size;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return vec3<f32>(
        ndc.x * p.inv_proj[0][0] * inv_w,
        ndc.y * p.inv_proj[1][1] * inv_w,
        p.inv_proj[3][2] * inv_w,
    );
}

// Off-screen taps take the border pixel, position and depth both, so they
// do not invent a surface beyond the screen edge.
fn view_at(px: vec2<i32>) -> vec3<f32> {
    let c = clamp(px, vec2<i32>(0), vec2<i32>(p.full_size) - vec2<i32>(1));
    return view_pos(c, load_depth(c));
}

// How much of the light from all round is left where `hidden` of it is taken
// away. The sum has no upper end: deep in a bush it is several times the whole,
// and cut off at nothing left, the bush was a pitch black hole under a grey sky.
// Some light always finds its way in from leaf to leaf, so the last part fades
// towards an eighth instead. Down to 0.4 nothing changes.
fn light_left(hidden: f32) -> f32 {
    if hidden <= 0.6 {
        return 1.0 - max(hidden, 0.0);
    }
    return 0.125 + 0.275 * exp((0.6 - hidden) / 0.275);
}

@fragment
fn fs_ao(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let cp = vec2<i32>(frag.xy) * 2;
    let d = load_depth(cp);
    // Reversed-Z: the sky clears to 0 and nothing occludes it.
    if d <= 0.0 {
        return vec4<f32>(1.0, FAR_DEPTH, 0.0, 1.0);
    }
    let pos = view_pos(cp, d);
    let depth = -pos.z;

    // Normal from the neighbour on the flatter side, so silhouettes do not
    // tilt it toward the background.
    let pr = view_at(cp + vec2<i32>(1, 0));
    let pl = view_at(cp - vec2<i32>(1, 0));
    let pd = view_at(cp + vec2<i32>(0, 1));
    let pu = view_at(cp - vec2<i32>(0, 1));
    let dx = select(pr - pos, pos - pl, abs(pl.z - pos.z) < abs(pr.z - pos.z));
    let dy = select(pd - pos, pos - pu, abs(pu.z - pos.z) < abs(pd.z - pos.z));
    var n = normalize(cross(dx, dy));
    if dot(n, pos) > 0.0 {
        n = -n;
    }
    // Interleaved gradient noise rotates the spiral per pixel; the blur
    // removes the pattern.
    let noise = fract(52.9829189 * fract(dot(frag.xy, vec2<f32>(0.06711056, 0.00583715))));
    let spin = noise * 6.2831853;
    let edge = edge_convexity(cp, pos, n, depth, spin);
    let contact = contact_shadow(pos, n, depth, noise);

    let radius_px = min(p.radius * p.proj_scale / depth, p.full_size.y * 0.12);
    if radius_px < 1.5 {
        return vec4<f32>(1.0, depth, edge, contact);
    }
    // Close to the camera the reach is less than `radius`: what it may cover
    // of the screen ends it. The sum is weighed by the metres really looked
    // at, or every shallow fold near the eye is drawn as a dark line.
    let reach = radius_px * depth / p.proj_scale;
    let r2 = reach * reach;
    var sum = 0.0;
    for (var i = 0; i < SAMPLE_COUNT; i++) {
        let a = (f32(i) + 0.5) / f32(SAMPLE_COUNT);
        let angle = a * 7.0 * 6.2831853 + spin;
        let offset = vec2<f32>(cos(angle), sin(angle)) * (a * radius_px);
        let q = cp + vec2<i32>(round(offset));
        let v = view_at(q) - pos;
        let vv = dot(v, v);
        // Alchemy AO: height above the surface over squared distance, so
        // close occluders count most. The bias grows with depth, as the
        // reconstruction error does.
        let falloff = max(1.0 - vv / r2, 0.0);
        let rise = dot(v, n) - (p.bias + depth * 0.002);
        sum += max(rise, 0.0) / (vv + 0.01 * r2) * falloff;
    }
    let ao = light_left(p.intensity * reach * sum / f32(SAMPLE_COUNT));
    return vec4<f32>(ao, depth, edge, contact);
}

// Where a view-space point lands on screen, in full-resolution pixels.
fn project_px(q: vec3<f32>) -> vec2<f32> {
    return p.full_size * 0.5 + vec2<f32>(q.x, -q.y) / -q.z * p.proj_scale;
}

const CONTACT_STEPS: i32 = 16;

// Sun visibility from small casters close by: march `sun_view.w` metres
// toward the sun and look for a surface in front of the ray, but not so far
// in front that it is something else entirely (a thickness test). 1 lit.
fn contact_shadow(pos: vec3<f32>, n: vec3<f32>, depth: f32, noise: f32) -> f32 {
    let len = p.sun_view.w;
    let l = p.sun_view.xyz;
    // Surfaces turned from the sun get none of it anyway.
    if len <= 0.0 || dot(n, l) <= 0.0 {
        return 1.0;
    }
    let fade = 1.0 - smoothstep(40.0, 80.0, depth);
    // Too short on screen to find anything.
    if fade <= 0.0 || len * p.proj_scale / depth < 2.0 {
        return 1.0;
    }
    let start = pos + n * (0.01 + depth * 0.002);
    let last = vec2<f32>(p.full_size) - vec2<f32>(1.0);
    for (var i = 0; i < CONTACT_STEPS; i++) {
        let f = (f32(i) + noise) / f32(CONTACT_STEPS);
        let t = len * f;
        let q = start + l * t;
        if q.z > -0.05 {
            break;
        }
        let px = project_px(q);
        if any(px < vec2<f32>(0.0)) || any(px > last) {
            break;
        }
        let sz = view_z(load_depth(vec2<i32>(px)));
        // How far the surface on screen stands in front of the ray point.
        let gap = sz - q.z;
        let bias = 0.005 + -q.z * 0.0015;
        // As thick as a shin where the ray leaves, a little more along it:
        // with room for more, a leg shades a square of ground behind itself
        // that its shadow never touches. (Thick casters are in the maps.)
        if gap > bias && gap < 0.06 + 0.3 * t {
            // Weaker towards the end of the ray, so its reach has no edge.
            return 1.0 - fade * (1.0 - smoothstep(0.6, 1.0, f));
        }
    }
    return 1.0;
}

// How sharply the surface falls away within `edge_radius` around `pos`:
// 0 on flat ground and in inside corners, near 1 on a block's outside
// corner. Taps that land far off (the background past a silhouette) say
// nothing, so a lone silhouette does not read as an edge.
fn edge_convexity(cp: vec2<i32>, pos: vec3<f32>, n: vec3<f32>, depth: f32, spin: f32) -> f32 {
    let r = p.edge_radius;
    if r <= 0.0 {
        return 0.0;
    }
    let r_px = r * p.proj_scale / depth;
    if r_px < 1.0 {
        return 0.0;
    }
    let reach2 = 9.0 * r * r;
    let bias = 0.15 * r + depth * 0.001;
    var fall = 0.0;
    for (var i = 0; i < 8; i++) {
        let angle = f32(i) * 0.7853982 + spin;
        let ring = select(1.0, 0.5, (i & 1) == 1);
        let offset = vec2<f32>(cos(angle), sin(angle)) * (r_px * ring);
        let v = view_at(cp + vec2<i32>(round(offset))) - pos;
        let vv = dot(v, v);
        if vv > reach2 || vv < 1e-10 {
            continue;
        }
        fall += max(-dot(v, n) - bias * ring, 0.0) * inverseSqrt(vv);
    }
    return saturate(fall * 0.6) * smoothstep(1.0, 3.0, r_px);
}
"#;

const BLUR_WGSL: &str = r#"
@group(0) @binding(1) var src: texture_2d<f32>;

fn blur(frag: vec4<f32>, dir: vec2<i32>) -> vec4<f32> {
    // exp(-i*i / 12.5) for i = 0..=4.
    var spatial = array<f32, 5>(1.0, 0.92311635, 0.72614904, 0.48675226, 0.27803730);
    let c = vec2<i32>(frag.xy);
    let last = vec2<i32>(p.half_size) - vec2<i32>(1);
    let centre = textureLoad(src, c, 0);
    let z = centre.g;
    let inv_z = 25.0 / max(z, 0.1);
    var sum = centre.r;
    var weight = 1.0;
    // Edges keep a narrow kernel: they are thin lines, not soft shading.
    var edge = centre.b;
    var edge_weight = 1.0;
    // Contact shadows keep a narrow kernel too: they are crisp.
    var contact = centre.a;
    var contact_weight = 1.0;
    for (var i = -4; i <= 4; i++) {
        if i == 0 {
            continue;
        }
        let ai = abs(i);
        let s = textureLoad(src, clamp(c + dir * i, vec2<i32>(0), last), 0);
        let similar = max(1.0 - abs(s.g - z) * inv_z, 0.0);
        let w = spatial[ai] * similar;
        sum += s.r * w;
        weight += w;
        if ai == 1 {
            edge += s.b * similar * 0.5;
            edge_weight += similar * 0.5;
        }
        if ai <= 2 {
            let wc = similar * select(0.35, 0.7, ai == 1);
            contact += s.a * wc;
            contact_weight += wc;
        }
    }
    return vec4<f32>(sum / weight, z, edge / edge_weight, contact / contact_weight);
}

@fragment
fn fs_blur_h(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return blur(frag, vec2<i32>(1, 0));
}

@fragment
fn fs_blur_v(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let r = blur(frag, vec2<i32>(0, 1));
    // Packed into Rgba8Unorm: R = ao, G = unused, B = edge convexity, A = contact shadow.
    return vec4<f32>(r.r, 0.0, r.b, r.a);
}
"#;

#[cfg(test)]
mod tests {
    #[test]
    fn scalar_view_pos_matches_full_inv_proj() {
        let proj = glam::camera::rh::proj::directx::perspective(1.0, 16.0 / 9.0, 2000.0, 0.1);
        let inv = proj.inverse();
        let cols = inv.to_cols_array_2d();
        for ndc in [
            glam::Vec2::new(0.0, 0.0),
            glam::Vec2::new(-0.75, 0.42),
            glam::Vec2::new(0.9, -0.8),
        ] {
            for d in [0.001_f32, 0.05, 0.5, 0.99] {
                let full = inv * glam::Vec4::new(ndc.x, ndc.y, d, 1.0);
                let want = full.truncate() / full.w;
                let inv_w = 1.0 / (d * cols[2][3] + cols[3][3]);
                let got = glam::Vec3::new(
                    ndc.x * cols[0][0] * inv_w,
                    ndc.y * cols[1][1] * inv_w,
                    cols[3][2] * inv_w,
                );
                assert!(
                    (got - want).length() < 1e-4,
                    "ndc={ndc} d={d}: got={got} want={want}"
                );
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn the_occlusion_and_edge_shaders_validate() {
        crate::render::assert_valid_wgsl(&super::ao_source(false));
        crate::render::assert_valid_wgsl(&super::ao_source(true));
        crate::render::assert_valid_wgsl(&super::blur_source());
    }
}
