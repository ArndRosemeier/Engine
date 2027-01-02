//! Ripples in space (`crate::ripples`), depth of field, motion blur, the painted
//! view and the dazed one on the GPU (see `crate::lens`): full-screen
//! passes on the finished HDR frame after TAA, reading the scene depth and
//! the motion vectors. Each effect that is on reads one target and writes the
//! other.

use crate::render::gpu_kit as kit;
use glam::{Mat4, Vec3};

use super::postprocess::HDR_FORMAT;
use crate::lens::{Dazed, DepthOfField, MotionBlur, Painted};
use crate::ripples::{RipplesRaw, MAX_RIPPLES};

/// What the lens does to a frame.
#[derive(Clone, Copy)]
pub struct LensLook {
    pub dof: Option<DepthOfField>,
    pub blur: Option<MotionBlur>,
    pub painted: Option<Painted>,
    pub dazed: Option<Dazed>,
    pub ripples: RipplesRaw,
    /// The world's clock, seconds.
    pub time: f32,
}

impl LensLook {
    /// The passes this frame needs, in their order.
    fn passes(&self) -> impl Iterator<Item = Pass> {
        let paint = self.painted.is_some();
        [
            (self.ripples.count > 0, Pass::Ripples),
            (!paint && self.dof.is_some(), Pass::Dof),
            (!paint && self.blur.is_some(), Pass::Blur),
            (paint, Pass::Painted),
            (self.dazed.is_some_and(|d| d.shows()), Pass::Dazed),
        ]
        .into_iter()
        .filter_map(|(on, pass)| on.then_some(pass))
    }

    pub fn any(&self) -> bool {
        self.passes().next().is_some()
    }
}

/// One full-screen pass, and its place in [`LensGpu::pipelines`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Ripples,
    Dof,
    Blur,
    Painted,
    Dazed,
}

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
    vp: [[f32; 4]; 4],
    /// Double sight, narrowing, blur, paleness.
    dazed: [f32; 4],
    /// Lids, time, how many ripples, width over height.
    dazed2: [f32; 4],
    ripples: [[[f32; 4]; 3]; MAX_RIPPLES],
}

const SHADER: &str = r#"
struct Ripple {
    // Its middle and radius.
    at: vec4<f32>,
    // How thick its rim is (m), how far it bends (radians).
    rim: vec4<f32>,
    light: vec4<f32>,
};
struct Lens {
    inv_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    eye: vec4<f32>,
    dof: vec4<f32>,
    dof2: vec4<f32>,
    blur: vec4<f32>,
    painted: vec4<f32>,
    wash: vec4<f32>,
    vp: mat4x4<f32>,
    dazed: vec4<f32>,
    dazed2: vec4<f32>,
    ripples: array<Ripple, 8>,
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
    if m.x == NEW_HERE {
        return center;
    }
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

// How a growing ball of bent space turns light that passes `b` from its
// middle: out at one side of the rim, in at the other, and a weaker ring
// that follows.
fn rim_bend(b: f32, radius: f32, rim: f32) -> f32 {
    let p = (b - radius) / rim;
    let q = (b - radius * 0.74) / (rim * 0.6);
    return 1.65 * (p * exp(-0.5 * p * p) + 0.35 * q * exp(-0.5 * q * q));
}

@fragment
fn fs_ripples(i: VOut) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(color_tex));
    let uv = i.clip.xy / size;
    let far = l.inv_vp * vec4<f32>(ndc_of(uv), 0.0001, 1.0);
    let d = normalize(far.xyz / far.w - l.eye.xyz);
    let seen = distance_at(uv);
    var turn = vec3<f32>(0.0);
    var light = vec3<f32>(0.0);
    var before = 1e6;
    for (var k = 0; k < i32(l.dazed2.z); k++) {
        let r = l.ripples[k];
        let to = r.at.xyz - l.eye.xyz;
        let along = dot(to, d);
        let off = d * along - to;
        let b = length(off);
        // What stands nearer than its middle lies before it.
        if along <= 0.0 || b > r.at.w + 4.0 * r.rim.x || seen < along {
            continue;
        }
        // Not as even as glass.
        let p = (off - d * r.at.w) / max(b, 1e-4);
        let uneven = 1.0 + 0.22 * sin(dot(p, vec3<f32>(3.1, 5.3, 2.3))) * sin(dot(p, vec3<f32>(-4.7, 2.9, 6.1)));
        let bend = rim_bend(b, r.at.w, r.rim.x) * uneven;
        turn += off / max(b, 1e-4) * bend * r.rim.y;
        let edge = (b - r.at.w) / (0.5 * r.rim.x);
        light += r.light.rgb * exp(-edge * edge);
        before = min(before, along);
    }
    let bare = textureSampleLevel(color_tex, lin, uv, 0.0).rgb;
    if dot(turn, turn) < 1e-12 {
        return vec4<f32>(bare + light, 1.0);
    }
    var c = bare;
    // Blue is turned a little further than red.
    for (var k = 0; k < 3; k++) {
        let way = normalize(d + turn * (0.99 + 0.01 * f32(k)));
        let at = l.vp * vec4<f32>(l.eye.xyz + way * 1000.0, 1.0);
        var there = (at.xy / at.w) * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
        // Past the picture's edge: back in from it.
        there = vec2<f32>(1.0) - abs(vec2<f32>(1.0) - abs(there));
        // Nothing that stands before the ripple shows in it.
        if at.w > 0.0 && distance_at(there) > before {
            c[k] = textureSampleLevel(color_tex, lin, there, 0.0)[k];
        }
    }
    return vec4<f32>(c + light, 1.0);
}

@fragment
fn fs_dazed(i: VOut) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(color_tex));
    let uv = i.clip.xy / size;
    let wide = vec2<f32>(l.dazed2.w, 1.0);
    let mid = (uv - vec2<f32>(0.5)) * wide;
    let r = length(mid) / 0.9;
    let t = l.dazed2.y;
    // The two eyes' pictures swim against each other.
    let swim = 0.25 * sin(t * 0.9) + 0.15 * sin(t * 2.3);
    let apart = vec2<f32>(1.0 + swim, 0.22 * sin(t * 1.3)) * 0.5 * l.dazed.x / wide;
    let soft = l.dazed.z * (0.004 + 0.030 * r * r);
    var sum = vec3<f32>(0.0);
    for (var eye = 0; eye < 2; eye++) {
        let side = select(-1.0, 1.0, eye == 1);
        for (var k = 0; k < 12; k++) {
            let a = f32(k) * 2.39996323 + side;
            let o = vec2<f32>(cos(a), sin(a)) * sqrt((f32(k) + 0.5) / 12.0) * soft;
            sum += textureSampleLevel(color_tex, lin, uv + apart * side + o / wide, 0.0).rgb;
        }
    }
    var c = sum / 24.0;
    let grey = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = mix(c, vec3<f32>(grey), l.dazed.w);
    // Sight goes from the edges in, and not evenly.
    let a = atan2(mid.y, mid.x);
    let ragged = 0.05 * sin(a * 3.0 + t * 0.7) + 0.03 * sin(a * 5.0 - t * 1.1);
    let open = mix(1.9, 0.16, sqrt(l.dazed.y)) + ragged * l.dazed.y;
    c *= 1.0 - smoothstep(open * 0.45, open, r) * min(l.dazed.y * 4.0, 1.0);
    // Two lids, the upper one comes down further; lashes blur their edge.
    let lids = l.dazed2.x;
    if lids > 0.0 {
        let arch = 0.20 * mid.x * mid.x;
        let upper = mix(-0.75, 0.12, lids) + arch;
        let lower = mix(0.75, 0.08, lids) - arch;
        let edge = mix(0.16, 0.05, lids);
        let gap = smoothstep(upper - edge, upper + edge, mid.y) * (1.0 - smoothstep(lower - edge, lower + edge, mid.y));
        c *= gap * (1.0 - smoothstep(0.9, 1.0, lids));
    }
    return vec4<f32>(c, 1.0);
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
    let new_here = format!("const NEW_HERE: f32 = {:?};\n", super::motion::NEW_HERE);
    [crate::brush::BRUSH_WGSL, &new_here, SHADER]
        .concat()
        .replace(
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
    /// One for each [`Pass`].
    pipelines: [wgpu::RenderPipeline; 5],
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
            pipelines: [
                make("lens-ripples", "fs_ripples"),
                make("lens-dof", "fs_dof"),
                make("lens-blur", "fs_blur"),
                make("lens-painted", "fs_painted"),
                make("lens-dazed", "fs_dazed"),
            ],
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

    /// Run the passes `look` asks for, reading from `source_view` (without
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
        look: &LensLook,
        own_motion: bool,
    ) -> usize {
        let carried = std::mem::replace(&mut self.carried, Mat4::IDENTITY);
        let prev_vp = self.prev_vp.replace(vp).map_or(vp, |p| p * carried);
        let (w, h) = (size.0.max(1), size.1.max(1));
        let scale = h as f32 / 1080.0;
        let dof_v = look.dof.unwrap_or_default();
        let blur_v = look.blur.unwrap_or_default();
        let painted_v = look.painted.unwrap_or_default();
        let dazed_v = look.dazed.unwrap_or_default();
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
            vp: vp.to_cols_array_2d(),
            dazed: [dazed_v.double, dazed_v.narrow, dazed_v.blur, dazed_v.pale],
            dazed2: [
                dazed_v.lids,
                look.time,
                look.ripples.count as f32,
                w as f32 / h as f32,
            ],
            ripples: look.ripples.rows,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        if self.depth_view.is_none() {
            self.depth_view = Some(depth.create_view(&wgpu::TextureViewDescriptor {
                label: Some("lens-depth"),
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            }));
        }
        // Each pass writes the target that it does not read.
        let first = usize::from(source_key == LensSource::Spare(0));
        let passes: Vec<Pass> = look.passes().collect();
        for k in 0..passes.len().min(2) {
            let _ = self.ensure_spare(device, (first + k) % 2, w, h);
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
        for k in 0..passes.len().saturating_sub(1).min(2) {
            let slot = (first + k) % 2;
            ensure_bind(
                &mut self.binds,
                LensSource::Spare(slot),
                &self.spare[slot].as_ref().expect("lens spare").1,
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

        let (mut from, mut to) = (source_key, first);
        for pass in passes {
            let view = &self.spare[to].as_ref().expect("lens spare").1;
            let pipeline = &self.pipelines[pass as usize];
            run(encoder, pipeline, &self.binds[&from], view);
            from = LensSource::Spare(to);
            to = 1 - to;
        }
        1 - to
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
