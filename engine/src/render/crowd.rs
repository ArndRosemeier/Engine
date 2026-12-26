//! Crowds on the GPU: each crowd's idle, walk and pose clips baked into a texture
//! of joint matrices (30 frames a second, blended in the vertex shader), and
//! every far agent one instance: one draw per mesh for the whole crowd.

mod visibility;
use super::frustum::Frustum;
use super::material::{map_slots, MapCache};
use super::shadow::CASTER_VIEW_WGSL;
use super::skinned::{GpuSkinnedMesh, SkinnedVertex};
use super::uploads::{GpuMaps, MapWarmUp, UploadBudget};
use crate::anim::{sample_joint_matrices, AnimatedModel, SkinMesh};
use crate::crowd::{CrowdInstance, CrowdKind, CROWD_BAKE_FPS};
use crate::fast_map::HashMap;
use crate::render::gpu_kit as kit;
use crate::scene::Scene;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CrowdInstanceRaw {
    model: [[f32; 4]; 4],
    /// Current clip: first row, frame count, frame position, weight of `fade`.
    clip: [f32; 4],
    /// The clip fading out: first row, frame count, frame position.
    fade: [f32; 4],
}

const INSTANCE_ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Float32x4,
    10 => Float32x4,
    11 => Float32x4,
];

/// One agent in the motion pass: this frame's instance and last frame's.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CrowdMotionRaw {
    cur: CrowdInstanceRaw,
    prev: CrowdInstanceRaw,
}

/// The motion pass reads only what places a vertex (16 attributes at most).
const MOTION_VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: std::mem::offset_of!(SkinnedVertex, position) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: std::mem::offset_of!(SkinnedVertex, uv) as u64,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint16x4,
        offset: std::mem::offset_of!(SkinnedVertex, joints) as u64,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: std::mem::offset_of!(SkinnedVertex, weights) as u64,
        shader_location: 3,
    },
];

const MOTION_INSTANCE_ATTRS: [wgpu::VertexAttribute; 12] = wgpu::vertex_attr_array![
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Float32x4,
    10 => Float32x4,
    11 => Float32x4,
    12 => Float32x4,
    13 => Float32x4,
    14 => Float32x4,
    15 => Float32x4,
];

/// Motion vectors of the far agents (see `super::motion`): the pose and
/// place now and a frame ago, from the same baked clips.
const CROWD_MOTION_WGSL: &str = r#"
@group(2) @binding(0) var albedo_tex: texture_2d<f32>;
@group(2) @binding(1) var albedo_sampler: sampler;

struct Motion {
    cur_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
};
@group(3) @binding(0) var<uniform> motion: Motion;

struct VelIn {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) joints: vec4<u32>,
    @location(3) weights: vec4<f32>,
    @location(4) m0: vec4<f32>,
    @location(5) m1: vec4<f32>,
    @location(6) m2: vec4<f32>,
    @location(7) m3: vec4<f32>,
    @location(8) clip: vec4<f32>,
    @location(9) fade: vec4<f32>,
    @location(10) p0: vec4<f32>,
    @location(11) p1: vec4<f32>,
    @location(12) p2: vec4<f32>,
    @location(13) p3: vec4<f32>,
    @location(14) prev_clip: vec4<f32>,
    @location(15) prev_fade: vec4<f32>,
};

struct VelOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) cur: vec4<f32>,
    @location(2) prev: vec4<f32>,
};

fn skin_at(clip: vec4<f32>, fade: vec4<f32>, joints: vec4<u32>, weights: vec4<f32>) -> Rows {
    var r = pose_rows(clip, joints, weights);
    if clip.w > 0.001 {
        let o = pose_rows(fade, joints, weights);
        r = Rows(mix(r.r0, o.r0, clip.w), mix(r.r1, o.r1, clip.w), mix(r.r2, o.r2, clip.w));
    }
    return r;
}

@vertex
fn vs_velocity(v: VelIn) -> VelOut {
    let p = vec4<f32>(v.position, 1.0);
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let world = model * vec4<f32>(apply_rows(skin_at(v.clip, v.fade, v.joints, v.weights), p), 1.0);
    let prev_model = mat4x4<f32>(v.p0, v.p1, v.p2, v.p3);
    let prev_world = prev_model
        * vec4<f32>(apply_rows(skin_at(v.prev_clip, v.prev_fade, v.joints, v.weights), p), 1.0);
    var out: VelOut;
    out.clip = on_screen(world);
    out.uv = v.uv;
    out.cur = motion.cur_vp * bent(world);
    out.prev = motion.prev_vp * bent(prev_world);
    return out;
}

@fragment
fn fs_velocity(in: VelOut) -> @location(0) vec4<f32> {
    if textureSample(albedo_tex, albedo_sampler, in.uv).a < 0.5 {
        discard;
    }
    let cur = in.cur.xy / in.cur.w;
    let prev = in.prev.xy / in.prev.w;
    return vec4<f32>((cur - prev) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
"#;

fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<CrowdInstanceRaw>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRS,
    }
}

/// Posing from the baked texture, shared by the shaded and shadow passes.
const CROWD_POSE_WGSL: &str = r#"
@group(1) @binding(0) var crowd_anim: texture_2d<f32>;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
    @location(10) clip: vec4<f32>,
    @location(11) fade: vec4<f32>,
};

// The top three rows of a skinning matrix.
struct Rows { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32> };

fn joint_rows(row: i32, j: u32) -> Rows {
    let x = i32(j) * 3;
    return Rows(textureLoad(crowd_anim, vec2<i32>(x, row), 0),
                textureLoad(crowd_anim, vec2<i32>(x + 1, row), 0),
                textureLoad(crowd_anim, vec2<i32>(x + 2, row), 0));
}

fn add_rows(a: Rows, b: Rows, w: f32) -> Rows {
    return Rows(a.r0 + b.r0 * w, a.r1 + b.r1 * w, a.r2 + b.r2 * w);
}

// One clip's skin matrix for this vertex, blended between baked frames.
fn pose_rows(c: vec4<f32>, joints: vec4<u32>, weights: vec4<f32>) -> Rows {
    let frames = max(i32(c.y), 1);
    let f0 = i32(floor(c.z)) % frames;
    let f1 = (f0 + 1) % frames;
    let t = fract(c.z);
    let row0 = i32(c.x) + f0;
    let row1 = i32(c.x) + f1;
    var acc = Rows(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var k = 0u; k < 4u; k++) {
        let w = weights[k];
        if w > 0.0 {
            acc = add_rows(acc, joint_rows(row0, joints[k]), w * (1.0 - t));
            acc = add_rows(acc, joint_rows(row1, joints[k]), w * t);
        }
    }
    return acc;
}

fn crowd_skin(v: VsIn) -> Rows {
    var r = pose_rows(v.clip, v.joints, v.weights);
    if v.clip.w > 0.001 {
        let o = pose_rows(v.fade, v.joints, v.weights);
        let w = v.clip.w;
        r = Rows(mix(r.r0, o.r0, w), mix(r.r1, o.r1, w), mix(r.r2, o.r2, w));
    }
    return r;
}

fn apply_rows(r: Rows, p: vec4<f32>) -> vec3<f32> {
    return vec3<f32>(dot(r.r0, p), dot(r.r1, p), dot(r.r2, p));
}
"#;

const CROWD_SHADER: &str = r#"
@group(2) @binding(0) var albedo_tex: texture_2d<f32>;
@group(2) @binding(1) var albedo_sampler: sampler;

struct VsOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world_n: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) seen_p: vec3<f32>, // from the eye (see pipeline.rs)
    @location(3) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let skin = crowd_skin(v);
    let world = model * vec4<f32>(apply_rows(skin, vec4<f32>(v.position, 1.0)), 1.0);
    let n = apply_rows(skin, vec4<f32>(v.normal, 0.0));
    var out: VsOut;
    out.clip = on_screen(world);
    out.world_n = safe_normal((model * vec4<f32>(n, 0.0)).xyz);
    out.color = v.color;
    out.seen_p = world.xyz - u.eye;
    out.uv = v.uv;
    return out;
}

// The same shading as full characters, so a swap doesn't change the look.
@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let world_p = in.seen_p + u.eye;
    let dp_x = dpdx(in.seen_p);
    let dp_y = dpdy(in.seen_p);
    let duv_x = dpdx(in.uv);
    let duv_y = dpdy(in.uv);
    let texel = textureSampleGrad(albedo_tex, albedo_sampler, in.uv, duv_x, duv_y);
    let base = in.color * texel;
    if base.a < SKIN_ALPHA_CUT {
        discard;
    }
    var geo_n = safe_normal(in.world_n);
    if (!front) {
        geo_n = -geo_n;
    }
    let lod_k = exp2(u.weathering.w);
    let duv_x_lod = duv_x * lod_k;
    let duv_y_lod = duv_y * lod_k;
    var n = geo_n;
    if mat.has_normal >= 0.5 {
        let frame = cotangent_frame(geo_n, dp_x, dp_y, duv_x, duv_y);
        n = mapped_normal_frame(geo_n, in.uv, frame, duv_x_lod, duv_y_lod).xyz;
    }
    let orm = material_orm_grad(in.uv, duv_x_lod, duv_y_lod);
    let l = sun_from(world_p);
    let ndl = max(dot(n, l), 0.0);
    let wrap = ndl * 0.5 + 0.5;
    let vis = sun_visibility(world_p, geo_n, u.eye);
    let sun_diffuse = wrap * wrap / max(1.0 - u.ambient, 0.05);
    decals_on_body = true;
    let lit = shade_surface_occluded(base.rgb, n, world_p, mat.roughness * orm.y,
            mat.metallic * orm.z, vis, sun_diffuse, orm.x, in.clip.xy)
        + base.rgb * torch_light(world_p, n)
        + material_emission_grad(in.uv, duv_x_lod, duv_y_lod);
    return vec4<f32>(hdr_safe(haze(lit, world_p)), base.a);
}
"#;

const CROWD_SHADOW_WGSL: &str = r#"

@vertex
fn vs_shadow(v: VsIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let skin = crowd_skin(v);
    return cast_from(model * vec4<f32>(apply_rows(skin, vec4<f32>(v.position, 1.0)), 1.0), false);
}
"#;

/// The baked clips of one model: rows of `joints * 3` texels per frame.
pub(crate) struct Bake {
    pub width: u32,
    /// Empty once they are on the card (a town's crowds held 150 MB here).
    pub rows: Vec<[f32; 4]>,
    /// First row and frame count of idle and walk.
    pub clips: Vec<(u32, u32)>,
}

pub(crate) fn bake(model: &AnimatedModel, clips: &[usize]) -> Bake {
    let joints = model.skeleton.joint_names.len().max(1);
    let width = (joints * 3) as u32;
    let mut rows = Vec::new();
    let mut out = vec![(0u32, 0u32); clips.len()];
    for (k, &clip) in clips.iter().enumerate() {
        let duration = model.clips[clip].duration.max(1e-3);
        let frames = ((duration * CROWD_BAKE_FPS).ceil() as u32).max(2);
        out[k] = ((rows.len() / width as usize) as u32, frames);
        for f in 0..frames {
            // Frames span the loop exactly, so the last blends into the first.
            let t = f as f32 * duration / frames as f32;
            let mats = sample_joint_matrices(model, clip, t);
            for j in 0..joints {
                let m = mats.get(j).copied().unwrap_or(glam::Mat4::IDENTITY);
                for r in 0..3 {
                    rows.push(m.row(r).to_array());
                }
            }
        }
    }
    Bake {
        width,
        rows,
        clips: out,
    }
}

impl Bake {
    fn raw(&self, c: &CrowdKind, i: &CrowdInstance) -> CrowdInstanceRaw {
        let pos = |clip: usize, time: f32| {
            let (start, frames) = self.clips[clip];
            let d = c.duration(clip);
            // The card goes from the last frame on to the first: a clip that
            // is held as it ends stays on its last.
            let most = if c.once(clip) { frames - 1 } else { frames };
            let at = (time / d * frames as f32).min(most as f32);
            [start as f32, frames as f32, at]
        };
        let [a0, a1, a2] = pos(i.clip, i.time);
        let (fade, w) = match i.fade {
            Some((clip, time, w)) => {
                let [b0, b1, b2] = pos(clip, time);
                ([b0, b1, b2, 0.0], w)
            }
            None => ([0.0; 4], 0.0),
        };
        CrowdInstanceRaw {
            model: i.place.to_matrix().to_cols_array_2d(),
            clip: [a0, a1, a2, w],
            fade,
        }
    }
}

/// What a frame's crowds are picked by.
pub struct CrowdViews {
    /// The camera's view.
    pub frustum: Frustum,
    /// The sun cascades' boxes, as placed for this frame.
    pub cascades: [Frustum; 3],
    pub eye: Vec3,
}

/// A crowd's model, the model it is drawn with, and its clips.
type CrowdKey = (usize, usize, Vec<usize>);

#[test]
fn bounds_follow_a_wide_model_across_clip_frames() {
    let v = SkinnedVertex {
        position: [5., 0., 0.],
        weights: [1., 0., 0., 0.],
        ..bytemuck::Zeroable::zeroed()
    };
    let bake = Bake {
        width: 3,
        clips: vec![(0, 2)],
        rows: vec![
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., 0.],
            [1., 0., 0., 2.],
            [0., 1., 0., 3.],
            [0., 0., 1., 0.],
        ],
    };
    let bounds = clip_bounds(&bake, &[vec![v]]);
    assert!(bounds.min.x <= 5. && bounds.max.x >= 7. && bounds.max.y >= 3.);
}

// Enclose every baked pose, including the far model's actual silhouette.
// Weighted skinning, time interpolation and cross-fades are convex blends
// of the transformed joint boxes. Computed on the bake worker only.
fn clip_bounds(bake: &Bake, vertices: &[Vec<SkinnedVertex>]) -> super::frustum::Aabb {
    use super::frustum::Aabb;
    let mut joints: Vec<Option<Aabb>> = vec![None; bake.width as usize / 3];
    for v in vertices.iter().flatten() {
        let p = Vec3::from_array(v.position);
        let point = Aabb { min: p, max: p };
        for (&j, &w) in v.joints.iter().zip(&v.weights) {
            if w <= 0. {
                continue;
            }
            if let Some(b) = joints.get_mut(j as usize) {
                *b = Some(b.map_or(point, |old| old.union(point)));
            }
        }
    }
    let mut bounds = None::<Aabb>;
    for (i, rows) in bake.rows.chunks_exact(3).enumerate() {
        let Some(b) = joints[i % joints.len()] else {
            continue;
        };
        let m = glam::Mat4::from_cols(
            rows[0].into(),
            rows[1].into(),
            rows[2].into(),
            glam::Vec4::W,
        )
        .transpose();
        let now = b.transformed(m);
        bounds = Some(bounds.map_or(now, |old| old.union(now)));
    }
    let b = bounds.unwrap_or(Aabb {
        min: Vec3::splat(-1.),
        max: Vec3::ONE,
    });
    Aabb {
        min: b.min - Vec3::splat(0.01),
        max: b.max + Vec3::splat(0.01),
    }
}

/// What a crowd's drawing needs that is only arithmetic (see
/// [`crate::parallel::Beside`]): the clips baked for the GPU and the drawn
/// meshes' vertices; the maps' hashes are made with them.
struct CrowdPrep {
    bounds: super::frustum::Aabb,
    /// Its rows are in `texels`.
    bake: Bake,
    /// The baked bones as half floats, `bake.width` a row.
    texels: Vec<[u16; 4]>,
    vertices: Vec<Vec<SkinnedVertex>>,
}

impl CrowdPrep {
    fn of(model: &AnimatedModel, drawn: &AnimatedModel, clips: &[usize]) -> Self {
        model.prepare();
        drawn.prepare();
        let mut bake = bake(model, clips);
        let vertices: Vec<_> = drawn
            .meshes
            .iter()
            .map(|m| super::skinned::skinned_vertices(m, None))
            .collect();
        Self {
            bounds: clip_bounds(&bake, &vertices),
            texels: half_rows(&std::mem::take(&mut bake.rows)),
            bake,
            vertices,
        }
    }
}

/// Whose maps mesh `i` of a crowd's drawn model shows: a simplified far mesh
/// is drawn with those of the mesh it was made from.
fn look_of<'a>(crowd: &'a CrowdKind, (i, mesh): (usize, &'a SkinMesh)) -> &'a SkinMesh {
    let source = crowd.far_source.get(i).filter(|_| crowd.far.is_some());
    source
        .and_then(|&s| crowd.model.meshes.get(s))
        .unwrap_or(mesh)
}

struct CrowdDraw {
    bounds: super::frustum::Aabb,
    compact: Option<visibility::Compact>,
    culled: bool,
    key: CrowdKey,
    meshes: Vec<GpuSkinnedMesh>,
    bake: Bake,
    _anim: wgpu::Texture,
    anim_bind: wgpu::BindGroup,
    instances: wgpu::Buffer,
    capacity: usize,
    /// Instances seen by the camera, then those casting shadows into each
    /// sun cascade in turn (`shadow[c]` of them for cascade `c`).
    visible: u32,
    shadow: [u32; 3],
    /// Last frame's instance of each agent slot drawn far, for motion.
    prev: Vec<Option<CrowdInstanceRaw>>,
    /// The seen agents' [`CrowdMotionRaw`] rows (`visible` of them).
    motion: Option<(wgpu::Buffer, usize)>,
}

pub(crate) struct CrowdGpu {
    cull_pipeline: Option<wgpu::ComputePipeline>,
    anim_layout: wgpu::BindGroupLayout,
    opaque: wgpu::RenderPipeline,
    opaque_portal: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    /// Writes the far agents' motion vectors (none under MSAA).
    velocity: Option<wgpu::RenderPipeline>,
    draws: HashMap<u32, CrowdDraw>,
    /// A crowd's baked clips and vertices, made on a background thread the
    /// first time a crowd (or a new model or clip list for it) is met.
    preps: crate::parallel::Beside<CrowdKey, CrowdPrep>,
    /// The maps of the crowds in `preps`, brought up a few a frame.
    warm: HashMap<CrowdKey, MapWarmUp>,
    scratch: Vec<CrowdInstanceRaw>,
    motion_scratch: Vec<CrowdMotionRaw>,
}

/// The baked bones as half floats.
fn half_rows(rows: &[[f32; 4]]) -> Vec<[u16; 4]> {
    rows.iter().map(|r| crate::mesh::half4(*r)).collect()
}

impl CrowdGpu {
    /// After `World::reset`: no crowd of the old scene is drawn again (they
    /// are keyed by index and model address, which new ones may reuse).
    pub fn forget(&mut self) {
        self.draws.clear();
        self.preps.retain(|_| false);
        self.warm.clear();
    }

    /// Video memory of the crowds' vertex and index buffers (bytes).
    pub fn buffer_bytes(&self) -> u64 {
        self.draws
            .values()
            .flat_map(|d| &d.meshes)
            .map(GpuSkinnedMesh::buffer_bytes)
            .sum()
    }

    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        scene_layout: &wgpu::BindGroupLayout,
        albedo_layout: &wgpu::BindGroupLayout,
        cascade_layout: &wgpu::BindGroupLayout,
        shadow_depth: wgpu::DepthStencilState,
        motion_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let anim_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crowd-anim-layout"),
            entries: &[kit::texture_of(
                0,
                wgpu::ShaderStages::VERTEX,
                wgpu::TextureSampleType::Float { filterable: false },
                wgpu::TextureViewDimension::D2,
            )],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "const SKIN_ALPHA_CUT: f32 = {};\n{}{CROWD_POSE_WGSL}{CROWD_SHADER}{}",
                    if super::stencil::scene_samples() > 1 {
                        "0.0"
                    } else {
                        "0.5"
                    },
                    super::pipeline::scene_shader_prefix(),
                    super::material::material_wgsl(2)
                )
                .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd-layout"),
            bind_group_layouts: &[scene_layout, &anim_layout, albedo_layout],
            push_constant_ranges: &[],
        });
        let make = |label: &str, depth: wgpu::DepthStencilState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[SkinnedVertex::LAYOUT, instance_layout()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(depth),
                multisample: super::stencil::scene_multisample(true),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let opaque = make(
            "crowd-opaque",
            super::stencil::scene_depth_stencil_unmasked(),
        );
        let opaque_portal = make(
            "crowd-opaque-portal",
            super::stencil::scene_depth_stencil_masked(),
        );
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crowd-shadow"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{CASTER_VIEW_WGSL}{CROWD_POSE_WGSL}{CROWD_SHADOW_WGSL}").into(),
            ),
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crowd-shadow-layout"),
            bind_group_layouts: &[cascade_layout, &anim_layout],
            push_constant_ranges: &[],
        });
        let shadow = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crowd-shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_shadow"),
                buffers: &[SkinnedVertex::LAYOUT, instance_layout()],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(shadow_depth),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });
        let velocity = (super::stencil::scene_samples() == 1).then(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("crowd-velocity"),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "{}{CROWD_POSE_WGSL}{CROWD_MOTION_WGSL}",
                        super::pipeline::SCENE_UNIFORMS_WGSL
                    )
                    .into(),
                ),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("crowd-velocity-layout"),
                bind_group_layouts: &[scene_layout, &anim_layout, albedo_layout, motion_layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("crowd-velocity"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_velocity"),
                    buffers: &[
                        wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<SkinnedVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &MOTION_VERTEX_ATTRS,
                        },
                        wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<CrowdMotionRaw>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &MOTION_INSTANCE_ATTRS,
                        },
                    ],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_velocity"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: super::motion::MOTION_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(super::motion::depth_test_state()),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        });
        Self {
            anim_layout,
            opaque,
            opaque_portal,
            shadow,
            velocity,
            cull_pipeline: None,
            draws: HashMap::default(),
            preps: crate::parallel::Beside::new(),
            warm: HashMap::default(),
            scratch: Vec::new(),
            motion_scratch: Vec::new(),
        }
    }

    /// Bake new crowds and write this frame's instances: those the camera
    /// sees, then those within shadow range. A new crowd's maps and buffers
    /// go up within `budget`, the frame's for first uploads.
    pub fn prepare(
        &mut self,
        card: GpuMaps<'_>,
        sc: Scene<'_>,
        views: &CrowdViews,
        budget: &mut UploadBudget,
        mut upload: impl FnMut(&mut MapCache, &SkinMesh, &SkinMesh, &[SkinnedVertex]) -> GpuSkinnedMesh,
    ) {
        let GpuMaps {
            cache: maps,
            device,
            queue,
        } = card;
        let CrowdViews {
            frustum,
            cascades,
            eye,
        } = *views;
        let live: Vec<u32> = sc.crowds().iter().map(|c| c.id.0).collect();
        self.draws.retain(|id, d| {
            d.culled = false;
            live.contains(id)
        });
        let keys: Vec<CrowdKey> = sc
            .crowds()
            .iter()
            .map(|crowd| {
                let drawn = crowd.far.as_ref().unwrap_or(&crowd.model);
                (
                    Arc::as_ptr(&crowd.model) as usize,
                    Arc::as_ptr(drawn) as usize,
                    crowd.clips.clone(),
                )
            })
            .collect();
        self.preps.retain(|k| keys.contains(k));
        self.warm.retain(|k, _| keys.contains(k));
        for crowd in sc.crowds() {
            let id = crowd.id;
            let drawn: &Arc<AnimatedModel> = crowd.far.as_ref().unwrap_or(&crowd.model);
            let models = (
                Arc::as_ptr(&crowd.model) as usize,
                Arc::as_ptr(drawn) as usize,
            );
            let same = |d: &CrowdDraw| (d.key.0, d.key.1) == models && d.key.2 == crowd.clips;
            if !self.draws.get(&id.0).is_some_and(same) {
                let key = (models.0, models.1, crowd.clips.clone());
                let (model, far, clips) = (
                    Arc::clone(&crowd.model),
                    Arc::clone(drawn),
                    crowd.clips.clone(),
                );
                let made = self
                    .preps
                    .ready(key.clone(), move || CrowdPrep::of(&model, &far, &clips));
                let materials = || drawn.meshes.iter().enumerate().map(|m| look_of(crowd, m));
                let there = made && {
                    let slots = materials()
                        .flat_map(|m| map_slots(m.albedo.as_ref(), &m.maps).into_iter().flatten());
                    let mut store = GpuMaps {
                        cache: &mut *maps,
                        device,
                        queue,
                    };
                    let warm = self.warm.entry(key.clone()).or_default();
                    warm.advance(slots, &mut store, budget) && budget.admit_large()
                };
                if !there {
                    // Not made or not all on the card yet: the crowd's far
                    // agents show from the frame it is (an older look is not
                    // drawn meanwhile).
                    if let Some(old) = self.draws.get_mut(&id.0) {
                        old.visible = 0;
                        old.shadow = [0; 3];
                    }
                    continue;
                }
                let began = crate::platform::time::Instant::now();
                let CrowdPrep {
                    bake,
                    texels,
                    vertices,
                    bounds,
                } = self.preps.take(&key).expect("ready");
                let height = (texels.len() / bake.width as usize).max(1) as u32;
                let anim = device.create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("crowd-anim"),
                        size: wgpu::Extent3d {
                            width: bake.width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        // Half floats: crowds are bodies a few metres across
                        // (a millimetre off at the hand), seen from afar.
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    bytemuck::cast_slice(&texels),
                );
                let anim_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("crowd-anim"),
                    layout: &self.anim_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &anim.create_view(&Default::default()),
                        ),
                    }],
                });
                let capacity = 256;
                let meshes = materials()
                    .zip(&drawn.meshes)
                    .zip(&vertices)
                    .map(|((material, m), vertices)| upload(maps, m, material, vertices))
                    .collect();
                // The materials hold the maps now.
                self.warm.remove(&key);
                self.draws.insert(
                    id.0,
                    CrowdDraw {
                        bounds,
                        key,
                        meshes,
                        bake,
                        _anim: anim,
                        anim_bind,
                        instances: instance_buffer(device, capacity),
                        capacity,
                        compact: None,
                        culled: false,
                        visible: 0,
                        shadow: [0; 3],
                        prev: Vec::new(),
                        motion: None,
                    },
                );
                budget.charge(began);
            }
            let draw = self.draws.get_mut(&id.0).expect("just made");
            self.scratch.clear();
            let p = &crowd.profile;
            // Per cascade: a caster outside a cascade's box cannot shade
            // anything inside it (the box runs along the light).
            let mut shadow: [Vec<CrowdInstanceRaw>; 3] = Default::default();
            self.motion_scratch.clear();
            draw.prev.resize(crowd.agents.len(), None);
            for (slot, agent) in crowd.agents.iter().enumerate() {
                let last = draw.prev[slot].take();
                let Some(a) = agent.as_ref().filter(|a| a.near.is_none()) else {
                    continue;
                };
                let at = a.place.position;
                let d = at.distance(eye);
                if d > p.far_m {
                    continue;
                }
                let raw = draw.bake.raw(crowd, &CrowdInstance::of(crowd, a));
                draw.prev[slot] = Some(raw);
                let b = draw
                    .bounds
                    .transformed(glam::Mat4::from_cols_array_2d(&raw.model));
                if frustum.intersects_aabb(b.min, b.max) {
                    self.scratch.push(raw);
                    if self.velocity.is_some() {
                        // An agent just come into far range has no last
                        // frame here: it moves with the camera this once.
                        self.motion_scratch.push(CrowdMotionRaw {
                            cur: raw,
                            prev: last.unwrap_or(raw),
                        });
                    }
                }
                if d <= p.shadow_m {
                    for (list, cascade) in shadow.iter_mut().zip(cascades) {
                        if cascade.intersects_aabb(b.min, b.max) {
                            list.push(raw);
                        }
                    }
                }
            }
            let rows = self.motion_scratch.len();
            if rows > 0 {
                if draw.motion.as_ref().is_none_or(|(_, cap)| *cap < rows) {
                    let cap = rows.next_power_of_two().max(64);
                    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("crowd-motion"),
                        size: (cap * std::mem::size_of::<CrowdMotionRaw>()) as u64,
                        usage: wgpu::BufferUsages::VERTEX
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    });
                    draw.motion = Some((buffer, cap));
                }
                if let Some((buffer, _)) = &draw.motion {
                    queue.write_buffer(buffer, 0, bytemuck::cast_slice(&self.motion_scratch));
                }
            }
            draw.visible = self.scratch.len() as u32;
            draw.shadow = [0, 1, 2].map(|c| shadow[c].len() as u32);
            for list in shadow {
                self.scratch.extend(list);
            }
            if self.scratch.len() > draw.capacity {
                draw.capacity = self.scratch.len().next_power_of_two();
                draw.instances = instance_buffer(device, draw.capacity);
            }
            if !self.scratch.is_empty() {
                queue.write_buffer(&draw.instances, 0, bytemuck::cast_slice(&self.scratch));
            }
        }
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, portal_mask: bool, main: bool) {
        if self.draws.values().all(|d| d.visible == 0) {
            return;
        }
        pass.set_pipeline(if portal_mask {
            &self.opaque_portal
        } else {
            &self.opaque
        });
        for d in self.draws.values().filter(|d| d.visible > 0) {
            d.draw_visible(pass, &d.instances, main, false);
        }
    }

    /// The seen far agents' motion vectors, with the scene's and the
    /// motion pass's uniforms.
    pub fn draw_motion(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        scene: &wgpu::BindGroup,
        motion: &wgpu::BindGroup,
    ) {
        let Some(pipeline) = &self.velocity else {
            return;
        };
        let mut set = false;
        for d in self.draws.values().filter(|d| d.visible > 0) {
            let Some((rows, _)) = &d.motion else {
                continue;
            };
            if !set {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, scene, &[]);
                pass.set_bind_group(3, motion, &[]);
                set = true;
            }
            d.draw_visible(pass, rows, true, true);
        }
    }

    /// Whether any far agent is seen (and the motion pass can draw them).
    pub fn has_motion(&self) -> bool {
        self.velocity.is_some()
            && self
                .draws
                .values()
                .any(|d| d.visible > 0 && d.motion.is_some())
    }

    /// Into sun cascade `cascade` (group 0 already holds its view).
    /// Whether any crowd instances cast shadows into `cascade` this frame.
    pub fn has_shadow_casters(&self, cascade: usize) -> bool {
        cascade < 3 && self.draws.values().any(|d| d.shadow[cascade] > 0)
    }

    pub fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view_bind: &wgpu::BindGroup,
        cascade: usize,
    ) {
        if !self.has_shadow_casters(cascade) {
            return;
        }
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(0, view_bind, &[]);
        for d in self.draws.values().filter(|d| d.shadow[cascade] > 0) {
            pass.set_bind_group(1, &d.anim_bind, &[]);
            pass.set_vertex_buffer(1, d.instances.slice(..));
            let start = d.visible + d.shadow[..cascade].iter().sum::<u32>();
            let range = start..start + d.shadow[cascade];
            for mesh in &d.meshes {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), mesh.index_format);
                pass.draw_indexed(0..mesh.index_count, 0, range.clone());
            }
        }
    }
}

fn instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crowd-instances"),
        size: (capacity * std::mem::size_of::<CrowdInstanceRaw>()) as u64,
        usage: wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_crowd_motion_shader_is_valid_wgsl() {
        crate::render::assert_valid_wgsl(&format!(
            "{}{}{}",
            crate::render::pipeline::SCENE_UNIFORMS_WGSL,
            super::CROWD_POSE_WGSL,
            super::CROWD_MOTION_WGSL
        ));
    }

    use super::*;
    use crate::crowd::{IDLE, WALK};

    #[test]
    #[ignore = "full"]
    fn baked_frames_match_the_animator() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        let model =
            AnimatedModel::load_with(path, examples, &crate::limits::EngineLimits::default())
                .unwrap();
        let walk = model.clips.iter().position(|c| c.name == "walk").unwrap();
        let idle = model.clips.iter().position(|c| c.name == "idle").unwrap();
        let b = bake(&model, &[idle, walk]);
        let joints = model.skeleton.joint_names.len();
        let (start, frames) = b.clips[WALK];
        let d = model.clips[walk].duration;
        let f = 5u32;
        let mats = sample_joint_matrices(&model, walk, f as f32 * d / frames as f32);
        let row = (start + f) as usize * joints * 3;
        for (j, mat) in mats.iter().enumerate().take(joints) {
            for r in 0..3 {
                let got = glam::Vec4::from_array(b.rows[row + j * 3 + r]);
                assert!((got - mat.row(r)).length() < 1e-5);
            }
        }
        assert_eq!(b.clips[IDLE].0, 0);
        assert_eq!(
            b.rows.len(),
            (b.clips[0].1 + b.clips[1].1) as usize * joints * 3
        );
        assert_eq!(std::mem::size_of::<CrowdInstanceRaw>(), 96);
    }
}
