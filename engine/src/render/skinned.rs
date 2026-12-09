//! GPU skinning pipeline and mesh upload.

use crate::anim::{AnimatedModel, SkinMesh, MAX_JOINTS, MAX_MORPH_TARGETS};
use crate::mesh::InstanceRaw;
use crate::render::frustum::Bounds;
use crate::render::material::{GpuMaterial, MapCache, NeutralMaps, SharedMap};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    /// Row of this vertex in the model's morph table, or [`NO_MORPH`].
    pub morph: u32,
}

/// `SkinnedVertex::morph` of a vertex no morph target moves.
pub const NO_MORPH: u32 = u32::MAX;

impl SkinnedVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SkinnedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
            3 => Float32x2,
            4 => Uint16x4,
            5 => Float32x4,
            15 => Uint32,
        ],
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct JointPalette {
    pub joints: [[[f32; 4]; 4]; MAX_JOINTS],
    /// Morph target weights, four per entry.
    pub morph_weights: [[f32; 4]; MAX_MORPH_TARGETS / 4],
    /// x: the model's morph target count (the morph table's row width).
    pub morph_info: [u32; 4],
}

impl JointPalette {
    /// Joint matrices plus the weights of the model's morph targets (one
    /// per target, in model order).
    /// The same palette with `model` applied to every joint: where each
    /// joint sits in the world, for last frame's positions.
    pub fn in_world(&self, model: Mat4) -> Self {
        let mut out = *self;
        for j in out.joints.iter_mut() {
            *j = (model * Mat4::from_cols_array_2d(j)).to_cols_array_2d();
        }
        out
    }

    pub fn with_morphs(mats: &[Mat4], morph_weights: &[f32]) -> Self {
        let mut joints = [[[0.0; 4]; 4]; MAX_JOINTS];
        for (i, m) in mats.iter().take(MAX_JOINTS).enumerate() {
            joints[i] = m.to_cols_array_2d();
        }
        // Unused slots identity so stray weights don't explode.
        for slot in joints.iter_mut().skip(mats.len().min(MAX_JOINTS)) {
            *slot = Mat4::IDENTITY.to_cols_array_2d();
        }
        let mut weights = [[0.0; 4]; MAX_MORPH_TARGETS / 4];
        let count = morph_weights.len().min(MAX_MORPH_TARGETS);
        for (i, w) in morph_weights.iter().take(count).enumerate() {
            weights[i / 4][i % 4] = *w;
        }
        Self {
            joints,
            morph_weights: weights,
            morph_info: [count as u32, 0, 0, 0],
        }
    }
}

/// WGSL shared by the skinned shaders: the joint palette with morph weights
/// (group 1) and the morph table, and `morph_vertex`, which adds the morph
/// offsets of a vertex to its bind-pose position and normal.
pub const SKIN_WGSL: &str = r#"
struct Joints {
    m: array<mat4x4<f32>, 128>,
    morph_w: array<vec4<f32>, 16>,
    morph_info: vec4<u32>,
};

@group(1) @binding(0) var<uniform> bones: Joints;
// Per morph table row and target: position offset (x, y | z, -) and normal
// offset (x, y | z, -) as half floats.
@group(1) @binding(1) var<storage, read> morph_table: array<vec4<u32>>;
// Last frame's palette with the model transform already applied (world
// joints) and last frame's morph weights: where each vertex was, for the
// motion vectors (see `vs_velocity`).
@group(1) @binding(2) var<uniform> prev_bones: Joints;

struct Morphed {
    p: vec3<f32>,
    n: vec3<f32>,
};

fn morph_vertex(row: u32, p: vec3<f32>, n: vec3<f32>) -> Morphed {
    var out = Morphed(p, n);
    let count = bones.morph_info.x;
    if row == 0xffffffffu || count == 0u {
        return out;
    }
    for (var t = 0u; t < count; t++) {
        let w = bones.morph_w[t / 4u][t % 4u];
        if w == 0.0 {
            continue;
        }
        let d = morph_table[row * count + t];
        out.p += w * vec3<f32>(unpack2x16float(d.x), unpack2x16float(d.y).x);
        out.n += w * vec3<f32>(unpack2x16float(d.z), unpack2x16float(d.w).x);
    }
    return out;
}

// `morph_vertex` with last frame's weights (position only).
fn morph_position_prev(row: u32, p: vec3<f32>) -> vec3<f32> {
    var out = p;
    let count = prev_bones.morph_info.x;
    if row == 0xffffffffu || count == 0u {
        return out;
    }
    for (var t = 0u; t < count; t++) {
        let w = prev_bones.morph_w[t / 4u][t % 4u];
        if w == 0.0 {
            continue;
        }
        let d = morph_table[row * count + t];
        out += w * vec3<f32>(unpack2x16float(d.x), unpack2x16float(d.y).x);
    }
    return out;
}
"#;

/// f32 to IEEE half float bits (round to nearest; out of range saturates).
fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    if !v.is_finite() {
        return sign;
    }
    let a = v.abs();
    if a < 6.0e-8 {
        return sign;
    }
    if a >= 65504.0 {
        return sign | 0x7bff;
    }
    if a < 6.103_515_6e-5 {
        // Subnormal: units of 2^-24.
        return sign | (a * 16_777_216.0).round() as u16;
    }
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    let mut h = ((exp as u32) << 10) | (mant >> 13);
    // Round to nearest, ties to even.
    let rest = mant & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h.min(0x7bff) as u16
}

fn pack_half2(a: f32, b: f32) -> u32 {
    f16_bits(a) as u32 | (f16_bits(b) as u32) << 16
}

/// A model's morph table: the rows of each mesh's vertices (one row per
/// vertex some target moves, [`NO_MORPH`] for the rest) and the table, one
/// `[u32; 4]` per row and target (see [`SKIN_WGSL`]).
pub fn morph_table(model: &AnimatedModel) -> (Vec<Vec<u32>>, Vec<[u32; 4]>) {
    let targets = model.morph_targets.len();
    let mut rows: Vec<Vec<u32>> = Vec::with_capacity(model.meshes.len());
    let mut table: Vec<[u32; 4]> = Vec::new();
    let mut next = 0u32;
    for mesh in &model.meshes {
        let mut mine = vec![NO_MORPH; mesh.positions.len()];
        if targets == 0 || mesh.morphs.is_empty() {
            rows.push(mine);
            continue;
        }
        for m in &mesh.morphs {
            for &v in &m.vertices {
                if let Some(r) = mine.get_mut(v as usize).filter(|r| **r == NO_MORPH) {
                    *r = next;
                    next += 1;
                }
            }
        }
        let mut offsets =
            vec![(glam::Vec3::ZERO, glam::Vec3::ZERO); next as usize * targets - table.len()];
        let base = table.len();
        for m in &mesh.morphs {
            for (k, &v) in m.vertices.iter().enumerate() {
                let Some(&row) = mine.get(v as usize) else {
                    continue;
                };
                let i = row as usize * targets + m.target - base;
                offsets[i].0 += m.positions[k];
                offsets[i].1 += m.normals.get(k).copied().unwrap_or_default();
            }
        }
        table.extend(offsets.iter().map(|(p, n)| {
            [
                pack_half2(p.x, p.y),
                pack_half2(p.z, 0.0),
                pack_half2(n.x, n.y),
                pack_half2(n.z, 0.0),
            ]
        }));
        rows.push(mine);
    }
    (rows, table)
}

/// The morph table on the GPU (a 1-row zero table when the model has none, so
/// the bind group is always complete).
pub fn upload_morph_table(device: &wgpu::Device, table: &[[u32; 4]]) -> wgpu::Buffer {
    let zero = [[0u32; 4]];
    let data = if table.is_empty() { &zero[..] } else { table };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("skinned-morph-table"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

const SKINNED_SHADER: &str = r#"
@group(2) @binding(0) var albedo_tex: texture_2d<f32>;
@group(2) @binding(1) var albedo_sampler: sampler;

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
    @location(15) morph: u32,
};

struct VsOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world_n: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) world_p: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    var skin = mat4x4<f32>(
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
    );
    skin += bones.m[v.joints.x] * v.weights.x;
    skin += bones.m[v.joints.y] * v.weights.y;
    skin += bones.m[v.joints.z] * v.weights.z;
    skin += bones.m[v.joints.w] * v.weights.w;

    let bind = morph_vertex(v.morph, v.position, v.normal);
    let skinned_pos = skin * vec4<f32>(bind.p, 1.0);
    let skinned_n = skin * vec4<f32>(bind.n, 0.0);
    let world = model * skinned_pos;
    var out: VsOut;
    out.clip = u.view_proj * world;
    out.world_n = safe_normal((model * skinned_n).xyz);
    out.color = v.color;
    out.world_p = world.xyz;
    out.uv = v.uv;
    return out;
}

struct EyeSurface {
    uv: vec2<f32>,
    occlusion: f32,
};

// Where the texture's iris (radius `eye_shape.x`) lands on the mesh's UV
// (radius `strand.w`): the iris scaled about its middle, the white around
// it stretched to the texture's edge, so the two meet without a seam.
fn eye_texture_uv(uv: vec2<f32>, center: vec2<f32>) -> vec2<f32> {
    let tex_r = mat.eye_shape.x;
    let mesh_r = mat.strand.w;
    let d = uv - center;
    let rho = length(d);
    let outer = 0.5;
    var t = rho * tex_r / mesh_r;
    if rho > mesh_r {
        t = tex_r + (rho - mesh_r) * (outer - tex_r) / max(outer - mesh_r, 1e-3);
    }
    return center + d * (t / max(rho, 1e-6));
}

// The eye's texture coordinate and shade at one point of its surface (the
// cornea and white). The UV's gradient on the surface comes from screen
// derivatives (the cotangent frame), so world offsets turn into UV ones.
fn eye_surface(uv: vec2<f32>, p: vec3<f32>, n: vec3<f32>, dp_x: vec3<f32>, dp_y: vec3<f32>, duv_x: vec2<f32>, duv_y: vec2<f32>) -> EyeSurface {
    var out: EyeSurface;
    out.occlusion = 1.0;
    // The iris's radius on the mesh, in UV.
    let radius = mat.strand.w;
    let d0 = uv - mat.eye.xy;
    let d1 = uv - mat.eye.zw;
    let center = select(mat.eye.zw, mat.eye.xy, dot(d0, d0) <= dot(d1, d1));
    out.uv = eye_texture_uv(uv, center);
    let d = uv - center;
    let r = length(d) / radius;
    let c_y = cross(dp_y, n);
    let c_x = cross(n, dp_x);
    let det = dot(dp_x, c_y);
    if abs(det) < 1e-14 {
        return out;
    }
    // World gradients of u and v along the surface.
    let gu = (c_y * duv_x.x + c_x * duv_y.x) / det;
    let gv = (c_y * duv_x.y + c_x * duv_y.y) / det;
    // The view ray bends into the cornea (index 1.376) and meets the iris
    // under the dome: deepest in the middle, at the surface at the rim.
    let v = normalize(u.eye - p);
    let bent = refract(-v, n, 1.0 / 1.376);
    let depth = mat.eye_shape.y * max(1.0 - r * r, 0.0);
    let travel = bent * (depth / max(dot(-bent, n), 0.25));
    // Held within a third of the iris: where the screen derivatives cross a
    // triangle's edge they can be far off, and the white would show
    // through the iris in splinters.
    var shift = vec2<f32>(dot(gu, travel), dot(gv, travel));
    let most = radius * 0.35;
    if dot(shift, shift) > most * most {
        shift = shift * (most / length(shift));
    }
    let seen = uv + shift;
    out.uv = eye_texture_uv(seen, center);
    let rs = length(seen - center) / radius;
    // The limbal ring: the iris darkens into the white.
    let ring = exp(-pow((rs - 0.98) / 0.09, 2.0));
    var occ = 1.0 - mat.eye_shape.z * ring;
    // The lids and lashes shade the white: most under the upper lid and
    // toward the corners. Distances in metres from the iris's middle.
    let gu2 = max(dot(gu, gu), 1e-6);
    let gv2 = max(dot(gv, gv), 1e-6);
    let offset = gu * (d.x / gu2) + gv * (d.y / gv2);
    let iris_m = radius / sqrt(0.5 * (gu2 + gv2));
    let up = offset.y / max(iris_m, 1e-4);
    let far = length(offset) / max(iris_m, 1e-4);
    let shade = mat.eye_shape.w * max(smoothstep(0.25, 1.4, up) * 0.85, smoothstep(1.2, 2.6, far) * 0.6);
    occ *= 1.0 - shade;
    out.occlusion = clamp(occ, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    // Derivatives in uniform control flow before the alpha discard below.
    let dp_x = dpdx(in.world_p);
    let dp_y = dpdy(in.world_p);
    let duv_x = dpdx(in.uv);
    let duv_y = dpdy(in.uv);
    var geo_n = safe_normal(in.world_n);
    if (!front) {
        geo_n = -geo_n;
    }
    // Eyes: the normal faces the viewer whichever way the triangle winds
    // (exports often wind some of an eye's triangles the other way round,
    // and a normal turned inward lights them as white splinters).
    var tex_uv = in.uv;
    var eye_occ = 1.0;
    var catchlight = vec3<f32>(0.0);
    if mat.eye_shape.x > 0.0 {
        geo_n = safe_normal(in.world_n);
        if dot(geo_n, u.eye - in.world_p) < 0.0 {
            geo_n = -geo_n;
        }
        // Eyes (SurfaceLook::eye): the iris lies under the cornea, so it is read
        // where the bent view ray meets it; a dark limbal ring; the lids shade
        // the white; the cornea is a wet mirror.
        let eye_n = geo_n;
        let e = eye_surface(in.uv, in.world_p, eye_n, dp_x, dp_y, duv_x, duv_y);
        tex_uv = e.uv;
        eye_occ = e.occlusion;
        look.coat = mat.strand.z;
        // The catchlight: the bright sky above and behind the viewer seen in
        // the cornea's mirror, a soft disc where the surface faces halfway
        // between the eye and that sky. It is what makes eyes read as wet.
        let v = normalize(u.eye - in.world_p);
        let sky_dir = normalize(v + vec3<f32>(0.0, 0.4, 0.0));
        let h = normalize(v + sky_dir);
        let nh = dot(eye_n, h);
        let disc = smoothstep(0.975, 0.988, nh);
        catchlight = u.sky_up * (0.5 * mat.strand.z * disc * e.occlusion);
    }
    // Light scatters a few millimetres under skin, so the soft band it makes
    // at the shadow line is wide where the skin curves tightly (nose, ears,
    // lips: it shows) and narrow on a flat cheek. Curvature from how fast the
    // normal turns per metre on screen, full at a 1 cm radius. Computed only
    // for materials that scatter (mat.scatter is uniform).
    var curvature = 0.0;
    if any(mat.scatter.rgb > vec3<f32>(0.0)) {
        curvature = length(fwidth(geo_n)) / max(length(abs(dp_x) + abs(dp_y)), 1e-6);
    }
    let texel = textureSampleGrad(albedo_tex, albedo_sampler, tex_uv, duv_x, duv_y);
    var base = in.color * texel;
    // Under MSAA alpha becomes coverage (soft lashes, hair cards). Without it
    // the cut moves per pixel and frame (hashed alpha), so TAA blends a
    // strand's soft edge and thin tip instead of cutting it at half: hair
    // and brows keep their wisps rather than turning to jagged ribbons.
    var cut = SKIN_ALPHA_CUT;
    if SKIN_ALPHA_DITHER {
        cut = fract(52.9829189 * fract(dot(floor(in.clip.xy), vec2<f32>(0.06711056, 0.00583715))) + u.dither_frame * 0.618034);
        cut = clamp(cut, 0.02, 0.98);
    }
    if base.a < cut {
        discard;
    }
    base = vec4<f32>(base.rgb * eye_occ, base.a);
    let lod_k = exp2(u.weathering.w);
    let duv_x_lod = duv_x * lod_k;
    let duv_y_lod = duv_y * lod_k;
    var n = geo_n;
    if mat.has_normal >= 0.5 || mat.strand.x > 0.0 {
        let frame = cotangent_frame(geo_n, dp_x, dp_y, duv_x, duv_y);
        if mat.has_normal >= 0.5 {
            n = mapped_normal_frame(geo_n, in.uv, frame, duv_x_lod, duv_y_lod).xyz;
        }
        if mat.strand.x > 0.0 {
            look.strand = vec4<f32>(uv_direction_frame(n, frame, mat.strand.y), mat.strand.x);
        }
    }
    let orm = material_orm_grad(in.uv, duv_x_lod, duv_y_lod);
    let roughness = select(mat.roughness * orm.y, 0.04, mat.eye_shape.x > 0.0);
    // The material's look (skin, hair, cloth) for every light below.
    look.scatter = vec4<f32>(mat.scatter.rgb * clamp(curvature * 0.01, 0.12, 1.0), mat.scatter.a);
    look.sheen = mat.sheen;
    look.sun_boost = 1.0 / max(1.0 - u.ambient, 0.05);
    let l = normalize(u.light_dir);
    let ndl = max(dot(n, l), 0.0);
    let wrap = ndl * 0.5 + 0.5;
    let vis = sun_visibility(in.world_p, geo_n, u.eye);
    // Characters keep their full-strength sun (no ambient budget split).
    let sun_diffuse = wrap * wrap / max(1.0 - u.ambient, 0.05);
    let lit = shade_surface_occluded(base.rgb, n, in.world_p, roughness,
            mat.metallic * orm.z, vis, sun_diffuse, orm.x * eye_occ, in.clip.xy)
        + base.rgb * torch_light(in.world_p, n)
        + material_emission_grad(in.uv, duv_x_lod, duv_y_lod)
        + catchlight;
    return vec4<f32>(hdr_safe(haze(lit, in.world_p)), base.a);
}

// Depth prepass: only texels the shaded pass covers on every sample, so
// see-through parts (lash cards, hair strands) never hide what is behind.
@fragment
fn fs_depth(in: VsOut) {
    let texel = textureSample(albedo_tex, albedo_sampler, in.uv);
    if in.color.a * texel.a < 0.999 {
        discard;
    }
}

// Motion vectors (see `super::motion`): how far each covered pixel's
// surface moved on screen since last frame, camera and character both.
// The position is worked out exactly as in `vs_main`, so the pass's depth
// test matches the depth the character left in the scene.
struct Motion {
    cur_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
};
@group(3) @binding(0) var<uniform> motion: Motion;

struct VelOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) color_a: f32,
    @location(1) uv: vec2<f32>,
    @location(2) cur: vec4<f32>,
    @location(3) prev: vec4<f32>,
};

@vertex
fn vs_velocity(v: VsIn) -> VelOut {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    var skin = mat4x4<f32>(
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
    );
    skin += bones.m[v.joints.x] * v.weights.x;
    skin += bones.m[v.joints.y] * v.weights.y;
    skin += bones.m[v.joints.z] * v.weights.z;
    skin += bones.m[v.joints.w] * v.weights.w;

    let bind = morph_vertex(v.morph, v.position, v.normal);
    let skinned_pos = skin * vec4<f32>(bind.p, 1.0);
    let world = model * skinned_pos;

    var prev_skin = mat4x4<f32>(
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
    );
    prev_skin += prev_bones.m[v.joints.x] * v.weights.x;
    prev_skin += prev_bones.m[v.joints.y] * v.weights.y;
    prev_skin += prev_bones.m[v.joints.z] * v.weights.z;
    prev_skin += prev_bones.m[v.joints.w] * v.weights.w;
    let prev_world = prev_skin * vec4<f32>(morph_position_prev(v.morph, v.position), 1.0);

    var out: VelOut;
    out.clip = u.view_proj * world;
    out.color_a = v.color.a;
    out.uv = v.uv;
    out.cur = motion.cur_vp * world;
    out.prev = motion.prev_vp * prev_world;
    return out;
}

// The screen motion in texture units (x right, y down), current minus
// previous, unjittered. Cut like the shaded pass, so a hair strand's
// motion lands only where the strand was drawn.
@fragment
fn fs_velocity(in: VelOut) -> @location(0) vec4<f32> {
    let texel = textureSample(albedo_tex, albedo_sampler, in.uv);
    var cut = SKIN_ALPHA_CUT;
    if SKIN_ALPHA_DITHER {
        cut = fract(52.9829189 * fract(dot(floor(in.clip.xy), vec2<f32>(0.06711056, 0.00583715))) + u.dither_frame * 0.618034);
        cut = clamp(cut, 0.02, 0.98);
    }
    if in.color_a * texel.a < cut {
        discard;
    }
    let cur = in.cur.xy / in.cur.w;
    let prev = in.prev.xy / in.prev.w;
    return vec4<f32>((cur - prev) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
"#;

/// The skinned shaders' whole source for a world pass with `samples` MSAA samples.
fn skinned_source(samples: u32) -> String {
    format!(
        "const SKIN_ALPHA_CUT: f32 = {};\nconst SKIN_ALPHA_DITHER: bool = {};\n{}{SKIN_WGSL}{SKINNED_SHADER}{}",
        if samples > 1 { "0.0" } else { "0.5" },
        samples == 1,
        super::pipeline::scene_shader_prefix(),
        super::material::material_wgsl(2)
    )
}

pub struct SkinnedPipelines {
    pub opaque: wgpu::RenderPipeline,
    /// After a depth prepass: same shading, depth test only (restores Early-Z).
    pub opaque_nowrite: wgpu::RenderPipeline,
    pub opaque_portal: wgpu::RenderPipeline,
    /// Depth-only twin of `opaque` for the depth prepass.
    pub depth_prepass: wgpu::RenderPipeline,
    /// Writes motion vectors into [`super::motion::MOTION_FORMAT`] against
    /// the scene's finished depth (none under MSAA; see `super::motion`).
    pub velocity: Option<wgpu::RenderPipeline>,
    pub joint_bind_layout: wgpu::BindGroupLayout,
}

pub fn joint_bind_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("joint-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // The model's morph table.
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Last frame's palette in world space, for motion vectors.
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

pub fn create_skinned_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    scene_bind_layout: &wgpu::BindGroupLayout,
    joint_bind_layout: wgpu::BindGroupLayout,
    albedo_layout: &wgpu::BindGroupLayout,
    motion_layout: &wgpu::BindGroupLayout,
) -> SkinnedPipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("skinned-shader"),
        source: wgpu::ShaderSource::Wgsl(skinned_source(super::stencil::scene_samples()).into()),
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("skinned-pipeline-layout"),
        bind_group_layouts: &[scene_bind_layout, &joint_bind_layout, albedo_layout],
        push_constant_ranges: &[],
    });

    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            6 => Float32x4,
            7 => Float32x4,
            8 => Float32x4,
            9 => Float32x4,
        ],
    };

    let make = |label: &str, depth_stencil: wgpu::DepthStencilState, shaded: bool| {
        let color_targets = [Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[SkinnedVertex::LAYOUT, instance_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(if shaded { "fs_main" } else { "fs_depth" }),
                targets: if shaded { &color_targets } else { &[] },
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil),
            // The shaded passes turn alpha into coverage.
            multisample: super::stencil::scene_multisample(shaded),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };

    let opaque = make(
        "skinned-opaque",
        super::stencil::scene_depth_stencil_unmasked(),
        true,
    );
    let opaque_nowrite = make(
        "skinned-opaque-nowrite",
        super::stencil::scene_depth_stencil_unmasked_write(false),
        true,
    );
    let opaque_portal = make(
        "skinned-opaque-portal",
        super::stencil::scene_depth_stencil_masked(),
        true,
    );
    let depth_prepass = make(
        "skinned-depth-prepass",
        super::stencil::scene_depth_stencil_unmasked(),
        false,
    );

    let velocity = (super::stencil::scene_samples() == 1).then(|| {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skinned-velocity-layout"),
            bind_group_layouts: &[
                scene_bind_layout,
                &joint_bind_layout,
                albedo_layout,
                motion_layout,
            ],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("skinned-velocity"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_velocity"),
                buffers: &[SkinnedVertex::LAYOUT, instance_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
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

    SkinnedPipelines {
        opaque,
        opaque_nowrite,
        opaque_portal,
        depth_prepass,
        velocity,
        joint_bind_layout,
    }
}

#[derive(Clone)]
pub struct GpuSkinnedMesh {
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub index_count: u32,
    /// Each detail level's indices in `index_buf` (level 0 the mesh).
    levels: [std::ops::Range<u32>; 4],
    pub albedo_bind: wgpu::BindGroup,
    /// The shared maps the bind group uses, kept alive with it.
    _maps: Vec<Arc<SharedMap>>,
}

impl GpuSkinnedMesh {
    /// Uploads `mesh`'s vertices and indices, textured with `material`'s
    /// maps (the mesh itself, or for a crowd's simplified far mesh the
    /// mesh it was made from). Maps come from `cache`, so characters that
    /// share a texture share one GPU copy.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        albedo_layout: &wgpu::BindGroupLayout,
        material_sampler: &wgpu::Sampler,
        neutral: &NeutralMaps,
        cache: &mut MapCache,
        mesh: &SkinMesh,
        material: &SkinMesh,
        vertices: &[SkinnedVertex],
        lods: &[Vec<u32>],
    ) -> Self {
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned-vertices"),
            contents: bytemuck::cast_slice(vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        // The detail levels follow the mesh's own indices.
        let mut indices = mesh.indices.clone();
        let full = 0..mesh.indices.len() as u32;
        let mut levels = [full.clone(), full.clone(), full.clone(), full];
        for (k, lod) in lods.iter().take(3).enumerate() {
            let start = indices.len() as u32;
            indices.extend_from_slice(lod);
            levels[k + 1] = start..indices.len() as u32;
        }
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned-indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let (material, maps) = GpuMaterial::shared(
            device,
            queue,
            albedo_layout,
            material_sampler,
            neutral,
            cache,
            material.albedo.as_ref(),
            &material.maps,
        );
        Self {
            vertex_buf,
            index_buf,
            index_count: mesh.indices.len() as u32,
            levels,
            albedo_bind: material.bind,
            _maps: maps,
        }
    }

    /// The indices to draw at detail `level` (0 to 3; see [`skin_level`]).
    pub fn level(&self, level: usize) -> std::ops::Range<u32> {
        self.levels[level.min(3)].clone()
    }

    /// Video memory of the vertex and index buffers (bytes).
    pub fn buffer_bytes(&self) -> u64 {
        self.vertex_buf.size() + self.index_buf.size()
    }
}

/// A mesh's vertices as the skinned pipelines read them (arithmetic only:
/// made off the main thread, see [`SkinPrep`]).
pub fn skinned_vertices(mesh: &SkinMesh, morph_rows: Option<&[u32]>) -> Vec<SkinnedVertex> {
    let normals = mesh.sound_normals();
    (0..mesh.positions.len())
        .map(|i| SkinnedVertex {
            position: mesh.positions[i].into(),
            normal: normals[i].into(),
            color: mesh.colors[i].into(),
            uv: mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            joints: mesh.joints[i],
            weights: mesh.weights[i],
            morph: morph_rows
                .and_then(|r| r.get(i))
                .copied()
                .unwrap_or(NO_MORPH),
        })
        .collect()
}

/// Everything a model's first drawing needs that is only arithmetic: its
/// vertices, morph table and reach, and its maps' hashes. Made on a
/// background thread when the renderer first meets the model (30 to 360 ms
/// for a dressed townsperson, a whole hitch on the main thread); the
/// character is drawn from the frame it is ready, a frame or two later.
pub struct SkinPrep {
    pub vertices: Vec<Vec<SkinnedVertex>>,
    /// Each mesh's coarser detail levels (see [`skin_lods`]).
    pub lods: Vec<Vec<Vec<u32>>>,
    pub morph_table: Vec<[u32; 4]>,
    pub reach: Arc<SkinReach>,
}

impl SkinPrep {
    pub fn of(model: &AnimatedModel) -> Self {
        model.prepare();
        let (rows, morph_table) = morph_table(model);
        let vertices = model
            .meshes
            .iter()
            .zip(&rows)
            .map(|(m, rows)| skinned_vertices(m, Some(rows)))
            .collect();
        let lods = model.meshes.iter().map(skin_lods).collect();
        Self {
            vertices,
            lods,
            morph_table,
            reach: Arc::new(SkinReach::of(model)),
        }
    }
}

/// How far (metres, model space) each detail level of a character may
/// move its surface: level 0 is the mesh itself. A level is drawn where
/// that is under one pixel (or one shadow texel), see [`skin_level`].
pub const SKIN_LOD_ERROR: [f32; 4] = [0.0, 0.004, 0.012, 0.035];

/// The detail level to draw a character with where one pixel (or shadow
/// texel) is `footprint` metres across at its nearest point.
pub fn skin_level(footprint: f32) -> usize {
    SKIN_LOD_ERROR
        .iter()
        .rposition(|&e| e <= footprint)
        .unwrap_or(0)
}

/// Coarser index lists over `mesh`'s own vertices for skin detail levels
/// 1 to 3: about a half, a quarter and an eighth of the triangles, each
/// stopping early where the surface would move more than its
/// [`SKIN_LOD_ERROR`]. A level that would not drop a tenth of the
/// triangles of the one before repeats it. Vertices stay as they are, so
/// skin weights, morphs and UV seams carry over; townsfolk in the distance
/// were drawn with every triangle in every pass (scene, motion vectors,
/// shadows): 3.3 ms of the Oakhaven market's frame on an RTX 5070.
pub fn skin_lods(mesh: &SkinMesh) -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<u32>> = Vec::with_capacity(3);
    let tris = mesh.indices.len() / 3;
    if tris < 64 || mesh.positions.is_empty() {
        return out;
    }
    let bytes: &[u8] = bytemuck::cast_slice(&mesh.positions);
    let Ok(adapter) = meshopt::VertexDataAdapter::new(bytes, 12, 0) else {
        return out;
    };
    let scale = meshopt::simplify_scale(&adapter).max(1e-6);
    let mut prev: &[u32] = &mesh.indices;
    for (level, fraction) in [(1usize, 0.5f32), (2, 0.25), (3, 0.125)] {
        let target = ((tris as f32 * fraction) as usize).max(16) * 3;
        let cut = meshopt::simplify(
            prev,
            &adapter,
            target,
            SKIN_LOD_ERROR[level] / scale,
            meshopt::SimplifyOptions::None,
            None,
        );
        let keep = if cut.is_empty() || cut.len() * 10 > prev.len() * 9 {
            prev.to_vec()
        } else {
            cut
        };
        out.push(keep);
        prev = out.last().expect("just pushed");
    }
    out
}

/// How far a model's skin reaches from its joints, to bound a posed
/// character for culling without touching its vertices.
pub struct SkinReach {
    /// Each joint's place in the bind pose (model space).
    joints: Vec<Vec3>,
    /// The farthest any vertex is from a joint that moves it, with a margin.
    pad: f32,
    /// A sphere around the bind pose, for a model without joints.
    bind: Bounds,
}

impl SkinReach {
    pub fn of(model: &AnimatedModel) -> Self {
        let joints: Vec<Vec3> = model
            .skeleton
            .inverse_bind
            .iter()
            .map(|ib| ib.inverse().w_axis.truncate())
            .map(|p| if p.is_finite() { p } else { Vec3::ZERO })
            .collect();
        let mut pad = 0.0f32;
        let mut all = Vec::new();
        for mesh in &model.meshes {
            // A morph target can push a vertex further out.
            let mut morph = vec![0.0f32; mesh.positions.len()];
            for m in &mesh.morphs {
                for (k, &v) in m.vertices.iter().enumerate() {
                    if let (Some(slot), Some(d)) = (morph.get_mut(v as usize), m.positions.get(k)) {
                        *slot += d.length();
                    }
                }
            }
            for (i, &p) in mesh.positions.iter().enumerate() {
                all.push(p);
                let (Some(js), Some(ws)) = (mesh.joints.get(i), mesh.weights.get(i)) else {
                    continue;
                };
                for (j, w) in js.iter().zip(ws) {
                    if *w > 0.0 {
                        if let Some(at) = joints.get(*j as usize) {
                            pad = pad.max(p.distance(*at) + morph[i]);
                        }
                    }
                }
            }
        }
        Self {
            joints,
            pad: pad * 1.1 + 0.05,
            bind: Bounds::around(&all).unwrap_or(Bounds {
                centre: Vec3::ZERO,
                radius: 1.0,
            }),
        }
    }

    /// A sphere that holds the character in `pose` (skinning matrices, as
    /// the GPU gets them) at `transform`. Every vertex is a blend of points
    /// that each stay within `pad` of a posed joint, so the joints' box
    /// grown by `pad` holds them all: also for a ragdoll or a lunge that
    /// carries the body away from the entity's place.
    pub fn bounds(&self, pose: &[Mat4], transform: Mat4) -> Bounds {
        let (mut min, mut max) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for (m, at) in pose.iter().zip(&self.joints) {
            let p = m.transform_point3(*at);
            if !p.is_finite() {
                // Never cull on a broken pose.
                return Bounds {
                    centre: transform.w_axis.truncate(),
                    radius: f32::MAX,
                };
            }
            min = min.min(p);
            max = max.max(p);
        }
        let local = if min.x > max.x {
            self.bind
        } else {
            let centre = 0.5 * (min + max);
            Bounds {
                centre,
                radius: (max - centre).length() + self.pad,
            }
        };
        local.transformed(transform)
    }
}

pub struct GpuSkinnedEntity {
    /// A sphere around the posed character in the world, renewed with
    /// every pose; what the views cull it by.
    pub bounds: Bounds,
    /// The model the meshes came from (`Arc::as_ptr`), to notice a new one.
    pub model_key: usize,
    pub meshes: Vec<GpuSkinnedMesh>,
    pub instance_buf: wgpu::Buffer,
    pub joint_buf: wgpu::Buffer,
    /// Last frame's palette in world space (`prev_bones` in the shaders).
    pub prev_joint_buf: wgpu::Buffer,
    pub joint_bind: wgpu::BindGroup,
    /// This frame's palette in world space: next frame's `prev_joint_buf`.
    last_world: Box<JointPalette>,
}

impl GpuSkinnedEntity {
    /// Same GPU vertices as another animal of this model; only pose buffers are new.
    pub fn from_shared_meshes(
        device: &wgpu::Device,
        joint_layout: &wgpu::BindGroupLayout,
        meshes: Vec<GpuSkinnedMesh>,
        morph_table: &wgpu::Buffer,
        transform: Mat4,
        joints: &[Mat4],
        morph_weights: &[f32],
    ) -> Self {
        let instance = InstanceRaw::from_matrix(transform);
        let instance_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned-instance"),
            contents: bytemuck::bytes_of(&instance),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let palette = JointPalette::with_morphs(joints, morph_weights);
        let joint_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("joint-palette"),
            contents: bytemuck::bytes_of(&palette),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        // A new character has not moved yet: last frame is this frame.
        let last_world = Box::new(palette.in_world(transform));
        let prev_joint_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("joint-palette-prev"),
            contents: bytemuck::bytes_of(last_world.as_ref()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let joint_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("joint-bind"),
            layout: joint_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: joint_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: morph_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: prev_joint_buf.as_entire_binding(),
                },
            ],
        });
        Self {
            bounds: Bounds {
                centre: transform.w_axis.truncate(),
                radius: f32::MAX,
            },
            model_key: 0,
            meshes,
            instance_buf,
            joint_buf,
            prev_joint_buf,
            joint_bind,
            last_world,
        }
    }

    /// The new pose. The pose it replaces becomes last frame's, which the
    /// motion vectors measure against, so call this once per frame.
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        transform: Mat4,
        joints: &[Mat4],
        morph_weights: &[f32],
    ) {
        let instance = InstanceRaw::from_matrix(transform);
        queue.write_buffer(&self.instance_buf, 0, bytemuck::bytes_of(&instance));
        let palette = JointPalette::with_morphs(joints, morph_weights);
        queue.write_buffer(&self.joint_buf, 0, bytemuck::bytes_of(&palette));
        queue.write_buffer(
            &self.prev_joint_buf,
            0,
            bytemuck::bytes_of(self.last_world.as_ref()),
        );
        *self.last_world = palette.in_world(transform);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::MeshMorph;

    #[test]
    #[ignore = "full"]
    fn the_skinned_shader_with_motion_vectors_is_valid_wgsl() {
        for samples in [1, 4] {
            crate::render::assert_valid_wgsl(&skinned_source(samples));
        }
    }

    #[test]
    fn last_frames_palette_carries_the_model_transform() {
        let joint = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
        let model = Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0));
        let world = JointPalette::with_morphs(&[joint], &[0.5]).in_world(model);
        let moved = Mat4::from_cols_array_2d(&world.joints[0]).transform_point3(Vec3::ZERO);
        assert!(
            (moved - Vec3::new(5.0, 1.0, 0.0)).length() < 1e-6,
            "{moved}"
        );
        // Unused slots follow the model too, and the morph weights stay.
        let unused = Mat4::from_cols_array_2d(&world.joints[1]).transform_point3(Vec3::ZERO);
        assert!((unused - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-6);
        assert_eq!(world.morph_weights[0][0], 0.5);
        assert_eq!(world.morph_info[0], 1);
    }

    #[test]
    #[ignore = "full"]
    fn far_characters_get_coarser_levels_that_keep_their_shape() {
        // A ball of 0.3 m radius, 64 x 32 quads: a head-sized round shape.
        let mut mesh = crate::anim::tests::morph_model(Vec::new(), &[]).meshes[0].clone();
        let (cols, rows) = (64u32, 32u32);
        mesh.positions.clear();
        for r in 0..=rows {
            let lat = std::f32::consts::PI * r as f32 / rows as f32;
            for c in 0..=cols {
                let lon = std::f32::consts::TAU * c as f32 / cols as f32;
                mesh.positions
                    .push(Vec3::new(lat.sin() * lon.cos(), lat.cos(), lat.sin() * lon.sin()) * 0.3);
            }
        }
        mesh.indices.clear();
        for r in 0..rows {
            for c in 0..cols {
                let a = r * (cols + 1) + c;
                let b = a + cols + 1;
                mesh.indices.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        let lods = skin_lods(&mesh);
        assert_eq!(lods.len(), 3);
        let mut before = mesh.indices.len();
        for (k, lod) in lods.iter().enumerate() {
            assert!(lod.len().is_multiple_of(3) && !lod.is_empty());
            assert!(
                lod.len() < before,
                "level {} keeps {} of {before}",
                k + 1,
                lod.len()
            );
            assert!(lod.iter().all(|&i| (i as usize) < mesh.positions.len()));
            before = lod.len();
            // Every kept triangle's centre lies near the ball's surface.
            let worst = lod
                .chunks(3)
                .map(|t| {
                    let c = (mesh.positions[t[0] as usize]
                        + mesh.positions[t[1] as usize]
                        + mesh.positions[t[2] as usize])
                        / 3.0;
                    (0.3 - c.length()).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                worst < SKIN_LOD_ERROR[k + 1] * 2.0 + 0.002,
                "level {}: {worst}",
                k + 1
            );
        }
        // Near the camera every triangle; one pixel of 2 cm allows level 2.
        assert_eq!(skin_level(0.001), 0);
        assert_eq!(skin_level(0.005), 1);
        assert_eq!(skin_level(0.02), 2);
        assert_eq!(skin_level(1.0), 3);
    }

    #[test]
    fn a_posed_character_stays_inside_its_bounds() {
        // The one-triangle model on one joint: (0,0,0), (1,0,0), (0,1,0).
        let model = crate::anim::tests::morph_model(Vec::new(), &[]);
        let reach = SkinReach::of(&model);
        let hold = |b: Bounds, p: Vec3| b.centre.distance(p) <= b.radius;
        // In place, and carried 50 m off by the pose (a ragdoll thrown away
        // from the entity's place): the bounds follow the joints.
        for pose in [
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(50.0, 3.0, 0.0)),
        ] {
            let at = Mat4::from_translation(Vec3::new(10.0, 0.0, -4.0))
                * Mat4::from_scale(Vec3::splat(2.0));
            let b = reach.bounds(&[pose], at);
            for v in &model.meshes[0].positions {
                let world = at.transform_point3(pose.transform_point3(*v));
                assert!(hold(b, world), "{world:?} outside {b:?}");
            }
            assert!(b.radius < 10.0, "tight enough to cull by: {b:?}");
        }
        // A broken pose is never culled.
        let b = reach.bounds(&[Mat4::from_scale(Vec3::splat(f32::NAN))], Mat4::IDENTITY);
        assert_eq!(b.radius, f32::MAX);
    }

    fn half(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = ((bits >> 10) & 0x1f) as i32;
        let mant = (bits & 0x3ff) as f32;
        sign * if exp == 0 {
            mant * 2f32.powi(-24)
        } else {
            (1.0 + mant / 1024.0) * 2f32.powi(exp - 15)
        }
    }

    #[test]
    fn half_floats_round_trip() {
        for v in [0.0, 1.0, -2.5, 0.0123, -0.000_4, 3.0e-6, 1000.0] {
            let back = half(f16_bits(v));
            assert!((back - v).abs() <= v.abs() * 1e-3 + 6e-8, "{v} -> {back}");
        }
        assert_eq!(f16_bits(1.0), 0x3c00);
        assert_eq!(f16_bits(-2.0), 0xc000);
        assert_eq!(f16_bits(1.0e9), 0x7bff);
    }

    #[test]
    fn morph_table_rows_cover_moved_vertices() {
        let m = |target, v: u32, y: f32| MeshMorph {
            target,
            vertices: vec![v],
            positions: vec![Vec3::new(0.0, y, 0.0)],
            normals: vec![Vec3::X],
        };
        let model = crate::anim::tests::morph_model(
            vec![m(0, 2, 0.5), m(1, 2, -0.25), m(1, 0, 1.0)],
            &["a", "b"],
        );
        let (rows, table) = morph_table(&model);
        // Vertex 2 gets row 0, vertex 0 row 1; vertex 1 moves with nothing.
        assert_eq!(rows, vec![vec![1, NO_MORPH, 0]]);
        assert_eq!(table.len(), 2 * 2);
        let y = |row: usize, t: usize| half((table[row * 2 + t][0] >> 16) as u16);
        assert_eq!((y(0, 0), y(0, 1), y(1, 0), y(1, 1)), (0.5, -0.25, 0.0, 1.0));
        assert_eq!(half(table[0][2] as u16), 1.0, "normal offset x");
        // No morph targets: every vertex is NO_MORPH and the table is empty.
        let (rows, table) = morph_table(&crate::anim::tests::morph_model(Vec::new(), &[]));
        assert!(rows[0].iter().all(|&r| r == NO_MORPH) && table.is_empty());
    }
}
