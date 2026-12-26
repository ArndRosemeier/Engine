//! Single-pass GPU compute skinning, ping-pong deformed vertex buffers, and
//! skinned rendering pipelines.
//!
//! Each active visible/shadow-casting character runs one compute dispatch
//! (`cs_skin`) per frame to apply morph targets and 4-bone linear blend
//! skinning in object space, writing `(position, normal)` into a ping-ponged
//! `deformed[0/1]` buffer. Sun cascades, lamp shadows, the depth prepass, the
//! main world pass, body FX shells, and motion vectors then read the
//! pre-skinned vertex streams directly without re-skinning.

use crate::anim::{AnimatedModel, SkinMesh, MAX_JOINTS, MAX_MORPH_TARGETS};
use crate::cloth::ClothBind;
use crate::render::frustum::Bounds;
use crate::render::gpu_kit as kit;
use crate::render::material::{GpuMaterial, MapCache, NeutralMaps, SharedMap};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Full vertex layout kept for crowd rendering (`crowd.rs`), which skins
/// directly in the vertex shader from baked animation textures.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    /// Its first entry in the model's morph table, or [`NO_MORPH`].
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

/// Pre-skinned object-space vertex written by `cs_skin` into per-entity
/// ping-pong buffers (`deformed[0/1]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DeformedVertex {
    pub position: [f32; 3],
    /// The normal as four signed 16-bit numbers (x, y, z, 0), see [`pack_normal`].
    pub normal: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<DeformedVertex>() == 20);

/// A unit normal as `Snorm16x4` (x, y, z, 0): what `pack2x16snorm` writes in `cs_skin`.
pub fn pack_normal(n: [f32; 3]) -> [u32; 2] {
    let s = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    [s(n[0]) | (s(n[1]) << 16), s(n[2])]
}

/// Four weights `0..=1` as `Unorm16x4`: what `unpack2x16unorm` reads in `cs_skin`.
fn pack_weights(w: [f32; 4]) -> [u32; 2] {
    let u = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u32;
    [u(w[0]) | (u(w[1]) << 16), u(w[2]) | (u(w[3]) << 16)]
}

impl DeformedVertex {
    /// Deformed position + normal (main world pass, body FX).
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<DeformedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Snorm16x4,
        ],
    };

    /// Deformed position only (shadows, depth prepass, motion current frame).
    pub const POS_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<DeformedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
        ],
    };

    /// Deformed previous-frame position at `@location(1)` (motion pass).
    pub const PREV_POS_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<DeformedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 1,
        }],
    };

    /// The same at `@location(14)`, beside this frame's normal: the shaded
    /// pass looks a moving body up in the shadow maps where it stood when
    /// they were drawn (`shadow_lag`).
    pub const THEN_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<DeformedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 14,
        }],
    };
}

/// Static per-vertex attributes of a compute-skinned submesh (shared per model).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct StaticSkinnedVertex {
    /// Linear colour in half floats.
    pub color: [u16; 4],
    pub uv: [f32; 2],
    /// Bind-pose position, used by body FX shells so procedural frost/char
    /// patterns stick to the skin as the character moves.
    pub bind_pos: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<StaticSkinnedVertex>() == 28);

impl StaticSkinnedVertex {
    /// Color and UV for shaded and cutout motion passes.
    pub const SHADED_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<StaticSkinnedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float16x4,
                offset: 0,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 8,
                shader_location: 3,
            },
        ],
    };

    /// UV at `@location(3)` (cards cut to shape) and bind-pose position at
    /// `@location(4)` for body FX shells.
    pub const BODY_FX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<StaticSkinnedVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 8,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 16,
                shader_location: 4,
            },
        ],
    };
}

/// Compact 36-byte compute-skinning source vertex (all submeshes of a model
/// packed into one storage buffer so each character dispatches once).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SkinSourceVertex {
    pub position: [f32; 3],
    pub morph: u32,
    /// [`pack_normal`].
    pub normal: [u32; 2],
    /// Four joint indices (`0..MAX_JOINTS`), one byte each.
    pub joints: u32,
    /// [`pack_weights`].
    pub weights: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<SkinSourceVertex>() == 36);

/// Per-character instance transforms: this frame's and last frame's world
/// matrices (128 bytes). Motion vectors read both; all other passes read `cur`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SkinnedInstanceRaw {
    pub cur: [[f32; 4]; 4],
    pub prev: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<SkinnedInstanceRaw>() == 128);

impl SkinnedInstanceRaw {
    pub fn new(cur: Mat4, prev: Mat4) -> Self {
        Self {
            cur: cur.to_cols_array_2d(),
            prev: prev.to_cols_array_2d(),
        }
    }

    pub const CUR_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SkinnedInstanceRaw>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            6 => Float32x4,
            7 => Float32x4,
            8 => Float32x4,
            9 => Float32x4,
        ],
    };

    pub const MOTION_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SkinnedInstanceRaw>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            6 => Float32x4,
            7 => Float32x4,
            8 => Float32x4,
            9 => Float32x4,
            10 => Float32x4,
            11 => Float32x4,
            12 => Float32x4,
            13 => Float32x4,
        ],
    };
}

/// Uniform buffer consumed by `cs_skin`. Placing header + morph weights before
/// `joints` lets per-frame uploads write only `SKIN_HEADER_BYTES + active_joints * 64`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SkinParams {
    /// x: total vertex count, y: morph target count, z: `cloth_blend` bits (`f32::to_bits`), w: unused.
    pub info: [u32; 4],
    /// Morph target weights, four per entry.
    pub morph_weights: [[f32; 4]; MAX_MORPH_TARGETS / 4],
    /// Skinning matrices (unused slots stay identity from buffer creation).
    pub joints: [[[f32; 4]; 4]; MAX_JOINTS],
}

const SKIN_HEADER_BYTES: usize = 16 + (MAX_MORPH_TARGETS / 4) * 16;
const _: () = assert!(SKIN_HEADER_BYTES == 272);
const _: () = assert!(std::mem::size_of::<SkinParams>() == SKIN_HEADER_BYTES + MAX_JOINTS * 64);

impl SkinParams {
    /// Full identity-padded initial buffer contents (used once on creation so
    /// unused joint slots stay identity forever).
    pub fn initial(
        vertex_count: u32,
        joints: &[Mat4],
        morph_weights: &[f32],
        cloth_blend: f32,
    ) -> Self {
        let mut out = Self::zeroed();
        for slot in out.joints.iter_mut() {
            *slot = Mat4::IDENTITY.to_cols_array_2d();
        }
        out.fill_active(vertex_count, joints, morph_weights, cloth_blend);
        out
    }

    /// Fill only the header, morph weights, and active `joints[..n]`, returning
    /// the prefix byte length to upload.
    pub fn fill_active(
        &mut self,
        vertex_count: u32,
        joints: &[Mat4],
        morph_weights: &[f32],
        cloth_blend: f32,
    ) -> usize {
        let mcount = morph_weights.len().min(MAX_MORPH_TARGETS);
        self.info = [
            vertex_count,
            mcount as u32,
            cloth_blend.clamp(0.0, 1.0).to_bits(),
            0,
        ];
        self.morph_weights = [[0.0; 4]; MAX_MORPH_TARGETS / 4];
        for (i, &w) in morph_weights.iter().take(mcount).enumerate() {
            self.morph_weights[i / 4][i % 4] = w;
        }
        let active = joints.len().min(MAX_JOINTS);
        for (dst, m) in self.joints[..active].iter_mut().zip(joints) {
            *dst = m.to_cols_array_2d();
        }
        SKIN_HEADER_BYTES + active * 64
    }
}

/// Workgroup size of `cs_skin`.
pub const SKIN_WORKGROUP: u32 = 64;

/// Single-pass GPU compute skinning shader: applies morph targets + 4-bone LBS
/// in object space and stores `(position, normal)` into `dst`.
const SKIN_COMPUTE_WGSL: &str = r#"
struct SkinParams {
    info: vec4<u32>,
    morph_w: array<vec4<f32>, 16>,
    joints: array<mat4x4<f32>, 128>,
};

struct SkinSource {
    px: f32,
    py: f32,
    pz: f32,
    morph: u32,
    nxy: u32,
    nz: u32,
    joints: u32,
    w01: u32,
    w23: u32,
};

struct DeformedVertex {
    px: f32,
    py: f32,
    pz: f32,
    nxy: u32,
    nz: u32,
};

struct ClothBind {
    tri: vec4<u32>,
    bary_off: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SkinParams;
@group(0) @binding(1) var<storage, read> src: array<SkinSource>;
@group(0) @binding(2) var<storage, read> morph_table: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<DeformedVertex>;
// Loose cloth (see `cloth.rs`): each source vertex's skin-wrap binding into
// `cloth` (compact proxy simulation particles in model space: two vec4s per
// particle, position at `p * 2` and smooth outward normal at `p * 2 + 1`).
@group(0) @binding(4) var<storage, read> cloth_binds: array<ClothBind>;
@group(0) @binding(5) var<storage, read> cloth: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cs_skin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.info.x {
        return;
    }
    let v = src[i];
    var p = vec3<f32>(v.px, v.py, v.pz);
    var n = vec3<f32>(unpack2x16snorm(v.nxy), unpack2x16snorm(v.nz).x);
    let weights = vec4<f32>(unpack2x16unorm(v.w01), unpack2x16unorm(v.w23));
    if v.morph != 0xffffffffu && params.info.y > 0u {
        // The targets that move this vertex, one entry each (`morph_table`).
        let after = morph_table[v.morph].w >> 16u;
        for (var k = 0u; k <= after; k++) {
            let d = morph_table[v.morph + k];
            let t = d.y >> 16u;
            let w = params.morph_w[t >> 2u][t & 3u];
            if w != 0.0 {
                p += w * vec3<f32>(unpack2x16float(d.x), unpack2x16float(d.y).x);
                n += w * vec3<f32>(unpack2x16float(d.z), unpack2x16float(d.w).x);
            }
        }
    }
    let j0 = v.joints & 0xffu;
    let j1 = (v.joints >> 8u) & 0xffu;
    let j2 = (v.joints >> 16u) & 0xffu;
    let j3 = (v.joints >> 24u) & 0xffu;
    var skin = params.joints[j0] * weights.x;
    if weights.y != 0.0 {
        skin += params.joints[j1] * weights.y;
    }
    if weights.z != 0.0 {
        skin += params.joints[j2] * weights.z;
    }
    if weights.w != 0.0 {
        skin += params.joints[j3] * weights.w;
    }
    var sp = (skin * vec4<f32>(p, 1.0)).xyz;
    var sn = (skin * vec4<f32>(n, 0.0)).xyz;
    let blend = bitcast<f32>(params.info.z);
    if blend > 0.0 && i < arrayLength(&cloth_binds) {
        let cb = cloth_binds[i];
        let p0_idx = cb.tri.x;
        let eff_blend = blend * cb.bary_off.w;
        if p0_idx != 0xffffffffu && eff_blend > 0.0 {
            var cp: vec3<f32>;
            var cn: vec3<f32>;
            if (cb.tri.w & 1u) != 0u {
                let b0 = p0_idx * 2u;
                cp = cloth[b0].xyz;
                cn = cloth[b0 + 1u].xyz;
            } else {
                let b0 = p0_idx * 2u;
                let b1 = cb.tri.y * 2u;
                let b2 = cb.tri.z * 2u;
                let u = cb.bary_off.x;
                let v_b = cb.bary_off.y;
                let w_b = 1.0 - u - v_b;
                let p0 = cloth[b0].xyz;
                let n0 = cloth[b0 + 1u].xyz;
                let p1 = cloth[b1].xyz;
                let n1 = cloth[b1 + 1u].xyz;
                let p2 = cloth[b2].xyz;
                let n2 = cloth[b2 + 1u].xyz;
                let n_sum = n0 * w_b + n1 * u + n2 * v_b;
                let n_len = length(n_sum);
                cn = select(vec3<f32>(0.0), n_sum / n_len, n_len > 1e-6);
                cp = p0 * w_b + p1 * u + p2 * v_b + cn * cb.bary_off.z;
            }
            sp = mix(sp, cp, eff_blend);
            if dot(cn, cn) > 1e-8 {
                let sn_len = length(sn);
                let sn_u = select(cn, sn / sn_len, sn_len > 1e-6);
                let blended = mix(sn_u, cn, eff_blend);
                let b_len = length(blended);
                sn = select(sn_u, blended / b_len, b_len > 1e-6);
            }
        }
    }
    dst[i] = DeformedVertex(sp.x, sp.y, sp.z, pack2x16snorm(sn.xy), pack2x16snorm(vec2<f32>(sn.z, 0.0)));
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

/// One target's pull on one vertex: position and normal offset in half
/// floats, with the target in the spare half beside `z` and the number of
/// this vertex's entries after this one in the half beside the normal's `z`.
pub type MorphEntry = [u32; 4];

/// Entries of the same vertex after this one.
pub fn morph_entries_left(entry: &MorphEntry) -> usize {
    (entry[3] >> 16) as usize
}

/// A model's morph table: per mesh the first entry of each vertex (or
/// [`NO_MORPH`]), and the entries. Only what moves has one: a face has some
/// fifty targets and each moves a small part of it, so a full row for every
/// vertex was mostly zeros (hundreds of megabytes for a town's people).
pub fn morph_table(model: &AnimatedModel) -> (Vec<Vec<u32>>, Vec<MorphEntry>) {
    let targets = model.morph_targets.len();
    let mut firsts: Vec<Vec<u32>> = Vec::with_capacity(model.meshes.len());
    let mut table: Vec<MorphEntry> = Vec::new();
    for mesh in &model.meshes {
        let mut first = vec![NO_MORPH; mesh.positions.len()];
        let mut moves = Vec::with_capacity(mesh.morphs.iter().map(|m| m.vertices.len()).sum());
        for m in mesh.morphs.iter().filter(|m| m.target < targets) {
            let (positions, normals) = (m.positions.read(), m.normals.read());
            for (k, &v) in m.vertices.read().iter().enumerate() {
                if (v as usize) < first.len() {
                    let n = normals.get(k).copied().unwrap_or_default();
                    moves.push((v, m.target, positions[k], n));
                }
            }
        }
        moves.sort_by_key(|&(v, target, ..)| (v, target));
        moves.dedup_by(|again, kept| {
            let same = (again.0, again.1) == (kept.0, kept.1);
            if same {
                kept.2 += again.2;
                kept.3 += again.3;
            }
            same
        });
        moves.retain(|(_, _, p, n)| *p != glam::Vec3::ZERO || *n != glam::Vec3::ZERO);
        for of_one in moves.chunk_by(|a, b| a.0 == b.0) {
            first[of_one[0].0 as usize] = table.len() as u32;
            for (k, (_, target, p, n)) in of_one.iter().enumerate() {
                let left = (of_one.len() - 1 - k) as u32;
                table.push([
                    pack_half2(p.x, p.y),
                    u32::from(f16_bits(p.z)) | (*target as u32) << 16,
                    pack_half2(n.x, n.y),
                    u32::from(f16_bits(n.z)) | left << 16,
                ]);
            }
        }
        firsts.push(first);
    }
    (firsts, table)
}

/// The morph table on the GPU (a 1-row zero table when the model has none, so
/// the bind group is always complete).
pub fn upload_morph_table(device: &wgpu::Device, table: &[MorphEntry]) -> wgpu::Buffer {
    let zero = [[0u32; 4]];
    let data = if table.is_empty() { &zero[..] } else { table };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("skinned-morph-table"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Upload a model's packed compute-skinning source vertices (1-vertex dummy
/// when empty so storage bindings are always non-zero).
pub fn upload_skin_sources(device: &wgpu::Device, sources: &[SkinSourceVertex]) -> wgpu::Buffer {
    let dummy = [SkinSourceVertex::zeroed()];
    let data = if sources.is_empty() {
        &dummy[..]
    } else {
        sources
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("skinned-compute-sources"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Upload a model's per-source-vertex cloth skin-wrap bindings (a 1-element
/// 32-byte dummy when the model has no cloth, so non-cloth models pay zero
/// per-vertex storage overhead).
pub fn upload_cloth_binds(device: &wgpu::Device, binds: &[ClothBind]) -> wgpu::Buffer {
    let none = [ClothBind::NONE];
    let data = if binds.is_empty() { &none[..] } else { binds };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("skinned-cloth-binds"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Whether `mesh` is completely opaque (no vertex alpha < 1 and no albedo
/// texel alpha < 255), so depth prepass and motion vectors can skip alpha tests.
pub fn skin_mesh_is_solid(mesh: &SkinMesh) -> bool {
    if mesh.colors.read().iter().any(|c| c.w < 1.0) {
        return false;
    }
    match &mesh.albedo {
        None => true,
        Some(map) => !map.rgba.texel_alpha().non_opaque,
    }
}

/// Only solids have guaranteed full coverage. A card's depth must be written
/// with its colour: minification, dither and hardware alpha-to-coverage can
/// leave some samples open even when a separate depth shader saw a solid texel.
pub(super) fn prepassed(solid: bool, prepass: bool) -> bool {
    solid && prepass
}

/// Pre-skinned world, depth-prepass, and cutout motion-vector shaders.
/// Reads deformed `(position, normal)` from `deformed[cur_slot]` directly.
const SKIN_SURFACE: &str = r#"
@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var albedo_sampler: sampler;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
    // Where the vertex was a frame ago, and the body's place then.
    @location(14) prev_position: vec3<f32>,
    @location(10) p0: vec4<f32>,
    @location(11) p1: vec4<f32>,
    @location(12) p2: vec4<f32>,
    @location(13) p3: vec4<f32>,
};

struct VsOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world_n: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) seen_p: vec3<f32>, // from the eye (see pipeline.rs)
    @location(3) uv: vec2<f32>,
    @location(4) lag: vec3<f32>, // to where it was a frame ago (shadow_lag)
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let world = model * vec4<f32>(v.position, 1.0);
    var out: VsOut;
    out.clip = on_screen(world);
    out.world_n = safe_normal((model * vec4<f32>(v.normal, 0.0)).xyz);
    out.color = v.color;
    out.seen_p = world.xyz - u.eye;
    out.uv = v.uv;
    let then = mat4x4<f32>(v.p0, v.p1, v.p2, v.p3) * vec4<f32>(v.prev_position, 1.0);
    out.lag = then.xyz - world.xyz;
    return out;
}

struct DepthSolidIn {
    @location(0) position: vec3<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
};

@vertex
fn vs_depth_solid(v: DepthSolidIn) -> @builtin(position) @invariant vec4<f32> {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let world = model * vec4<f32>(v.position, 1.0);
    return on_screen(world);
}

// The colour and velocity passes agree on which hair texels own depth.
// The fringe only contributes colour, after the opaque scene and sky.
const STRAND_CORE: f32 = 0.60;
fn skin_texel(uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, vertex_a: f32, pixel: vec2<f32>, strands: bool, fringe: bool) -> vec4<f32> {
    let texel = textureSampleGrad(albedo_tex, albedo_sampler, uv, dx, dy);
    let alpha = vertex_a * texel.a;
    if fringe {
        if alpha <= 0.02 || alpha >= STRAND_CORE { discard; }
        return vec4<f32>(texel.rgb, alpha);
    }
    if strands {
        if alpha < STRAND_CORE { discard; }
        // Full sample coverage in the depth-writing pass, also with MSAA.
        return vec4<f32>(texel.rgb, 1.0);
    }
    if SKIN_ALPHA_DITHER {
        let hash = fract(dot(floor(pixel), vec2<f32>(0.06711056, 0.00583715)));
        let cut = fract(52.9829189 * hash + u.dither_frame * 0.618034);
        if alpha < clamp(cut, 0.02, 0.98) {
            discard;
        }
    }
    return vec4<f32>(texel.rgb, alpha);
}
"#;

const SKINNED_SHADER: &str = r#"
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
    return shade_skin(in, front, false);
}

@fragment
fn fs_fringe(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return shade_skin(in, front, true);
}

fn shade_skin(in: VsOut, front: bool, fringe: bool) -> vec4<f32> {
    let world_p = in.seen_p + u.eye;
    shadow_lag = in.lag;
    decals_on_body = true;
    // Derivatives in uniform control flow before the alpha discard below.
    let dp_x = dpdx(in.seen_p);
    let dp_y = dpdy(in.seen_p);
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
        if dot(geo_n, -in.seen_p) < 0.0 {
            geo_n = -geo_n;
        }
        // Eyes (SurfaceLook::eye): the iris lies under the cornea, so it is read
        // where the bent view ray meets it; a dark limbal ring; the lids shade
        // the white; the cornea is a wet mirror.
        let eye_n = geo_n;
        let e = eye_surface(in.uv, world_p, eye_n, dp_x, dp_y, duv_x, duv_y);
        tex_uv = e.uv;
        eye_occ = e.occlusion;
        look.coat = mat.strand.z;
        // The catchlight: the bright sky above and behind the viewer seen in
        // the cornea's mirror, a soft disc where the surface faces halfway
        // between the eye and that sky. It is what makes eyes read as wet.
        let v = normalize(-in.seen_p);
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
    let texel = skin_texel(tex_uv, duv_x, duv_y, in.color.a, in.clip.xy, mat.strand.x > 0.0, fringe);
    let base = vec4<f32>(in.color.rgb * texel.rgb * eye_occ, texel.a);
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
            let s_a = sin(mat.strand.y);
            let c_a = cos(mat.strand.y);
            let across = -in.uv.x * s_a + in.uv.y * c_a;
            let along = in.uv.x * c_a + in.uv.y * s_a;
            look.strand_shift = sin(across * 95.0 + sin(along * 12.0) * 1.4) * 0.075
                + sin(across * 213.0 + along * 5.0) * 0.035;
        }
    }
    let orm = material_orm_grad(in.uv, duv_x_lod, duv_y_lod);
    let roughness = select(mat.roughness * orm.y, 0.04, mat.eye_shape.x > 0.0);
    // The material's look (skin, hair, cloth) for every light below.
    look.scatter = vec4<f32>(mat.scatter.rgb * clamp(curvature * 0.01, 0.12, 1.0), mat.scatter.a);
    look.sheen = mat.sheen;
    look.sun_boost = 1.0 / max(1.0 - u.ambient, 0.05);
    look.character = 1.0;
    let l = sun_from(world_p);
    let ndl = max(dot(n, l), 0.0);
    let wrap = ndl * 0.5 + 0.5;
    let vis = surface_sun(world_p, geo_n);
    // Characters keep their full-strength sun (no ambient budget split).
    let sun_diffuse = wrap * wrap / max(1.0 - u.ambient, 0.05);
    let lit = shade_surface_occluded(base.rgb, n, world_p, roughness,
            mat.metallic * orm.z, vis, sun_diffuse, orm.x * eye_occ, in.clip.xy)
        + base.rgb * torch_light(world_p, n)
        + material_emission_grad(in.uv, duv_x_lod, duv_y_lod)
        + catchlight;
    return vec4<f32>(hdr_safe(haze(lit, world_p)), base.a);
}

// Motion vectors (see `super::motion`): how far each covered pixel's
// surface moved on screen since last frame, camera and character both.
// Current and previous deformed positions come straight from `deformed[0/1]`.
struct Motion {
    cur_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
};
@group(2) @binding(0) var<uniform> motion: Motion;

struct VelIn {
    @location(0) position: vec3<f32>,
    @location(1) prev_position: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
    @location(10) p0: vec4<f32>,
    @location(11) p1: vec4<f32>,
    @location(12) p2: vec4<f32>,
    @location(13) p3: vec4<f32>,
};

struct VelOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) color_a: f32,
    @location(1) uv: vec2<f32>,
    @location(2) cur: vec4<f32>,
    @location(3) prev: vec4<f32>,
};

@vertex
fn vs_velocity(v: VelIn) -> VelOut {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let prev_model = mat4x4<f32>(v.p0, v.p1, v.p2, v.p3);
    let world = model * vec4<f32>(v.position, 1.0);
    let prev_world = prev_model * vec4<f32>(v.prev_position, 1.0);
    var out: VelOut;
    out.clip = on_screen(world);
    out.color_a = v.color.a;
    out.uv = v.uv;
    out.cur = motion.cur_vp * bent(world);
    out.prev = motion.prev_vp * bent(prev_world);
    return out;
}

// The screen motion in texture units (x right, y down), current minus
// previous, unjittered. Cut like the shaded pass, so a hair strand's
// motion lands only where the strand was drawn.
@fragment
fn fs_velocity(in: VelOut) -> @location(0) vec4<f32> {
    _ = skin_texel(in.uv, dpdx(in.uv), dpdy(in.uv), in.color_a, in.clip.xy, mat.strand.x > 0.0, false);
    let cur = in.cur.xy / in.cur.w;
    let prev = in.prev.xy / in.prev.w;
    return vec4<f32>((cur - prev) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
"#;

/// Motion-vector shader for solid (non-cutout) skinned submeshes: no albedo
/// texture fetch and no discard, preserving hardware Early-Z.
const SKINNED_VELOCITY_SOLID_WGSL: &str = r#"
struct Motion {
    cur_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
};
@group(1) @binding(0) var<uniform> motion: Motion;

struct VelSolidIn {
    @location(0) position: vec3<f32>,
    @location(1) prev_position: vec3<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
    @location(10) p0: vec4<f32>,
    @location(11) p1: vec4<f32>,
    @location(12) p2: vec4<f32>,
    @location(13) p3: vec4<f32>,
};

struct VelSolidOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) cur: vec4<f32>,
    @location(1) prev: vec4<f32>,
};

@vertex
fn vs_velocity_solid(v: VelSolidIn) -> VelSolidOut {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let prev_model = mat4x4<f32>(v.p0, v.p1, v.p2, v.p3);
    let world = model * vec4<f32>(v.position, 1.0);
    let prev_world = prev_model * vec4<f32>(v.prev_position, 1.0);
    return VelSolidOut(
        on_screen(world),
        motion.cur_vp * bent(world),
        motion.prev_vp * bent(prev_world),
    );
}

@fragment
fn fs_velocity_solid(in: VelSolidOut) -> @location(0) vec4<f32> {
    let cur = in.cur.xy / in.cur.w;
    let prev = in.prev.xy / in.prev.w;
    return vec4<f32>((cur - prev) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
"#;

/// The skinned shaders' whole source for a world pass with `samples` MSAA samples.
fn skinned_source(samples: u32) -> String {
    format!(
        "const SKIN_ALPHA_DITHER: bool = {};\n{}{SKIN_SURFACE}{SKINNED_SHADER}{}",
        samples == 1,
        super::pipeline::scene_shader_prefix(),
        super::material::material_wgsl(1)
    )
}

fn velocity_solid_source() -> String {
    format!(
        "{}{SKINNED_VELOCITY_SOLID_WGSL}",
        super::pipeline::SCENE_UNIFORMS_WGSL
    )
}

pub struct SkinnedPipelines {
    pub compute_skin: wgpu::ComputePipeline,
    pub compute_skin_layout: wgpu::BindGroupLayout,
    pub opaque: wgpu::RenderPipeline,
    /// After a depth prepass: same shading, depth test only (restores Early-Z).
    pub opaque_nowrite: wgpu::RenderPipeline,
    pub opaque_portal: wgpu::RenderPipeline,
    pub fringe: wgpu::RenderPipeline,
    pub fringe_portal: wgpu::RenderPipeline,
    /// Solid depth-only prepass (`fragment: None`, no albedo bind or texture fetch).
    pub depth_prepass_solid: wgpu::RenderPipeline,
    /// Writes motion vectors for cutout submeshes (none under MSAA).
    pub velocity: Option<wgpu::RenderPipeline>,
    /// Writes motion vectors for solid submeshes without alpha test (none under MSAA).
    pub velocity_solid: Option<wgpu::RenderPipeline>,
}

pub fn create_skinned_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    scene_bind_layout: &wgpu::BindGroupLayout,
    albedo_layout: &wgpu::BindGroupLayout,
    motion_layout: &wgpu::BindGroupLayout,
) -> SkinnedPipelines {
    let compute_skin_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("skin-compute-layout"),
        entries: &[
            kit::uniform_sized(
                0,
                wgpu::ShaderStages::COMPUTE,
                wgpu::BufferSize::new(std::mem::size_of::<SkinParams>() as u64),
            ),
            kit::storage(1, wgpu::ShaderStages::COMPUTE, true),
            kit::storage(2, wgpu::ShaderStages::COMPUTE, true),
            kit::storage(3, wgpu::ShaderStages::COMPUTE, false),
            kit::storage(4, wgpu::ShaderStages::COMPUTE, true),
            kit::storage(5, wgpu::ShaderStages::COMPUTE, true),
        ],
    });
    let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("skin-compute-shader"),
        source: wgpu::ShaderSource::Wgsl(SKIN_COMPUTE_WGSL.into()),
    });
    let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("skin-compute-pipeline-layout"),
        bind_group_layouts: &[&compute_skin_layout],
        push_constant_ranges: &[],
    });
    let compute_skin = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("skin-compute"),
        layout: Some(&compute_pl),
        module: &compute_shader,
        entry_point: Some("cs_skin"),
        compilation_options: Default::default(),
        cache: crate::render::pipeline_cache::get(device).as_ref(),
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("skinned-shader"),
        source: wgpu::ShaderSource::Wgsl(skinned_source(super::stencil::scene_samples()).into()),
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("skinned-pipeline-layout"),
        bind_group_layouts: &[scene_bind_layout, albedo_layout],
        push_constant_ranges: &[],
    });
    let depth_solid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("skinned-depth-solid-layout"),
        bind_group_layouts: &[scene_bind_layout],
        push_constant_ranges: &[],
    });

    let make_shaded = |label: &str, depth_stencil: wgpu::DepthStencilState, fringe: bool| {
        let color_targets = [Some(wgpu::ColorTargetState {
            format,
            blend: Some(if fringe {
                wgpu::BlendState::ALPHA_BLENDING
            } else {
                wgpu::BlendState::REPLACE
            }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[
                    DeformedVertex::LAYOUT,
                    StaticSkinnedVertex::SHADED_LAYOUT,
                    SkinnedInstanceRaw::MOTION_LAYOUT,
                    DeformedVertex::THEN_LAYOUT,
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(if fringe { "fs_fringe" } else { "fs_main" }),
                targets: &color_targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil),
            // Blended alpha must never also modulate the MSAA sample mask.
            multisample: super::stencil::scene_multisample(!fringe),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };

    let opaque = make_shaded(
        "skinned-opaque",
        super::stencil::scene_depth_stencil_unmasked(),
        false,
    );
    let opaque_nowrite = make_shaded(
        "skinned-opaque-nowrite",
        super::stencil::scene_depth_stencil_unmasked_write(false),
        false,
    );
    let opaque_portal = make_shaded(
        "skinned-opaque-portal",
        super::stencil::scene_depth_stencil_masked(),
        false,
    );
    let fringe = make_shaded(
        "skinned-fringe",
        super::stencil::scene_depth_stencil_unmasked_write(false),
        true,
    );
    let fringe_portal = make_shaded(
        "skinned-fringe-portal",
        super::stencil::scene_depth_stencil_masked_write(false),
        true,
    );
    let depth_prepass_solid = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("skinned-depth-prepass-solid"),
        layout: Some(&depth_solid_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_depth_solid"),
            buffers: &[DeformedVertex::POS_LAYOUT, SkinnedInstanceRaw::CUR_LAYOUT],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(super::stencil::scene_depth_stencil_unmasked()),
        multisample: super::stencil::scene_multisample(false),
        multiview: None,
        cache: crate::render::pipeline_cache::get(device).as_ref(),
    });

    let (velocity, velocity_solid) = if super::stencil::scene_samples() == 1 {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skinned-velocity-layout"),
            bind_group_layouts: &[scene_bind_layout, albedo_layout, motion_layout],
            push_constant_ranges: &[],
        });
        let vel = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("skinned-velocity"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_velocity"),
                buffers: &[
                    DeformedVertex::POS_LAYOUT,
                    DeformedVertex::PREV_POS_LAYOUT,
                    StaticSkinnedVertex::SHADED_LAYOUT,
                    SkinnedInstanceRaw::MOTION_LAYOUT,
                ],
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
        });

        let solid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skinned-velocity-solid-shader"),
            source: wgpu::ShaderSource::Wgsl(velocity_solid_source().into()),
        });
        let solid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skinned-velocity-solid-layout"),
            bind_group_layouts: &[scene_bind_layout, motion_layout],
            push_constant_ranges: &[],
        });
        let vel_solid = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("skinned-velocity-solid"),
            layout: Some(&solid_layout),
            vertex: wgpu::VertexState {
                module: &solid_shader,
                entry_point: Some("vs_velocity_solid"),
                buffers: &[
                    DeformedVertex::POS_LAYOUT,
                    DeformedVertex::PREV_POS_LAYOUT,
                    SkinnedInstanceRaw::MOTION_LAYOUT,
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &solid_shader,
                entry_point: Some("fs_velocity_solid"),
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
        });
        (Some(vel), Some(vel_solid))
    } else {
        (None, None)
    };

    SkinnedPipelines {
        compute_skin,
        compute_skin_layout,
        opaque,
        opaque_nowrite,
        opaque_portal,
        fringe,
        fringe_portal,
        depth_prepass_solid,
        velocity,
        velocity_solid,
    }
}

#[derive(Clone)]
pub struct GpuSkinnedMesh {
    /// Holds [`StaticSkinnedVertex`] for compute-skinned characters, or
    /// [`SkinnedVertex`] for baked crowd meshes (`crowd.rs`).
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    /// 16-bit for a submesh of up to 65,536 points (its indices count from
    /// its own first point), else 32-bit.
    pub index_format: wgpu::IndexFormat,
    pub index_count: u32,
    /// First vertex of this submesh inside the model's packed deformed buffer.
    pub vertex_offset: u32,
    /// Vertex count of this submesh inside the model's packed deformed buffer.
    pub vertex_count: u32,
    /// True when the submesh has no alpha cutout (opaque vertex colors and
    /// opaque albedo map), enabling `fragment: None` depth prepass and
    /// early-Z motion vectors.
    pub solid: bool,
    /// Only alpha-bearing strand materials need the second draw.
    pub fringe: bool,
    /// Each detail level's indices in `index_buf` (level 0 the mesh).
    levels: [std::ops::Range<u32>; 4],
    pub albedo_bind: wgpu::BindGroup,
    /// The shared maps the bind group uses, kept alive with it.
    _maps: Vec<Arc<SharedMap>>,
}

impl GpuSkinnedMesh {
    /// Uploads `mesh`'s full [`SkinnedVertex`] buffer and indices (used by
    /// `crowd.rs`, which skins from baked textures in the vertex shader).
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
        Self::finish_upload(
            device,
            queue,
            albedo_layout,
            material_sampler,
            neutral,
            cache,
            &mesh.indices,
            (material.albedo.as_ref(), &material.maps),
            vertex_buf,
            0,
            vertices.len() as u32,
            false,
            lods,
        )
    }

    /// Uploads a compute-skinned submesh's [`StaticSkinnedVertex`] buffer and
    /// LOD index lists.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_static(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        albedo_layout: &wgpu::BindGroupLayout,
        material_sampler: &wgpu::Sampler,
        neutral: &NeutralMaps,
        cache: &mut MapCache,
        surface: &SkinSurface,
        vertices: &[StaticSkinnedVertex],
        vertex_offset: u32,
        solid: bool,
        lods: &[Vec<u32>],
    ) -> Self {
        let dummy = [StaticSkinnedVertex::zeroed()];
        let data = if vertices.is_empty() {
            &dummy[..]
        } else {
            vertices
        };
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned-static-vertices"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::VERTEX,
        });
        Self::finish_upload(
            device,
            queue,
            albedo_layout,
            material_sampler,
            neutral,
            cache,
            &surface.indices,
            (surface.albedo.as_ref(), &surface.maps),
            vertex_buf,
            vertex_offset,
            vertices.len() as u32,
            solid,
            lods,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        albedo_layout: &wgpu::BindGroupLayout,
        material_sampler: &wgpu::Sampler,
        neutral: &NeutralMaps,
        cache: &mut MapCache,
        base: &[u32],
        material: (Option<&crate::mesh::AlbedoMap>, &crate::mesh::MaterialMaps),
        vertex_buf: wgpu::Buffer,
        vertex_offset: u32,
        vertex_count: u32,
        solid: bool,
        lods: &[Vec<u32>],
    ) -> Self {
        // The detail levels follow the mesh's own indices.
        let mut indices = base.to_vec();
        let full = 0..base.len() as u32;
        let mut levels = [full.clone(), full.clone(), full.clone(), full];
        for (k, lod) in lods.iter().take(3).enumerate() {
            let start = indices.len() as u32;
            indices.extend_from_slice(lod);
            levels[k + 1] = start..indices.len() as u32;
        }
        // A mesh dressing hid whole (hose under boots and a tunic) has no
        // triangles left; a buffer of size 0 cannot be bound, so it keeps
        // one index it never draws.
        if indices.is_empty() {
            indices.push(0);
        }
        let short = indices.iter().all(|&i| i <= u32::from(u16::MAX));
        let short_indices: Vec<u16> = match short {
            true => indices.iter().map(|&i| i as u16).collect(),
            false => Vec::new(),
        };
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned-indices"),
            contents: match short {
                true => bytemuck::cast_slice(&short_indices),
                false => bytemuck::cast_slice(&indices),
            },
            usage: wgpu::BufferUsages::INDEX,
        });
        let index_format = match short {
            true => wgpu::IndexFormat::Uint16,
            false => wgpu::IndexFormat::Uint32,
        };
        let fringe = !solid && material.1.look.strands > 0.;
        let (material, maps) = GpuMaterial::shared(
            device,
            queue,
            albedo_layout,
            material_sampler,
            neutral,
            cache,
            material.0,
            material.1,
        );
        Self {
            vertex_buf,
            index_buf,
            index_format,
            index_count: base.len() as u32,
            vertex_offset,
            vertex_count,
            solid,
            fringe,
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

/// Shared GPU data for one [`AnimatedModel`], referenced by every character
/// wearing that model.
#[derive(Clone)]
pub struct GpuSkinnedModel {
    pub tier: SkinTier,
    pub source_size: (u32, usize),
    /// Keep the pointer key unique even if a game replaces the last Arc
    /// between renderer syncs.
    pub _source: std::sync::Weak<AnimatedModel>,
    pub meshes: Vec<GpuSkinnedMesh>,
    /// Packed bind-pose positions, normals, joints, weights and morph rows for
    /// every submesh, read by `cs_skin`.
    pub source_buf: wgpu::Buffer,
    pub morph_table: wgpu::Buffer,
    /// Per-source-vertex cloth skin-wrap bindings (1-element 32-byte dummy
    /// when the model has no cloth).
    pub cloth_binds: wgpu::Buffer,
    /// How many simulated cloth particles (proxy or 1:1) the model has.
    pub cloth_particles: u32,
    pub total_vertices: u32,
}

impl GpuSkinnedModel {
    pub fn buffer_bytes(&self) -> u64 {
        self.meshes
            .iter()
            .map(GpuSkinnedMesh::buffer_bytes)
            .sum::<u64>()
            + self.source_buf.size()
            + self.morph_table.size()
            + self.cloth_binds.size()
    }
}

/// A mesh's vertices as the crowd pipeline reads them.
pub fn skinned_vertices(mesh: &SkinMesh, morph_rows: Option<&[u32]>) -> Vec<SkinnedVertex> {
    let normals = mesh.sound_normals();
    let (colors, uvs) = (mesh.colors.read(), mesh.uvs.read());
    (0..mesh.positions.len())
        .map(|i| SkinnedVertex {
            position: mesh.positions[i].into(),
            normal: normals[i].into(),
            color: colors[i].into(),
            uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            joints: mesh.joints[i],
            weights: mesh.weights[i],
            morph: morph_rows
                .and_then(|r| r.get(i))
                .copied()
                .unwrap_or(NO_MORPH),
        })
        .collect()
}

/// Static attributes (`color`, `uv`, `bind_pos`) of one compute-skinned submesh.
fn static_skinned_vertices(mesh: &SkinMesh) -> Vec<StaticSkinnedVertex> {
    let (colors, uvs) = (mesh.colors.read(), mesh.uvs.read());
    (0..mesh.positions.len())
        .map(|i| StaticSkinnedVertex {
            color: crate::mesh::half4(colors[i].into()),
            uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            bind_pos: mesh.positions[i].into(),
        })
        .collect()
}

/// Pack four joint indices (`0..MAX_JOINTS`) into one `u32`.
fn pack_joints(joints: [u16; 4]) -> u32 {
    let cap = (MAX_JOINTS - 1) as u16;
    (joints[0].min(cap) as u32)
        | ((joints[1].min(cap) as u32) << 8)
        | ((joints[2].min(cap) as u32) << 16)
        | ((joints[3].min(cap) as u32) << 24)
}

/// Compute-skinning input vertices for one submesh.
fn append_skin_sources(mesh: &SkinMesh, morph_rows: &[u32], out: &mut Vec<SkinSourceVertex>) {
    let normals = mesh.sound_normals();
    out.reserve(mesh.positions.len());
    for i in 0..mesh.positions.len() {
        out.push(SkinSourceVertex {
            position: mesh.positions[i].into(),
            morph: morph_rows.get(i).copied().unwrap_or(NO_MORPH),
            normal: pack_normal(normals[i].into()),
            joints: pack_joints(mesh.joints[i]),
            weights: pack_weights(mesh.weights[i]),
        });
    }
}

#[path = "skin_budget.rs"]
mod skin_budget;
pub(super) use skin_budget::{estimate_skin_bytes, SkinSurface, SkinTier};

/// Everything a model's first drawing needs that is only arithmetic: its
/// static and compute-skinning vertices, solid/cutout tags, morph table, LODs,
/// reach, and map hashes. Made on a background thread when the renderer first
/// meets the model.
pub struct SkinPrep {
    pub surfaces: Vec<SkinSurface>,
    pub static_vertices: Vec<Vec<StaticSkinnedVertex>>,
    pub source_vertices: Vec<SkinSourceVertex>,
    pub vertex_offsets: Vec<u32>,
    pub solid: Vec<bool>,
    /// Each mesh's coarser detail levels (see [`skin_lods`]).
    pub lods: Vec<Vec<Vec<u32>>>,
    pub morph_table: Vec<MorphEntry>,
    /// Per-source-vertex cloth skin-wrap bindings (empty when the model has no cloth).
    pub cloth_binds: Vec<ClothBind>,
    pub cloth_particles: u32,
    pub reach: Arc<SkinReach>,
}

impl SkinPrep {
    pub fn of(model: &AnimatedModel, tier: SkinTier) -> Self {
        model.prepare();
        let (rows, morph_table) = morph_table(model);
        let mut static_vertices = Vec::with_capacity(model.meshes.len());
        let mut source_vertices = Vec::new();
        let mut vertex_offsets = Vec::with_capacity(model.meshes.len());
        let mut solid = Vec::with_capacity(model.meshes.len());
        let has_cloth = model.cloth.as_ref().is_some_and(|c| !c.is_empty());
        let mut cloth_binds = Vec::new();
        for (mi, (m, r)) in model.meshes.iter().zip(&rows).enumerate() {
            if has_cloth {
                let binds = model
                    .cloth
                    .as_ref()
                    .map(|c| c.binds(mi))
                    .unwrap_or_default();
                cloth_binds.extend(
                    (0..m.positions.len() as u32)
                        .map(|v| binds.get(&v).copied().unwrap_or(ClothBind::NONE)),
                );
            }
            let offset = u32::try_from(source_vertices.len())
                .expect("skinned model vertex count exceeds u32");
            vertex_offsets.push(offset);
            append_skin_sources(m, r, &mut source_vertices);
            static_vertices.push(static_skinned_vertices(m));
            solid.push(skin_mesh_is_solid(m));
        }
        let lods = model.meshes.iter().map(skin_lods).collect();
        let mut prep = Self {
            surfaces: Vec::new(),
            static_vertices,
            source_vertices,
            vertex_offsets,
            solid,
            lods,
            morph_table,
            cloth_binds,
            cloth_particles: model.cloth.as_ref().map_or(0, |c| c.particles() as u32),
            reach: Arc::new(SkinReach::of(model)),
        };
        prep.adapt(model, tier);
        prep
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
/// 1 to 3: about a half, a quarter and an eighth of the triangles on solid
/// meshes, each stopping early where the surface would move more than its
/// [`SKIN_LOD_ERROR`]. Cutout submeshes (`!skin_mesh_is_solid`, such as hair
/// cards and lashes) lock open card borders and step down more gently so
/// disconnected micro-cards do not collapse into bald holes.
pub fn skin_lods(mesh: &SkinMesh) -> Vec<Vec<u32>> {
    let solid = skin_mesh_is_solid(mesh);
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
    let (fractions, options, err_scale) = if solid {
        (
            [(1usize, 0.5f32), (2, 0.25), (3, 0.125)],
            meshopt::SimplifyOptions::None,
            1.0f32,
        )
    } else {
        (
            [(1usize, 0.75f32), (2, 0.5), (3, 0.3)],
            meshopt::SimplifyOptions::LockBorder,
            0.5f32,
        )
    };
    let mut prev: &[u32] = &mesh.indices;
    for (level, fraction) in fractions {
        let target = ((tris as f32 * fraction) as usize).max(16) * 3;
        let cut = meshopt::simplify(
            prev,
            &adapter,
            target,
            SKIN_LOD_ERROR[level] * err_scale / scale,
            options,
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
                let positions = m.positions.read();
                for (k, &v) in m.vertices.read().iter().enumerate() {
                    if let (Some(slot), Some(d)) = (morph.get_mut(v as usize), positions.get(k)) {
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
    /// the GPU gets them) at `transform`.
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

/// Pure per-character ping-pong and culling state machine.
///
/// Tracks `cur_slot` and `prev_slot` independently so:
/// - Normal moving frames alternate `0 <-> 1` (`prev_slot` holds last frame's
///   exact deformed vertices).
/// - Frozen poses skip compute skinning and point `prev_slot = cur_slot`.
/// - Culled characters skip uploads and dispatches completely, and on the
///   first frame back in view set `prev_slot = cur_slot` and
///   `prev_transform = cur_transform` for zero motion-vector smear.
#[derive(Clone, Debug)]
pub(crate) struct SkinFrameState {
    pub cur_slot: usize,
    pub prev_slot: usize,
    pub cur_transform: Mat4,
    pub prev_transform: Mat4,
    last_pose_rev: u64,
    last_morph_weights: Vec<f32>,
    skinned_once: bool,
    culled_last_frame: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SkinFrameDecision {
    /// If `Some(slot)`, upload active `SkinParams` and dispatch `cs_skin` into
    /// `deformed[slot]`.
    pub dispatch_slot: Option<usize>,
    /// Whether `instance_buf` (`cur`, `prev`) needs to be uploaded.
    pub upload_instance: bool,
}

impl SkinFrameState {
    pub fn new(transform: Mat4) -> Self {
        Self {
            cur_slot: 0,
            prev_slot: 0,
            cur_transform: transform,
            prev_transform: transform,
            last_pose_rev: 0,
            last_morph_weights: Vec::new(),
            skinned_once: false,
            culled_last_frame: false,
        }
    }

    /// Skin anew at the next visible frame, with no motion from before
    /// (the posed copies were let go).
    pub fn forget_pose(&mut self) {
        self.skinned_once = false;
    }

    pub fn step(
        &mut self,
        visible: bool,
        transform: Mat4,
        pose_rev: u64,
        morph_weights: &[f32],
    ) -> SkinFrameDecision {
        if !visible {
            self.culled_last_frame = true;
            return SkinFrameDecision {
                dispatch_slot: None,
                upload_instance: false,
            };
        }
        let pose_changed = !self.skinned_once
            || pose_rev != self.last_pose_rev
            || morph_weights != self.last_morph_weights.as_slice();
        let reset_motion = !self.skinned_once || self.culled_last_frame;
        self.culled_last_frame = false;

        if reset_motion {
            let dispatch_slot = pose_changed.then_some(self.cur_slot);
            self.prev_slot = self.cur_slot;
            let upload_instance = !self.skinned_once
                || self.cur_transform != transform
                || self.prev_transform != transform;
            self.cur_transform = transform;
            self.prev_transform = transform;
            if pose_changed {
                self.last_pose_rev = pose_rev;
                self.last_morph_weights.clear();
                self.last_morph_weights.extend_from_slice(morph_weights);
                self.skinned_once = true;
            }
            return SkinFrameDecision {
                dispatch_slot,
                upload_instance,
            };
        }

        let want_prev = self.cur_transform;
        let upload_instance = self.cur_transform != transform || self.prev_transform != want_prev;
        self.prev_transform = want_prev;
        self.cur_transform = transform;

        if pose_changed {
            let next_slot = 1 - self.cur_slot;
            self.prev_slot = self.cur_slot;
            self.cur_slot = next_slot;
            self.last_pose_rev = pose_rev;
            self.last_morph_weights.clear();
            self.last_morph_weights.extend_from_slice(morph_weights);
            SkinFrameDecision {
                dispatch_slot: Some(next_slot),
                upload_instance,
            }
        } else {
            self.prev_slot = self.cur_slot;
            SkinFrameDecision {
                dispatch_slot: None,
                upload_instance,
            }
        }
    }
}

/// Frames a character goes unseen (no view, no shadow, no doorway, no probe)
/// before its posed copies leave the card. It skins anew when next seen,
/// as after any cull, so only memory changes.
pub const SKIN_SLEEP_FRAMES: u32 = 240;

/// The model buffers a character's skinning reads.
struct SkinInputs {
    source: wgpu::Buffer,
    morph_table: wgpu::Buffer,
    cloth_binds: wgpu::Buffer,
}

/// A character's posed copies: ping-pong deformed `(position, normal)`
/// vertex buffers written by `cs_skin`, and the compute bind group for each.
pub struct Posed {
    pub deformed: [wgpu::Buffer; 2],
    pub skin_binds: [wgpu::BindGroup; 2],
}

pub struct GpuSkinnedEntity {
    /// A sphere around the posed character in the world, renewed whenever its
    /// pose or transform changes; what the views cull it by.
    pub bounds: Bounds,
    /// `pose_rev` and transform at which `bounds` was last computed.
    pub bounds_rev: u64,
    pub bounds_transform: Mat4,
    /// The model the meshes came from (`Arc::as_ptr`), to notice a new one.
    pub model_key: usize,
    pub meshes: Vec<GpuSkinnedMesh>,
    pub total_vertices: u32,
    pub instance_buf: wgpu::Buffer,
    pub skin_buf: wgpu::Buffer,
    /// The model's buffers `cs_skin` reads, to bind again when it wakes.
    inputs: SkinInputs,
    /// The posed copies, only while the character is seen or casts a shadow
    /// that is (see [`SKIN_SLEEP_FRAMES`]).
    posed: Option<Posed>,
    /// Frames in a row in which no view needed this character.
    unseen_frames: u32,
    /// Where the character's loose cloth is (model space), two `vec4`s per
    /// particle (`pos`, `normal`), read by `cs_skin`.
    pub cloth_buf: wgpu::Buffer,
    /// Counts cloth uploads / blend transitions, so a frame whose cloth moved
    /// skins anew while inactive (`cloth_blend == 0`) characters keep Wave 5's
    /// frozen-pose skip intact.
    pub cloth_rev: u64,
    /// Current `[0.0, 1.0]` blend factor between bone-skinned and simulated
    /// cloth in `cs_skin`.
    pub cloth_blend: f32,
    /// Ping-pong, frozen-pose, and visibility-reentry tracking.
    pub(crate) state: SkinFrameState,
    /// Reusable CPU staging buffer for partial `SkinParams` writes.
    params_scratch: Box<SkinParams>,
}

impl GpuSkinnedEntity {
    /// Same shared GPU source/static meshes as another character of this model;
    /// allocates per-entity uniform buffers. The posed copies come when a view
    /// first needs the character (`prepare_frame`).
    pub fn from_model(
        device: &wgpu::Device,
        model: &GpuSkinnedModel,
        transform: Mat4,
        joints: &[Mat4],
        morph_weights: &[f32],
    ) -> Self {
        let instance = SkinnedInstanceRaw::new(transform, transform);
        let instance_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned-instance"),
            contents: bytemuck::bytes_of(&instance),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let params = Box::new(SkinParams::initial(
            model.total_vertices,
            joints,
            morph_weights,
            0.0,
        ));
        let skin_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skinned-params"),
            contents: bytemuck::bytes_of(params.as_ref()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        // Two vec4<f32> entries (position + normal) per particle = 32 bytes.
        let cloth_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skinned-cloth"),
            size: u64::from(model.cloth_particles.max(1)) * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let inputs = SkinInputs {
            source: model.source_buf.clone(),
            morph_table: model.morph_table.clone(),
            cloth_binds: model.cloth_binds.clone(),
        };
        Self {
            bounds: Bounds {
                centre: transform.w_axis.truncate(),
                radius: f32::MAX,
            },
            bounds_rev: 0,
            bounds_transform: Mat4::ZERO,
            model_key: 0,
            meshes: model.meshes.clone(),
            total_vertices: model.total_vertices,
            instance_buf,
            skin_buf,
            inputs,
            posed: None,
            unseen_frames: 0,
            cloth_buf,
            cloth_rev: 0,
            cloth_blend: 0.0,
            state: SkinFrameState::new(transform),
            params_scratch: params,
        }
    }

    fn make_posed(&self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Posed {
        let bytes =
            (self.total_vertices.max(1) as u64) * std::mem::size_of::<DeformedVertex>() as u64;
        let deformed: [wgpu::Buffer; 2] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(["skinned-deformed-0", "skinned-deformed-1"][slot]),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            })
        });
        let skin_binds = std::array::from_fn(|slot| {
            let entries = [
                &self.skin_buf,
                &self.inputs.source,
                &self.inputs.morph_table,
                &deformed[slot],
                &self.inputs.cloth_binds,
                &self.cloth_buf,
            ]
            .into_iter()
            .enumerate()
            .map(|(binding, buf)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buf.as_entire_binding(),
            })
            .collect::<Vec<_>>();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("skin-compute-bind"),
                layout,
                entries: &entries,
            })
        });
        Posed {
            deformed,
            skin_binds,
        }
    }

    /// Whether the character has posed copies on the card; a pass draws it only then.
    pub fn is_posed(&self) -> bool {
        self.posed.is_some()
    }

    /// The compute bind group that writes `slot` (only after `prepare_frame` chose it).
    pub fn skin_bind(&self, slot: usize) -> &wgpu::BindGroup {
        &self
            .posed
            .as_ref()
            .expect("skinned only while posed")
            .skin_binds[slot]
    }

    /// Both colour passes use the same deformation and triangle selection.
    pub fn draw_mesh(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: &GpuSkinnedMesh,
        level: usize,
        args: Option<(&wgpu::Buffer, u64)>,
    ) {
        pass.set_bind_group(1, &mesh.albedo_bind, &[]);
        pass.set_vertex_buffer(0, self.deformed_cur_slice(mesh));
        pass.set_vertex_buffer(1, mesh.vertex_buf.slice(..));
        pass.set_vertex_buffer(3, self.deformed_prev_slice(mesh));
        pass.set_index_buffer(mesh.index_buf.slice(..), mesh.index_format);
        if let Some((buf, offset)) = args {
            pass.draw_indexed_indirect(buf, offset);
        } else {
            pass.draw_indexed(mesh.level(level), 0, 0..1);
        }
    }

    /// Byte slice of `mesh`'s current deformed vertices in `deformed[cur_slot]`.
    pub fn deformed_cur_slice(&self, mesh: &GpuSkinnedMesh) -> wgpu::BufferSlice<'_> {
        self.deformed_slice(self.state.cur_slot, mesh)
    }

    /// Byte slice of `mesh`'s previous-frame deformed vertices in `deformed[prev_slot]`.
    pub fn deformed_prev_slice(&self, mesh: &GpuSkinnedMesh) -> wgpu::BufferSlice<'_> {
        self.deformed_slice(self.state.prev_slot, mesh)
    }

    fn deformed_slice(&self, slot: usize, mesh: &GpuSkinnedMesh) -> wgpu::BufferSlice<'_> {
        let stride = std::mem::size_of::<DeformedVertex>() as u64;
        let start = u64::from(mesh.vertex_offset) * stride;
        let len = u64::from(mesh.vertex_count.max(1)) * stride;
        let buf = &self
            .posed
            .as_ref()
            .expect("drawn only while posed")
            .deformed[slot];
        let end = (start + len).min(buf.size());
        buf.slice(start..end)
    }

    /// Advance this character's frame state, uploading only what changed, and
    /// return `Some(slot)` if `cs_skin` should be dispatched into `deformed[slot]`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        compute_layout: &wgpu::BindGroupLayout,
        queue: &wgpu::Queue,
        visible: bool,
        transform: Mat4,
        pose_rev: u64,
        joints: &[Mat4],
        morph_weights: &[f32],
    ) -> Option<usize> {
        self.unseen_frames = if visible {
            0
        } else {
            self.unseen_frames.saturating_add(1)
        };
        if self.unseen_frames >= SKIN_SLEEP_FRAMES {
            self.posed = None;
        }
        if visible && self.posed.is_none() {
            self.posed = Some(self.make_posed(device, compute_layout));
            self.state.forget_pose();
        }
        let decision = self.state.step(visible, transform, pose_rev, morph_weights);
        if decision.upload_instance {
            let raw = SkinnedInstanceRaw::new(self.state.cur_transform, self.state.prev_transform);
            queue.write_buffer(&self.instance_buf, 0, bytemuck::bytes_of(&raw));
        }
        let slot = decision.dispatch_slot?;
        if self.total_vertices == 0 {
            return None;
        }
        let bytes_len = self.params_scratch.fill_active(
            self.total_vertices,
            joints,
            morph_weights,
            self.cloth_blend,
        );
        let bytes = bytemuck::bytes_of(self.params_scratch.as_ref());
        queue.write_buffer(&self.skin_buf, 0, &bytes[..bytes_len]);
        Some(slot)
    }

    /// Video memory of this entity's ping-pong deformed buffers (bytes).
    pub fn deformed_bytes(&self) -> u64 {
        self.posed
            .as_ref()
            .map_or(0, |p| p.deformed[0].size() + p.deformed[1].size())
    }
}

#[cfg(test)]
#[path = "skinned_coverage.rs"]
mod coverage;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::MeshMorph;

    #[test]
    fn the_compute_skin_and_solid_velocity_shaders_are_valid_wgsl() {
        crate::render::assert_valid_wgsl(SKIN_COMPUTE_WGSL);
        crate::render::assert_valid_wgsl(&velocity_solid_source());
    }

    // Over budget: 15 to 25 ms; a shader that does not build stops every game that draws with it.
    #[test]
    fn the_skinned_shader_with_motion_vectors_is_valid_wgsl() {
        for samples in [1, 4] {
            crate::render::assert_valid_wgsl(&skinned_source(samples));
        }
    }

    #[test]
    fn a_still_character_whose_posed_copies_left_skins_again_when_seen() {
        let t = Mat4::IDENTITY;
        let mut s = SkinFrameState::new(t);
        assert_eq!(s.step(true, t, 7, &[]).dispatch_slot, Some(0));
        assert_eq!(s.step(false, t, 7, &[]).dispatch_slot, None);
        // The same pose as before, but its copies are new and empty.
        s.forget_pose();
        let d = s.step(true, t, 7, &[]);
        assert_eq!(d.dispatch_slot, Some(s.cur_slot));
        assert_eq!(s.prev_slot, s.cur_slot);
    }

    #[test]
    fn skin_frame_state_handles_moving_frozen_and_culled_reentry_cleanly() {
        let t0 = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));
        let t1 = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        let t2 = Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0));
        let t3 = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0));
        let mut s = SkinFrameState::new(t0);

        // Frame 0 (spawn): skins into slot 0, prev == cur (zero initial smear).
        let d0 = s.step(true, t0, 1, &[]);
        assert_eq!(d0.dispatch_slot, Some(0));
        assert!(d0.upload_instance);
        assert_eq!((s.cur_slot, s.prev_slot), (0, 0));
        assert_eq!((s.cur_transform, s.prev_transform), (t0, t0));

        // Frame 1 (moving): alternates to slot 1, prev_slot == 0, prev_transform == t0.
        let d1 = s.step(true, t1, 2, &[]);
        assert_eq!(d1.dispatch_slot, Some(1));
        assert!(d1.upload_instance);
        assert_eq!((s.cur_slot, s.prev_slot), (1, 0));
        assert_eq!((s.cur_transform, s.prev_transform), (t1, t0));

        // Frame 2 (frozen pose, stationary): skips compute skinning, syncs prev_slot & prev_transform.
        let d2 = s.step(true, t1, 2, &[]);
        assert_eq!(d2.dispatch_slot, None);
        assert!(d2.upload_instance); // clears prev_transform from t0 -> t1
        assert_eq!((s.cur_slot, s.prev_slot), (1, 1));
        assert_eq!((s.cur_transform, s.prev_transform), (t1, t1));

        // Frame 3 (still frozen & stationary): zero compute AND zero instance upload.
        let d3 = s.step(true, t1, 2, &[]);
        assert_eq!(d3.dispatch_slot, None);
        assert!(!d3.upload_instance);
        assert_eq!((s.cur_slot, s.prev_slot), (1, 1));

        // Frame 4 (frozen pose, rigid motion): zero compute, updates cur/prev transforms.
        let d4 = s.step(true, t2, 2, &[]);
        assert_eq!(d4.dispatch_slot, None);
        assert!(d4.upload_instance);
        assert_eq!((s.cur_slot, s.prev_slot), (1, 1));
        assert_eq!((s.cur_transform, s.prev_transform), (t2, t1));

        // Frame 5 (culled): zero compute, zero instance upload.
        let d5 = s.step(false, t2, 3, &[0.5]);
        assert_eq!(d5.dispatch_slot, None);
        assert!(!d5.upload_instance);

        // Frame 6 (re-enters visibility with new pose & transform): skins into cur_slot,
        // seeds prev_slot = cur_slot and prev_transform = cur_transform (zero smear!).
        let d6 = s.step(true, t3, 4, &[0.5]);
        assert_eq!(d6.dispatch_slot, Some(1));
        assert!(d6.upload_instance);
        assert_eq!((s.cur_slot, s.prev_slot), (1, 1));
        assert_eq!((s.cur_transform, s.prev_transform), (t3, t3));

        // Frame 7 (animates again): alternates to slot 0, prev_slot == 1 (Frame 6's pose).
        let d7 = s.step(true, t3, 5, &[0.5]);
        assert_eq!(d7.dispatch_slot, Some(0));
        assert!(!d7.upload_instance);
        assert_eq!((s.cur_slot, s.prev_slot), (0, 1));
    }

    #[test]
    fn skin_params_writes_only_active_joint_prefix() {
        let joint0 = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
        let joint1 = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        let mut params = SkinParams::initial(120, &[joint0, joint1], &[0.5], 0.0);
        let bytes = params.fill_active(120, &[joint0, joint1], &[0.5], 0.75);
        assert_eq!(bytes, SKIN_HEADER_BYTES + 2 * 64);
        assert_eq!(params.info[0], 120);
        assert_eq!(params.info[1], 1);
        assert_eq!(f32::from_bits(params.info[2]), 0.75);
        assert_eq!(params.morph_weights[0][0], 0.5);
        // Unused slot stays identity from initial().
        assert_eq!(Mat4::from_cols_array_2d(&params.joints[2]), Mat4::IDENTITY);
    }

    #[test]
    fn only_a_solid_skinned_surface_can_omit_its_shaded_depth_write() {
        assert!(prepassed(true, true));
        assert!(!prepassed(true, false));
        assert!(!prepassed(false, true));
        assert!(!prepassed(false, false));
        // A second alpha prepass cannot reproduce hardware per-sample coverage.
        assert!(!SKIN_SURFACE.contains("fn vs_depth_cutout"));
        assert!(!SKINNED_SHADER.contains("fn fs_depth"));
    }

    #[test]
    fn solid_submesh_tagging_detects_vertex_and_texture_alpha() {
        let mut mesh = crate::anim::tests::morph_model(Vec::new(), &[]).meshes[0].clone();
        assert!(
            skin_mesh_is_solid(&mesh),
            "no albedo and alpha=1 colors is solid"
        );

        mesh.albedo = Some(crate::mesh::AlbedoMap {
            width: 1,
            height: 1,
            rgba: vec![200, 150, 100, 255].into(),
        });
        assert!(skin_mesh_is_solid(&mesh), "opaque albedo is solid");

        mesh.albedo = Some(crate::mesh::AlbedoMap {
            width: 1,
            height: 1,
            rgba: vec![200, 150, 100, 128].into(),
        });
        assert!(!skin_mesh_is_solid(&mesh), "cutout albedo is not solid");

        mesh.albedo = None;
        mesh.colors[0].w = 0.999;
        assert!(!skin_mesh_is_solid(&mesh), "only exact opacity is solid");
        mesh.colors[0].w = 0.5;
        assert!(
            !skin_mesh_is_solid(&mesh),
            "translucent vertex color is not solid"
        );
    }

    #[test]
    fn cutout_skin_lods_preserve_disconnected_hair_cards() {
        // 48 disconnected 2-triangle micro-cards (96 tris), like a scalp of hair cards.
        let mut mesh = crate::anim::tests::morph_model(Vec::new(), &[]).meshes[0].clone();
        mesh.positions.clear();
        mesh.normals.clear();
        mesh.colors.clear();
        mesh.uvs.clear();
        mesh.joints.clear();
        mesh.weights.clear();
        mesh.indices.clear();
        let cards = 48u32;
        for c in 0..cards {
            let x = (c % 8) as f32 * 0.04;
            let z = (c / 8) as f32 * 0.04;
            let base = mesh.positions.len() as u32;
            mesh.positions.extend([
                Vec3::new(x, 0.0, z),
                Vec3::new(x + 0.03, 0.0, z),
                Vec3::new(x + 0.03, 0.06, z + 0.005),
                Vec3::new(x, 0.06, z + 0.005),
            ]);
            mesh.normals.extend([Vec3::Z; 4]);
            mesh.colors.extend([glam::Vec4::ONE; 4]);
            mesh.uvs
                .extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            mesh.joints.extend([[0; 4]; 4]);
            mesh.weights.extend([[1.0, 0.0, 0.0, 0.0]; 4]);
            mesh.indices
                .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        // Solid version: unrestricted simplification collapses cards aggressively.
        assert!(skin_mesh_is_solid(&mesh));
        let solid_lods = skin_lods(&mesh);
        assert_eq!(solid_lods.len(), 3);

        // Cutout hair-card version (alpha < 255): LockBorder keeps every open
        // micro-card border intact so LOD 1..3 never punch bald holes.
        mesh.albedo = Some(crate::mesh::AlbedoMap {
            width: 2,
            height: 1,
            rgba: vec![200, 160, 120, 255, 0, 0, 0, 0].into(),
        });
        assert!(!skin_mesh_is_solid(&mesh));
        let cutout_lods = skin_lods(&mesh);
        assert_eq!(cutout_lods.len(), 3);
        for (level, (cutout, solid)) in cutout_lods.iter().zip(&solid_lods).enumerate() {
            assert_eq!(
                cutout.len(),
                mesh.indices.len(),
                "cutout level {} must preserve disconnected card borders",
                level + 1
            );
            assert!(
                cutout.len() >= solid.len(),
                "cutout level {} kept fewer indices than solid",
                level + 1
            );
        }
        assert!(
            solid_lods[2].len() < cutout_lods[2].len(),
            "solid LOD 3 should still simplify more aggressively than cutout"
        );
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
    fn the_morph_table_holds_what_moves_and_nothing_else() {
        let m = |target, v: u32, y: f32| MeshMorph {
            target,
            vertices: vec![v].into(),
            positions: vec![Vec3::new(0.0, y, 0.0)].into(),
            normals: vec![Vec3::X].into(),
        };
        let model = crate::anim::tests::morph_model(
            vec![m(0, 2, 0.5), m(1, 2, -0.25), m(1, 0, 1.0)],
            &["a", "b"],
        );
        let (rows, table) = morph_table(&model);
        // Vertex 0 moves with target 1, vertex 2 with both, vertex 1 with none.
        assert_eq!(rows, vec![vec![0, NO_MORPH, 1]]);
        let entries: Vec<_> = table
            .iter()
            .map(|e| (e[1] >> 16, half((e[0] >> 16) as u16), morph_entries_left(e)))
            .collect();
        assert_eq!(entries, [(1, 1.0, 0), (0, 0.5, 1), (1, -0.25, 0)]);
        assert_eq!(half(table[0][2] as u16), 1.0, "normal offset x");
        // No morph targets: every vertex is NO_MORPH and the table is empty.
        let (rows, table) = morph_table(&crate::anim::tests::morph_model(Vec::new(), &[]));
        assert!(rows[0].iter().all(|&r| r == NO_MORPH) && table.is_empty());
    }
}
