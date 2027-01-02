//! GPU surface nets for [`crate::voxel_terrain::VoxelTerrain`].
//!
//! The CPU copies the density around each mesh region into an upload buffer
//! and counts what the region will produce (exact vertex and index counts, so
//! arena space is never guessed). A compute pass then places one vertex per
//! surface cell (crossing average, gradient normal) and one quad per crossing
//! edge, straight into shared vertex and index arenas that stay on the GPU.
//!
//! Regions form an octree: near the camera one region is one chunk at full
//! resolution; further away one region covers 2^L chunks per axis, sampled
//! every 2^L voxels. Where two levels meet, both sides extend one cell into
//! the other and then turn down into the land, so the seam is covered and
//! the step between their two sheets is closed. A new region set is only shown once all
//! its regions are meshed, so the view never has holes while moving.

use super::frustum::{Aabb, Bounds, Frustum};
use super::geometry::RangeAlloc;
use crate::fast_map::{HashMap, HashSet};
use crate::lands::Pose;
use crate::mesh::InstanceRaw;
use crate::render::gpu_kit as kit;
use crate::stream::far_relief::Relief;
use crate::volume::SourceGather;
use crate::voxel_terrain::{FarTileKey, FarTileMesh, VoxelTerrain};
use glam::{IVec2, IVec3, Mat4, Vec3};
use rayon::prelude::*;
use std::ops::Range;

const CHUNK: i32 = crate::volume::CHUNK_SIZE;
/// Samples per axis that one region uploads: corners -3..=34 (in region steps).
const GRID: i32 = CHUNK + 6;
/// Cells per axis of the sample grid.
const CELLS: i32 = GRID - 1;
/// Region corner 0 sits at grid index PAD.
const PAD: i32 = 3;
/// Regions meshed per frame at most (edits first, then new regions).
const JOBS_PER_FRAME: usize = 32;
/// CPU time per frame for sampling regions to mesh (at least one round).
const MESH_BUDGET_MS: f32 = 2.0;
/// u32 words per vertex: position xyz (f32) + normal (snorm16 x4).
const VERTEX_WORDS: u64 = 5;
const VERTEX_BYTES: u64 = VERTEX_WORDS * 4;

/// Per-vertex buffer: position and packed normal.
pub const VOXEL_VERTEX_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: VERTEX_BYTES,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &[
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: wgpu::VertexFormat::Snorm16x4,
        },
        // uv.y = how much of the surface an edit exposed (0 natural, 1 bare).
        wgpu::VertexAttribute {
            offset: 16,
            shader_location: 3,
            format: wgpu::VertexFormat::Snorm16x2,
        },
    ],
};

/// Per-region instance: transform plus everything the lit shader reads per
/// vertex for a regular mesh (colour, uv, surface material), constant here.
/// The transform is three rows, as in [`InstanceRaw`]: every shader builds the
/// matrix with `instance_model`, whatever it draws. (While the land kept four
/// columns, the bounce light read them as rows and put the land elsewhere.)
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VoxelInstance {
    rows: [[f32; 4]; 3],
    tint: [f32; 4],
    color: [f32; 4],
    uv: [f32; 2],
    _pad: [f32; 2],
    surface: [[f32; 4]; 5],
}

const fn attr(offset: u64, location: u32, format: wgpu::VertexFormat) -> wgpu::VertexAttribute {
    wgpu::VertexAttribute {
        offset,
        shader_location: location,
        format,
    }
}

pub const VOXEL_INSTANCE_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: std::mem::size_of::<VoxelInstance>() as u64,
    step_mode: wgpu::VertexStepMode::Instance,
    attributes: &[
        attr(0, 6, wgpu::VertexFormat::Float32x4),
        attr(16, 7, wgpu::VertexFormat::Float32x4),
        attr(32, 8, wgpu::VertexFormat::Float32x4),
        attr(48, 10, wgpu::VertexFormat::Float32x4),
        attr(64, 2, wgpu::VertexFormat::Float32x4),
        attr(96, 4, wgpu::VertexFormat::Float32x4),
        attr(112, 5, wgpu::VertexFormat::Float32x4),
        attr(128, 11, wgpu::VertexFormat::Float32x4),
        attr(144, 12, wgpu::VertexFormat::Float32x4),
        attr(160, 13, wgpu::VertexFormat::Float32x4),
        // The padding after uv: always 0, voxels are never breakable elements.
        attr(88, 14, wgpu::VertexFormat::Uint32),
    ],
};

/// Both voxel buffers, for pipelines that draw voxel terrain.
pub const VOXEL_BUFFERS: [wgpu::VertexBufferLayout<'static>; 2] =
    [VOXEL_VERTEX_LAYOUT, VOXEL_INSTANCE_LAYOUT];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct JobRaw {
    cell: f32,
    vertex_base: u32,
    index_base: u32,
    faces: u32,
    vertex_count: u32,
    index_count: u32,
    hem: f32,
    _pad: u32,
}

const MESH_WGSL: &str = r#"
const GRID: i32 = 38;
const CELLS: i32 = 37;
const PAD: i32 = 3;
const CHUNK: i32 = 32;

struct Job {
    cell: f32,
    vertex_base: u32,
    index_base: u32,
    faces: u32,
    vertex_count: u32,
    index_count: u32,
    hem: f32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> density: array<f32>;
@group(0) @binding(1) var<storage, read> jobs: array<Job>;
@group(0) @binding(2) var<storage, read_write> cell_vertex: array<u32>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> vertices: array<u32>;
@group(0) @binding(5) var<storage, read_write> indices: array<u32>;

fn d(job: u32, g: vec3<i32>) -> f32 {
    let c = clamp(g, vec3<i32>(0), vec3<i32>(GRID - 1));
    return density[job * u32(GRID * GRID * GRID) + u32(c.x + c.y * GRID + c.z * GRID * GRID)];
}

// Region-local range of edge corners this job owns, per axis.
fn owned_lo(faces: u32) -> vec3<i32> {
    return vec3<i32>(
        select(0, -2, (faces & 1u) != 0u),
        select(0, -2, (faces & 4u) != 0u),
        select(0, -2, (faces & 16u) != 0u));
}

fn owned_hi(faces: u32) -> vec3<i32> {
    return vec3<i32>(
        select(CHUNK, CHUNK + 2, (faces & 2u) != 0u),
        select(CHUNK, CHUNK + 2, (faces & 8u) != 0u),
        select(CHUNK, CHUNK + 2, (faces & 32u) != 0u));
}

// How deep the land must be at a corner to count as solid: 0, but
// `job.hem` on the outermost corners past a seam, where the surface so turns
// down into the land and closes the step to the neighbour's (`hem_starts`).
fn solid_from(job: Job, g: vec3<i32>) -> f32 {
    let local = g - vec3<i32>(PAD);
    let below = local <= vec3<i32>(-2);
    let above = local >= vec3<i32>(CHUNK + 2);
    let hemmed = (below.x && (job.faces & 1u) != 0u) || (above.x && (job.faces & 2u) != 0u)
        || (below.y && (job.faces & 4u) != 0u) || (above.y && (job.faces & 8u) != 0u)
        || (below.z && (job.faces & 16u) != 0u) || (above.z && (job.faces & 32u) != 0u);
    return select(0.0, job.hem, hemmed);
}

fn grid_of(id: u32) -> vec3<i32> {
    let i = i32(id);
    return vec3<i32>(i % CELLS, (i / CELLS) % CELLS, i / (CELLS * CELLS));
}

fn gradient(job: u32, g: vec3<i32>) -> vec3<f32> {
    return vec3<f32>(
        d(job, g + vec3<i32>(1, 0, 0)) - d(job, g - vec3<i32>(1, 0, 0)),
        d(job, g + vec3<i32>(0, 1, 0)) - d(job, g - vec3<i32>(0, 1, 0)),
        d(job, g + vec3<i32>(0, 0, 1)) - d(job, g - vec3<i32>(0, 0, 1)));
}

fn corner_offset(i: u32) -> vec3<i32> {
    return vec3<i32>(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
}

@compute @workgroup_size(64)
fn cs_vertices(@builtin(global_invocation_id) gid: vec3<u32>,
               @builtin(workgroup_id) wg: vec3<u32>) {
    let job_id = wg.y;
    if gid.x >= u32(CELLS * CELLS * CELLS) {
        return;
    }
    let job = jobs[job_id];
    let g = grid_of(gid.x);
    let local = g - vec3<i32>(PAD);
    let lo = owned_lo(job.faces) - vec3<i32>(1);
    let hi = owned_hi(job.faces);
    if any(local < lo) || any(local >= hi) {
        return;
    }
    var v: array<f32, 8>;
    var mask = 0u;
    var exposed = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let at = g + corner_offset(i);
        let deep = d(job_id, at);
        let from_here = solid_from(job, at);
        exposed += select(0.0, 1.0, (bitcast<u32>(deep) & 3u) == 1u);
        if deep > from_here {
            mask |= 1u << i;
        }
        v[i] = deep - from_here;
    }
    if mask == 0u || mask == 255u {
        return;
    }
    // Average of the edge crossings inside the cell.
    var sum = vec3<f32>(0.0);
    var count = 0.0;
    for (var i = 0u; i < 8u; i++) {
        for (var axis = 0u; axis < 3u; axis++) {
            let bit = 1u << axis;
            if (i & bit) != 0u {
                continue;
            }
            let j = i | bit;
            let si = (mask >> i) & 1u;
            let sj = (mask >> j) & 1u;
            if si == sj {
                continue;
            }
            let t = clamp(v[i] / (v[i] - v[j]), 0.0, 1.0);
            sum += mix(vec3<f32>(corner_offset(i)), vec3<f32>(corner_offset(j)), t);
            count += 1.0;
        }
    }
    let f = sum / count;
    // Trilinear blend of the corner gradients at the vertex.
    var grad = vec3<f32>(0.0);
    for (var i = 0u; i < 8u; i++) {
        let o = vec3<f32>(corner_offset(i));
        let w = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y) * mix(1.0 - f.z, f.z, o.z);
        grad += gradient(job_id, g + corner_offset(i)) * w;
    }
    var n = -grad;
    if dot(n, n) < 1e-12 {
        n = vec3<f32>(0.0, 1.0, 0.0);
    }
    n = normalize(n);

    let slot = atomicAdd(&counters[job_id * 2u], 1u);
    if slot >= job.vertex_count {
        return;
    }
    let p = (vec3<f32>(local) + f) * job.cell;
    let base = (job.vertex_base + slot) * 5u;
    vertices[base] = bitcast<u32>(p.x);
    vertices[base + 1u] = bitcast<u32>(p.y);
    vertices[base + 2u] = bitcast<u32>(p.z);
    vertices[base + 3u] = pack2x16snorm(n.xy);
    vertices[base + 4u] = pack2x16snorm(vec2<f32>(n.z, min(exposed * 0.25, 1.0)));
    cell_vertex[job_id * u32(CELLS * CELLS * CELLS) + gid.x] = slot;
}

fn cell_index(job: u32, g: vec3<i32>) -> u32 {
    return cell_vertex[job * u32(CELLS * CELLS * CELLS) + u32(g.x + g.y * CELLS + g.z * CELLS * CELLS)];
}

@compute @workgroup_size(64)
fn cs_indices(@builtin(global_invocation_id) gid: vec3<u32>,
              @builtin(workgroup_id) wg: vec3<u32>) {
    let job_id = wg.y;
    if gid.x >= u32(CELLS * CELLS * CELLS) {
        return;
    }
    let job = jobs[job_id];
    let g = grid_of(gid.x);
    let local = g - vec3<i32>(PAD);
    let lo = owned_lo(job.faces);
    let hi = owned_hi(job.faces);
    if any(local < lo) || any(local >= hi) {
        return;
    }
    let inside = d(job_id, g) > solid_from(job, g);
    for (var axis = 0; axis < 3; axis++) {
        var ea = vec3<i32>(0);
        ea[axis] = 1;
        if inside == (d(job_id, g + ea) > solid_from(job, g + ea)) {
            continue;
        }
        var eu = vec3<i32>(0);
        eu[(axis + 1) % 3] = 1;
        var ev = vec3<i32>(0);
        ev[(axis + 2) % 3] = 1;
        let c00 = cell_index(job_id, g - eu - ev);
        let c10 = cell_index(job_id, g - ev);
        let c11 = cell_index(job_id, g);
        let c01 = cell_index(job_id, g - eu);
        let at = atomicAdd(&counters[job_id * 2u + 1u], 6u);
        if at + 6u > job.index_count {
            continue;
        }
        let o = job.index_base + at;
        if inside {
            indices[o] = c00; indices[o + 1u] = c10; indices[o + 2u] = c11;
            indices[o + 3u] = c00; indices[o + 4u] = c11; indices[o + 5u] = c01;
        } else {
            indices[o] = c00; indices[o + 1u] = c11; indices[o + 2u] = c10;
            indices[o + 3u] = c00; indices[o + 4u] = c01; indices[o + 5u] = c11;
        }
    }
}
"#;

/// A growable GPU buffer managed in element units.
struct Arena {
    buffer: wgpu::Buffer,
    alloc: RangeAlloc,
    unit: u64,
    usage: wgpu::BufferUsages,
    label: &'static str,
}

impl Arena {
    fn new(
        device: &wgpu::Device,
        label: &'static str,
        units: u64,
        unit: u64,
        usage: wgpu::BufferUsages,
    ) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: units * unit,
                usage,
                mapped_at_creation: false,
            }),
            alloc: RangeAlloc::new(units),
            unit,
            usage,
            label,
        }
    }

    /// Allocate, growing the buffer (and copying it) when full. Returns
    /// `None` only when the device cannot hold a buffer that large.
    fn alloc(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        len: u64,
        max_bytes: u64,
    ) -> Option<(Range<u64>, bool)> {
        if let Some(r) = self.alloc.alloc(len) {
            return Some((r, false));
        }
        let mut units = self.alloc.capacity.max(1);
        while units < self.alloc.capacity + len {
            units *= 2;
        }
        units = units.max(self.alloc.capacity * 2);
        if units * self.unit > max_bytes {
            units = max_bytes / self.unit;
            if units < self.alloc.capacity + len {
                return None;
            }
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: units * self.unit,
            usage: self.usage,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &buffer, 0, self.buffer.size());
        self.buffer = buffer;
        self.alloc.grow(units);
        self.alloc.alloc(len).map(|r| (r, true))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct NodeKey {
    level: u32,
    /// Chunk coordinate of the region's minimum corner (aligned to 2^level).
    key: IVec3,
}

impl NodeKey {
    fn stride(self) -> i32 {
        1 << self.level
    }

    fn chunks(self) -> i32 {
        1 << self.level
    }

    fn aabb(self, chunk_world: f32) -> (Vec3, Vec3) {
        let min = self.key.as_vec3() * chunk_world;
        (min, min + Vec3::splat(chunk_world * self.chunks() as f32))
    }

    /// Chunk keys whose samples this region reads (its own plus padding).
    fn reads_chunk(self, chunk: IVec3) -> bool {
        let s = self.stride();
        let lo = (self.key * CHUNK - IVec3::splat(PAD * s)).div_euclid(IVec3::splat(CHUNK));
        let hi = (self.key * CHUNK + IVec3::splat((CHUNK + PAD - 1) * s))
            .div_euclid(IVec3::splat(CHUNK));
        chunk.cmpge(lo).all() && chunk.cmple(hi).all()
    }
}

struct NodeMesh {
    vertices: Range<u64>,
    indices: Range<u64>,
    slot: u32,
    faces: u32,
    bounds: Option<Bounds>,
}

/// CPU side of one meshing job: the samples plus exact output counts.
/// Whether new ground is sampled within the frame instead of on background
/// threads: in a verify run, or as `ENGINE_VOXEL_INLINE` says (`1` within
/// the frame, `0` in the background even in a verify run).
fn sample_inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::flag("ENGINE_VOXEL_INLINE", crate::verify::steady_frames()))
}

/// A region sampled on a background thread, with what it was asked for.
struct Sampled {
    gen: u64,
    gather: SourceGather,
    prepared: Prepared,
}

/// Regions sampled in the background at once, at most (half the cores,
/// two at least). Each takes a core for a few to a few dozen milliseconds
/// (a height-field source works out 38 x 38 columns); the frame's own
/// threads are not among them.
const SAMPLING_MOST: usize = 8;

struct Prepared {
    node: NodeKey,
    faces: u32,
    samples: Vec<f32>,
    vertex_count: u32,
    index_count: u32,
    /// Region-local cell range holding vertices, for culling bounds.
    cells: Option<(IVec3, IVec3)>,
}

fn owned_range(faces: u32) -> (IVec3, IVec3) {
    let bit = |b: u32| faces & (1 << b) != 0;
    let lo = IVec3::new(
        if bit(0) { -2 } else { 0 },
        if bit(2) { -2 } else { 0 },
        if bit(4) { -2 } else { 0 },
    );
    let hi = IVec3::new(
        if bit(1) { CHUNK + 2 } else { CHUNK },
        if bit(3) { CHUNK + 2 } else { CHUNK },
        if bit(5) { CHUNK + 2 } else { CHUNK },
    );
    (lo, hi)
}

/// How far a region's surface turns down into the land past a seam, metres.
/// Two levels put the same slope at slightly different heights: seen from the
/// side there is a step between their sheets, and light comes in through it.
fn hem(cell: f32) -> f32 {
    cell * 4.0
}

/// Whether a corner lies on the outermost ones past a seam, where the hem is.
fn hem_starts(local: IVec3, faces: u32) -> bool {
    (0..3).any(|axis| {
        (local[axis] <= -2 && faces & (1 << (axis * 2)) != 0)
            || (local[axis] >= CHUNK + 2 && faces & (2 << (axis * 2)) != 0)
    })
}

/// Count exactly what the compute pass will emit (same tests, same order of
/// float comparisons), so arena ranges are sized right.
fn count_surface(samples: &[f32], faces: u32, cell: f32) -> (u32, u32, Option<(IVec3, IVec3)>) {
    let mut solid: Vec<bool> = samples.iter().map(|&d| d > 0.0).collect();
    if faces != 0 {
        for (i, solid) in solid.iter_mut().enumerate() {
            let i = i as i32;
            let g = IVec3::new(i % GRID, i / GRID % GRID, i / (GRID * GRID));
            if hem_starts(g - IVec3::splat(PAD), faces) {
                *solid = samples[i as usize] > hem(cell);
            }
        }
    }
    let at = |g: IVec3| solid[(g.x + g.y * GRID + g.z * GRID * GRID) as usize];
    let (lo, hi) = owned_range(faces);
    let mut verts = 0u32;
    let mut quads = 0u32;
    let (mut cmin, mut cmax) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
    for z in lo.z - 1..hi.z {
        for y in lo.y - 1..hi.y {
            for x in lo.x - 1..hi.x {
                let local = IVec3::new(x, y, z);
                let g = local + IVec3::splat(PAD);
                let first = at(g);
                let mut mixed = false;
                for i in 1..8 {
                    let o = IVec3::new(i & 1, (i >> 1) & 1, (i >> 2) & 1);
                    if at(g + o) != first {
                        mixed = true;
                        break;
                    }
                }
                if mixed {
                    verts += 1;
                    cmin = cmin.min(local);
                    cmax = cmax.max(local);
                }
                if local.cmpge(lo).all() {
                    for axis in [IVec3::X, IVec3::Y, IVec3::Z] {
                        if at(g) != at(g + axis) {
                            quads += 1;
                        }
                    }
                }
            }
        }
    }
    let cells = (verts > 0).then_some((cmin, cmax));
    (verts, quads * 6, cells)
}

pub struct VoxelTerrainGpu {
    /// Where the land stands ([`crate::lands`]); `None`: it is the world.
    pose: Option<Pose>,
    vertices_pipeline: wgpu::ComputePipeline,
    indices_pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    upload: wgpu::Buffer,
    jobs: wgpu::Buffer,
    cell_vertex: wgpu::Buffer,
    counters: wgpu::Buffer,
    vertex_arena: Arena,
    index_arena: Arena,
    instances: wgpu::Buffer,
    instance_capacity: u32,
    free_slots: Vec<u32>,
    next_slot: u32,
    bind: Option<wgpu::BindGroup>,
    nodes: HashMap<NodeKey, NodeMesh>,
    /// Regions drawn this frame.
    drawn: Vec<NodeKey>,
    /// Volume revision already folded into node dirtiness.
    seen_rev: u64,
    /// Volume layout revision already folded into the occupancy.
    seen_layout_rev: u64,
    occupancy: Vec<HashSet<IVec3>>,
    /// Columns (x and z of the coarsest regions) with voxels at all: beyond
    /// them the land goes on as far tiles.
    columns: HashSet<IVec2>,
    dirty: HashSet<NodeKey>,
    /// Regions being sampled from the volume's source on background
    /// threads (what was asked for), and where their results come back.
    sampling: HashMap<NodeKey, (u32, SourceGather)>,
    sampled: std::sync::Arc<std::sync::Mutex<Vec<Sampled>>>,
    /// Bumped by [`Self::clear`]: results asked for before it are dropped.
    sample_gen: u64,
    instance_key: Option<([u32; 8], Option<Pose>)>,
    voxel_size: f32,
    /// Bumped whenever what is drawn changes (for the GI rebuild).
    epoch: u64,
    moves: u64,
    /// The size of a chunk of the volume (m).
    chunk_world: f32,
    present: bool,
    /// Far height-field tiles, drawn where no voxel region covers them.
    far: HashMap<FarTileKey, FarNode>,
    seen_far_rev: u64,
    /// Whether far tiles must be re-checked against the drawn voxel regions.
    far_cover_stale: bool,
    /// Reusable growable staging buffer for uploading far tile vertices and indices.
    far_staging: Option<wgpu::Buffer>,
    far_staging_bytes: u64,
    far_staging_cpu: Vec<u32>,
    /// True when the octree cut for `last_select_eyes` is fully meshed and drawn.
    select_converged: bool,
    last_select_eyes: Vec<Vec3>,
    last_detail_distance: f32,
}

struct FarNode {
    /// Identity of the mesh uploaded (the `Arc` pointer).
    mesh: usize,
    origin: Vec3,
    vertices: Range<u64>,
    indices: Range<u64>,
    slot: u32,
    bounds: Bounds,
    relief: Option<Relief>,
    footprint: [f32; 4],
    hidden: bool,
}

/// Vertices, indices and the layout of both.
type Pipelines = (
    wgpu::ComputePipeline,
    wgpu::ComputePipeline,
    wgpu::BindGroupLayout,
);

impl VoxelTerrainGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with(device, None, Self::pipelines(device))
    }

    /// For one more land, with the pipelines of this one.
    pub fn sibling(&self, device: &wgpu::Device, pose: Pose) -> Self {
        let made = (
            self.vertices_pipeline.clone(),
            self.indices_pipeline.clone(),
            self.layout.clone(),
        );
        Self::with(device, Some(pose), made)
    }

    fn pipelines(device: &wgpu::Device) -> Pipelines {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel-surface-nets"),
            source: wgpu::ShaderSource::Wgsl(MESH_WGSL.into()),
        });
        let storage = |binding: u32, read_only: bool| {
            kit::storage(binding, wgpu::ShaderStages::COMPUTE, read_only)
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel-mesh-layout"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel-mesh-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let compute = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        (compute("cs_vertices"), compute("cs_indices"), layout)
    }

    fn with(
        device: &wgpu::Device,
        pose: Option<Pose>,
        (vertices_pipeline, indices_pipeline, layout): Pipelines,
    ) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage_dst = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let jobs = JOBS_PER_FRAME as u64;
        let grid3 = (GRID * GRID * GRID) as u64;
        let cells3 = (CELLS * CELLS * CELLS) as u64;
        let arena_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let instance_capacity = 64;
        Self {
            pose,
            vertices_pipeline,
            indices_pipeline,
            layout,
            upload: buffer("voxel-density-upload", jobs * grid3 * 4, storage_dst),
            jobs: buffer(
                "voxel-mesh-jobs",
                jobs * std::mem::size_of::<JobRaw>() as u64,
                storage_dst,
            ),
            cell_vertex: buffer(
                "voxel-cell-vertex",
                jobs * cells3 * 4,
                wgpu::BufferUsages::STORAGE,
            ),
            counters: buffer("voxel-mesh-counters", jobs * 8, storage_dst),
            vertex_arena: Arena::new(
                device,
                "voxel-vertex-arena",
                1 << 18,
                VERTEX_BYTES,
                arena_usage | wgpu::BufferUsages::VERTEX,
            ),
            index_arena: Arena::new(
                device,
                "voxel-index-arena",
                3 << 19,
                4,
                arena_usage | wgpu::BufferUsages::INDEX,
            ),
            instances: buffer(
                "voxel-instances",
                instance_capacity as u64 * std::mem::size_of::<VoxelInstance>() as u64,
                wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            instance_capacity,
            free_slots: Vec::new(),
            next_slot: 0,
            bind: None,
            nodes: HashMap::default(),
            drawn: Vec::new(),
            seen_rev: 0,
            seen_layout_rev: u64::MAX,
            occupancy: Vec::new(),
            columns: HashSet::default(),
            dirty: HashSet::default(),
            sampling: HashMap::default(),
            sampled: Default::default(),
            sample_gen: 0,
            instance_key: None,
            voxel_size: 0.0,
            epoch: 0,
            moves: 0,
            chunk_world: 0.0,
            present: false,
            far: HashMap::default(),
            seen_far_rev: u64::MAX,
            far_cover_stale: true,
            far_staging: None,
            far_staging_bytes: 0,
            far_staging_cpu: Vec::new(),
            select_converged: false,
            last_select_eyes: Vec::new(),
            last_detail_distance: 0.0,
        }
    }

    /// The land stands somewhere else: only where its pieces lie is written
    /// anew.
    pub fn stand(&mut self, queue: &wgpu::Queue, pose: Pose) {
        if self.pose == Some(pose) {
            return;
        }
        self.pose = Some(pose);
        if let Some(key) = &mut self.instance_key {
            key.1 = Some(pose);
        }
        let stride = std::mem::size_of::<VoxelInstance>() as u64;
        let put = |slot: u32, origin: Vec3| {
            let m = pose.matrix() * Mat4::from_translation(origin);
            let rows = InstanceRaw::from_matrix(m).rows;
            let at = slot as u64 * stride + std::mem::offset_of!(VoxelInstance, rows) as u64;
            queue.write_buffer(&self.instances, at, bytemuck::bytes_of(&rows));
        };
        for node in self.far.values() {
            put(node.slot, node.origin);
        }
        for (key, node) in &self.nodes {
            put(node.slot, key.key.as_vec3() * self.chunk_world);
        }
        self.moves += 1;
    }

    /// How often it was stood somewhere else.
    pub fn moves(&self) -> u64 {
        self.moves
    }

    /// Changes whenever the drawn voxel surface changes.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn is_drawing(&self) -> bool {
        self.present && (!self.drawn.is_empty() || self.far.values().any(|f| !f.hidden))
    }

    pub(super) fn clear(&mut self) {
        let keys: Vec<NodeKey> = self.nodes.keys().copied().collect();
        for key in keys {
            self.free_node(key);
        }
        let far: Vec<FarTileKey> = self.far.keys().copied().collect();
        for key in far {
            self.free_far(key);
        }
        self.seen_far_rev = u64::MAX;
        self.drawn.clear();
        self.dirty.clear();
        self.sampling.clear();
        self.sample_gen += 1;
        self.occupancy.clear();
        self.columns.clear();
        self.seen_rev = 0;
        self.seen_layout_rev = u64::MAX;
        self.instance_key = None;
        self.select_converged = false;
        self.last_select_eyes.clear();
        self.last_detail_distance = 0.0;
        if self.present {
            self.epoch += 1;
        }
        self.present = false;
    }

    fn free_node(&mut self, key: NodeKey) {
        if let Some(node) = self.nodes.remove(&key) {
            self.vertex_arena.alloc.release(node.vertices);
            self.index_arena.alloc.release(node.indices);
            self.free_slots.push(node.slot);
        }
    }

    fn free_far(&mut self, key: FarTileKey) {
        if let Some(node) = self.far.remove(&key) {
            self.vertex_arena.alloc.release(node.vertices);
            self.index_arena.alloc.release(node.indices);
            self.free_slots.push(node.slot);
        }
    }

    /// Upload new far tiles and free removed ones. Returns whether an arena
    /// grew (the meshing bind group must be rebuilt).
    fn sync_far(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        terrain: &VoxelTerrain,
        max_bytes: u64,
    ) -> bool {
        let far = terrain.far_tiles();
        if far.rev == self.seen_far_rev {
            return false;
        }
        self.seen_far_rev = far.rev;
        self.far_cover_stale = true;
        self.epoch += 1;
        let gone: Vec<FarTileKey> = self
            .far
            .iter()
            .filter(|(k, n)| {
                far.tiles
                    .get(k)
                    .is_none_or(|m| std::sync::Arc::as_ptr(m) as usize != n.mesh)
            })
            .map(|(k, _)| *k)
            .collect();
        for key in gone {
            self.free_far(key);
        }
        let mut grew = false;
        let mut new: Vec<(FarTileKey, &std::sync::Arc<FarTileMesh>)> = far
            .tiles
            .iter()
            .filter(|(k, _)| !self.far.contains_key(k))
            .map(|(k, m)| (*k, m))
            .collect();
        new.sort_by_key(|(k, _)| *k);
        // Pack all new far tiles into one reusable staging buffer so loading a
        // batch of tiles does not create two transient GPU buffers per tile.
        self.far_staging_cpu.clear();
        struct Staged<'a> {
            key: FarTileKey,
            mesh: &'a std::sync::Arc<FarTileMesh>,
            vertices: Range<u64>,
            indices: Range<u64>,
            v_off_bytes: u64,
            v_len_bytes: u64,
            i_off_bytes: u64,
            i_len_bytes: u64,
        }
        let mut staged: Vec<Staged<'_>> = Vec::with_capacity(new.len());
        for (key, mesh) in new {
            let vcount = mesh.vertex_count() as u64;
            let icount = mesh.indices.len() as u64;
            if vcount == 0 || icount == 0 {
                continue;
            }
            let v = self.vertex_arena.alloc(device, encoder, vcount, max_bytes);
            let i = self.index_arena.alloc(device, encoder, icount, max_bytes);
            let (vertices, indices) = match (v, i) {
                (Some((v, gv)), Some((i, gi))) => {
                    grew |= gv || gi;
                    (v, i)
                }
                (v, i) => {
                    if let Some((v, _)) = v {
                        self.vertex_arena.alloc.release(v);
                    }
                    if let Some((i, _)) = i {
                        self.index_arena.alloc.release(i);
                    }
                    eprintln!("voxel terrain: GPU mesh arena is full (far tiles)");
                    continue;
                }
            };
            let v_off_bytes = self.far_staging_cpu.len() as u64 * 4;
            self.far_staging_cpu.extend_from_slice(&mesh.vertices);
            let i_off_bytes = self.far_staging_cpu.len() as u64 * 4;
            self.far_staging_cpu.extend_from_slice(&mesh.indices);
            staged.push(Staged {
                key,
                mesh,
                vertices,
                indices,
                v_off_bytes,
                v_len_bytes: vcount * VERTEX_BYTES,
                i_off_bytes,
                i_len_bytes: icount * 4,
            });
        }
        if !staged.is_empty() {
            let total_bytes = self.far_staging_cpu.len() as u64 * 4;
            if self.far_staging.is_none() || total_bytes > self.far_staging_bytes {
                let cap = total_bytes.next_power_of_two().max(64 * 1024);
                self.far_staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("far-tile-staging"),
                    size: cap,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }));
                self.far_staging_bytes = cap;
            }
            let buf = self.far_staging.as_ref().expect("far staging buffer");
            // `queue.write_buffer` runs before the encoder's copies, which in turn
            // run after any arena growth copies recorded above.
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&self.far_staging_cpu));
            for item in staged {
                let buf = self.far_staging.as_ref().expect("far staging buffer");
                encoder.copy_buffer_to_buffer(
                    buf,
                    item.v_off_bytes,
                    &self.vertex_arena.buffer,
                    item.vertices.start * VERTEX_BYTES,
                    item.v_len_bytes,
                );
                encoder.copy_buffer_to_buffer(
                    buf,
                    item.i_off_bytes,
                    &self.index_arena.buffer,
                    item.indices.start * 4,
                    item.i_len_bytes,
                );
                let slot = self.take_slot(device, encoder);
                queue.write_buffer(
                    &self.instances,
                    slot as u64 * std::mem::size_of::<VoxelInstance>() as u64,
                    bytemuck::bytes_of(&Self::instance_for(
                        self.pose,
                        terrain,
                        item.mesh.origin,
                        item.mesh.footprint[2] - item.mesh.footprint[0],
                    )),
                );
                self.far.insert(
                    item.key,
                    FarNode {
                        mesh: std::sync::Arc::as_ptr(item.mesh) as usize,
                        origin: item.mesh.origin,
                        vertices: item.vertices,
                        indices: item.indices,
                        slot,
                        bounds: Bounds::of_box(Aabb {
                            min: item.mesh.min,
                            max: item.mesh.max,
                        }),
                        relief: item.mesh.relief.clone(),
                        footprint: item.mesh.footprint,
                        hidden: false,
                    },
                );
            }
            self.far_staging_cpu.clear();
        }
        grew
    }

    /// Hide far tiles whose whole area is covered by drawn voxel regions.
    fn update_far_cover(&mut self, chunk_world: f32) {
        if !self.far_cover_stale {
            return;
        }
        self.far_cover_stale = false;
        let mut covered: HashSet<IVec2> = HashSet::default();
        for node in &self.drawn {
            let n = node.chunks();
            for dz in 0..n {
                for dx in 0..n {
                    covered.insert(IVec2::new(node.key.x + dx, node.key.z + dz));
                }
            }
        }
        let (lo, hi) = covered.iter().fold(
            (IVec2::splat(i32::MAX), IVec2::splat(i32::MIN)),
            |(lo, hi), c| (lo.min(*c), hi.max(*c)),
        );
        for node in self.far.values_mut() {
            let [x0, z0, x1, z1] = node.footprint;
            // Chunk columns the tile spans (a hair inside its edges).
            let a = (glam::Vec2::new(x0, z0) / chunk_world + 1e-3)
                .floor()
                .as_ivec2();
            let b = (glam::Vec2::new(x1, z1) / chunk_world - 1e-3)
                .floor()
                .as_ivec2();
            node.hidden = !covered.is_empty()
                && a.cmpge(lo).all()
                && b.cmple(hi).all()
                && (a.y..=b.y).all(|z| (a.x..=b.x).all(|x| covered.contains(&IVec2::new(x, z))));
        }
    }

    /// The instance of a region or far tile at `origin`, `size` metres
    /// square. With a ground cover the rows the voxel shader does not
    /// otherwise read carry it: the cover at the four corners (the shader
    /// blends between them, so neighbours meet), the dry colour, and
    /// `-1 / size` in `surface.w` as the sign that it is there.
    fn instance_for(
        pose: Option<Pose>,
        terrain: &VoxelTerrain,
        origin: Vec3,
        size: f32,
    ) -> VoxelInstance {
        let m = terrain.material();
        let mut surface = [
            [m.roughness, m.metallic, m.emission, m.detail_scale],
            [m.strata_strength, m.seed, m.warp_strength, m.noise_gain],
            [
                m.orientation[0],
                m.orientation[1],
                m.orientation[2],
                m.profile,
            ],
            [
                m.coverage_direction[0],
                m.coverage_direction[1],
                m.coverage_direction[2],
                m.coverage_level,
            ],
            // The voxel shader has no snow cover; this row carries the
            // beach instead: top height and an on flag.
            match terrain.beach() {
                Some(top) => [top, 1.0, 0.0, 0.0],
                None => [0.0; 4],
            },
        ];
        // The row's last number: flowers in hundredths (the whole part) and
        // painted rock (the fraction).
        surface[4][3] =
            (terrain.flowers() * 100.0).round() + terrain.painted_rock().clamp(0.0, 1.0) * 0.99;
        if size > 0.0 && terrain.ground_cover(origin.x, origin.z).is_some() {
            let at = |dx: f32, dz: f32| {
                let c = terrain
                    .ground_cover(origin.x + dx, origin.z + dz)
                    .unwrap_or(crate::voxel_terrain::GroundCover::GRASS);
                let green = if c.green.is_finite() {
                    c.green.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                // Kept small enough to blend in f32 without losing the metres.
                let snow = if c.snow_line.is_finite() {
                    c.snow_line.clamp(-1.0e5, 1.0e5)
                } else {
                    1.0e5
                };
                (green, snow)
            };
            let corners = [at(0.0, 0.0), at(size, 0.0), at(0.0, size), at(size, size)];
            let dry = terrain.dry_ground().to_vec4();
            surface[0][3] = -1.0 / size;
            surface[1][0] = corners[0].1;
            surface[1][2] = corners[1].1;
            surface[1][3] = corners[2].1;
            surface[4][2] = corners[3].1;
            surface[2][0] = dry.x;
            surface[2][1] = dry.y;
            surface[2][2] = dry.z;
            surface[3] = [corners[0].0, corners[1].0, corners[2].0, corners[3].0];
        }
        VoxelInstance {
            rows: InstanceRaw::from_matrix(match pose {
                Some(p) => p.matrix() * Mat4::from_translation(origin),
                None => Mat4::from_translation(origin),
            })
            .rows,
            tint: [1.0; 4],
            color: terrain.color().to_vec4().into(),
            uv: [0.0, 0.0],
            _pad: [0.0; 2],
            surface,
        }
    }

    fn take_slot(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) -> u32 {
        if let Some(slot) = self.free_slots.pop() {
            return slot;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        if slot >= self.instance_capacity {
            let capacity = self.instance_capacity * 2;
            let stride = std::mem::size_of::<VoxelInstance>() as u64;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("voxel-instances"),
                size: capacity as u64 * stride,
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&self.instances, 0, &buffer, 0, self.instances.size());
            self.instances = buffer;
            self.instance_capacity = capacity;
        }
        slot
    }

    fn rebuild_occupancy(&mut self, terrain: &VoxelTerrain) {
        let levels = terrain.max_lod() as usize + 1;
        self.occupancy = vec![HashSet::default(); levels];
        for key in terrain.volume().chunk_keys() {
            for (level, set) in self.occupancy.iter_mut().enumerate() {
                let size = IVec3::splat(1 << level);
                set.insert(key.div_euclid(size) * size);
            }
        }
        self.columns = (self.occupancy.last().into_iter().flatten())
            .map(|key| IVec2::new(key.x, key.z))
            .collect();
    }

    /// The octree cut for this camera position.
    /// Regions to draw, finer near any of `eyes` (the camera first, then
    /// the far views of open portals).
    fn select(&self, terrain: &VoxelTerrain, eyes: &[Vec3]) -> Vec<NodeKey> {
        let chunk_world = terrain.volume().chunk_world_size();
        let detail = terrain.detail_distance();
        let Some(top) = self.occupancy.last() else {
            return Vec::new();
        };
        let top_level = self.occupancy.len() as u32 - 1;
        let mut out = Vec::new();
        let mut stack: Vec<NodeKey> = top
            .iter()
            .map(|&key| NodeKey {
                level: top_level,
                key,
            })
            .collect();
        while let Some(node) = stack.pop() {
            let (min, max) = node.aabb(chunk_world);
            let dist = eyes
                .iter()
                .map(|eye| (eye.clamp(min, max) - *eye).length())
                .fold(f32::INFINITY, f32::min);
            let size = chunk_world * node.chunks() as f32;
            if node.level == 0 || dist > detail * size {
                out.push(node);
                continue;
            }
            let child_level = node.level - 1;
            let half = 1 << child_level;
            for i in 0..8 {
                let key = node.key + IVec3::new(i & 1, (i >> 1) & 1, (i >> 2) & 1) * half;
                if self.occupancy[child_level as usize].contains(&key) {
                    stack.push(NodeKey {
                        level: child_level,
                        key,
                    });
                }
            }
        }
        out.sort_unstable_by_key(|n| (n.level, n.key.x, n.key.y, n.key.z));
        out
    }

    /// Faces of `node` where its sheet meets another than its own level's: a
    /// neighbour at another level, or the far tiles past the last voxels.
    fn seam_faces(
        node: NodeKey,
        selected: &HashSet<NodeKey>,
        occupancy: &[HashSet<IVec3>],
        columns: &HashSet<IVec2>,
    ) -> u32 {
        let coarsest = 1 << occupancy.len().saturating_sub(1);
        let mut faces = 0;
        for axis in 0..3 {
            for side in 0..2 {
                let mut key = node.key;
                key[axis] += if side == 0 {
                    -node.chunks()
                } else {
                    node.chunks()
                };
                // As coarse as this one or coarser, one region is the whole
                // neighbour; finer ones may stand anywhere along the face.
                let whole = (node.level..occupancy.len() as u32).find(|&level| {
                    let size = IVec3::splat(1 << level);
                    let key = key.div_euclid(size) * size;
                    selected.contains(&NodeKey { level, key })
                });
                let level = node.level;
                let column = key.div_euclid(IVec3::splat(coarsest)) * coarsest;
                let last = axis != 1 && !columns.contains(&IVec2::new(column.x, column.z));
                let seam = last
                    || match whole {
                        Some(found) => found != level,
                        None => Self::finer_along(
                            NodeKey { level, key },
                            axis,
                            side,
                            selected,
                            occupancy,
                        ),
                    };
                if seam {
                    faces |= 1 << (axis * 2 + side);
                }
            }
        }
        faces
    }

    /// Whether a drawn region finer than `beside` lies in it along the face
    /// it shares with the region it is the neighbour of (on that region's
    /// `side` of `axis`).
    fn finer_along(
        beside: NodeKey,
        axis: usize,
        side: usize,
        selected: &HashSet<NodeKey>,
        occupancy: &[HashSet<IVec3>],
    ) -> bool {
        if beside.level == 0 || !occupancy[beside.level as usize].contains(&beside.key) {
            return false;
        }
        let level = beside.level - 1;
        let half = 1 << level;
        (0..4).any(|i| {
            let mut key = beside.key;
            key[axis] += if side == 0 { half } else { 0 };
            key[(axis + 1) % 3] += (i & 1) * half;
            key[(axis + 2) % 3] += (i >> 1) * half;
            let child = NodeKey { level, key };
            selected.contains(&child) || Self::finer_along(child, axis, side, selected, occupancy)
        })
    }

    /// Whether the land around `eyes` is not all meshed yet, as it stands in
    /// `terrain` now: what is drawn has holes, or is the land of the place
    /// the eye was at before.
    pub fn is_behind(&self, terrain: Option<&VoxelTerrain>, eyes: &[Vec3]) -> bool {
        terrain.is_some_and(|t| {
            !self.select_converged
                || t.volume().rev() != self.seen_rev
                || t.volume().layout_rev() != self.seen_layout_rev
                || t.far_tiles().rev != self.seen_far_rev
                || self.eyes_moved(eyes)
        })
    }

    /// Whether an eye is somewhere else than when the regions were chosen.
    fn eyes_moved(&self, eyes: &[Vec3]) -> bool {
        let eye_tol_sq = if crate::verify::steady_frames() {
            0.0
        } else {
            0.25 * 0.25
        };
        eyes.len() != self.last_select_eyes.len()
            || eyes
                .iter()
                .zip(&self.last_select_eyes)
                .any(|(a, b)| a.distance_squared(*b) > eye_tol_sq)
    }

    /// Mesh what changed or newly came into view, then pick what to draw.
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        terrain: Option<&VoxelTerrain>,
        eyes: &[Vec3],
    ) {
        let Some(terrain) = terrain else {
            if self.present || !self.nodes.is_empty() {
                self.clear();
            }
            return;
        };
        let volume = terrain.volume();
        let voxel_size = volume.voxel_size();
        if volume.voxel_size() != self.voxel_size
            || self.occupancy.len() != terrain.max_lod() as usize + 1
        {
            self.clear();
            self.voxel_size = volume.voxel_size();
        }
        self.present = true;
        let layout_changed = volume.layout_rev() != self.seen_layout_rev;
        if layout_changed {
            // Chunks were loaded or dropped as cached copies of the source:
            // the density is the same, so meshes stay valid; only which
            // regions exist changes.
            self.rebuild_occupancy(terrain);
            self.seen_layout_rev = volume.layout_rev();
        }
        let rev_changed = volume.rev() != self.seen_rev;
        if rev_changed {
            let (changed, _) = volume.changed_since(self.seen_rev);
            let removed = volume.removed_since(self.seen_rev);
            let new_chunk = changed.iter().any(|k| {
                self.occupancy
                    .first()
                    .is_none_or(|level0| !level0.contains(k))
            });
            let any_removed = removed.as_ref().is_none_or(|r| !r.is_empty());
            if any_removed || new_chunk || self.occupancy.is_empty() {
                self.rebuild_occupancy(terrain);
            }
            match removed {
                None => self.dirty.extend(self.nodes.keys().copied()),
                Some(removed) => {
                    for &key in self.nodes.keys() {
                        if changed
                            .iter()
                            .chain(removed.iter())
                            .any(|&c| key.reads_chunk(c))
                        {
                            self.dirty.insert(key);
                        }
                    }
                }
            }
            self.seen_rev = volume.rev();
        }

        let instance_key = {
            let m = terrain.material();
            let c = terrain.color().to_vec4();
            [
                m.roughness.to_bits(),
                m.profile.to_bits(),
                m.seed.to_bits(),
                m.metallic.to_bits(),
                c.x.to_bits(),
                c.y.to_bits(),
                c.z.to_bits(),
                m.detail_scale.to_bits() ^ terrain.beach().unwrap_or(f32::NAN).to_bits() ^ {
                    let d = terrain.dry_ground().to_vec4();
                    d.x.to_bits().rotate_left(7)
                        ^ d.y.to_bits().rotate_left(13)
                        ^ d.z.to_bits().rotate_left(19)
                        ^ terrain.ground_cover(0.0, 0.0).is_some() as u32
                        ^ terrain.flowers().to_bits().rotate_left(3)
                        ^ terrain.painted_rock().to_bits().rotate_left(23)
                },
            ]
        };
        let instance_key = (instance_key, self.pose);
        let rewrite_instances = self.instance_key != Some(instance_key);
        self.instance_key = Some(instance_key);

        let far_changed = terrain.far_tiles().rev != self.seen_far_rev;
        let detail = terrain.detail_distance();
        let detail_changed = detail.to_bits() != self.last_detail_distance.to_bits();
        let eyes_moved = self.eyes_moved(eyes);
        if self.select_converged
            && !layout_changed
            && !rev_changed
            && !rewrite_instances
            && !far_changed
            && !detail_changed
            && !eyes_moved
            && self.dirty.is_empty()
            && self.sampling.is_empty()
            && !self.far_cover_stale
            && self.bind.is_some()
        {
            return;
        }
        self.select_converged = false;

        let desired = self.select(terrain, eyes);
        let desired_set: HashSet<NodeKey> = desired.iter().copied().collect();
        let max_level = terrain.max_lod();

        // Edited regions on screen first, nearest first; then regions the new
        // cut needs; then seam changes of regions already meshed.
        let chunk_world = volume.chunk_world_size();
        self.chunk_world = chunk_world;
        let distance = |n: &NodeKey| {
            let (min, max) = n.aabb(chunk_world);
            eyes.iter()
                .map(|eye| (eye.clamp(min, max) - *eye).length_squared())
                .fold(f32::INFINITY, f32::min)
        };
        let mut work: Vec<(u8, f32, NodeKey, u32)> = Vec::new();
        for &node in &desired {
            let faces = Self::seam_faces(node, &desired_set, &self.occupancy, &self.columns);
            let priority = match self.nodes.get(&node) {
                None => 1,
                Some(_) if self.dirty.contains(&node) => 0,
                Some(mesh) if mesh.faces != faces => 2,
                Some(_) => continue,
            };
            work.push((priority, distance(&node), node, faces));
        }
        for &node in &self.drawn {
            if !desired_set.contains(&node) && self.dirty.contains(&node) {
                let faces = self.nodes.get(&node).map_or(0, |m| m.faces);
                work.push((0, distance(&node), node, faces));
            }
        }
        let total_work = work.len();
        work.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));

        // Regions not wholly loaded need the volume's source (new ground
        // coming into view, the usual case; a height-field source takes
        // some 20 ms a region): the source's part is sampled on background
        // threads and taken up in the frame they arrive, so a
        // slow source never holds a frame. Order is explicit: a result is
        // used only if this frame still asks for exactly that region with
        // those seams from that source; anything else is dropped and asked
        // for again. A verify run samples them here instead, so its frames
        // do not depend on thread timing.
        let inline = sample_inline();
        let at_once = (rayon::current_num_threads() / 2).clamp(2, SAMPLING_MOST);
        let mut arrived: HashMap<NodeKey, Sampled> = HashMap::default();
        let finished = std::mem::take(&mut *self.sampled.lock().expect("sampled regions"));
        for s in finished {
            if s.gen != self.sample_gen {
                continue;
            }
            let node = s.prepared.node;
            // It answers what is in flight for this region now (not an
            // earlier, since replaced, request).
            let current = self
                .sampling
                .get(&node)
                .is_none_or(|(faces, g)| *faces == s.prepared.faces && g.same(&s.gather));
            if current {
                self.sampling.remove(&node);
                arrived.insert(node, s);
            }
        }
        let mut prepared: Vec<Prepared> = Vec::new();
        let mut wanted: HashSet<NodeKey> = HashSet::default();
        let mut direct: Vec<(u8, f32, NodeKey, u32)> = Vec::new();
        for item in work {
            let (_, _, node, faces) = item;
            let s = node.stride();
            let origin = node.key * CHUNK - IVec3::splat(PAD * s);
            let Some(gather) = volume.source_gather(origin, s, GRID).filter(|_| !inline) else {
                direct.push(item);
                continue;
            };
            wanted.insert(node);
            if let Some(done) = arrived.remove(&node) {
                if done.prepared.faces == faces && done.gather.same(&gather) {
                    if prepared.len() < JOBS_PER_FRAME {
                        // What is loaded there now (edits; a copy of the
                        // source changes nothing) goes over the source's
                        // values, here, so it is the volume as it is now.
                        let mut p = done.prepared;
                        if volume.overlay_loaded(origin, s, GRID, &mut p.samples) {
                            (p.vertex_count, p.index_count, p.cells) =
                                count_surface(&p.samples, faces, voxel_size * node.stride() as f32);
                        }
                        prepared.push(p);
                    } else {
                        // Over this frame's share: next frame.
                        arrived.insert(node, done);
                    }
                    continue;
                }
            }
            if let Some((asked, g)) = self.sampling.get(&node) {
                if *asked == faces && g.same(&gather) {
                    continue;
                }
            }
            if self.sampling.len() >= at_once && !self.sampling.contains_key(&node) {
                continue;
            }
            self.sampling.insert(node, (faces, gather.clone()));
            let (tx, gen) = (self.sampled.clone(), self.sample_gen);
            let cell = voxel_size * node.stride() as f32;
            crate::parallel::background_pool().spawn(move || {
                let samples = gather.run();
                let (vertex_count, index_count, cells) = count_surface(&samples, faces, cell);
                tx.lock().expect("sampled regions").push(Sampled {
                    gen,
                    gather,
                    prepared: Prepared {
                        node,
                        faces,
                        samples,
                        vertex_count,
                        index_count,
                        cells,
                    },
                });
            });
        }
        // Results held over for next frame go back in the queue; ones
        // nobody asks for any more are dropped.
        let held_any = {
            let mut held = self.sampled.lock().expect("sampled regions");
            held.extend(
                arrived
                    .into_values()
                    .filter(|d| wanted.contains(&d.prepared.node)),
            );
            !held.is_empty()
        };
        self.sampling.retain(|node, _| wanted.contains(node));
        let mut work = direct;
        work.truncate(JOBS_PER_FRAME.saturating_sub(prepared.len()));

        // The rest (wholly loaded ground, a plain copy) is read here in
        // rounds of one job per core until the frame's budget is spent, so
        // flying fast never stalls a frame on meshing.
        let started = crate::platform::time::Instant::now();
        let round = rayon::current_num_threads().max(1);
        for batch in work.chunks(round) {
            prepared.par_extend(batch.par_iter().map(|&(_, _, node, faces)| {
                let s = node.stride();
                let origin = node.key * CHUNK - IVec3::splat(PAD * s);
                let mut samples = Vec::new();
                volume.gather(origin, s, GRID, &mut samples);
                let cell = voxel_size * s as f32;
                let (vertex_count, index_count, cells) = count_surface(&samples, faces, cell);
                Prepared {
                    node,
                    faces,
                    samples,
                    vertex_count,
                    index_count,
                    cells,
                }
            }));
            // A verify run meshes all of the frame's jobs: how many fit
            // the budget depends on the machine and on what else it does.
            let spent = started.elapsed().as_secs_f32() * 1000.0 > MESH_BUDGET_MS;
            if spent && !crate::verify::steady_frames() {
                break;
            }
        }
        let prepared_count = prepared.len();

        let limits = device.limits();
        let max_bytes = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let mut jobs_raw = Vec::new();
        let mut grew = false;
        for job in prepared {
            self.free_node(job.node);
            self.dirty.remove(&job.node);
            let mut vertices = 0..0;
            let mut indices = 0..0;
            if job.index_count > 0 {
                let v =
                    self.vertex_arena
                        .alloc(device, encoder, job.vertex_count as u64, max_bytes);
                let i = self
                    .index_arena
                    .alloc(device, encoder, job.index_count as u64, max_bytes);
                match (v, i) {
                    (Some((v, gv)), Some((i, gi))) => {
                        grew |= gv || gi;
                        vertices = v;
                        indices = i;
                    }
                    (v, i) => {
                        if let Some((v, _)) = v {
                            self.vertex_arena.alloc.release(v);
                        }
                        if let Some((i, _)) = i {
                            self.index_arena.alloc.release(i);
                        }
                        eprintln!("voxel terrain: GPU mesh arena is full");
                        continue;
                    }
                }
            }
            let slot = self.take_slot(device, encoder);
            let cell = volume.voxel_size() * job.node.stride() as f32;
            let origin = job.node.key.as_vec3() * chunk_world;
            queue.write_buffer(
                &self.instances,
                slot as u64 * std::mem::size_of::<VoxelInstance>() as u64,
                bytemuck::bytes_of(&Self::instance_for(
                    self.pose,
                    terrain,
                    origin,
                    chunk_world * job.node.chunks() as f32,
                )),
            );
            let bounds = job.cells.map(|(lo, hi)| {
                let min = origin + lo.as_vec3() * cell;
                let max = origin + (hi + IVec3::ONE).as_vec3() * cell;
                Bounds::of_box(Aabb { min, max })
            });
            if !indices.is_empty() {
                let j = jobs_raw.len() as u64;
                queue.write_buffer(
                    &self.upload,
                    j * (GRID * GRID * GRID) as u64 * 4,
                    bytemuck::cast_slice(&job.samples),
                );
                jobs_raw.push(JobRaw {
                    cell,
                    vertex_base: vertices.start as u32,
                    index_base: indices.start as u32,
                    faces: job.faces,
                    vertex_count: job.vertex_count,
                    index_count: job.index_count,
                    hem: hem(cell),
                    _pad: 0,
                });
            }
            self.nodes.insert(
                job.node,
                NodeMesh {
                    vertices,
                    indices,
                    slot,
                    faces: job.faces,
                    bounds,
                },
            );
            self.epoch += 1;
        }

        grew |= self.sync_far(device, queue, encoder, terrain, max_bytes);

        if rewrite_instances {
            for node in self.far.values() {
                queue.write_buffer(
                    &self.instances,
                    node.slot as u64 * std::mem::size_of::<VoxelInstance>() as u64,
                    bytemuck::bytes_of(&Self::instance_for(
                        self.pose,
                        terrain,
                        node.origin,
                        node.footprint[2] - node.footprint[0],
                    )),
                );
            }
            for (key, node) in &self.nodes {
                let origin = key.key.as_vec3() * chunk_world;
                queue.write_buffer(
                    &self.instances,
                    node.slot as u64 * std::mem::size_of::<VoxelInstance>() as u64,
                    bytemuck::bytes_of(&Self::instance_for(
                        self.pose,
                        terrain,
                        origin,
                        chunk_world * key.chunks() as f32,
                    )),
                );
            }
            self.epoch += 1;
        }

        if grew || self.bind.is_none() {
            self.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("voxel-mesh-bind"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.upload.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.jobs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.cell_vertex.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.counters.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.vertex_arena.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.index_arena.buffer.as_entire_binding(),
                    },
                ],
            }));
        }

        if !jobs_raw.is_empty() {
            queue.write_buffer(&self.jobs, 0, bytemuck::cast_slice(&jobs_raw));
            encoder.clear_buffer(&self.counters, 0, None);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel-surface-nets"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, self.bind.as_ref(), &[]);
            let groups = ((CELLS * CELLS * CELLS) as u32).div_ceil(64);
            pass.set_pipeline(&self.vertices_pipeline);
            pass.dispatch_workgroups(groups, jobs_raw.len() as u32, 1);
            pass.set_pipeline(&self.indices_pipeline);
            pass.dispatch_workgroups(groups, jobs_raw.len() as u32, 1);
        }

        // Show the new cut once all of it is meshed; until then keep the old
        // one (edited regions in it were re-meshed in place above).
        let ready = desired.iter().all(|n| self.nodes.contains_key(n));
        if ready && self.drawn != desired {
            self.drawn = desired;
            self.epoch += 1;
            self.far_cover_stale = true;
            if crate::env::flag("ENGINE_VOXEL_STATS", false) {
                let mut per_level = vec![0usize; max_level as usize + 1];
                let mut triangles = 0u64;
                for key in &self.drawn {
                    per_level[key.level as usize] += 1;
                    if let Some(node) = self.nodes.get(key) {
                        triangles += (node.indices.end - node.indices.start) / 3;
                    }
                }
                eprintln!(
                    "voxel_terrain regions per level {per_level:?} triangles={triangles} \
                     arena vertices={} indices={}",
                    self.vertex_arena.alloc.capacity, self.index_arena.alloc.capacity
                );
            }
        } else if self.drawn.is_empty() {
            // First fill: show what is ready rather than nothing.
            let partial: Vec<NodeKey> = desired
                .iter()
                .copied()
                .filter(|n| self.nodes.contains_key(n))
                .collect();
            if !partial.is_empty() {
                self.drawn = partial;
                self.epoch += 1;
                self.far_cover_stale = true;
            }
        }
        self.update_far_cover(chunk_world);
        let keep: HashSet<NodeKey> = self
            .drawn
            .iter()
            .chain(desired_set.iter())
            .copied()
            .collect();
        let stale: Vec<NodeKey> = self
            .nodes
            .keys()
            .copied()
            .filter(|k| !keep.contains(k))
            .collect();
        for key in stale {
            self.free_node(key);
            self.dirty.remove(&key);
        }
        self.last_select_eyes.clear();
        self.last_select_eyes.extend_from_slice(eyes);
        self.last_detail_distance = detail;
        self.select_converged = ready
            && self.dirty.is_empty()
            && self.sampling.is_empty()
            && !held_any
            && prepared_count == total_work
            && !self.far_cover_stale
            && self.bind.is_some();
    }

    /// Regions in `frustum` (all drawn ones when `None`) with geometry.
    /// `test` also gets the relief of a tall far tile.
    pub fn visible(
        &self,
        test: impl Fn(Bounds, Option<&Relief>) -> bool,
    ) -> Vec<(Range<u32>, i32, u32)> {
        if !self.present {
            return Vec::new();
        }
        let mut out = Vec::new();
        self.visible_into(test, &mut out);
        out
    }

    fn visible_into(
        &self,
        test: impl Fn(Bounds, Option<&Relief>) -> bool,
        out: &mut Vec<(Range<u32>, i32, u32)>,
    ) {
        out.clear();
        if !self.is_drawing() {
            return;
        }
        let pose = self.pose;
        // (A relief stands in the land's own metres.)
        let test = |b: Bounds, relief: Option<&Relief>| match pose {
            Some(p) => test(Bounds::ball(p.to_world(b.centre), b.radius), None),
            None => test(b, relief),
        };
        out.extend(self.drawn.iter().filter_map(|key| {
            let node = self.nodes.get(key)?;
            let bounds = node.bounds?;
            if node.indices.is_empty() || !test(bounds, None) {
                return None;
            }
            Some((
                node.indices.start as u32..node.indices.end as u32,
                node.vertices.start as i32,
                node.slot,
            ))
        }));
        out.extend(self.far.values().filter_map(|node| {
            (!node.hidden && test(node.bounds, node.relief.as_ref())).then_some((
                node.indices.start as u32..node.indices.end as u32,
                node.vertices.start as i32,
                node.slot,
            ))
        }));
    }

    pub fn visible_in(&self, frustum: &Frustum) -> Vec<(Range<u32>, i32, u32)> {
        self.visible(|b, relief| frustum.intersects_land(b, relief))
    }

    pub fn visible_in_into(&self, frustum: &Frustum, out: &mut Vec<(Range<u32>, i32, u32)>) {
        self.visible_into(|b, relief| frustum.intersects_land(b, relief), out);
    }

    /// Bind the voxel buffers and draw `draws` with the pipeline already set.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, draws: &[(Range<u32>, i32, u32)]) {
        if draws.is_empty() {
            return;
        }
        pass.set_vertex_buffer(0, self.vertex_arena.buffer.slice(..));
        pass.set_vertex_buffer(1, self.instances.slice(..));
        pass.set_index_buffer(self.index_arena.buffer.slice(..), wgpu::IndexFormat::Uint32);
        for (indices, base_vertex, slot) in draws {
            pass.draw_indexed(indices.clone(), *base_vertex, *slot..*slot + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn land_is_placed_by_the_same_rows_as_a_mesh() {
        let place = |l: &wgpu::VertexBufferLayout| {
            let mut at: Vec<_> = l
                .attributes
                .iter()
                .filter(|a| (6..9).contains(&a.shader_location))
                .map(|a| (a.shader_location, a.offset, a.format))
                .collect();
            at.sort_by_key(|a| a.0);
            at
        };
        assert_eq!(place(&VOXEL_INSTANCE_LAYOUT), place(&InstanceRaw::LAYOUT));
        let end = VOXEL_INSTANCE_LAYOUT
            .attributes
            .iter()
            .map(|a| a.offset + a.format.size())
            .max();
        assert_eq!(end, Some(VOXEL_INSTANCE_LAYOUT.array_stride));
    }

    #[test]
    fn range_alloc_reuses_and_coalesces() {
        let mut a = RangeAlloc::new(100);
        let x = a.alloc(40).unwrap();
        let y = a.alloc(40).unwrap();
        assert!(a.alloc(40).is_none());
        a.release(x);
        a.release(y);
        assert_eq!(a.free.first(), Some(&(0..100)));
        assert_eq!(a.free.len(), 1);
        a.grow(200);
        assert_eq!(a.alloc(200), Some(0..200));
    }

    /// The land passes through a corner of the face, so nothing is drawn at
    /// its middle. A coarse block that asked only there left its seam open,
    /// and a low sun shone through the hill into the halls under it.
    #[test]
    fn a_coarse_block_finds_a_finer_neighbour_at_a_corner_of_its_face() {
        for (axis, side) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)] {
            let coarse = NodeKey {
                level: 2,
                key: IVec3::ZERO,
            };
            let mut corner = IVec3::ZERO;
            corner[axis] = if side == 0 { -1 } else { 4 };
            let fine = NodeKey {
                level: 0,
                key: corner,
            };
            let selected: HashSet<NodeKey> = [coarse, fine].into_iter().collect();
            let occupancy: Vec<HashSet<IVec3>> = (0..4)
                .map(|level| {
                    let size = IVec3::splat(1 << level);
                    [coarse.key, fine.key]
                        .map(|k| k.div_euclid(size) * size)
                        .into_iter()
                        .collect()
                })
                .collect();
            let around = (-1..=1).flat_map(|x| (-1..=1).map(move |z| IVec2::new(x, z) * 8));
            let columns: HashSet<IVec2> = around.collect();
            let faces = |n| VoxelTerrainGpu::seam_faces(n, &selected, &occupancy, &columns);
            assert_eq!(
                faces(coarse),
                1 << (axis * 2 + side),
                "axis {axis} side {side}"
            );
            assert_eq!(
                faces(fine),
                1 << (axis * 2 + 1 - side),
                "axis {axis} side {side}"
            );
        }
    }

    /// Past the last voxels the land goes on as far tiles, a little lower:
    /// a voxel sheet that just ended there let a low sun in under it, 200 m
    /// off and through a hundred metres of rock into a hall.
    #[test]
    fn the_last_voxels_close_their_sheet_toward_the_far_tiles() {
        let node = |x| NodeKey {
            level: 0,
            key: IVec3::new(x, 0, 0),
        };
        let selected: HashSet<NodeKey> = (0..4).map(node).collect();
        let occupancy: Vec<HashSet<IVec3>> = vec![
            (0..4).map(|x| IVec3::new(x, 0, 0)).collect(),
            [IVec3::ZERO, IVec3::new(2, 0, 0)].into_iter().collect(),
        ];
        let columns: HashSet<IVec2> = [IVec2::ZERO, IVec2::new(2, 0)].into_iter().collect();
        let faces = |x| VoxelTerrainGpu::seam_faces(node(x), &selected, &occupancy, &columns);
        let (low_x, high_x, low_z) = (1, 2, 16);
        assert_eq!(faces(0), low_x | low_z);
        assert_eq!(faces(1), low_z);
        assert_eq!(faces(3), high_x | low_z);
    }

    #[test]
    fn the_meshing_shader_is_valid() {
        crate::render::assert_valid_wgsl(MESH_WGSL);
    }

    #[test]
    fn flat_ground_counts_one_quad_per_column() {
        // Solid below grid y index PAD + 10.5: one horizontal sheet.
        let mut samples = Vec::new();
        for z in 0..GRID {
            for y in 0..GRID {
                for _x in 0..GRID {
                    let _ = z;
                    samples.push((PAD + 10 - y) as f32 + 0.5);
                }
            }
        }
        let (verts, indices, cells) = count_surface(&samples, 0, 1.0);
        let n = CHUNK as u32;
        // Vertices for cells -1..32 in x and z, quads for edges 0..32.
        assert_eq!(verts, (n + 1) * (n + 1));
        assert_eq!(indices, n * n * 6);
        let (lo, hi) = cells.unwrap();
        assert_eq!((lo.y, hi.y), (10, 10));
        // Past a seam on +x: two columns more, and the sheet's end turned
        // down into the land, four cells deep.
        let (_, wider, _) = count_surface(&samples, 2, 1.0);
        assert_eq!(wider, (n + 2 + 4) * n * 6);
    }
}
