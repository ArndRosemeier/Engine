//! Occlusion culling: skip meshes hidden behind other things.
//!
//! The frustum test keeps everything inside the camera's view, so a street
//! wall still lets every block behind it through, a kilometre deep. This pass
//! drops those draws on the GPU, in two phases per frame:
//!
//! 1. The depth prepass draws the meshes that were visible a few frames ago
//!    (and everything that is never tested: land, terrain, characters).
//! 2. A depth pyramid ("Hi-Z", each level keeping the farthest depth of four
//!    texels below) is built from that depth. A compute pass projects every
//!    candidate's box onto the screen and compares its nearest point with the
//!    farthest depth under it. It writes one indirect draw per candidate:
//!    instance count `n` when any part may show, 0 when it is hidden.
//! 3. The prepass then draws the candidates that were not in phase 1 through
//!    those draws, and the main pass draws every candidate through them.
//!
//! Why nothing pops: the pyramid holds only depths of things really drawn
//! this frame with this frame's camera, and a mesh is dropped only when its
//! whole box lies behind them. Last frame's visibility only chooses what goes
//! into phase 1, so a stale answer costs speed, never a missing mesh. That
//! answer comes back through a small ring of read buffers that are mapped
//! without waiting; when none is free that frame simply reads nothing back.

use super::frustum::Aabb;
use super::instance_cull::{DrawIndexedArgs, INDIRECT_STRIDE};
use crate::world::EntityId;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const GROUP: u32 = 64;
/// Maximum Hi-Z mip levels generated per LDS compute dispatch (WebGPU core
/// limit is 4 storage textures per stage).
const PYRAMID_MIPS_PER_PASS: usize = 4;
/// Two draws per candidate: its opaque range, then its translucent range.
pub const ARGS_PER_CANDIDATE: u64 = 2;
/// Then three packed regions of one draw per candidate: every shown draw,
/// phase 1 (seen last frame) and phase 2 (shown, not drawn in phase 1).
const ARGS_ROWS: u64 = ARGS_PER_CANDIDATE + 3;
/// A box must lie this far (relative depth) behind the pyramid to be dropped,
/// so rounding in the depth buffer can never hide a mesh standing right at a wall.
const DEPTH_MARGIN: f32 = 1.0 - 1.0 / 2048.0;
const READBACK_RING: usize = 3;

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const MAPPED: u8 = 2;

/// One mesh to test, as the cull shader reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Candidate {
    lo: [f32; 3],
    opaque_index_count: u32,
    hi: [f32; 3],
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

impl From<&CandidateMesh> for Candidate {
    fn from(c: &CandidateMesh) -> Self {
        Self {
            lo: c.aabb.min.into(),
            opaque_index_count: c.opaque_index_count,
            hi: c.aabb.max.into(),
            index_count: c.index_count,
            instance_count: c.instance_count,
            first_index: c.first_index,
            base_vertex: c.base_vertex,
            first_instance: c.first_instance,
        }
    }
}

/// One mesh to test: its box, index counts, instances and where its
/// indices and vertices start in the shared geometry arena.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CandidateMesh {
    pub id: EntityId,
    pub aabb: Aabb,
    pub opaque_index_count: u32,
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    /// Its first slot in the instance arena page, for the packed draws.
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CullParams {
    view_proj: [[f32; 4]; 4],
    screen: [f32; 2],
    levels: u32,
    count: u32,
    margin: f32,
    /// 0: frustum only (no pyramid test).
    occlude: u32,
    /// Rows the args buffer has room for (its regions start at multiples).
    capacity: u32,
    /// 1: the GPU scene's packed regions are compacted per group (see
    /// `put` in the shader); 0: one row per candidate.
    compact: u32,
}

/// Uniforms for one multi-mip Hi-Z downsample dispatch (producing 1..=4 mips
/// per pass using workgroup shared memory).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PyramidPassParams {
    src_size: [u32; 2],
    /// Number of mips produced by this dispatch (1..=4).
    mips: u32,
    /// 1 for the first chunk reading full-res depth (level 0 is ceil(src/2),
    /// so 2x2 already covers every pixel); 0 for subsequent mip chunks.
    is_first: u32,
    /// Sizes of dst0 (xy) and dst1 (zw).
    dst01: [u32; 4],
    /// Sizes of dst2 (xy) and dst3 (zw).
    dst23: [u32; 4],
    /// xy: dispatched workgroup count, z: tile0 (`1 << (mips - 1)`), w: unused.
    dispatch: [u32; 4],
}

/// Shared multi-mip LDS Hi-Z pyramid compute shader body.
/// Each 8x8 workgroup covers an interior tile of `tile0 x tile0` texels of
/// `dst0` (`tile0 = 1 << (mips - 1)`, up to 8x8 -> 4x4 -> 2x2 -> 1x1). On odd
/// dimensions the last workgroup along X or Y absorbs the remainder (at most
/// 15x15 in `dst0`, 7x7 in `dst1`, 3x3 in `dst2`), keeping every dependency
/// inside LDS for bit-exact parity with per-mip reduction.
const PYRAMID_MULTI_WGSL: &str = r#"
struct PyramidParams {
    src_size: vec2<u32>,
    mips: u32,
    is_first: u32,
    dst01: vec4<u32>,
    dst23: vec4<u32>,
    dispatch: vec4<u32>,
};

@group(0) @binding(0) var<uniform> p: PyramidParams;
@group(0) @binding(1) var src_tex: SRC_TYPE;
@group(0) @binding(2) var dst0: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var dst1: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var dst2: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var dst3: texture_storage_2d<r32float, write>;

var<workgroup> lds0: array<f32, 256>;
var<workgroup> lds1: array<f32, 64>;

@compute @workgroup_size(8, 8)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let s0 = p.dst01.xy;
    let tile0 = p.dispatch.z;
    let base0 = wg.xy * tile0;
    let is_last = wg.xy + vec2<u32>(1u) == p.dispatch.xy;
    let end0 = select(base0 + vec2<u32>(tile0), s0, is_last);
    let count0 = end0 - base0;
    let src_last = vec2<i32>(p.src_size) - vec2<i32>(1);

    for (var ly = lid.y; ly < count0.y; ly += 8u) {
        for (var lx = lid.x; lx < count0.x; lx += 8u) {
            let g = base0 + vec2<u32>(lx, ly);
            let reach = vec2<i32>(
                select(1, 2, p.is_first == 0u && g.x + 1u == s0.x && (p.src_size.x & 1u) == 1u),
                select(1, 2, p.is_first == 0u && g.y + 1u == s0.y && (p.src_size.y & 1u) == 1u),
            );
            // Depth is reversed (near 1, far 0): the farthest is the smallest.
            var far = 1.0;
            for (var dy = 0; dy <= reach.y; dy++) {
                for (var dx = 0; dx <= reach.x; dx++) {
                    let sp = min(vec2<i32>(g) * 2 + vec2<i32>(dx, dy), src_last);
                    SAMPLE_SRC
                }
            }
            lds0[ly * 16u + lx] = far;
            textureStore(dst0, vec2<i32>(g), vec4<f32>(far, 0.0, 0.0, 0.0));
        }
    }
    workgroupBarrier();

    if p.mips > 1u {
        let s1 = p.dst01.zw;
        let tile1 = tile0 >> 1u;
        let base1 = wg.xy * tile1;
        let end1 = select(base1 + vec2<u32>(tile1), s1, is_last);
        let count1 = end1 - base1;
        if lid.x < count1.x && lid.y < count1.y {
            let g = base1 + lid.xy;
            let rx = select(1u, 2u, g.x + 1u == s1.x && (s0.x & 1u) == 1u);
            let ry = select(1u, 2u, g.y + 1u == s1.y && (s0.y & 1u) == 1u);
            var far = 1.0;
            for (var dy = 0u; dy <= ry; dy++) {
                let sy = min(lid.y * 2u + dy, count0.y - 1u);
                for (var dx = 0u; dx <= rx; dx++) {
                    let sx = min(lid.x * 2u + dx, count0.x - 1u);
                    far = min(far, lds0[sy * 16u + sx]);
                }
            }
            lds1[lid.y * 8u + lid.x] = far;
            textureStore(dst1, vec2<i32>(g), vec4<f32>(far, 0.0, 0.0, 0.0));
        }
        workgroupBarrier();

        if p.mips > 2u {
            let s2 = p.dst23.xy;
            let tile2 = tile1 >> 1u;
            let base2 = wg.xy * tile2;
            let end2 = select(base2 + vec2<u32>(tile2), s2, is_last);
            let count2 = end2 - base2;
            if lid.x < count2.x && lid.y < count2.y {
                let g = base2 + lid.xy;
                let rx = select(1u, 2u, g.x + 1u == s2.x && (s1.x & 1u) == 1u);
                let ry = select(1u, 2u, g.y + 1u == s2.y && (s1.y & 1u) == 1u);
                var far = 1.0;
                for (var dy = 0u; dy <= ry; dy++) {
                    let sy = min(lid.y * 2u + dy, count1.y - 1u);
                    for (var dx = 0u; dx <= rx; dx++) {
                        let sx = min(lid.x * 2u + dx, count1.x - 1u);
                        far = min(far, lds1[sy * 8u + sx]);
                    }
                }
                lds0[lid.y * 16u + lid.x] = far;
                textureStore(dst2, vec2<i32>(g), vec4<f32>(far, 0.0, 0.0, 0.0));
            }
            workgroupBarrier();

            if p.mips > 3u {
                let s3 = p.dst23.zw;
                if lid.x == 0u && lid.y == 0u {
                    let g = wg.xy;
                    let rx = select(1u, 2u, g.x + 1u == s3.x && (s2.x & 1u) == 1u);
                    let ry = select(1u, 2u, g.y + 1u == s3.y && (s2.y & 1u) == 1u);
                    var far = 1.0;
                    for (var dy = 0u; dy <= ry; dy++) {
                        let sy = min(dy, count2.y - 1u);
                        for (var dx = 0u; dx <= rx; dx++) {
                            let sx = min(dx, count2.x - 1u);
                            far = min(far, lds0[sy * 16u + sx]);
                        }
                    }
                    textureStore(dst3, vec2<i32>(g), vec4<f32>(far, 0.0, 0.0, 0.0));
                }
            }
        }
    }
}
"#;

fn pyramid_first_wgsl(multisampled: bool) -> String {
    let (src_type, sample_src) = if multisampled {
        (
            "texture_depth_multisampled_2d",
            "for (var s = 0; s < i32(textureNumSamples(src_tex)); s++) { far = min(far, textureLoad(src_tex, sp, s)); }",
        )
    } else {
        (
            "texture_depth_2d",
            "far = min(far, textureLoad(src_tex, sp, 0));",
        )
    };
    PYRAMID_MULTI_WGSL
        .replace("SRC_TYPE", src_type)
        .replace("SAMPLE_SRC", sample_src)
}

fn pyramid_down_wgsl() -> String {
    PYRAMID_MULTI_WGSL
        .replace("SRC_TYPE", "texture_2d<f32>")
        .replace(
            "SAMPLE_SRC",
            "far = min(far, textureLoad(src_tex, sp, 0).r);",
        )
}

/// The box test, shared with the per-instance cull (`instance_cull.rs`).
/// The including shader binds `params: Params` and `pyramid`.
pub(crate) const BOX_TEST_WGSL: &str = r#"
struct Params {
    view_proj: mat4x4<f32>,
    screen: vec2<f32>,
    levels: u32,
    count: u32,
    margin: f32,
    occlude: u32,
    capacity: u32,
    compact: u32,
};

fn may_show(lo: vec3<f32>, hi: vec3<f32>) -> bool {
    return box_class(lo, hi) == 1u;
}

// Same test as `box_may_show` in occlusion.rs (the CPU copy the tests run):
// 1 when the box may show, 0 when it is hidden behind the pyramid, 2 when
// it is outside the view.
fn box_class(lo: vec3<f32>, hi: vec3<f32>) -> u32 {
    var mn = vec2<f32>(1e30);
    var mx = vec2<f32>(-1e30);
    var nearest = 0.0;
    // Which of the view's six planes every corner is outside of. A box
    // wholly outside one cannot show, wherever it is: beside the camera or
    // behind it too, where the corners cannot be put on the screen.
    var outside = 63u;
    var reaches = false;
    for (var i = 0u; i < 8u; i++) {
        let corner = vec3<f32>(
            select(lo.x, hi.x, (i & 1u) != 0u),
            select(lo.y, hi.y, (i & 2u) != 0u),
            select(lo.z, hi.z, (i & 4u) != 0u),
        );
        let clip = occ.view_proj * vec4<f32>(corner, 1.0);
        var code = 0u;
        if clip.x < -clip.w { code |= 1u; }
        if clip.x > clip.w { code |= 2u; }
        if clip.y < -clip.w { code |= 4u; }
        if clip.y > clip.w { code |= 8u; }
        // Reversed depth: 0 is the far plane, w the near one.
        if clip.z < 0.0 { code |= 16u; }
        if clip.z > clip.w { code |= 32u; }
        outside &= code;
        // A corner at or behind the eye: the box reaches the camera.
        if clip.w <= 1e-5 {
            reaches = true;
            continue;
        }
        let ndc = clip.xyz / clip.w;
        mn = min(mn, ndc.xy);
        mx = max(mx, ndc.xy);
        nearest = max(nearest, ndc.z);
    }
    if outside != 0u {
        return 2u;
    }
    if reaches || nearest >= 1.0 {
        return 1u;
    }
    // Wholly beyond the far plane or beside the screen: nothing can show.
    if nearest <= 0.0 || mx.x < -1.0 || mn.x > 1.0 || mx.y < -1.0 || mn.y > 1.0 {
        return 2u;
    }
    if occ.occlude == 0u {
        return 1u;
    }
    // Pixel rectangle (y down), one pixel wider all round.
    let a = clamp(vec2<f32>(mn.x, -mx.y) * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
    let b = clamp(vec2<f32>(mx.x, -mn.y) * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
    let last_px = vec2<i32>(occ.screen) - vec2<i32>(1);
    let p0 = clamp(vec2<i32>(floor(a * occ.screen)) - vec2<i32>(1), vec2<i32>(0), last_px);
    let p1 = clamp(vec2<i32>(floor(b * occ.screen)) + vec2<i32>(1), vec2<i32>(0), last_px);
    // The level where the rectangle spans at most 4 x 4 texels. Level l
    // texels cover 2^(l+1) pixels (level 0 is half the screen).
    var level = 0u;
    loop {
        let t0 = p0 >> vec2<u32>(level + 1u);
        let t1 = p1 >> vec2<u32>(level + 1u);
        if (t1.x - t0.x <= 3 && t1.y - t0.y <= 3) || level + 1u >= occ.levels {
            break;
        }
        level += 1u;
    }
    // Level sizes from level 0 (half the screen), halved rounding down. Not
    // textureDimensions: lavapipe answers it for the next level down.
    let size0 = vec2<u32>(occ.screen) / 2u;
    let top = vec2<i32>(max(size0 >> vec2<u32>(level), vec2<u32>(1u))) - vec2<i32>(1);
    let t0 = min(p0 >> vec2<u32>(level + 1u), top);
    let t1 = min(p1 >> vec2<u32>(level + 1u), top);
    var far = 1.0;
    for (var y = t0.y; y <= t1.y; y++) {
        for (var x = t0.x; x <= t1.x; x++) {
            far = min(far, textureLoad(pyramid, vec2<i32>(x, y), i32(level)).r);
        }
    }
    return select(0u, 1u, nearest >= far * occ.margin);
}

"#;

const CULL: &str = r#"

struct Candidate {
    lo: vec3<f32>,
    opaque_index_count: u32,
    hi: vec3<f32>,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct DrawArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> occ: Params;
@group(0) @binding(1) var<storage, read> candidates: array<Candidate>;
@group(0) @binding(2) var<storage, read_write> draws: array<DrawArgs>;
@group(0) @binding(3) var<storage, read_write> visible: array<u32>;
@group(0) @binding(4) var pyramid: texture_2d<f32>;
// GPU scene: each row's multi-draw group (index, first row) and the
// per-region, per-group draw counts.
@group(0) @binding(5) var<storage, read> row_groups: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> draw_counts: array<atomic<u32>>;

fn packed(c: Candidate, n: u32) -> DrawArgs {
    return DrawArgs(c.opaque_index_count, n, c.first_index, c.base_vertex, c.first_instance);
}

// Row `i`'s draw in a packed region (0 shown, 1 phase 1, 2 phase 2): at its
// own row, or (compacted) only when it draws, after its group's other
// drawn rows, counted for `multi_draw_indexed_indirect_count`.
fn put(region: u32, i: u32, c: Candidate, n: u32) {
    let base = occ.capacity * (2u + region);
    if occ.compact == 0u {
        draws[base + i] = packed(c, n);
        return;
    }
    if n == 0u {
        return;
    }
    let g = row_groups[i];
    let at = atomicAdd(&draw_counts[region * occ.capacity + g.x], 1u);
    draws[base + g.y + at] = packed(c, n);
}

// Phase 1 of the GPU scene (before the depth prepass): draw what was seen
// last frame. Its region holds one row per candidate, after the main rows.
@compute @workgroup_size(64)
fn seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= occ.count {
        return;
    }
    let c = candidates[i];
    put(1u, i, c, select(0u, c.instance_count, visible[i] == 1u));
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= occ.count {
        return;
    }
    let c = candidates[i];
    let kind = box_class(c.lo, c.hi);
    let show = kind == 1u;
    let n = select(0u, c.instance_count, show);
    draws[2u * i] = DrawArgs(c.opaque_index_count, n, c.first_index, c.base_vertex, 0u);
    // The packed copies after both per-candidate draws, for multi-draws that
    // bind the whole instance page: every draw, then (GPU scene) phase 2,
    // the ones not drawn in phase 1.
    put(0u, i, c, n);
    put(2u, i, c, select(0u, n, visible[i] != 1u));
    draws[2u * i + 1u] = DrawArgs(
        c.index_count - c.opaque_index_count,
        n,
        c.first_index + c.opaque_index_count,
        c.base_vertex,
        0u,
    );
    visible[i] = kind;
}
"#;

/// One multi-mip LDS compute dispatch producing up to 4 mip levels.
struct PyramidStep {
    bind: wgpu::BindGroup,
    workgroups: (u32, u32),
    is_first: bool,
}

/// The depth pyramid for one screen size.
struct Pyramid {
    texture: wgpu::Texture,
    full_view: wgpu::TextureView,
    sizes: Vec<(u32, u32)>,
    steps: Vec<PyramidStep>,
}

struct Readback {
    buffer: wgpu::Buffer,
    capacity: usize,
    /// The candidates in row order; empty when only counting (GPU scene).
    ids: Vec<EntityId>,
    /// Each row's triangles (index count over 3 times instances): the share
    /// hidden is weighed by what drawing them costs.
    tris: Vec<u32>,
    rows: usize,
    /// Frame number the answer belongs to: the newest mapped one wins.
    frame: u64,
    state: Arc<AtomicU8>,
}

/// What this frame's occlusion pass set up, for the draws that follow.
pub struct OcclusionFrame {
    /// Draw arguments, [`ARGS_PER_CANDIDATE`] per candidate.
    pub args: wgpu::Buffer,
    /// Candidate -> its index in `args`.
    pub slots: Arc<HashMap<EntityId, u32>>,
    /// Candidates the prepass draws in phase 1 (seen lately).
    pub first: HashSet<EntityId>,
    /// Candidates `args` has room for.
    pub capacity: u32,
    /// GPU scene with compacted regions: each group's draw count per
    /// region (see [`Self::count_offset`]).
    pub draw_counts: Option<wgpu::Buffer>,
}

impl OcclusionFrame {
    /// Byte offset of a candidate's opaque (0) or translucent (`INDIRECT_STRIDE`) draw.
    pub fn offset(slot: u32, range_offset: u64) -> u64 {
        u64::from(slot) * ARGS_PER_CANDIDATE * INDIRECT_STRIDE + range_offset
    }

    /// Byte offset of a candidate's opaque draw in the packed rows: one
    /// draw per candidate, tightly packed in slot order, with the instances
    /// at their place in the arena page (for `multi_draw_indexed_indirect`).
    pub fn packed_offset(&self, slot: u32) -> u64 {
        self.region_offset(ArgsRegion::Shown, slot)
    }

    /// Byte offset of group `group`'s draw count in a compacted region.
    pub fn count_offset(&self, region: ArgsRegion, group: u32) -> u64 {
        let r = match region {
            ArgsRegion::Shown => 0,
            ArgsRegion::Phase1 => 1,
            ArgsRegion::Phase2 => 2,
        };
        (u64::from(self.capacity) * r + u64::from(group)) * 4
    }

    /// Byte offset of a candidate's row in one of the packed regions.
    pub fn region_offset(&self, region: ArgsRegion, slot: u32) -> u64 {
        let base = match region {
            ArgsRegion::Shown => ARGS_PER_CANDIDATE,
            ArgsRegion::Phase1 => ARGS_PER_CANDIDATE + 1,
            ArgsRegion::Phase2 => ARGS_PER_CANDIDATE + 2,
        };
        (u64::from(self.capacity) * base + u64::from(slot)) * INDIRECT_STRIDE
    }
}

/// The packed draw regions (one row per candidate, instances at their place
/// in the arena page).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgsRegion {
    /// Every candidate that may show (frustum, and the pyramid when culling).
    Shown,
    /// GPU scene phase 1: the candidates seen last frame.
    Phase1,
    /// GPU scene phase 2: shown now but not drawn in phase 1.
    Phase2,
}

/// Fewer opaque meshes in view than this: nothing worth testing.
const AUTO_MIN_CANDIDATES: usize = 32;
/// Frames a try lasts (and between re-checks while on).
const AUTO_WINDOW: u32 = 30;
/// The first frames of a try are skipped: their answers come back late.
const AUTO_SETTLE: u32 = 4;
/// Kept on while at least this share of the tested meshes' triangles is hidden.
const AUTO_KEEP_SHARE: f32 = 0.15;
/// Frames before the first retry after a try that didn't pay; doubles up to
/// `AUTO_MAX_WAIT` with every try that doesn't.
const AUTO_FIRST_WAIT: u32 = 120;
const AUTO_MAX_WAIT: u32 = 1920;

/// Chooses, frame by frame, whether `OcclusionMode::Auto` culls: it tries,
/// measures the share of tested meshes found hidden, and keeps culling only
/// while that share is worth the test.
#[derive(Debug, Clone, Default)]
pub(crate) struct OcclusionAuto {
    active: bool,
    /// Frames in the current state.
    frames: u32,
    /// Frames to wait (off) before the next try.
    wait: u32,
    tested: u64,
    hidden: u64,
}

impl OcclusionAuto {
    /// Whether to cull this frame. `candidates` is how many opaque meshes
    /// the last frame drew; `counts` the newest answer read back.
    pub(crate) fn decide(&mut self, candidates: usize, counts: OcclusionCounts) -> bool {
        if candidates < AUTO_MIN_CANDIDATES {
            // Nothing to gain; try as soon as there is.
            *self = Self {
                wait: self.wait,
                ..Self::default()
            };
            return false;
        }
        self.frames += 1;
        if !self.active {
            if self.frames > self.wait {
                self.active = true;
                self.frames = 0;
                self.tested = 0;
                self.hidden = 0;
            }
            return self.active;
        }
        // Weighed by triangles: a town's few big house meshes hidden behind
        // the near houses are worth more than many small props in view
        // (Oakhaven market: counted by meshes the test never stayed on, yet
        // forcing it on saved 1.3 ms of meshes on an RTX 5070 at 4K).
        if self.frames > AUTO_SETTLE {
            self.tested += counts.tris_tested;
            self.hidden += counts.tris_hidden;
        }
        if self.frames >= AUTO_WINDOW {
            let share = if self.tested == 0 {
                0.0
            } else {
                self.hidden as f32 / self.tested as f32
            };
            self.frames = 0;
            self.tested = 0;
            self.hidden = 0;
            if share < AUTO_KEEP_SHARE {
                self.active = false;
                self.wait = if self.wait == 0 {
                    AUTO_FIRST_WAIT
                } else {
                    (self.wait * 2).min(AUTO_MAX_WAIT)
                };
            } else {
                self.wait = 0;
            }
        }
        self.active
    }
}

/// Numbers from the newest read-back frame, for frame stats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OcclusionCounts {
    pub tested: u32,
    pub hidden: u32,
    /// The same weighed by triangles (see [`OcclusionAuto::decide`]).
    pub tris_tested: u64,
    pub tris_hidden: u64,
}

pub struct Occlusion {
    first_layout: wgpu::BindGroupLayout,
    down_layout: wgpu::BindGroupLayout,
    cull_layout: wgpu::BindGroupLayout,
    first_pipeline: wgpu::ComputePipeline,
    down_pipeline: wgpu::ComputePipeline,
    cull_pipeline: wgpu::ComputePipeline,
    seed_pipeline: wgpu::ComputePipeline,
    /// Three distinct 1x1 R32Float storage views for unused mip slots in the
    /// final dispatch when fewer than 4 mips remain (avoids subresource aliasing).
    dummy_dst: [wgpu::TextureView; 3],
    params: wgpu::Buffer,
    candidates: wgpu::Buffer,
    args: wgpu::Buffer,
    visible: wgpu::Buffer,
    /// GPU scene: each row's (group, first row of its group).
    row_groups: wgpu::Buffer,
    /// GPU scene: draws per region and group, when compacting.
    draw_counts: wgpu::Buffer,
    /// GPU scene: compact the packed regions (draw-count multi-draws).
    pub compact: bool,
    /// GPU scene: the rows as last written (for `ENGINE_OCCLUSION_CHECK`).
    resident: Vec<Candidate>,
    capacity: usize,
    cull_bind: Option<wgpu::BindGroup>,
    pyramid: Option<Pyramid>,
    ring: Vec<Readback>,
    /// Candidates seen in the newest read-back frame.
    seen: HashSet<EntityId>,
    /// The ring slot this frame copied its answer into, mapped after submit.
    pending: Option<usize>,
    counts: OcclusionCounts,
    scratch: Vec<Candidate>,
    frame: u64,
    seen_frame: u64,
    /// `ENGINE_OCCLUSION_CHECK=1`: what to compare after this frame.
    check: Option<Check>,
}

/// One frame's GPU answer, read back in full and compared with the CPU copy
/// of the test (a self-check for drivers, like the renderer audit).
struct Check {
    view_proj: Mat4,
    boxes: Vec<Aabb>,
    levels: Vec<(u32, u32, u32, wgpu::Buffer)>,
    visible: wgpu::Buffer,
}

fn check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ENGINE_OCCLUSION_CHECK").is_ok_and(|v| v == "1"))
}

/// Compute the uniform parameters for one multi-mip pyramid dispatch starting at
/// mip `base` (`base == 0` reads the full-res depth buffer of size `src_size`).
fn pyramid_step_params(
    src_size: (u32, u32),
    sizes: &[(u32, u32)],
    base: usize,
) -> PyramidPassParams {
    let mips = (sizes.len() - base).min(PYRAMID_MIPS_PER_PASS);
    let tile0 = 1u32 << (mips - 1);
    let size_at = |k: usize| sizes.get(base + k).copied().unwrap_or((1, 1));
    let s0 = size_at(0);
    let s1 = size_at(1);
    let s2 = size_at(2);
    let s3 = size_at(3);
    let last = size_at(mips - 1);
    PyramidPassParams {
        src_size: [src_size.0, src_size.1],
        mips: mips as u32,
        is_first: u32::from(base == 0),
        dst01: [s0.0, s0.1, s1.0, s1.1],
        dst23: [s2.0, s2.1, s3.0, s3.1],
        dispatch: [last.0, last.1, tile0, 0],
    }
}

impl Occlusion {
    pub fn new(device: &wgpu::Device, samples: u32) -> Self {
        let multisampled = samples > 1;
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(
                    std::mem::size_of::<PyramidPassParams>() as u64
                ),
            },
            count: None,
        };
        let storage_out = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::R32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let first_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("occlusion-pyramid-first"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
                storage_out(2),
                storage_out(3),
                storage_out(4),
                storage_out(5),
            ],
        });
        let down_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("occlusion-pyramid-down"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_out(2),
                storage_out(3),
                storage_out(4),
                storage_out(5),
            ],
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("occlusion-cull"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<CullParams>() as u64
                        ),
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(5, true),
                storage(6, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let first_src = pyramid_first_wgsl(multisampled);
        let down_src = pyramid_down_wgsl();
        let pipeline = |label: &str, layout: &wgpu::BindGroupLayout, src: &str, entry: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let first_pipeline = pipeline("occlusion-pyramid-first", &first_layout, &first_src, "main");
        let down_pipeline = pipeline("occlusion-pyramid-down", &down_layout, &down_src, "main");
        let cull_src = format!("{BOX_TEST_WGSL}{CULL}");
        let cull_pipeline = pipeline("occlusion-cull", &cull_layout, &cull_src, "cull");
        let seed_pipeline = pipeline("occlusion-seed", &cull_layout, &cull_src, "seed");
        let dummy_dst = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("occlusion-pyramid-dummy"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("occlusion-params"),
            size: std::mem::size_of::<CullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let RowBuffers {
            candidates,
            args,
            visible,
            row_groups,
            draw_counts,
        } = candidate_buffers(device, 1);
        Self {
            first_layout,
            down_layout,
            cull_layout,
            first_pipeline,
            down_pipeline,
            cull_pipeline,
            seed_pipeline,
            dummy_dst,
            params,
            candidates,
            args,
            visible,
            row_groups,
            draw_counts,
            compact: false,
            resident: Vec::new(),
            capacity: 1,
            cull_bind: None,
            pyramid: None,
            ring: Vec::new(),
            seen: HashSet::new(),
            pending: None,
            counts: OcclusionCounts::default(),
            scratch: Vec::new(),
            frame: 0,
            seen_frame: 0,
            check: None,
        }
    }

    /// Follow the scene depth texture (new size, new texture).
    pub fn resize(&mut self, device: &wgpu::Device, depth: &wgpu::Texture) {
        let (width, height) = (depth.width().max(1), depth.height().max(1));
        let sizes = pyramid_sizes(width, height);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("occlusion-pyramid"),
            size: wgpu::Extent3d {
                width: sizes[0].0,
                height: sizes[0].1,
                depth_or_array_layers: 1,
            },
            mip_level_count: sizes.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let level_views: Vec<wgpu::TextureView> = (0..sizes.len() as u32)
            .map(|l| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("occlusion-pyramid-level"),
                    base_mip_level: l,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor {
            label: Some("occlusion-depth"),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let mut steps = Vec::with_capacity(sizes.len().div_ceil(PYRAMID_MIPS_PER_PASS));
        let mut base = 0usize;
        while base < sizes.len() {
            let is_first = base == 0;
            let src_size = if is_first {
                (width, height)
            } else {
                sizes[base - 1]
            };
            let pass_params = pyramid_step_params(src_size, &sizes, base);
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("occlusion-pyramid-params"),
                contents: bytemuck::bytes_of(&pass_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let src_view = if is_first {
                &depth_view
            } else {
                &level_views[base - 1]
            };
            let dst = |k: usize| -> &wgpu::TextureView {
                level_views
                    .get(base + k)
                    .unwrap_or_else(|| &self.dummy_dst[k - 1])
            };
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if is_first {
                    "occlusion-pyramid-first"
                } else {
                    "occlusion-pyramid-down"
                }),
                layout: if is_first {
                    &self.first_layout
                } else {
                    &self.down_layout
                },
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(dst(0)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(dst(1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(dst(2)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(dst(3)),
                    },
                ],
            });
            steps.push(PyramidStep {
                bind,
                workgroups: (pass_params.dispatch[0], pass_params.dispatch[1]),
                is_first,
            });
            base += pass_params.mips as usize;
        }
        let full_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.pyramid = Some(Pyramid {
            texture,
            full_view,
            sizes,
            steps,
        });
        self.cull_bind = None;
    }

    /// Take in the newest finished read-back (never waits for the GPU).
    pub fn collect(&mut self, device: &wgpu::Device) {
        device
            .poll(wgpu::PollType::Poll)
            .expect("occlusion read-back poll failed");
        for entry in &mut self.ring {
            if entry.state.load(Ordering::Acquire) != MAPPED {
                continue;
            }
            if entry.frame > self.seen_frame {
                self.seen_frame = entry.frame;
                let mapped = entry.buffer.slice(..).get_mapped_range();
                let flags: &[u32] = &bytemuck::cast_slice(&mapped)[..entry.rows];
                self.seen.clear();
                for (id, flag) in entry.ids.iter().zip(flags) {
                    if *flag == 1 {
                        self.seen.insert(*id);
                    }
                }
                // Outside the view (2) is not the pyramid's doing.
                let count = |want: u32| flags.iter().filter(|f| **f == want).count() as u32;
                let hidden = count(0);
                let (mut tris_tested, mut tris_hidden) = (0u64, 0u64);
                for (flag, tris) in flags.iter().zip(&entry.tris) {
                    if *flag <= 1 {
                        tris_tested += u64::from(*tris);
                        if *flag == 0 {
                            tris_hidden += u64::from(*tris);
                        }
                    }
                }
                self.counts = OcclusionCounts {
                    tested: hidden + count(1),
                    hidden,
                    tris_tested,
                    tris_hidden,
                };
            }
            entry.buffer.unmap();
            entry.state.store(IDLE, Ordering::Release);
        }
    }

    /// The test's uniform (written by [`Self::encode`]) and the pyramid, for
    /// the per-instance cull.
    pub fn test_resources(&self) -> (&wgpu::Buffer, &wgpu::TextureView) {
        let pyramid = self
            .pyramid
            .as_ref()
            .expect("occlusion pyramid follows the depth texture from the start");
        (&self.params, &pyramid.full_view)
    }

    pub fn counts(&self) -> OcclusionCounts {
        self.counts
    }

    /// Upload this frame's candidates (id, box, opaque and total index
    /// counts, instance count) and return the frame's draw set-up.
    pub fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        candidates: &[CandidateMesh],
    ) -> OcclusionFrame {
        if candidates.len() > self.capacity {
            self.capacity = candidates
                .len()
                .checked_next_power_of_two()
                .expect("occlusion candidate capacity overflow");
            self.set_buffers(candidate_buffers(device, self.capacity));
            self.cull_bind = None;
        }
        self.scratch.clear();
        let mut slots = HashMap::with_capacity(candidates.len());
        let mut first = HashSet::new();
        for (i, c) in candidates.iter().enumerate() {
            let id = c.id;
            self.scratch.push(Candidate::from(c));
            slots.insert(id, u32::try_from(i).expect("candidate index exceeds u32"));
            if self.seen.contains(&id) {
                first.insert(id);
            }
        }
        if !self.scratch.is_empty() {
            queue.write_buffer(&self.candidates, 0, bytemuck::cast_slice(&self.scratch));
        }
        OcclusionFrame {
            args: self.args.clone(),
            slots: Arc::new(slots),
            first,
            capacity: u32::try_from(self.capacity).expect("candidate capacity exceeds u32"),
            draw_counts: None,
        }
    }

    /// Build the pyramid from the phase-1 depth and test every candidate.
    /// `ids` is the candidate order given to [`Self::begin`].
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: Mat4,
        ids: &[EntityId],
    ) {
        self.encode_pyramid(encoder);
        self.encode_cull(
            device,
            queue,
            encoder,
            view_proj,
            ids,
            ids.len(),
            true,
            false,
        );
    }

    fn encode_pyramid(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let pyramid = self
            .pyramid
            .as_ref()
            .expect("occlusion pyramid follows the depth texture from the start");
        for step in &pyramid.steps {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("occlusion-pyramid"),
                timestamp_writes: None,
            });
            pass.set_pipeline(if step.is_first {
                &self.first_pipeline
            } else {
                &self.down_pipeline
            });
            pass.set_bind_group(0, &step.bind, &[]);
            pass.dispatch_workgroups(step.workgroups.0, step.workgroups.1, 1);
        }
    }

    fn write_params(
        &self,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        rows: usize,
        occlude: bool,
        compact: bool,
    ) {
        let pyramid = self
            .pyramid
            .as_ref()
            .expect("occlusion pyramid follows the depth texture from the start");
        let count = u32::try_from(rows).expect("candidate count exceeds u32");
        let params = CullParams {
            view_proj: view_proj.to_cols_array_2d(),
            screen: [
                (pyramid.sizes[0].0 * 2) as f32,
                (pyramid.sizes[0].1 * 2) as f32,
            ],
            levels: pyramid.sizes.len() as u32,
            count,
            margin: DEPTH_MARGIN,
            occlude: u32::from(occlude),
            capacity: u32::try_from(self.capacity).expect("candidate capacity exceeds u32"),
            compact: u32::from(compact),
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    fn set_buffers(&mut self, b: RowBuffers) {
        self.candidates = b.candidates;
        self.args = b.args;
        self.visible = b.visible;
        self.row_groups = b.row_groups;
        self.draw_counts = b.draw_counts;
        self.cull_bind = None;
    }

    /// GPU scene: each row's multi-draw group and that group's first row.
    pub fn write_row_groups(&self, queue: &wgpu::Queue, groups: &[[u32; 2]]) {
        self.write_row_groups_at(queue, 0, groups);
    }

    /// [`Self::write_row_groups`] for the rows from `start`.
    pub fn write_row_groups_at(&self, queue: &wgpu::Queue, start: usize, groups: &[[u32; 2]]) {
        if !groups.is_empty() {
            queue.write_buffer(
                &self.row_groups,
                start as u64 * 8,
                bytemuck::cast_slice(groups),
            );
        }
    }

    /// Whether `rows` rows fit without new buffers (see [`Self::reserve_rows`]).
    pub fn fits(&self, rows: usize) -> bool {
        rows <= self.capacity
    }

    fn ensure_cull_bind(&mut self, device: &wgpu::Device) {
        let pyramid = self
            .pyramid
            .as_ref()
            .expect("occlusion pyramid follows the depth texture from the start");
        if self.cull_bind.is_none() {
            self.cull_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("occlusion-cull"),
                layout: &self.cull_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.candidates.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.args.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.visible.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&pyramid.full_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.row_groups.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.draw_counts.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    /// Test `rows` candidates (frustum, and the pyramid when `occlude`) and
    /// write their draws; read the answer back (`ids` empty: counts only).
    #[allow(clippy::too_many_arguments)]
    fn encode_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: Mat4,
        ids: &[EntityId],
        rows: usize,
        occlude: bool,
        scene: bool,
    ) {
        let compact = scene && self.compact;
        self.write_params(queue, view_proj, rows, occlude, compact);
        // Written even with no candidates: the instance cull reads it too.
        if rows == 0 {
            return;
        }
        self.ensure_cull_bind(device);
        if compact && !occlude {
            // No seed pass ran this frame to clear the counts.
            encoder.clear_buffer(&self.draw_counts, 0, None);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("occlusion-cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.cull_pipeline);
        pass.set_bind_group(0, self.cull_bind.as_ref(), &[]);
        pass.dispatch_workgroups((rows as u32).div_ceil(GROUP), 1, 1);
        drop(pass);
        // Without the pyramid nothing is learnt about hiding (and nobody
        // collects the answer).
        if occlude {
            if check_enabled() {
                self.copy_check(device, encoder, view_proj, rows, scene);
            }
            self.copy_answer(device, encoder, ids, rows, scene);
        }
    }

    /// GPU scene: make room for `rows` candidates. True when the buffers
    /// were made anew (every row and its visibility must be written again).
    pub fn reserve_rows(&mut self, device: &wgpu::Device, rows: usize) -> bool {
        if rows <= self.capacity {
            return false;
        }
        self.capacity = rows
            .checked_next_power_of_two()
            .expect("occlusion candidate capacity overflow");
        self.set_buffers(candidate_buffers(device, self.capacity));
        self.cull_bind = None;
        true
    }

    /// GPU scene: write candidate rows from `start`, and mark them seen so
    /// the next phase 1 draws them (their old answers belong to other rows).
    pub fn write_rows(
        &mut self,
        queue: &wgpu::Queue,
        start: usize,
        rows: &[CandidateMesh],
        reset_seen: bool,
    ) {
        if rows.is_empty() {
            return;
        }
        let end = start + rows.len();
        if self.resident.len() < end {
            self.resident.resize(end, Candidate::zeroed());
        }
        for (to, row) in self.resident[start..end].iter_mut().zip(rows) {
            *to = Candidate::from(row);
        }
        let stride = std::mem::size_of::<Candidate>() as u64;
        queue.write_buffer(
            &self.candidates,
            start as u64 * stride,
            bytemuck::cast_slice(&self.resident[start..end]),
        );
        if reset_seen {
            let ones = vec![1u32; rows.len()];
            queue.write_buffer(&self.visible, start as u64 * 4, bytemuck::cast_slice(&ones));
        }
    }

    /// GPU scene: this frame's draw set-up over the resident rows.
    pub fn scene_frame(&self, slots: Arc<HashMap<EntityId, u32>>) -> OcclusionFrame {
        OcclusionFrame {
            args: self.args.clone(),
            slots,
            first: HashSet::new(),
            capacity: u32::try_from(self.capacity).expect("candidate capacity exceeds u32"),
            draw_counts: self.compact.then(|| self.draw_counts.clone()),
        }
    }

    /// GPU scene phase 1: write the draws of the rows seen last frame
    /// (before the depth prepass).
    pub fn encode_seed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: Mat4,
        rows: usize,
    ) {
        self.write_params(queue, view_proj, rows, true, self.compact);
        if rows == 0 {
            return;
        }
        self.ensure_cull_bind(device);
        if self.compact {
            encoder.clear_buffer(&self.draw_counts, 0, None);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("occlusion-seed"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.seed_pipeline);
        pass.set_bind_group(0, self.cull_bind.as_ref(), &[]);
        pass.dispatch_workgroups((rows as u32).div_ceil(GROUP), 1, 1);
    }

    /// GPU scene: test every resident row and write its draws; with
    /// `occlude` after building the pyramid from the phase-1 depth, else
    /// against the view only.
    pub fn encode_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: Mat4,
        rows: usize,
        occlude: bool,
    ) {
        if occlude {
            self.encode_pyramid(encoder);
        }
        self.encode_cull(device, queue, encoder, view_proj, &[], rows, occlude, true);
    }

    fn copy_check(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: Mat4,
        count: usize,
        scene: bool,
    ) {
        let pyramid = self.pyramid.as_ref().expect("pyramid exists");
        let mut levels = Vec::new();
        for (l, &(w, h)) in pyramid.sizes.iter().enumerate() {
            let row = (w * 4).div_ceil(256) * 256;
            let buffer = read_buffer(device, (row * h / 4) as usize);
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &pyramid.texture,
                    mip_level: l as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            levels.push((w, h, row, buffer));
        }
        let visible = read_buffer(device, count);
        encoder.copy_buffer_to_buffer(&self.visible, 0, &visible, 0, flag_bytes(count));
        let rows = if scene {
            &self.resident[..count]
        } else {
            &self.scratch[..]
        };
        let boxes = rows
            .iter()
            .map(|c| Aabb {
                min: c.lo.into(),
                max: c.hi.into(),
            })
            .collect();
        self.check = Some(Check {
            view_proj,
            boxes,
            levels,
            visible,
        });
    }

    /// Compare the GPU's answers with the CPU copy (waits for the GPU).
    fn run_check(&mut self, device: &wgpu::Device) {
        let Some(check) = self.check.take() else {
            return;
        };
        let read = |buffer: &wgpu::Buffer| -> Vec<u8> {
            let slice = buffer.slice(..);
            slice.map_async(wgpu::MapMode::Read, |r| r.expect("check map failed"));
            device
                .poll(wgpu::PollType::Wait)
                .expect("check poll failed");
            let bytes = slice.get_mapped_range().to_vec();
            buffer.unmap();
            bytes
        };
        let levels = check
            .levels
            .iter()
            .map(|(w, h, row, buffer)| {
                let bytes = read(buffer);
                let mut texels = Vec::with_capacity((w * h) as usize);
                for y in 0..*h {
                    let start = (y * row) as usize;
                    let line: &[f32] =
                        bytemuck::cast_slice(&bytes[start..start + (*w * 4) as usize]);
                    texels.extend_from_slice(line);
                }
                (*w, *h, texels)
            })
            .collect();
        let cpu = CpuPyramid { levels };
        let flags: Vec<u32> = bytemuck::cast_slice(&read(&check.visible)).to_vec();
        let mut wrong = 0;
        for (i, aabb) in check.boxes.iter().enumerate() {
            let want = cpu.box_may_show(check.view_proj, *aabb);
            if want != (flags[i] == 1) {
                wrong += 1;
                if wrong <= 5 {
                    eprintln!(
                        "[engine] occlusion check: candidate {i} box {aabb:?} gpu={} cpu={want}",
                        flags[i]
                    );
                }
            }
        }
        let hidden = flags
            .iter()
            .take(check.boxes.len())
            .filter(|f| **f == 0)
            .count();
        eprintln!(
            "[engine] occlusion check: {} candidates, {hidden} hidden, {wrong} differ from the CPU test",
            check.boxes.len()
        );
    }

    fn copy_answer(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        ids: &[EntityId],
        rows: usize,
        scene: bool,
    ) {
        let slot = match self
            .ring
            .iter()
            .position(|e| e.state.load(Ordering::Acquire) == IDLE)
        {
            Some(slot) => slot,
            None if self.ring.len() < READBACK_RING => {
                self.ring.push(Readback {
                    buffer: read_buffer(device, rows),
                    capacity: rows,
                    ids: Vec::new(),
                    tris: Vec::new(),
                    rows: 0,
                    frame: 0,
                    state: Arc::new(AtomicU8::new(IDLE)),
                });
                self.ring.len() - 1
            }
            // Every read buffer is still on its way back: skip this frame's.
            None => return,
        };
        let entry = &mut self.ring[slot];
        if entry.capacity < rows {
            let capacity = rows
                .checked_next_power_of_two()
                .expect("occlusion read-back capacity overflow");
            entry.buffer = read_buffer(device, capacity);
            entry.capacity = capacity;
        }
        self.frame += 1;
        entry.frame = self.frame;
        entry.ids.clear();
        entry.ids.extend_from_slice(ids);
        let source = if scene {
            &self.resident[..rows.min(self.resident.len())]
        } else {
            &self.scratch[..rows.min(self.scratch.len())]
        };
        entry.tris.clear();
        entry.tris.extend(
            source
                .iter()
                .map(|c| c.index_count / 3 * c.instance_count.max(1)),
        );
        entry.rows = rows;
        encoder.copy_buffer_to_buffer(&self.visible, 0, &entry.buffer, 0, flag_bytes(rows));
        self.pending = Some(slot);
    }

    /// Start mapping this frame's answer. Call after the frame is submitted.
    pub fn after_submit(&mut self, device: &wgpu::Device) {
        self.run_check(device);
        let Some(slot) = self.pending.take() else {
            return;
        };
        let entry = &self.ring[slot];
        entry.state.store(MAPPING, Ordering::Release);
        let state = entry.state.clone();
        let bytes = flag_bytes(entry.rows);
        entry
            .buffer
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                result.expect("occlusion read-back map failed");
                state.store(MAPPED, Ordering::Release);
            });
    }
}

fn flag_bytes(count: usize) -> u64 {
    (count.max(1) * std::mem::size_of::<u32>()) as u64
}

fn read_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("occlusion-read-back"),
        size: flag_bytes(capacity),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

struct RowBuffers {
    candidates: wgpu::Buffer,
    args: wgpu::Buffer,
    visible: wgpu::Buffer,
    row_groups: wgpu::Buffer,
    draw_counts: wgpu::Buffer,
}

fn candidate_buffers(device: &wgpu::Device, capacity: usize) -> RowBuffers {
    let candidates = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("occlusion-candidates"),
        size: (capacity * std::mem::size_of::<Candidate>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let args = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("occlusion-draws"),
        // Two draws per candidate, then the packed opaque rows.
        size: capacity as u64 * ARGS_ROWS * std::mem::size_of::<DrawIndexedArgs>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let visible = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("occlusion-visible"),
        size: flag_bytes(capacity),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let row_groups = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("occlusion-row-groups"),
        size: capacity as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let draw_counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("occlusion-draw-counts"),
        size: capacity as u64 * 3 * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    RowBuffers {
        candidates,
        args,
        visible,
        row_groups,
        draw_counts,
    }
}

/// Pyramid level sizes: level 0 is half the screen (rounded up, so every
/// pixel has a texel), then the texture's own mip sizes (halved, rounded
/// down) to 1 x 1.
fn pyramid_sizes(width: u32, height: u32) -> Vec<(u32, u32)> {
    let (w0, h0) = (width.div_ceil(2).max(1), height.div_ceil(2).max(1));
    let levels = 32 - w0.max(h0).leading_zeros();
    (0..levels)
        .map(|l| ((w0 >> l).max(1), (h0 >> l).max(1)))
        .collect()
}

/// CPU copy of the shader's pyramid and test, for the tests and for
/// `ENGINE_OCCLUSION_CHECK=1`.
pub(crate) struct CpuPyramid {
    levels: Vec<(u32, u32, Vec<f32>)>,
}

impl CpuPyramid {
    #[cfg(test)]
    pub(crate) fn from_depth(width: u32, height: u32, depth: &[f32]) -> Self {
        let sizes = pyramid_sizes(width, height);
        let mut levels: Vec<(u32, u32, Vec<f32>)> = Vec::new();
        for (l, &(w, h)) in sizes.iter().enumerate() {
            let (sw, sh, src): (u32, u32, &[f32]) = if l == 0 {
                (width, height, depth)
            } else {
                let (sw, sh, ref v) = levels[l - 1];
                (sw, sh, v.as_slice())
            };
            let mut out = vec![1.0f32; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let odd_x = l > 0 && x + 1 == w && sw % 2 == 1;
                    let odd_y = l > 0 && y + 1 == h && sh % 2 == 1;
                    let mut far = 1.0f32;
                    for dy in 0..=(1 + u32::from(odd_y)) {
                        for dx in 0..=(1 + u32::from(odd_x)) {
                            let px = (x * 2 + dx).min(sw - 1);
                            let py = (y * 2 + dy).min(sh - 1);
                            far = far.min(src[(py * sw + px) as usize]);
                        }
                    }
                    out[(y * w + x) as usize] = far;
                }
            }
            levels.push((w, h, out));
        }
        Self { levels }
    }

    /// Same steps as `may_show` in the cull shader.
    pub(crate) fn box_may_show(&self, view_proj: Mat4, aabb: Aabb) -> bool {
        let (lo, hi) = (aabb.min, aabb.max);
        let (mut mn, mut mx, mut nearest) = (Vec2::splat(1e30), Vec2::splat(-1e30), 0.0f32);
        let (mut outside, mut reaches) = (63u32, false);
        for i in 0..8u32 {
            let corner = Vec3::new(
                if i & 1 != 0 { hi.x } else { lo.x },
                if i & 2 != 0 { hi.y } else { lo.y },
                if i & 4 != 0 { hi.z } else { lo.z },
            );
            let clip = view_proj * corner.extend(1.0);
            let mut code = 0;
            code |= u32::from(clip.x < -clip.w);
            code |= u32::from(clip.x > clip.w) << 1;
            code |= u32::from(clip.y < -clip.w) << 2;
            code |= u32::from(clip.y > clip.w) << 3;
            code |= u32::from(clip.z < 0.0) << 4;
            code |= u32::from(clip.z > clip.w) << 5;
            outside &= code;
            if clip.w <= 1e-5 {
                reaches = true;
                continue;
            }
            let ndc = clip.truncate() / clip.w;
            mn = mn.min(ndc.truncate());
            mx = mx.max(ndc.truncate());
            nearest = nearest.max(ndc.z);
        }
        if outside != 0 {
            return false;
        }
        if reaches || nearest >= 1.0 {
            return true;
        }
        if nearest <= 0.0 || mx.x < -1.0 || mn.x > 1.0 || mx.y < -1.0 || mn.y > 1.0 {
            return false;
        }
        let (w0, h0, _) = self.levels[0];
        let screen = Vec2::new((w0 * 2) as f32, (h0 * 2) as f32);
        let a = (Vec2::new(mn.x, -mx.y) * 0.5 + 0.5).clamp(Vec2::ZERO, Vec2::ONE);
        let b = (Vec2::new(mx.x, -mn.y) * 0.5 + 0.5).clamp(Vec2::ZERO, Vec2::ONE);
        let last = (screen.x as i32 - 1, screen.y as i32 - 1);
        let p0 = (
            ((a.x * screen.x).floor() as i32 - 1).clamp(0, last.0),
            ((a.y * screen.y).floor() as i32 - 1).clamp(0, last.1),
        );
        let p1 = (
            ((b.x * screen.x).floor() as i32 + 1).clamp(0, last.0),
            ((b.y * screen.y).floor() as i32 + 1).clamp(0, last.1),
        );
        let mut level = 0usize;
        loop {
            let s = level + 1;
            let span = ((p1.0 >> s) - (p0.0 >> s), (p1.1 >> s) - (p0.1 >> s));
            if (span.0 <= 3 && span.1 <= 3) || level + 1 >= self.levels.len() {
                break;
            }
            level += 1;
        }
        let s = level + 1;
        let (w, h, ref texels) = self.levels[level];
        let (tx, ty) = (w as i32 - 1, h as i32 - 1);
        let mut far = 1.0f32;
        for y in (p0.1 >> s).min(ty)..=(p1.1 >> s).min(ty) {
            for x in (p0.0 >> s).min(tx)..=(p1.0 >> s).min(tx) {
                far = far.min(texels[(y * w as i32 + x) as usize]);
            }
        }
        nearest >= far * DEPTH_MARGIN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    const W: u32 = 160;
    const H: u32 = 90;

    fn street_camera() -> (Camera, Mat4) {
        let camera = Camera::from_parts(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, -1.0),
            Vec3::Y,
            60.0,
            0.1,
            2_000.0,
        );
        let vp = camera.view_projection(W as f32 / H as f32);
        (camera, vp)
    }

    /// Reversed depth of the nearest box face along each pixel's ray, by
    /// marching: enough to stand in for the rasterised prepass.
    fn render_depth(vp: Mat4, boxes: &[Aabb]) -> Vec<f32> {
        let inv = vp.inverse();
        let mut depth = vec![0.0f32; (W * H) as usize];
        for y in 0..H {
            for x in 0..W {
                let ndc = Vec2::new(
                    (x as f32 + 0.5) / W as f32 * 2.0 - 1.0,
                    1.0 - (y as f32 + 0.5) / H as f32 * 2.0,
                );
                let near = inv.project_point3(ndc.extend(1.0));
                let far = inv.project_point3(ndc.extend(0.0001));
                let dir = (far - near).normalize();
                let mut best: Option<f32> = None;
                for b in boxes {
                    if let Some(t) = ray_box(near, dir, *b) {
                        best = Some(best.map_or(t, |bt: f32| bt.min(t)));
                    }
                }
                if let Some(t) = best {
                    let p = near + dir * t;
                    let clip = vp * p.extend(1.0);
                    depth[(y * W + x) as usize] = clip.z / clip.w;
                }
            }
        }
        depth
    }

    fn ray_box(o: Vec3, d: Vec3, b: Aabb) -> Option<f32> {
        let inv = d.recip();
        let t0 = (b.min - o) * inv;
        let t1 = (b.max - o) * inv;
        let enter = t0.min(t1).max_element();
        let exit = t0.max(t1).min_element();
        (exit >= enter.max(0.0)).then_some(enter.max(0.0))
    }

    fn cube(centre: Vec3, half: Vec3) -> Aabb {
        Aabb {
            min: centre - half,
            max: centre + half,
        }
    }

    #[test]
    fn auto_keeps_culling_where_it_hides_and_backs_off_where_it_does_not() {
        let mut auto = OcclusionAuto::default();
        let counts = |tested: u32, hidden: u32| OcclusionCounts {
            tested,
            hidden,
            tris_tested: u64::from(tested) * 100,
            tris_hidden: u64::from(hidden) * 100,
        };
        // Too few meshes: never.
        assert!(!auto.decide(10, counts(0, 0)));
        // A city: tried at once and kept.
        let mut on = 0;
        for _ in 0..300 {
            on += usize::from(auto.decide(500, counts(500, 400)));
        }
        assert!(on >= 299, "kept on in a city: {on}");
        // An open field: switched off after one window, retried later,
        // less often each time.
        let mut runs = Vec::new();
        let mut was = true;
        for frame in 0..4000 {
            let now = auto.decide(500, counts(500, 10));
            if now && !was {
                runs.push(frame);
            }
            was = now;
        }
        assert!(runs.len() >= 2 && runs.len() < 8, "retries: {runs:?}");
        let gaps: Vec<_> = runs.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.windows(2).all(|g| g[1] >= g[0]), "backs off: {gaps:?}");
        // Back in the city: kept on again after the next try.
        let mut on_late = 0;
        for _ in 0..2500 {
            on_late += usize::from(auto.decide(500, counts(500, 400)));
        }
        assert!(on_late > 0);
        assert!(auto.decide(500, counts(500, 400)));
    }

    /// A town square: few of the meshes are hidden, but they are the big
    /// houses behind the near ones, most of the triangles. Counted by
    /// meshes the test switched itself off there (Oakhaven market).
    #[test]
    #[ignore = "full"]
    fn auto_weighs_what_it_hides_by_triangles() {
        let mut auto = OcclusionAuto::default();
        let town = OcclusionCounts {
            tested: 500,
            hidden: 40,
            tris_tested: 2_000_000,
            tris_hidden: 700_000,
        };
        let on = (0..300).filter(|_| auto.decide(500, town)).count();
        assert!(on >= 299, "kept on in a town: {on}");
    }

    #[test]
    fn pyramid_sizes_halve_down_to_one() {
        assert_eq!(
            pyramid_sizes(5, 3),
            vec![(3, 2), (1, 1)],
            "level 0 rounds up so every pixel has a texel, then mips round down"
        );
        assert_eq!(pyramid_sizes(1, 1), vec![(1, 1)]);
        let full_hd = pyramid_sizes(1920, 1080);
        assert_eq!(full_hd[0], (960, 540));
        assert_eq!(full_hd.len(), 10, "as many levels as the texture allows");
        assert_eq!(*full_hd.last().unwrap(), (1, 1));
    }

    #[test]
    fn a_block_behind_a_wall_is_hidden_and_one_beside_it_is_not() {
        let (_, vp) = street_camera();
        // 12 m high, 40 m ahead: its top edge is 14 degrees over the eye.
        let wall = cube(Vec3::new(0.0, 6.0, -40.0), Vec3::new(200.0, 6.0, 1.0));
        let depth = render_depth(vp, &[wall]);
        let pyramid = CpuPyramid::from_depth(W, H, &depth);
        // Its top, 170 m off, is 6 degrees up.
        let behind = cube(Vec3::new(0.0, 10.0, -200.0), Vec3::new(30.0, 10.0, 30.0));
        assert!(!pyramid.box_may_show(vp, behind), "hidden behind the wall");
        // Taller than the wall's top edge as seen from the street.
        let tower = cube(Vec3::new(0.0, 150.0, -200.0), Vec3::new(10.0, 150.0, 10.0));
        assert!(
            pyramid.box_may_show(vp, tower),
            "a tower over the wall shows"
        );
        // The wall itself was drawn: never hidden by its own depth.
        assert!(pyramid.box_may_show(vp, wall));
        // Just in front of the wall.
        let car = cube(Vec3::new(0.0, 1.0, -38.0), Vec3::new(1.0, 1.0, 0.5));
        assert!(pyramid.box_may_show(vp, car));
    }

    #[test]
    fn a_gap_in_the_wall_lets_things_through() {
        let (_, vp) = street_camera();
        let left = cube(Vec3::new(-31.0, 15.0, -20.0), Vec3::new(30.0, 15.0, 1.0));
        let right = cube(Vec3::new(31.0, 15.0, -20.0), Vec3::new(30.0, 15.0, 1.0));
        let depth = render_depth(vp, &[left, right]);
        let pyramid = CpuPyramid::from_depth(W, H, &depth);
        // Seen through the 2 m gap only.
        let far = cube(Vec3::new(0.0, 2.0, -300.0), Vec3::new(3.0, 2.0, 3.0));
        assert!(pyramid.box_may_show(vp, far));
        // Off to the side, behind the wall.
        let hidden = cube(Vec3::new(-60.0, 2.0, -300.0), Vec3::new(3.0, 2.0, 3.0));
        assert!(!pyramid.box_may_show(vp, hidden));
    }

    #[test]
    fn boxes_at_the_camera_or_off_screen() {
        let (_, vp) = street_camera();
        let wall = cube(Vec3::new(0.0, 2.0, -10.0), Vec3::new(60.0, 2.0, 1.0));
        let pyramid = CpuPyramid::from_depth(W, H, &render_depth(vp, &[wall]));
        // Around the eye: always kept.
        let around = cube(Vec3::new(0.0, 2.0, 0.0), Vec3::splat(3.0));
        assert!(pyramid.box_may_show(vp, around));
        // Behind the eye: outside the view.
        let behind = cube(Vec3::new(0.0, 2.0, 50.0), Vec3::splat(3.0));
        assert!(!pyramid.box_may_show(vp, behind));
        // A long block beside the camera, from behind the eye to far ahead
        // but wholly left of the view (60 degrees upright, 16:9): its corners
        // behind the eye must not keep it.
        let beside = cube(Vec3::new(-400.0, 2.0, -20.0), Vec3::new(50.0, 2.0, 100.0));
        assert!(!pyramid.box_may_show(vp, beside));
        // The same block reaching into the view is kept.
        let into = cube(Vec3::new(-40.0, 2.0, -20.0), Vec3::new(50.0, 2.0, 100.0));
        assert!(pyramid.box_may_show(vp, into));
        // Over the 4 m wall: a balloon 30 m up shows.
        let balloon = cube(Vec3::new(0.0, 30.0, -100.0), Vec3::splat(3.0));
        assert!(pyramid.box_may_show(vp, balloon));
    }

    #[test]
    fn nothing_drawn_hides_nothing() {
        let (_, vp) = street_camera();
        let pyramid = CpuPyramid::from_depth(W, H, &vec![0.0; (W * H) as usize]);
        for z in [-10.0, -100.0, -1_000.0, -1_900.0] {
            let b = cube(Vec3::new(0.0, 2.0, z), Vec3::splat(1.0));
            assert!(pyramid.box_may_show(vp, b), "z={z}");
        }
    }

    #[test]
    fn box_transform_keeps_every_corner() {
        let local = cube(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 1.0, 2.0));
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 0.5, 1.5),
            glam::Quat::from_rotation_y(0.7) * glam::Quat::from_rotation_x(0.3),
            Vec3::new(10.0, -3.0, 7.0),
        );
        let world = local.transformed(m);
        for i in 0..8u32 {
            let c = Vec3::new(
                if i & 1 != 0 { local.max.x } else { local.min.x },
                if i & 2 != 0 { local.max.y } else { local.min.y },
                if i & 4 != 0 { local.max.z } else { local.min.z },
            );
            let p = m.transform_point3(c);
            assert!(p.cmpge(world.min - 1e-4).all() && p.cmple(world.max + 1e-4).all());
        }
    }

    #[test]
    fn multi_mip_pyramid_shaders_are_valid_wgsl() {
        crate::render::assert_valid_wgsl(&pyramid_first_wgsl(false));
        crate::render::assert_valid_wgsl(&pyramid_first_wgsl(true));
        crate::render::assert_valid_wgsl(&pyramid_down_wgsl());
        crate::render::assert_valid_wgsl(&format!("{BOX_TEST_WGSL}{CULL}"));
    }

    /// Exact CPU simulation of `PYRAMID_MULTI_WGSL` (workgroup-by-workgroup LDS
    /// reduction) to prove bit-exact parity with `CpuPyramid::from_depth` on
    /// arbitrary power-of-two and odd/non-power-of-two dimensions.
    fn build_pyramid_multi_mip_cpu(
        width: u32,
        height: u32,
        depth: &[f32],
    ) -> (Vec<(u32, u32, Vec<f32>)>, usize) {
        let sizes = pyramid_sizes(width, height);
        let mut levels: Vec<(u32, u32, Vec<f32>)> = sizes
            .iter()
            .map(|&(w, h)| (w, h, vec![-1.0f32; (w * h) as usize]))
            .collect();
        let mut base = 0usize;
        let mut dispatches = 0usize;
        while base < sizes.len() {
            let is_first = base == 0;
            let src_size = if is_first {
                (width, height)
            } else {
                sizes[base - 1]
            };
            let src_data: Vec<f32> = if is_first {
                depth.to_vec()
            } else {
                levels[base - 1].2.clone()
            };
            let p = pyramid_step_params(src_size, &sizes, base);
            let mips = p.mips as usize;
            let num_wg = (p.dispatch[0], p.dispatch[1]);
            let tile0 = p.dispatch[2];
            let s0 = (p.dst01[0], p.dst01[1]);
            let s1 = (p.dst01[2], p.dst01[3]);
            let s2 = (p.dst23[0], p.dst23[1]);
            let s3 = (p.dst23[2], p.dst23[3]);
            for wgy in 0..num_wg.1 {
                for wgx in 0..num_wg.0 {
                    let is_last_x = wgx + 1 == num_wg.0;
                    let is_last_y = wgy + 1 == num_wg.1;
                    let base0 = (wgx * tile0, wgy * tile0);
                    let end0 = (
                        if is_last_x { s0.0 } else { base0.0 + tile0 },
                        if is_last_y { s0.1 } else { base0.1 + tile0 },
                    );
                    let count0 = (end0.0 - base0.0, end0.1 - base0.1);
                    assert!(
                        count0.0 <= 16 && count0.1 <= 16,
                        "count0 {count0:?} exceeds LDS"
                    );
                    let mut lds0 = [1.0f32; 256];
                    let mut lds1 = [1.0f32; 64];
                    for ly in 0..count0.1 {
                        for lx in 0..count0.0 {
                            let gx = base0.0 + lx;
                            let gy = base0.1 + ly;
                            let rx = if !is_first && gx + 1 == s0.0 && (src_size.0 & 1) == 1 {
                                2
                            } else {
                                1
                            };
                            let ry = if !is_first && gy + 1 == s0.1 && (src_size.1 & 1) == 1 {
                                2
                            } else {
                                1
                            };
                            let mut far = 1.0f32;
                            for dy in 0..=ry {
                                for dx in 0..=rx {
                                    let sx = (gx * 2 + dx).min(src_size.0 - 1);
                                    let sy = (gy * 2 + dy).min(src_size.1 - 1);
                                    far = far.min(src_data[(sy * src_size.0 + sx) as usize]);
                                }
                            }
                            lds0[(ly * 16 + lx) as usize] = far;
                            levels[base].2[(gy * s0.0 + gx) as usize] = far;
                        }
                    }
                    if mips > 1 {
                        let tile1 = tile0 >> 1;
                        let base1 = (wgx * tile1, wgy * tile1);
                        let end1 = (
                            if is_last_x { s1.0 } else { base1.0 + tile1 },
                            if is_last_y { s1.1 } else { base1.1 + tile1 },
                        );
                        let count1 = (end1.0 - base1.0, end1.1 - base1.1);
                        assert!(
                            count1.0 <= 8 && count1.1 <= 8,
                            "count1 {count1:?} exceeds LDS"
                        );
                        for ly in 0..count1.1 {
                            for lx in 0..count1.0 {
                                let gx = base1.0 + lx;
                                let gy = base1.1 + ly;
                                let rx = if gx + 1 == s1.0 && (s0.0 & 1) == 1 {
                                    2
                                } else {
                                    1
                                };
                                let ry = if gy + 1 == s1.1 && (s0.1 & 1) == 1 {
                                    2
                                } else {
                                    1
                                };
                                let mut far = 1.0f32;
                                for dy in 0..=ry {
                                    let sy = (ly * 2 + dy).min(count0.1 - 1);
                                    for dx in 0..=rx {
                                        let sx = (lx * 2 + dx).min(count0.0 - 1);
                                        far = far.min(lds0[(sy * 16 + sx) as usize]);
                                    }
                                }
                                lds1[(ly * 8 + lx) as usize] = far;
                                levels[base + 1].2[(gy * s1.0 + gx) as usize] = far;
                            }
                        }
                        if mips > 2 {
                            let tile2 = tile1 >> 1;
                            let base2 = (wgx * tile2, wgy * tile2);
                            let end2 = (
                                if is_last_x { s2.0 } else { base2.0 + tile2 },
                                if is_last_y { s2.1 } else { base2.1 + tile2 },
                            );
                            let count2 = (end2.0 - base2.0, end2.1 - base2.1);
                            assert!(
                                count2.0 <= 4 && count2.1 <= 4,
                                "count2 {count2:?} exceeds LDS"
                            );
                            for ly in 0..count2.1 {
                                for lx in 0..count2.0 {
                                    let gx = base2.0 + lx;
                                    let gy = base2.1 + ly;
                                    let rx = if gx + 1 == s2.0 && (s1.0 & 1) == 1 {
                                        2
                                    } else {
                                        1
                                    };
                                    let ry = if gy + 1 == s2.1 && (s1.1 & 1) == 1 {
                                        2
                                    } else {
                                        1
                                    };
                                    let mut far = 1.0f32;
                                    for dy in 0..=ry {
                                        let sy = (ly * 2 + dy).min(count1.1 - 1);
                                        for dx in 0..=rx {
                                            let sx = (lx * 2 + dx).min(count1.0 - 1);
                                            far = far.min(lds1[(sy * 8 + sx) as usize]);
                                        }
                                    }
                                    lds0[(ly * 16 + lx) as usize] = far;
                                    levels[base + 2].2[(gy * s2.0 + gx) as usize] = far;
                                }
                            }
                            if mips > 3 {
                                let gx = wgx;
                                let gy = wgy;
                                let rx = if gx + 1 == s3.0 && (s2.0 & 1) == 1 {
                                    2
                                } else {
                                    1
                                };
                                let ry = if gy + 1 == s3.1 && (s2.1 & 1) == 1 {
                                    2
                                } else {
                                    1
                                };
                                let mut far = 1.0f32;
                                for dy in 0..=ry {
                                    let sy = dy.min(count2.1 - 1);
                                    for dx in 0..=rx {
                                        let sx = dx.min(count2.0 - 1);
                                        far = far.min(lds0[(sy * 16 + sx) as usize]);
                                    }
                                }
                                levels[base + 3].2[(gy * s3.0 + gx) as usize] = far;
                            }
                        }
                    }
                }
            }
            dispatches += 1;
            base += mips;
        }
        (levels, dispatches)
    }

    #[test]
    fn multi_mip_lds_matches_reference_exact_across_resolutions() {
        // Verify dispatch count for 4K (11 mips -> 3 dispatches) and 720p (10 -> 3).
        for (w, h, want_dispatches) in [(3840, 2160, 3), (1280, 720, 3), (2560, 1440, 3)] {
            let sizes = pyramid_sizes(w, h);
            let mut base = 0;
            let mut count = 0;
            while base < sizes.len() {
                let src = if base == 0 { (w, h) } else { sizes[base - 1] };
                let p = pyramid_step_params(src, &sizes, base);
                base += p.mips as usize;
                count += 1;
            }
            assert_eq!(count, want_dispatches, "{w}x{h} dispatches");
        }

        // Verify bit-for-bit equality across regular, odd, prime, and 1D sizes.
        let cases = [
            (1, 1),
            (2, 2),
            (5, 3),
            (15, 15),
            (31, 17),
            (67, 35),
            (3, 100),
            (100, 3),
            (160, 90),
            (240, 135),
            (321, 181),
            (513, 3),
            (3, 513),
        ];
        for (w, h) in cases {
            let mut state = (w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (h as u64);
            let depth: Vec<f32> = (0..(w * h))
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 40) as f32) / ((1u32 << 24) as f32)
                })
                .collect();
            let reference = CpuPyramid::from_depth(w, h, &depth);
            let (got, dispatches) = build_pyramid_multi_mip_cpu(w, h, &depth);
            assert_eq!(got.len(), reference.levels.len(), "{w}x{h} level count");
            assert!(dispatches <= 3, "{w}x{h} took {dispatches} dispatches");
            for (l, (g, r)) in got.iter().zip(&reference.levels).enumerate() {
                assert_eq!((g.0, g.1), (r.0, r.1), "{w}x{h} mip {l} size");
                assert_eq!(g.2, r.2, "{w}x{h} mip {l} texels differ");
            }
        }
    }
}
