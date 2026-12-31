//! Grass blades on the clipmap terrain.
//!
//! Two grids follow the camera. One draws a blade from each 3×3 block
//! at all distances. The other fills the gaps nearby. Both snap so blades stay
//! put in the world as the camera moves. Each blade asks the terrain shader
//! for its height and ground layer, so grass grows only where the ground is
//! painted grass or meadow, takes its colour from that texture, sways with
//! the world wind and thins out with distance.

use crate::proc_terrain::Grass;
use crate::round::MAX_PARTS;
use crate::trodden::TroddenRaw;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// Most blades drawn per frame (both grids), whatever the settings ask.
pub(crate) const MAX_BLADES: u32 = 600_000;

/// The far grid's spacing over the near one's (it has 1/9 of the blades).
pub(crate) const FAR_STEP: f32 = 3.0;

/// Vertices per blade: three quads tapering to a tip (a triangle strip).
pub(crate) const BLADE_VERTICES: u32 = 7;

/// Vertices per loose stone in the shared indexed mesh (6 at the foot, 6
/// round the broken top, 1 on it).
#[cfg(test)]
const STONE_VERTICES: u32 = 13;

/// Indices per loose stone: 18 outward-CCW triangles (6 on top, 12 round the
/// sides). The foot is in the ground, so there is no underside.
pub(crate) const STONE_INDICES: [u16; 54] = {
    let mut out = [0u16; 54];
    let mut a = 0u16;
    while a < 6 {
        let b = (a + 1) % 6;
        let tris = [6 + a, 12, 6 + b, 6 + b, b, 6 + a, a, 6 + a, b];
        let mut i = 0;
        while i < 9 {
            out[a as usize * 9 + i] = tris[i];
            i += 1;
        }
        a += 1;
    }
    out
};

/// Size in bytes of one compact `GrassBlade` record written by `cs_cull_grass`.
pub(crate) const GRASS_BLADE_BYTES: u64 = 64;

/// Size in bytes of one compact `StoneInstance` record written by `cs_cull_stones`.
pub(crate) const STONE_INSTANCE_BYTES: u64 = 64;

/// Initial indirect draw arguments copied before each compute cull pass:
/// - `[0..4]`: `DrawIndirect` for plain/seed blades (`fs_grass_solid`, Early-Z)
/// - `[4..8]`: `DrawIndirect` for flower/clover heads (`fs_grass_cutout`, discard)
/// - `[8..13]`: `DrawIndexedIndirect` for loose stones (indexed, back-face culled)
pub(crate) const INDIRECT_TEMPLATE: [u32; 16] = [
    BLADE_VERTICES,
    0,
    0,
    0,
    BLADE_VERTICES,
    0,
    0,
    0,
    STONE_INDICES.len() as u32,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// The flat tufts beyond the blades: metres between them, where they start as
/// a share of the grass's reach, and where they end as a multiple of it.
const TUFT_SPACING: f32 = 1.15;
const TUFT_FROM: f32 = 0.35;
const TUFT_TO: f32 = 3.7;

/// Loose stones' grid spacing (m): at most one stone per cell.
const STONE_SPACING: f32 = 0.3;

/// Where loose stones end at full quality (m from the camera).
const STONE_REACH: f32 = 18.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct GrassCullUniform {
    /// Six inward-pointing frustum planes (nx, ny, nz, d).
    pub planes: [[f32; 4]; 6],
    /// x: blade cells dispatched, y: stone cells dispatched, z: blade buffer capacity, w: stone buffer capacity.
    pub counts: [u32; 4],
    /// Conservative vertical ground range (min_y, max_y, 0, 0) for pre-Voronoi/pre-map XZ column culling.
    pub y_bounds: [f32; 4],
    /// x: how many of the blade cells are flat tufts, the last of them.
    pub tufts: [u32; 4],
    /// The lowest and highest ground of the wide map (min_y, max_y, 0, 0).
    pub wide_y: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GrassCullUniform>() == 160);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct GrassUniform {
    /// World XZ of cell (0, 0) of the near and the far grid.
    origin0: [f32; 2],
    origin1: [f32; 2],
    /// Cells per side of each grid.
    n0: u32,
    n1: u32,
    /// Near grid spacing (the far grid is twice as wide).
    spacing: f32,
    /// Half-width of the near grid (m).
    inner: f32,
    /// Where grass ends (m).
    outer: f32,
    height: f32,
    time: f32,
    wind: f32,
    /// The ground map (streamed ground): its first sample (x, z), the
    /// spacing and samples per side.
    map_origin: [f32; 2],
    map_cell: f32,
    map_n: u32,
    /// The dry ground's colour (linear); w is 1 when the blades grow on
    /// the ground map instead of the clipmap's formula.
    dry: [f32; 4],
    /// x: how much the grass flowers (0..1, streamed ground); y: where
    /// loose stones end (m, 0: none), z: their grid spacing, w: cells per
    /// side of their grid.
    extra: [f32; 4],
    /// On a round place, the parts of its map near the eye (0: flat ground),
    /// each with a grid of its own: the first cells of both grids, and the
    /// part's corners; then where the eye is over each.
    parts: [u32; 4],
    part_origin: [[f32; 4]; MAX_PARTS],
    part_box: [[f32; 4]; MAX_PARTS],
    part_eye: [[f32; 4]; MAX_PARTS],
    /// The flat tufts beyond the blades: cells per side (0: none), their
    /// spacing, where they start and where they end (m).
    tufts: [f32; 4],
    /// The wide ground map: its first sample (x, z), its cell and side.
    far_map: [f32; 4],
    /// Trodden grass ([`crate::trodden::Trodden`]).
    trodden: TroddenRaw,
}

const _: () = assert!(
    std::mem::size_of::<GrassUniform>() == 144 + 48 * MAX_PARTS + std::mem::size_of::<TroddenRaw>()
);

impl GrassUniform {
    /// Match the painted ground beyond the blades to their budgeted reach.
    pub(super) fn reach(grass: &Grass, scale: f32) -> f32 {
        Self::around(Vec3::ZERO, grass, scale, 0.0, 0.0).0.outer
    }

    /// Grids around `eye` for these settings; `scale` stretches the distance
    /// (quality and LOD bias). Returns the uniform and the blade count.
    pub(crate) fn around(
        eye: Vec3,
        grass: &Grass,
        scale: f32,
        time: f32,
        wind: f32,
    ) -> (Self, u32) {
        let outer = (grass.distance * scale).clamp(0.0, 400.0);
        let spacing = 0.2 / grass.density.clamp(0.05, 4.0).sqrt();
        if outer < 2.0 || grass.height <= 0.0 {
            return (Self::default(), 0);
        }
        let inner = (outer * 0.35).min(16.0);
        let grid = |half: f32, step: f32| {
            let n = ((2.0 * half / step).ceil() as u32 + 1).max(1);
            let x = ((eye.x - half) / step).floor() * step;
            let z = ((eye.z - half) / step).floor() * step;
            (n, [x, z])
        };
        let (n0, origin0) = grid(inner, spacing);
        // Cap the radius before snapping the grid. Truncating its rows
        // afterwards cuts the grass off on just two sides of the eye.
        let max_side = ((MAX_BLADES - n0 * n0) as f32).sqrt().floor();
        let outer = outer.min((max_side - 2.0) * spacing * FAR_STEP * 0.5);
        let (n1, origin1) = grid(outer, spacing * FAR_STEP);
        let u = Self {
            origin0,
            origin1,
            n0,
            n1,
            spacing,
            inner,
            outer,
            height: grass.height,
            time,
            wind,
            ..Self::default()
        };
        (u, n0 * n0 + n1 * n1)
    }

    /// Grow on a ground map (see [`crate::ground_map`]) instead of the
    /// clipmap terrain: heights and green come from the map, the colour
    /// from the voxel ground's grass and `dry`.
    pub(crate) fn on_map(
        mut self,
        origin: [f32; 2],
        cell: f32,
        n: u32,
        dry: [f32; 3],
        flowers: f32,
    ) -> Self {
        self.extra = [flowers.clamp(0.0, 1.0), 0.0, 0.0, 0.0];
        self.map_origin = origin;
        self.map_cell = cell;
        self.map_n = n;
        self.dry = [dry[0], dry[1], dry[2], 1.0];
        self
    }

    /// Grow on the map of a round place, a grid for every part of it near
    /// the eye. Returns the uniform and how many grids there are.
    pub(crate) fn on_round(mut self, round: &crate::round::Round, eye: Vec3) -> (Self, u32) {
        let parts = round.map_parts(eye, self.outer);
        for (i, (at, [lo, hi])) in parts.iter().enumerate() {
            let first = |half: f32, step: f32| ((*at - half) / step).floor() * step;
            let near = first(self.inner, self.spacing);
            let far = first(self.outer, self.spacing * FAR_STEP);
            self.part_origin[i] = [near.x, near.y, far.x, far.y];
            self.part_box[i] = [lo.x, lo.y, hi.x, hi.y];
            self.part_eye[i] = [at.x, at.y, 0.0, 0.0];
        }
        self.parts[0] = parts.len() as u32;
        (self, parts.len() as u32)
    }

    /// Grow on flat ground set down somewhere: a map of one endless part.
    pub(crate) fn on_one_part(mut self, eye: Vec3) -> Self {
        self.part_origin[0] = [
            self.origin0[0],
            self.origin0[1],
            self.origin1[0],
            self.origin1[1],
        ];
        self.part_box[0] = [-1e9, -1e9, 1e9, 1e9];
        self.part_eye[0] = [eye.x, eye.z, 0.0, 0.0];
        self.parts[0] = 1;
        self
    }

    /// Stand flat tufts of what grows there on the wide ground map (its
    /// first sample, cell and side), where the blades and the small plants
    /// have ended. Returns the uniform and how many places there are.
    pub(crate) fn with_tufts(mut self, far_map: [f32; 4]) -> (Self, u32) {
        let reach = (self.outer * TUFT_TO).min(300.0);
        let side = (2.0 * reach / TUFT_SPACING).ceil() + 1.0;
        self.tufts = [side, TUFT_SPACING, self.outer * TUFT_FROM, reach];
        self.far_map = far_map;
        (self, side as u32 * side as u32)
    }

    /// Press the blades down along the ways somebody went.
    pub(crate) fn with_trodden(mut self, trodden: TroddenRaw) -> Self {
        self.trodden = trodden;
        self
    }

    /// Lay loose stones round the camera too (painted ground with
    /// [`crate::ground_paint::Stones`]); `scale` is the grass's quality
    /// scale. Returns the uniform and the stone count.
    pub(crate) fn with_stones(mut self, scale: f32) -> (Self, u32) {
        let reach = (STONE_REACH * scale.sqrt()).clamp(0.0, 30.0);
        if reach < 2.0 {
            return (self, 0);
        }
        let n = (2.0 * reach / STONE_SPACING).ceil() as u32 + 1;
        self.extra[1] = reach;
        self.extra[2] = STONE_SPACING;
        self.extra[3] = n as f32;
        (self, n * n)
    }
}

/// Shared grass & stone evaluation WGSL, compiled into both the compute
/// compaction shader and the render shader (for portal direct rendering).
pub(crate) const GRASS_COMMON_WGSL: &str = r#"
struct GrassParams {
    origin0: vec2<f32>,
    origin1: vec2<f32>,
    n0: u32,
    n1: u32,
    spacing: f32,
    inner: f32,
    outer: f32,
    height: f32,
    time: f32,
    wind: f32,
    map_origin: vec2<f32>,
    map_cell: f32,
    map_n: u32,
    dry: vec4<f32>,
    extra: vec4<f32>,
    parts: vec4<u32>,
    part_origin: array<vec4<f32>, 4>,
    part_box: array<vec4<f32>, 4>,
    part_eye: array<vec4<f32>, 4>,
    tufts: vec4<f32>,
    far_map: vec4<f32>,
    trodden_box: vec4<f32>,
    trodden: array<vec4<f32>, 128>,
};

// Which way the grass at xz lies, and how flat, 0 to 1, where somebody went
// (crate::trodden).
fn trodden_at(xz: vec2<f32>) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    let b = grass.trodden_box;
    if any(xz < b.xy) || any(xz > b.zw) || b.x >= b.z {
        return out;
    }
    for (var i = 0; i < 127; i++) {
        let p = grass.trodden[i];
        let q = grass.trodden[i + 1];
        if q.z <= 0.0 {
            // Nothing after the last way.
            break;
        }
        if p.w <= 0.0 {
            // One way ends here and the next begins.
            continue;
        }
        let along = q.xy - p.xy;
        let t = clamp(dot(xz - p.xy, along) / max(dot(along, along), 1e-6), 0.0, 1.0);
        let off = length(xz - p.xy - along * t);
        let flat_here = p.w * (1.0 - smoothstep(0.55 * p.z, p.z, off));
        if flat_here > out.z {
            out = vec3<f32>(normalize(along + vec2<f32>(1e-6, 0.0)), flat_here);
        }
    }
    return out;
}

struct GrassCullParams {
    planes: array<vec4<f32>, 6>,
    counts: vec4<u32>,
    y_bounds: vec4<f32>,
    // x: how many of the blade cells are flat tufts (the last), yz: how low
    // and high the wide map's ground is.
    tufts: vec4<u32>,
    wide_y: vec4<f32>,
};

struct GrassBlade {
    // xyz: root world position (at.x, root_y, at.y), w: height h
    root_h: vec4<f32>,
    // xy: side.xz (unit), zw: bend.xz (for kind 3 clover: wind_dir.xz * gust * h * 0.3)
    side_bend: vec4<f32>,
    // x: width (kind 0), head size (kind 1), leaf size (kind 3)
    // y: head_w (for kind 1 & 3)
    // z: bitcast<f32>(pack2x16snorm(ground_n.xz))
    // w: bitcast<f32>(kind)  (0=plain, 1=flower, 2=seed, 3=clover)
    size_meta: vec4<f32>,
    // x: pack2x16float(base0.rg)
    // y: pack2x16float(vec2<f32>(base0.b, base1.r))
    // z: pack2x16float(base1.gb)
    // w: bitcast<u32>(ground_h - 0.05)  (clover stalk base y)
    color_extra: vec4<u32>,
};

struct StoneInstance {
    // xyz: centre base (xz.x, g.x + 0.03 - r * 0.1, xz.y), w: radius r
    pos_r: vec4<f32>,
    // xyz: up normal (unit), w: flat_y
    up_flat: vec4<f32>,
    // rgb: final shaded stone albedo, w: ground_h (g.x)
    color_g: vec4<f32>,
    // x: bitcast<f32>(cell.x), y: bitcast<f32>(cell.y), z: yaw, w: 0.0
    cell_yaw: vec4<f32>,
};

@group(0) @binding(3) var<uniform> grass: GrassParams;
// Streamed ground: height (r), green (g) and grain (b) around the camera.
@group(3) @binding(0) var ground_map: texture_2d<f32>;
// The wide ground map: the same four, and in a second square under it what
// else stands there: its colour (5 bits each), the share of the ground it
// covers and how high it stands (m).
@group(3) @binding(7) var wide_map: texture_2d<f32>;
// Where a point of the ground's map stands in the world, and how the map's x,
// up and z lie there. Flat ground is its own map (crate::round).
fn from_map(p: vec3<f32>) -> vec3<f32> {
    if grass.parts.x == 0u {
        return p;
    }
    let own = own_from_map(p);
    if !set_down() {
        return own;
    }
    let at = vec4<f32>(own, 1.0);
    return vec3<f32>(dot(frame.set_down[0], at), dot(frame.set_down[1], at), dot(frame.set_down[2], at));
}

// Whether the land was set down somewhere (crate::lands), how it is turned
// there, and a point of the world in the land's own metres.
fn set_down() -> bool {
    return dot(frame.set_down[0], frame.set_down[0]) > 0.0;
}

fn set_down_turn() -> mat3x3<f32> {
    return transpose(mat3x3<f32>(frame.set_down[0].xyz, frame.set_down[1].xyz, frame.set_down[2].xyz));
}

fn own_point(p: vec3<f32>) -> vec3<f32> {
    if !set_down() {
        return p;
    }
    return (p - vec3<f32>(frame.set_down[0].w, frame.set_down[1].w, frame.set_down[2].w)) * set_down_turn();
}

fn own_from_map(p: vec3<f32>) -> vec3<f32> {
    if frame.round_at.w == 0.0 {
        return p;
    }
    return round_from_map(p, frame.round_at, frame.round_axis);
}

// The map's x, up and z in the world, at a point of the land on face `f`.
fn frame_at(own: vec3<f32>, f: i32) -> mat3x3<f32> {
    var m = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    if frame.round_at.w != 0.0 {
        m = round_frame(own, f, frame.round_at, frame.round_axis);
    }
    if set_down() {
        m = set_down_turn() * m;
    }
    return m;
}

fn up_here(p: vec3<f32>) -> vec3<f32> {
    let up = round_up(own_point(p), frame.round_at, frame.round_axis);
    if !set_down() {
        return up;
    }
    return set_down_turn() * up;
}

fn map_frame(root: vec3<f32>) -> mat3x3<f32> {
    if grass.parts.x == 0u {
        return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    }
    return frame_at(own_from_map(root), round_map_face(root.xz, frame.round_at));
}

fn outside_part(part: u32, xz: vec2<f32>) -> bool {
    return grass.parts.x > 0u && (any(xz < grass.part_box[part].xy) || any(xz >= grass.part_box[part].zw));
}

// Metres from the eye to the ground at a point of the map: over the ground
// on flat land.
fn map_dist(xz: vec2<f32>) -> f32 {
    if grass.parts.x == 0u {
        return length(xz - frame.eye.xz);
    }
    return distance(from_map(vec3<f32>(xz.x, 0.0, xz.y)), frame.eye);
}

// The painted ground (struct GroundPaint), for grass in the joints of a set.
@group(3) @binding(1) var gpg_relief: texture_2d_array<f32>;
@group(3) @binding(2) var gpg_near: texture_2d<u32>;
@group(3) @binding(3) var gpg_layer_sampler: sampler;
@group(3) @binding(4) var gpg_map_sampler: sampler;
@group(3) @binding(5) var<uniform> gpg: GroundPaint;

// How thickly grass grows in the joints of the painted ground at xz: the
// sets given joints, where they cover the ground and their relief is low
// (between flags and cobbles). 0 off the near paint map.
fn joint_grass(xz: vec2<f32>) -> f32 {
    let m = gpg.near;
    if gpg.info.x < 0.5 || gpg.info.y < 0.5 || m.w < 2.0 {
        return 0.0;
    }
    let span = m.z * (m.w - 1.0);
    let d = min(xz - m.xy, m.xy + vec2<f32>(span) - xz);
    if min(d.x, d.y) <= 0.0 {
        return 0.0;
    }
    var wt: GpWeights;
    gp_map_add(&wt, gpg_near, m, xz, 1.0, i32(gpg.info.x));
    var out = 0.0;
    for (var k = 0; k < wt.n; k++) {
        let i = wt.id[k];
        let j = gpg.joints[i / 4][i % 4];
        let w = wt.w[k];
        if j <= 0.0 || w < 0.25 {
            continue;
        }
        let ruv = vec2<f32>(xz.x, -xz.y) * gpg.inv_tile[i / 4][i % 4];
        let relief = textureSampleLevel(gpg_relief, gpg_layer_sampler, ruv, i, 0.0).a;
        out = max(out, j * (1.0 - smoothstep(0.1, 0.28, relief)) * smoothstep(0.25, 0.6, w));
    }
    return out;
}

// Height, green and grain on the ground map, bilinear; w is 0 outside it.
fn ground_map_at(xz: vec2<f32>) -> vec4<f32> {
    let f = (xz - grass.map_origin) / grass.map_cell;
    let top = f32(grass.map_n - 1u);
    if f.x < 0.0 || f.y < 0.0 || f.x > top || f.y > top {
        return vec4<f32>(0.0);
    }
    let i = vec2<i32>(min(floor(f), vec2<f32>(top - 1.0)));
    let t = f - vec2<f32>(i);
    let a = textureLoad(ground_map, i, 0).rgb;
    let b = textureLoad(ground_map, i + vec2<i32>(1, 0), 0).rgb;
    let c = textureLoad(ground_map, i + vec2<i32>(0, 1), 0).rgb;
    let d = textureLoad(ground_map, i + vec2<i32>(1, 1), 0).rgb;
    return vec4<f32>(mix(mix(a, b, t.x), mix(c, d, t.x), t.y), 1.0);
}

// Wild (long grass and wildflowers) on the ground map, bilinear.
fn ground_wild_at(xz: vec2<f32>) -> f32 {
    let f = (xz - grass.map_origin) / grass.map_cell;
    let top = f32(grass.map_n - 1u);
    if f.x < 0.0 || f.y < 0.0 || f.x > top || f.y > top {
        return 0.0;
    }
    let i = vec2<i32>(min(floor(f), vec2<f32>(top - 1.0)));
    let t = f - vec2<f32>(i);
    let a = textureLoad(ground_map, i, 0).a;
    let b = textureLoad(ground_map, i + vec2<i32>(1, 0), 0).a;
    let c = textureLoad(ground_map, i + vec2<i32>(0, 1), 0).a;
    let d = textureLoad(ground_map, i + vec2<i32>(1, 1), 0).a;
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// Head size (m) of each species: yarrow and poppies broad, buttercups small.
fn flower_size(i: u32) -> f32 {
    switch i {
        case 0u: { return 0.06; }
        case 1u: { return 0.045; }
        case 2u: { return 0.07; }
        case 3u: { return 0.032; }
        default: { return 0.045; }
    }
}

struct BladeCell {
    valid: bool,
    cell: vec2<i32>,
    k: u32,
    sp: f32,
    r0: f32,
    r1: f32,
    r2: f32,
    r3: f32,
    xz: vec2<f32>,
    widen: f32,
    dist: f32,
    fade: f32,
};

// One permanent blade per 3x3 block. Both grids use the very same fine
// cell for its position, species, joint samples and wind phase.
fn grass_anchor(block: vec2<i32>) -> vec2<i32> {
    let pick = min(8, i32(9.0 * hash21(block.x, block.y, terrain.seed ^ 0x9E37u)));
    return block * 3 + vec2<i32>(pick % 3, pick / 3);
}

fn blade_cell_init(blade: u32) -> BladeCell {
    var out: BladeCell;
    out.valid = false;
    let near_count = grass.n0 * grass.n0;
    let on_map = grass.parts.x > 0u;
    var ii = blade;
    var part = 0u;
    var origins = vec4<f32>(grass.origin0, grass.origin1);
    if on_map {
        let each = near_count + grass.n1 * grass.n1;
        part = blade / each;
        if part >= grass.parts.x {
            return out;
        }
        ii = blade - part * each;
        origins = grass.part_origin[part];
    }
    let anchor = ii >= near_count;
    let idx = select(ii, ii - near_count, anchor);
    let n = select(grass.n0, grass.n1, anchor);
    let sp = grass.spacing;
    let origin = select(origins.xy, origins.zw, anchor);
    let step_m = select(sp, sp * 3.0, anchor);
    var cell = vec2<i32>(round(origin / step_m)) + vec2<i32>(i32(idx % n), i32(idx / n));
    if anchor {
        cell = grass_anchor(cell);
    } else {
        // Integer division truncates towards zero. Floor also west and
        // south of the origin so each anchor is drawn exactly once.
        let block = vec2<i32>(floor(vec2<f32>(cell) / 3.0));
        if all(cell == grass_anchor(block)) {
            return out;
        }
    }
    let k = terrain.seed;
    let r0 = hash21(cell.x, cell.y, k ^ 0x1111u);
    let r1 = hash21(cell.x, cell.y, k ^ 0x2222u);
    let r2 = hash21(cell.x, cell.y, k ^ 0x3333u);
    let r3 = hash21(cell.x, cell.y, k ^ 0x4444u);
    let xz = (vec2<f32>(cell) + vec2<f32>(r0, r1)) * sp;

    if outside_part(part, xz) {
        return out;
    }

    // Thin the other eight blades radially. Each has its own short
    // taper, so no whole row vanishes as the camera crosses a grid line.
    let dist = map_dist(xz);
    let detail = 1.0 - smoothstep(grass.inner * 0.5, grass.inner, dist);
    var taper = 1.0;
    if !anchor {
        let rank = hash21(cell.x, cell.y, k ^ 0xC19Du) * 0.8;
        taper = smoothstep(0.0, 0.2, detail - rank);
        if taper <= 0.0 {
            return out;
        }
    }
    let widen = inverseSqrt(mix(1.0 / 9.0, 1.0, detail));
    let thin_from = gpg.sward_band.x;
    var fade = 1.0 - smoothstep(grass.outer * 0.65, grass.outer, dist);
    var thin = 1.0 - smoothstep(select(grass.outer * 0.45, thin_from, thin_from > 0.0), grass.outer, dist);
    if grass.dry.w > 0.5 {
        let f = (xz - grass.map_origin) / grass.map_cell;
        let top = f32(grass.map_n - 1u);
        let inside = min(min(f.x, f.y), min(top - f.x, top - f.y)) * grass.map_cell;
        let edge = smoothstep(0.0, 10.0, inside);
        fade = min(fade, edge);
        thin = min(thin, edge);
    }
    let lot = hash21(cell.x, cell.y, k ^ 0xD17Eu);
    // Give distant blades the same soft exit before culling them.
    let remaining = thin * thin * (3.0 - 2.0 * thin);
    fade *= taper * smoothstep(0.0, 0.12, remaining - 0.88 * lot);
    if fade <= 0.0 {
        return out;
    }
    out.valid = true;
    out.cell = cell;
    out.k = k;
    out.sp = sp;
    out.r0 = r0;
    out.r1 = r1;
    out.r2 = r2;
    out.r3 = r3;
    out.xz = xz;
    out.widen = widen;
    out.dist = dist;
    out.fade = fade;
    return out;
}

struct BladeEval {
    valid: bool,
    blade: GrassBlade,
};

fn eval_blade_from_cell(c: BladeCell) -> BladeEval {
    var out: BladeEval;
    out.valid = false;
    let cell = c.cell;
    let k = c.k;
    let sp = c.sp;
    let r0 = c.r0;
    let r1 = c.r1;
    let r2 = c.r2;
    let r3 = c.r3;
    let xz = c.xz;
    let widen = c.widen;
    let dist = c.dist;
    let fade = c.fade;

    var ground_h = 0.0;
    var ground_n = vec3<f32>(0.0, 1.0, 0.0);
    var cover = 0.0;
    var leafy = 1.0;
    var heathy = 0.0;
    var patches = 0.0;
    var grain = 0.0;
    var wild = 0.0;
    var green_here = 1.0;
    var joint = 0.0;
    var at = xz;

    // Clumps: blades gather round tuft centres (about 0.7 m apart).
    let tk = terrain.seed ^ 0x7F7Fu;
    let warp = vec2<f32>(
        value_noise(xz * 0.9, tk ^ 0x1u),
        value_noise(xz * 0.9, tk ^ 0x2u),
    ) * 0.3;
    let rot = mat2x2<f32>(0.8290, 0.5592, -0.5592, 0.8290);
    let q = rot * (xz + warp) / 0.7;
    let q0 = vec2<i32>(floor(q));
    var best = 1e9;
    var tuft_id = q0;
    var tuft_q = q;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let tc = q0 + vec2<i32>(dx, dy);
            let centre = vec2<f32>(tc) + vec2<f32>(
                0.1 + 0.8 * hash21(tc.x, tc.y, tk ^ 0x5555u),
                0.1 + 0.8 * hash21(tc.x, tc.y, tk ^ 0x6666u),
            );
            let d = dot(centre - q, centre - q);
            if d < best {
                best = d;
                tuft_id = tc;
                tuft_q = centre;
            }
        }
    }
    let tuft = transpose(rot) * tuft_q * 0.7 - warp;
    let tuft_h = hash21(tuft_id.x, tuft_id.y, tk ^ 0x7777u);
    let tuft_hue = hash21(tuft_id.x, tuft_id.y, tk ^ 0x8888u);
    let on_map = grass.dry.w > 0.5;
    if on_map {
        let g0 = ground_map_at(xz);
        if g0.w < 0.5 {
            return out;
        }
        let loose = step(0.7, hash21(cell.x, cell.y, k ^ 0x10C5u));
        let pull = (0.25 + 0.25 * hash21(tuft_id.x, tuft_id.y, tk ^ 0x9999u)) * (1.0 - loose);
        at = mix(xz, tuft, pull * (1.0 - g0.z));
        let g = ground_map_at(at);
        if g.w < 0.5 {
            return out;
        }
        let e = grass.map_cell;
        let gx = ground_map_at(at + vec2<f32>(e, 0.0)).x;
        let gz = ground_map_at(at + vec2<f32>(0.0, e)).x;
        ground_h = g.x;
        ground_n = normalize(vec3<f32>(g.x - gx, e, g.x - gz));
        grain = g.z;
        wild = ground_wild_at(at) * (1.0 - grain);
        cover = max(max(g.y, g.z), wild) * sward_slope(ground_n);
        leafy = smoothstep(0.0, 0.6, g.y);
        patches = sward_patches(at, bitcast<u32>(gpg.sward_dry.w));
        green_here = g.y;
    } else {
        let hf = sample_field(xz);
        if hf.water > 0.5 {
            return out;
        }
        let e = 0.6;
        let gx = sample_field(xz + vec2<f32>(e, 0.0)).ground;
        let gz = sample_field(xz + vec2<f32>(0.0, e)).ground;
        ground_h = hf.ground;
        ground_n = normalize(vec3<f32>(hf.ground - gx, e, hf.ground - gz));
        let m = ground_mix(xz, hf.ground, ground_n.y);
        cover = m.w[0] + m.w[1] * 0.55;
        heathy = m.w[1] / max(m.w[0] + m.w[1], 1e-4);
        patches = m.patches;
    }

    var jointed = false;
    if r3 > cover * 1.15 {
        if !on_map || gpg.info.y < 0.5 {
            return out;
        }
        var best_at = xz;
        joint = joint_grass(xz);
        for (var jc = 0u; jc < 2u; jc++) {
            let p = (vec2<f32>(cell) + vec2<f32>(
                hash21(cell.x, cell.y, k ^ (0x9A10u + jc)),
                hash21(cell.x, cell.y, k ^ (0x9B20u + jc)),
            )) * sp;
            let j = joint_grass(p);
            if j > joint {
                joint = j;
                best_at = p;
            }
        }
        if r3 > joint * 1.15 {
            return out;
        }
        at = best_at;
        ground_h = ground_map_at(at).x;
        jointed = true;
        cover = 1.0;
        wild = 0.0;
        grain = 0.0;
    }

    let r4 = hash21(cell.x, cell.y, k ^ 0x5A5Au);
    let r5 = hash21(cell.x, cell.y, k ^ 0xA5A5u);
    let sward_seed = bitcast<u32>(gpg.sward_dry.w);
    var species = sward_species(at, sward_seed);
    if r5 < 0.3 {
        species = u32(r5 / 0.3 * 5.0) % 5u;
    }
    let flower_p = select(0.0, sward_flowers(grass.extra.x, green_here, cover, wild,
        sward_drift(at, sward_seed), sward_cluster(at, sward_seed)), on_map);
    var kind = 0u;
    if r4 < flower_p {
        kind = 1u;
    } else if r4 < flower_p + 0.16 * wild {
        kind = 2u;
    } else if on_map && grain < 0.5 {
        var clover_patch = smoothstep(0.35, 0.75, value_noise(at * 0.35, terrain.seed ^ 0x7C10u) * 0.5 + 0.5);
        clover_patch = select(clover_patch, 0.9, jointed);
        if r4 > 1.0 - 0.55 * clover_patch * (1.0 - wild) {
            kind = 3u;
        }
    }

    let tall = 0.7 + 0.6 * (value_noise(xz * 0.07, terrain.seed ^ 0x6161u) * 0.5 + 0.5);
    let even = mix(0.55 + 0.9 * r0 * r1 + 0.25 * r3, 0.9 + 0.2 * r0, grain);
    let tufted = mix(0.7 + 0.6 * tuft_h, 1.0, grain);
    var h = grass.height * even * tufted * mix(tall, 2.0 + 0.2 * tall, grain)
        * mix(1.0, 0.55, heathy) * mix(1.0, 2.1, wild) * fade * clamp(cover * 1.4, 0.35, 1.0);
    h *= mix(1.0, mix(0.5, 1.0, grain), smoothstep(12.0, grass.outer, dist));
    if kind == 1u || kind == 2u {
        h = grass.height * (0.9 + 0.9 * wild) * (0.75 + 0.5 * r0) * fade;
    } else if kind == 3u {
        h = (0.05 + 0.06 * r0) * fade;
    }
    if jointed {
        h *= 0.35 + 0.3 * r0;
    }
    let trod = trodden_at(at);
    if kind != 0u && trod.z > 0.3 {
        // Heads and leaves are trampled off.
        kind = 0u;
    }
    h *= 1.0 - 0.62 * trod.z;
    if h < 0.025 {
        return out;
    }

    let yaw = r1 * 6.2831853;
    var side = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    var eye_to = vec2<f32>(frame.eye.x - at.x, frame.eye.z - at.y);
    if grass.parts.x > 0u {
        let foot = vec3<f32>(at.x, ground_h, at.y);
        eye_to = ((frame.eye - from_map(foot)) * map_frame(foot)).xz;
    }
    let to_eye = normalize(vec3<f32>(eye_to.x, 0.0, eye_to.y) + vec3<f32>(1e-4, 0.0, 0.0));
    let facing_cam = vec3<f32>(-to_eye.z, 0.0, to_eye.x);
    // Turn smoothly through edge-on. A sign flip here reverses the
    // lean and lighting of a blade in a single frame.
    let turn = clamp(dot(side, facing_cam) * 5.0, -1.0, 1.0);
    side = select(normalize(side + 0.82 * turn * facing_cam), facing_cam, kind != 0u);
    let fwd = vec3<f32>(-side.z, 0.0, side.x);

    let head = flower_size(species) * (1.0 + 0.5 * r3) * mix(1.2, 2.2, smoothstep(6.0, 30.0, dist)) * 1.5;
    let width = (0.024 + 0.017 * r3) * widen * mix(1.0, 1.6, heathy) * mix(1.0, 0.55, grain)
        * sqrt(h / grass.height) * mix(1.0, 0.6, wild);
    let leaf = (0.05 + 0.03 * r3) * mix(1.0, 1.8, smoothstep(6.0, 30.0, dist));

    let wind_dir = vec3<f32>(0.9216, 0.0, 0.3871);
    let wave = sin(dot(at, wind_dir.xz) * 0.18 - grass.time * 1.7 + value_noise(at * 0.05, terrain.seed) * 2.0);
    let flutter = sin(grass.time * 4.3 + r0 * 30.0 + dot(at, vec2<f32>(0.9, 0.4)));
    let gust = grass.wind * (0.35 + 0.4 * (wave * 0.5 + 0.5)) + grass.wind * 0.06 * flutter;
    // Most blades stand, some arch over: a sward of straight ones is spikes.
    let lean = (0.14 + 0.7 * r2 * r2 * (1.0 - 0.7 * grain)) * h * mix(1.0, 1.25, wild) * select(1.0, 0.4, kind != 0u);
    var bend = fwd * lean + wind_dir * gust * h * 0.75;
    if kind == 3u {
        bend = wind_dir * gust * h * 0.3;
    }
    if trod.z > 0.0 {
        // Combed over the way it went, a little to either side.
        let astray = vec2<f32>(-trod.y, trod.x) * (r2 - 0.5) * 0.9;
        let over = normalize(trod.xy + astray) * h * 2.4;
        bend = mix(bend, vec3<f32>(over.x, 0.0, over.y), trod.z);
    }

    // Colour at root (t=0) and tip (t=1).
    var base0 = terrain.grass.rgb;
    var base1 = base0;
    if on_map {
        let sw_seed = bitcast<u32>(gpg.sward_dry.w);
        let sw_g = sward_green(at, cover, leafy, grass.dry.rgb, sw_seed);
        base0 = mix(sw_g, sward_straw(at, 0.0, sw_seed), grain) * select(1.0, 0.75, jointed);
        base1 = mix(sw_g, sward_straw(at, 1.0, sw_seed), grain) * select(1.0, 0.75, jointed);
    } else {
        let layer = select(0, 1, heathy > 0.5);
        let uv = vec2<f32>(xz.x, -xz.y) * layer_tile(layer);
        if layers.inv_tile_b.y >= 0.5 {
            base0 = textureSampleLevel(layer_albedo, layer_sampler, uv, layer, 5.0).rgb;
        }
        base1 = base0;
    }
    let tone = (0.78 + 0.44 * r2)
        * (0.88 + 0.24 * (patches * 0.5 + 0.5))
        * mix(vec3<f32>(1.06, 1.04, 0.8), vec3<f32>(0.9, 1.0, 1.08), tuft_hue)
        * (0.85 + 0.3 * tuft_h);
    base0 *= tone;
    base1 *= tone;
    let clump = select(
        smoothstep(0.55, 0.9, value_noise(at * 0.11, terrain.seed ^ 0x9191u) * 0.5 + 0.5),
        sward_clump(at, bitcast<u32>(gpg.sward_dry.w)),
        on_map,
    );
    let dry_k = clamp(0.32 * clump + 0.25 * step(0.93, r3) + 0.1 * wild, 0.0, 0.7);
    let dry0 = vec3<f32>(0.62, 0.56, 0.3) * dot(base0, vec3<f32>(0.33)) * 2.4;
    let dry1 = vec3<f32>(0.62, 0.56, 0.3) * dot(base1, vec3<f32>(0.33)) * 2.4;
    base0 = mix(base0, dry0, dry_k);
    base1 = mix(base1, dry1, dry_k);
    if kind == 1u {
        base1 = flower_species(species) * (0.85 + 0.3 * r2);
    } else if kind == 3u {
        base0 = mix(base0, vec3<f32>(0.06, 0.15, 0.045), 0.75) * (0.85 + 0.3 * r2);
        base1 = base0;
    } else if kind == 2u {
        base1 = mix(vec3<f32>(0.55, 0.45, 0.24), vec3<f32>(0.32, 0.2, 0.24), step(0.6, r5));
    }

    let root_y = ground_h - select(0.0, 0.04, on_map);
    var size_val = width;
    var head_w = 0.0;
    if kind == 1u {
        size_val = head * fade;
        head_w = f32(species) + 0.25 + 0.5 * r5;
    } else if kind == 3u {
        size_val = leaf * fade;
        head_w = 5.0 + 0.25 + 0.5 * r5;
    }

    var b: GrassBlade;
    b.root_h = vec4<f32>(at.x, root_y, at.y, h);
    b.side_bend = vec4<f32>(side.x, side.z, bend.x, bend.z);
    b.size_meta = vec4<f32>(
        size_val,
        head_w,
        bitcast<f32>(pack2x16snorm(ground_n.xz)),
        bitcast<f32>(kind),
    );
    b.color_extra = vec4<u32>(
        pack2x16float(base0.rg),
        pack2x16float(vec2<f32>(base0.b, base1.r)),
        pack2x16float(base1.gb),
        bitcast<u32>(ground_h - 0.05),
    );
    out.valid = true;
    out.blade = b;
    return out;
}

// ----------------------------------------------------------------- tufts
// Beyond the blades and the small plants: flat pictures of whole tufts and
// bushes, turned to the eye, of what grows at the place in its own colours and
// amounts (the wide ground map). They give far land its rough outline back.

fn wide_at(i: vec2<i32>) -> vec4<f32> {
    return textureLoad(wide_map, i, 0);
}

fn wide_height(xz: vec2<f32>) -> f32 {
    let f = clamp((xz - grass.far_map.xy) / grass.far_map.z, vec2<f32>(0.0), vec2<f32>(grass.far_map.w - 1.001));
    let i = vec2<i32>(floor(f));
    let t = f - floor(f);
    // As the ground is drawn: two triangles to a cell (FarTileMesh).
    let a = wide_at(i).x;
    let b = wide_at(i + vec2<i32>(1, 0)).x;
    let c = wide_at(i + vec2<i32>(0, 1)).x;
    let d = wide_at(i + vec2<i32>(1, 1)).x;
    if t.x + t.y < 1.0 {
        return a + (b - a) * t.x + (c - a) * t.y;
    }
    return d + (c - d) * (1.0 - t.x) + (b - d) * (1.0 - t.y);
}

struct TuftCell {
    valid: bool,
    cell: vec2<i32>,
    xz: vec2<f32>,
    dist: f32,
    // 0..1: how far it has come up.
    up: f32,
};

// A card is mostly its shaded foot, where blades show their lit tips.
const TUFT_TONE: f32 = 1.55;
// Where the first stand-ins for low plants show and where all of them do.
const PLANTS_FROM_M: f32 = 55.0;
const PLANTS_FULL_M: f32 = 120.0;

fn tuft_cell(i: u32) -> TuftCell {
    var out: TuftCell;
    let n = u32(grass.tufts.x);
    let sp = grass.tufts.y;
    let reach = grass.tufts.w;
    let cell = vec2<i32>(floor((frame.eye.xz - vec2<f32>(reach)) / sp)) + vec2<i32>(i32(i % n), i32(i / n));
    let k = terrain.seed ^ 0x7AF7u;
    out.cell = cell;
    out.xz = (vec2<f32>(cell) + vec2<f32>(hash21(cell.x, cell.y, k), hash21(cell.x, cell.y, k ^ 0x22u))) * sp;
    out.dist = length(out.xz - frame.eye.xz);
    // They come in one by one as the blades thin, and go one by one.
    let lot = hash21(cell.x, cell.y, k ^ 0x33u);
    let comes = smoothstep(0.0, 0.15, smoothstep(grass.tufts.z, grass.outer * 0.8, out.dist) * 1.15 - lot);
    let goes = smoothstep(0.0, 0.15, (1.0 - smoothstep(reach * 0.4, reach, out.dist)) * 1.15 - lot);
    out.up = comes * goes;
    out.valid = out.up > 0.0;
    return out;
}

fn eval_tuft(c: TuftCell) -> BladeEval {
    var out: BladeEval;
    out.valid = false;
    let m = grass.far_map;
    let xz = c.xz;
    let f = (xz - m.xy) / m.z;
    if m.w < 2.0 || min(f.x, f.y) < 1.0 || max(f.x, f.y) > m.w - 3.0 {
        return out;
    }
    let k = terrain.seed ^ 0x7AF7u;
    let cell = c.cell;
    let r0 = hash21(cell.x, cell.y, k ^ 0x44u);
    let r1 = hash21(cell.x, cell.y, k ^ 0x55u);
    let r2 = hash21(cell.x, cell.y, k ^ 0x66u);
    let r3 = hash21(cell.x, cell.y, k ^ 0x77u);
    let side_m = i32(m.w);
    // One of the four samples round it, the nearer the likelier: the edge of a
    // meadow frays instead of running along the map's cells.
    let pick = vec2<i32>(floor(f + vec2<f32>(r2, r3)));
    let g = wide_at(pick);
    let stand = wide_at(pick + vec2<i32>(0, side_m));
    let ground_h = wide_height(xz);
    let e = m.z * 0.5;
    let ground_n = normalize(vec3<f32>(
        wide_height(xz - vec2<f32>(e, 0.0)) - wide_height(xz + vec2<f32>(e, 0.0)), 2.0 * e,
        wide_height(xz - vec2<f32>(0.0, e)) - wide_height(xz + vec2<f32>(0.0, e))));
    let slope = sward_slope(ground_n);
    let wild = g.w * (1.0 - g.z);
    let cover = max(max(g.y, g.z), wild) * slope;
    let seed = bitcast<u32>(gpg.sward_dry.w);
    // They are larger than life and grow with the distance, as they thin out.
    let far = smoothstep(grass.outer, grass.tufts.w, c.dist);
    var h = 0.0;
    var width = 0.0;
    var base0 = vec3<f32>(0.0);
    var base1 = vec3<f32>(0.0);
    var style = 6u;
    var flowers = 0.0;
    // A plant where plants stand: as many as cover their share of the ground.
    let lump = value_noise(xz * 0.4, seed ^ 0x2F19u) * 0.5 + 0.5;
    // (From where the small plants themselves end, in metres: on a lower grass
    // setting they came among them, and went as one walked up to them.)
    let plants = stand.y * slope * smoothstep(0.75 - stand.y, 1.05 - stand.y, lump) * 1.2
        * smoothstep(max(grass.outer * 0.8, PLANTS_FROM_M), max(grass.outer * 2.0, PLANTS_FULL_M), c.dist);
    if r0 < plants {
        let bits = u32(stand.x);
        let root = vec3<f32>(vec3<u32>(bits, bits >> 5u, bits >> 10u) & vec3<u32>(31u)) / 31.0;
        h = stand.z * (0.7 + 0.6 * r1) * mix(1.0, 1.35, far);
        // It grows as one goes away from it, and does not jump up.
        h *= smoothstep(0.0, 0.08, plants - r0);
        width = clamp(h * (1.3 + 0.7 * r2), 0.1, 2.4);
        base1 = root * root * (0.8 + 0.5 * r3) * TUFT_TONE;
        base0 = base1;
        style = 7u;
    } else {
        // (A cell is a meadow's own stretch of 1.3 square metres.)
        if hash21(cell.x, cell.y, k ^ 0x88u) > cover * 1.15 {
            return out;
        }
        let tall = 0.7 + 0.6 * (value_noise(xz * 0.07, terrain.seed ^ 0x6161u) * 0.5 + 0.5);
        h = grass.height * mix(tall, 2.0 + 0.2 * tall, g.z) * (0.75 + 0.5 * r1) * mix(1.0, 2.1, wild)
            * mix(1.2, 1.7, far) * clamp(cover * 1.4, 0.6, 1.0);
        // (On thin ground a few blades together, in a meadow a whole clump.)
        width = (0.55 + 0.45 * r2) * mix(1.0, 1.9, far) * mix(0.5, 1.0, smoothstep(0.15, 0.7, cover));
        let green = sward_green(xz, cover, smoothstep(0.0, 0.6, g.y), grass.dry.rgb, seed);
        base0 = mix(green, sward_straw(xz, 0.0, seed), g.z);
        base1 = mix(green, sward_straw(xz, 1.0, seed), g.z);
        let tone = TUFT_TONE * (0.8 + 0.4 * r3) * (0.88 + 0.24 * (sward_patches(xz, seed) * 0.5 + 0.5))
            * mix(vec3<f32>(1.06, 1.04, 0.8), vec3<f32>(0.9, 1.0, 1.08), r1);
        let dry_k = clamp(0.32 * sward_clump(xz, seed) + 0.1 * wild, 0.0, 0.7);
        let dry = vec3<f32>(0.62, 0.56, 0.3) * dot(base1, vec3<f32>(0.33)) * 2.4;
        base0 = mix(base0, dry, dry_k) * tone;
        base1 = mix(base1, dry, dry_k) * tone;
        flowers = sward_flowers(grass.extra.x, g.y, cover, wild, sward_drift(xz, seed), 0.5);
    }
    h *= c.up;
    if h < 0.06 {
        return out;
    }
    let to_eye = normalize(frame.eye.xz - xz + vec2<f32>(1e-4, 0.0));
    let species = sward_species(xz, seed);
    // Its foot goes into the ground, deeper far off, where that is drawn coarser.
    let sunk = 0.05 + 0.15 * smoothstep(80.0, 250.0, c.dist);
    let bend = vec2<f32>(0.9216, 0.3871) * grass.wind * h * 0.2
        * (0.4 + 0.6 * sin(dot(xz, vec2<f32>(0.166, 0.07)) - grass.time * 1.7 + r0 * 2.0));
    var b: GrassBlade;
    b.root_h = vec4<f32>(xz.x, ground_h - sunk, xz.y, h + sunk);
    b.side_bend = vec4<f32>(-to_eye.y, to_eye.x, bend.x, bend.y);
    b.size_meta = vec4<f32>(width, f32(style) + 0.02 + 0.96 * r3,
        bitcast<f32>(pack2x16snorm(ground_n.xz)), bitcast<f32>(4u));
    b.color_extra = vec4<u32>(
        pack2x16float(base0.rg),
        pack2x16float(vec2<f32>(base0.b, base1.r)),
        pack2x16float(base1.gb),
        pack2x16float(vec2<f32>(min(flowers * 3.0, 0.6), f32(species))),
    );
    out.valid = true;
    out.blade = b;
    return out;
}

// ---------------------------------------------------------------- stones
fn stone_corner(c: u32, cell: vec2<i32>, k: u32) -> vec3<f32> {
    // A broken block: corners 0..5 the foot, sunk into the ground, 6..11 the
    // rim of the top above them, drawn in, 12 the middle of the top. The top
    // is a face out of level, so the stone is no tent and no pillow.
    let tilt = vec2<f32>(hash21(cell.x, cell.y, k ^ 0x71u), hash21(cell.x, cell.y, k ^ 0x72u)) - 0.5;
    if c == 12u {
        return vec3<f32>(0.0, 0.5, 0.0);
    }
    let i = c % 6u;
    let a = (f32(i) + 0.7 * (hash21(cell.x, cell.y, k ^ (0x80u + i)) - 0.5)) * 1.0471976;
    let foot = 0.65 + 0.5 * hash21(cell.x, cell.y, k ^ (0x90u + i));
    if c < 6u {
        return vec3<f32>(cos(a) * foot, -0.35, sin(a) * foot);
    }
    let drawn = hash21(cell.x, cell.y, k ^ (0xA0u + i));
    let reach = foot * (0.55 + 0.37 * drawn);
    let q = vec2<f32>(cos(a), sin(a)) * reach;
    return vec3<f32>(q.x, 0.44 + dot(q, tilt) * 0.55 + 0.08 * drawn, q.y);
}

struct StoneCell {
    valid: bool,
    cell: vec2<i32>,
    k: u32,
    r0: f32,
    r2: f32,
    r3: f32,
    xz: vec2<f32>,
    dist: f32,
    reach: f32,
};

fn stone_cell_init(stone: u32) -> StoneCell {
    var out: StoneCell;
    out.valid = false;
    let reach = grass.extra.y;
    let sp = grass.extra.z;
    let n = u32(grass.extra.w);
    if reach <= 0.0 || n == 0u || gpg.info.x < 0.5 {
        return out;
    }
    var ii = stone;
    var part = 0u;
    var eye_xz = frame.eye.xz;
    if grass.parts.x > 0u {
        part = stone / (n * n);
        if part >= grass.parts.x {
            return out;
        }
        ii = stone - part * n * n;
        eye_xz = grass.part_eye[part].xy;
    }
    let base_cell = vec2<i32>(floor((eye_xz - vec2<f32>(reach)) / sp));
    let cell = base_cell + vec2<i32>(i32(ii % n), i32(ii / n));
    let k = terrain.seed ^ 0x5701u;
    let r0 = hash21(cell.x, cell.y, k ^ 0x11u);
    let r1 = hash21(cell.x, cell.y, k ^ 0x22u);
    let r2 = hash21(cell.x, cell.y, k ^ 0x33u);
    let r3 = hash21(cell.x, cell.y, k ^ 0x44u);
    let xz = (vec2<f32>(cell) + vec2<f32>(0.15 + 0.7 * r0, 0.15 + 0.7 * r1)) * sp;
    let dist = map_dist(xz);
    if dist > reach || outside_part(part, xz) {
        return out;
    }
    let m = gpg.near;
    if m.w < 2.0 {
        return out;
    }
    let span = m.z * (m.w - 1.0);
    let dm = min(xz - m.xy, m.xy + vec2<f32>(span) - xz);
    if min(dm.x, dm.y) <= 0.0 {
        return out;
    }
    out.valid = true;
    out.cell = cell;
    out.k = k;
    out.r0 = r0;
    out.r2 = r2;
    out.r3 = r3;
    out.xz = xz;
    out.dist = dist;
    out.reach = reach;
    return out;
}

// The steepest ground a loose stone stays on (rise per metre, 42 degrees).
const STONE_REPOSE: f32 = 0.9;
// How far a loose stone's foot reaches into the ground below its shape: the
// height it is laid above the map, and a share of its radius for the slope.
const STONE_FOOT_M: f32 = 0.04;
const STONE_FOOT: f32 = 0.45;

struct StoneEval {
    valid: bool,
    stone: StoneInstance,
};

fn eval_stone_from_cell(c: StoneCell) -> StoneEval {
    var out: StoneEval;
    out.valid = false;
    let cell = c.cell;
    let k = c.k;
    let xz = c.xz;
    let dist = c.dist;
    let reach = c.reach;
    let m = gpg.near;

    var wt: GpWeights;
    gp_map_add(&wt, gpg_near, m, xz, 1.0, i32(gpg.info.x));
    var amount = 0.0;
    var col = vec3<f32>(0.0);
    var size = 0.0;
    var sw = 0.0;
    var ground = vec4<f32>(0.0);
    for (var j = 0; j < wt.n; j++) {
        let i = wt.id[j];
        ground += vec4<f32>(gpg.mean_rgb[i].rgb, 1.0) * wt.w[j];
        let st = gpg.stones[i];
        if st.w <= 0.0 {
            continue;
        }
        let w = wt.w[j];
        amount += w * st.w;
        col += w * st.rgb;
        size += w * gpg.stone_size[i / 4][i % 4];
        sw += w;
    }
    let drift = 0.55 + 0.9 * (value_noise(xz * 0.35, k ^ 0x99u) * 0.5 + 0.5);
    let fade = 1.0 - smoothstep(reach * 0.55, reach, dist);
    if sw <= 0.0 || c.r2 > amount * drift || hash21(cell.x, cell.y, k ^ 0x55u) > fade {
        return out;
    }
    col /= sw;
    size /= sw;
    let g = ground_map_at(xz);
    if g.w < 0.5 {
        return out;
    }
    let e = grass.map_cell;
    let gx = ground_map_at(xz + vec2<f32>(e, 0.0)).x;
    let gz = ground_map_at(xz + vec2<f32>(0.0, e)).x;
    // On ground steeper than loose stone lies on it would have rolled off. All
    // four sides are asked: on the brow of a cliff the map runs a straight line
    // to the next sample, over the edge, and a stone there hung in the air.
    let behind = vec2<f32>(ground_map_at(xz - vec2<f32>(e, 0.0)).x, ground_map_at(xz - vec2<f32>(0.0, e)).x);
    let falls = max(abs(vec2<f32>(gx, gz) - g.x), abs(behind - g.x));
    if max(falls.x, falls.y) > STONE_REPOSE * e {
        return out;
    }
    let ground_n = normalize(vec3<f32>(g.x - gx, e, g.x - gz));
    let r = size * 0.5 * mix(0.25, 1.0, c.r3 * c.r3) * mix(1.0, 0.6, smoothstep(reach * 0.4, reach, dist));
    let rs = vec2<f32>(hash21(cell.x, cell.y, k ^ 0x65u), hash21(cell.x, cell.y, k ^ 0x66u));
    let flat_y = 0.45 + 0.5 * hash21(cell.x, cell.y, k ^ 0x67u);
    let yaw = c.r0 * 6.2831853;
    var up = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), ground_n, 0.7));
    var at = vec3<f32>(xz.x, g.x + 0.03 - r * 0.1, xz.y);
    if grass.parts.x > 0u {
        up = map_frame(at) * up;
        at = from_map(at);
    }
    let tint = mix(vec3<f32>(1.06, 0.98, 0.9), vec3<f32>(0.92, 0.97, 1.04), rs.x);
    let final_col = col * tint * (0.65 + 0.6 * rs.y);

    var s: StoneInstance;
    s.pos_r = vec4<f32>(at, r);
    s.up_flat = vec4<f32>(up, flat_y);
    s.color_g = vec4<f32>(final_col, g.x);
    s.cell_yaw = vec4<f32>(bitcast<f32>(cell.x), bitcast<f32>(cell.y), yaw, gp_snowed(ground.rgb / max(ground.w, 1e-3)));
    out.valid = true;
    out.stone = s;
    return out;
}
"#;

/// Compute compaction entry points for grass blades (split into solid vs
/// cutout ranges in a double-ended buffer) and loose stones.
pub(crate) const GRASS_COMPUTE_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> cull: GrassCullParams;
@group(1) @binding(1) var<storage, read_write> blades_out: array<GrassBlade>;
@group(1) @binding(2) var<storage, read_write> stones_out: array<StoneInstance>;
@group(1) @binding(3) var<storage, read_write> indirect_out: array<atomic<u32>>;

fn aabb_in_frustum(c: vec3<f32>, e: vec3<f32>) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let p = cull.planes[i];
        let r = dot(e, abs(p.xyz));
        if dot(p.xyz, c) + p.w < -r {
            return false;
        }
    }
    return true;
}

fn cull_tuft(i: u32) {
    let c = tuft_cell(i);
    if !c.valid {
        return;
    }
    let half = 0.5 * (cull.wide_y.y - cull.wide_y.x) + 2.5;
    let mid = vec3<f32>(c.xz.x, 0.5 * (cull.wide_y.x + cull.wide_y.y), c.xz.y);
    if !aabb_in_frustum(mid, vec3<f32>(2.0, half, 2.0)) {
        return;
    }
    let ev = eval_tuft(c);
    let h = ev.blade.root_h.w;
    if !ev.valid || !sphere_in_frustum(ev.blade.root_h.xyz + vec3<f32>(0.0, h * 0.5, 0.0), h + ev.blade.size_meta.x * 0.5) {
        return;
    }
    let slot = atomicAdd(&indirect_out[5], 1u);
    if slot < cull.counts.z {
        blades_out[cull.counts.z - 1u - slot] = ev.blade;
    }
}

// Whether the ground at a point of the map can be in sight at all, whatever
// stands there.
fn column_shows(xz: vec2<f32>, margin: f32, tall: f32) -> bool {
    let y_mid = 0.5 * (cull.y_bounds.x + cull.y_bounds.y);
    let y_half = 0.5 * (cull.y_bounds.y - cull.y_bounds.x) + tall;
    let mid = vec3<f32>(xz.x, y_mid, xz.y);
    if grass.parts.x > 0u {
        return aabb_in_frustum(from_map(mid), vec3<f32>(y_half + margin));
    }
    return aabb_in_frustum(mid, vec3<f32>(margin, y_half, margin));
}

fn sphere_in_frustum(c: vec3<f32>, r: f32) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let p = cull.planes[i];
        if dot(p.xyz, c) + p.w < -r {
            return false;
        }
    }
    return cull.y_bounds.z == 0.0 || may_show(c-vec3<f32>(r),c+vec3<f32>(r));
}

@compute @workgroup_size(64)
fn cs_cull_grass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ii = gid.x;
    if ii >= cull.counts.x {
        return;
    }
    if ii >= cull.counts.x - cull.tufts.x {
        cull_tuft(ii - (cull.counts.x - cull.tufts.x));
        return;
    }
    let c = blade_cell_init(ii);
    if !c.valid {
        return;
    }
    // Frustum-cull the cell's vertical column before Voronoi and ground-map lookups.
    if !column_shows(c.xz, 1.0 + c.sp, 2.5) {
        return;
    }
    let ev = eval_blade_from_cell(c);
    if !ev.valid {
        return;
    }
    // Tight 3D frustum test once exact ground height and blade height are known.
    let h = ev.blade.root_h.w;
    let centre = from_map(ev.blade.root_h.xyz + vec3<f32>(0.0, h * 0.5, 0.0));
    let radius = h * 1.2 + ev.blade.size_meta.x + 0.35;
    if !sphere_in_frustum(centre, radius) {
        return;
    }
    let kind = bitcast<u32>(ev.blade.size_meta.w);
    let cap = cull.counts.z;
    if kind == 1u || kind == 3u {
        // Cutout flower/clover heads compact from the back of the shared buffer.
        let slot = atomicAdd(&indirect_out[5], 1u);
        if slot < cap {
            blades_out[cap - 1u - slot] = ev.blade;
        }
    } else {
        // Plain blades and seed heads compact from the front (no discard -> Early-Z).
        let slot = atomicAdd(&indirect_out[1], 1u);
        if slot < cap {
            blades_out[slot] = ev.blade;
        }
    }
}

@compute @workgroup_size(64)
fn cs_cull_stones(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ii = gid.x;
    if ii >= cull.counts.y {
        return;
    }
    let c = stone_cell_init(ii);
    if !c.valid {
        return;
    }
    if !column_shows(c.xz, 1.5, 2.0) {
        return;
    }
    let ev = eval_stone_from_cell(c);
    if !ev.valid {
        return;
    }
    let r = ev.stone.pos_r.w;
    if !sphere_in_frustum(ev.stone.pos_r.xyz, r * 1.5 + 0.15) {
        return;
    }
    let slot = atomicAdd(&indirect_out[9], 1u);
    if slot < cull.counts.w {
        stones_out[slot] = ev.stone;
    }
}
"#;

/// Render entry points for compute-compacted grass & stones (main view) and
/// direct portal grass & stones, with split Early-Z solid vs cutout fragment
/// shaders and single-pass two-sided lamp shading.
pub(crate) const GRASS_RENDER_WGSL: &str = r#"
@group(3) @binding(6) var<uniform> grass_cull: GrassCullParams;
@group(3) @binding(7) var<storage, read> compact_blades: array<GrassBlade>;
@group(3) @binding(8) var<storage, read> compact_stones: array<StoneInstance>;

struct GrassOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) seen_p: vec3<f32>, // from the eye (see pipeline.rs)
    @location(1) n: vec3<f32>,
    @location(2) color: vec3<f32>,
    // 0 at the root, 1 at the tip.
    @location(3) t: f32,
    // A flower head: x, y across and along it (-1..1 on its diamond), z 1 on
    // the head's triangles, w the species. A stone: x its share of the land's snow.
    @location(4) head: vec4<f32>,
};

fn grass_none() -> GrassOut {
    var out: GrassOut;
    // Behind the far plane in every API: the triangle is clipped away.
    out.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    out.seen_p = vec3<f32>(0.0);
    out.n = vec3<f32>(0.0, 1.0, 0.0);
    out.color = vec3<f32>(0.0);
    out.t = 0.0;
    out.head = vec4<f32>(0.0);
    return out;
}

fn build_blade_vertex(vi: u32, b: GrassBlade) -> GrassOut {
    let root = b.root_h.xyz;
    let h = b.root_h.w;
    let side = vec3<f32>(b.side_bend.x, 0.0, b.side_bend.y);
    let fwd = vec3<f32>(-side.z, 0.0, side.x);
    let bend = vec3<f32>(b.side_bend.z, 0.0, b.side_bend.w);
    let size_val = b.size_meta.x;
    let head_w = b.size_meta.y;
    let nxz = unpack2x16snorm(bitcast<u32>(b.size_meta.z));
    let ground_n = vec3<f32>(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 0.0)), nxz.y);
    let kind = bitcast<u32>(b.size_meta.w);

    let c0_rg = unpack2x16float(b.color_extra.x);
    let c0b_c1r = unpack2x16float(b.color_extra.y);
    let c1_gb = unpack2x16float(b.color_extra.z);
    let base0 = vec3<f32>(c0_rg.x, c0_rg.y, c0b_c1r.x);
    let base1 = vec3<f32>(c0b_c1r.y, c1_gb.x, c1_gb.y);

    let seg = min(vi / 2u, 3u);
    var t = f32(seg) / 3.0;
    var flower_t = array<f32, 4>(0.0, 0.86, 0.93, 1.0);
    var seed_t = array<f32, 4>(0.0, 0.66, 0.8, 1.0);
    if kind == 1u {
        let fk = clamp(size_val / max(h, 0.05), 0.02, 0.4);
        flower_t = array<f32, 4>(0.0, 1.0 - fk, 1.0 - 0.5 * fk, 1.0);
        t = flower_t[seg];
    } else if kind == 2u {
        t = seed_t[seg];
    }
    var across = select(-0.5, 0.5, (vi & 1u) == 1u);
    if vi >= 6u {
        across = 0.0;
    }
    var width = size_val;
    var taper = pow(max(1.0 - t, 0.0), 0.7);
    if kind == 1u {
        width = select(0.006, size_val, seg == 2u);
        taper = 1.0;
    } else if kind == 2u {
        width = select(0.005, 0.016, seg == 2u);
        taper = 1.0;
    } else if kind == 4u {
        // A card, cut to a point only above its picture.
        var card_t = array<f32, 4>(0.0, 0.45, 0.85, 1.0);
        t = card_t[seg];
        taper = 1.0;
    }

    let bend_len = length(bend);
    let turn = map_frame(root);
    let up_h = h * inverseSqrt(1.0 + (bend_len * bend_len) / max(h * h, 1e-6));
    var p = root
        + side * (across * width * taper)
        + vec3<f32>(0.0, up_h * t, 0.0)
        + bend * (t * t);
    if kind == 3u {
        let leaf = size_val;
        let top = root + vec3<f32>(0.0, h, 0.0) + bend;
        if seg == 0u {
            let stalk_y = bitcast<f32>(b.color_extra.w);
            p = vec3<f32>(root.x, stalk_y, root.z) + side * (across * 0.004);
        } else if seg == 1u {
            p = top - fwd * leaf;
        } else if seg == 2u {
            p = top + side * (across * 2.0 * leaf) + vec3<f32>(0.0, 0.006, 0.0);
        } else {
            p = top + fwd * leaf;
        }
    }

    let tangent = normalize(vec3<f32>(0.0, up_h, 0.0) + bend * (2.0 * t) + vec3<f32>(0.0, 1e-4, 0.0));
    let face = normalize(cross(side, tangent));
    // Bent towards the ground's normal only partly, so each blade catches
    // the sun by its own facing and the sward shows its blades.
    var nrm = normalize(mix(face, ground_n, 0.45 + 0.35 * t));
    if kind == 0u {
        // Folded along the midrib: its two halves catch the light apart.
        nrm = normalize(nrm + side * across * 1.1);
    } else if kind == 3u {
        nrm = normalize(ground_n + face * 0.12);
    } else if kind == 4u {
        // Round, as a tuft is, and lit from above like the ground it stands on.
        nrm = normalize(ground_n * 1.4 + side * across * 0.9 + face * 0.3);
    }

    var base = mix(base0, base1, t);
    if kind == 1u || kind == 2u {
        base = select(base0, base1, seg >= 2u);
    } else if kind == 3u {
        base = base0;
    }

    if grass.parts.x > 0u {
        p = from_map(root) + turn * (p - root);
        nrm = turn * nrm;
    }

    var out: GrassOut;
    out.clip = frame.view_proj * vec4<f32>(land_bend(p, frame.eye, frame.land_curve), 1.0);
    out.seen_p = p - frame.eye;
    out.n = nrm;
    out.color = base;
    out.t = t;
    out.head = vec4<f32>(across * 2.0, 0.0, 0.0, 0.0);
    if (kind == 1u || kind == 3u) && seg >= 1u {
        let hx = select(0.0, select(-1.0, 1.0, (vi & 1u) == 1u), seg == 2u);
        let hy = select(select(-1.0, 0.0, seg == 2u), 1.0, seg == 3u);
        out.head = vec4<f32>(hx, hy, 1.0, head_w);
    }
    if kind == 4u {
        // z: 2 and the share of flowers among its tips; the species rides in
        // the style's place past 8.
        let flowers = unpack2x16float(b.color_extra.w);
        out.head = vec4<f32>(across * 2.0, t, 2.0 + flowers.x, head_w + 8.0 * flowers.y);
    }
    return out;
}

@vertex
fn vs_grass_solid(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GrassOut {
    return build_blade_vertex(vi, compact_blades[ii]);
}

@vertex
fn vs_grass_cutout(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GrassOut {
    let cap = grass_cull.counts.z;
    return build_blade_vertex(vi, compact_blades[cap - 1u - ii]);
}

@vertex
fn vs_grass_portal(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GrassOut {
    let c = blade_cell_init(ii);
    if !c.valid {
        return grass_none();
    }
    let ev = eval_blade_from_cell(c);
    if !ev.valid {
        return grass_none();
    }
    return build_blade_vertex(vi, ev.blade);
}

// A flower head's shape and colour at (x, y) on its diamond: 0 where it is
// cut away. Poppies are four broad petals round a dark eye, cornflowers a
// ragged ring, yarrow a flat cushion of tiny florets, buttercups five
// glossy petals, knapweed a tufted purple button.
fn flower_head(h: vec4<f32>, base: vec3<f32>) -> vec4<f32> {
    let species = u32(floor(h.w));
    let r = length(h.xy) / 0.7071;
    let a = atan2(h.y, h.x) + fract(h.w) * 6.2831853;
    var edge = 1.0;
    var col = flower_species(species);
    switch species {
        case 0u: {
            // Broad petals with narrow notches: a plain cosine of four
            // made a red square of it.
            let petal = pow(abs(cos(2.0 * a)), 0.3);
            edge = 0.72 + 0.24 * petal + 0.025 * cos(19.0 * a);
            col *= mix(1.0, 0.6 + 0.4 * petal, smoothstep(0.25, 0.6, r));
            // Crumpled like paper, and a cup: darker down inside.
            let crease = sin(23.0 * a + 5.0 * r) * sin(9.0 * a - 7.0 * r);
            col *= (0.86 + 0.16 * crease) * mix(0.5, 1.1, smoothstep(0.2, 0.85, r));
            col = mix(vec3<f32>(0.03, 0.02, 0.02), col, smoothstep(0.18, 0.3, r));
        }
        case 1u: {
            edge = 0.72 + 0.28 * abs(cos(4.0 * a)) * (0.7 + 0.3 * cos(17.0 * a));
            col = mix(vec3<f32>(0.18, 0.08, 0.3), col, smoothstep(0.15, 0.3, r));
        }
        case 2u: {
            // Florets in rows set off by half, each a little out of its
            // place, over the darker cushion. A square grid with holes in
            // it read as a piece of netting.
            let row = floor(h.y * 6.0);
            let g = vec2<f32>(h.x * 6.0 + fract(row * 0.5), h.y * 6.0);
            // (Rounded: interpolated, h.w wobbles in its last bits.)
            let own = round(h.w * 64.0) / 64.0;
            let j = fract(sin(dot(vec2<f32>(floor(g.x), row), vec2<f32>(12.9898, 78.233)) + own) * 43758.5453);
            let c = fract(g) - 0.5 - (vec2<f32>(j, fract(j * 57.31)) - 0.5) * 0.24;
            let floret = 1.0 - smoothstep(0.3, 0.62, length(c));
            edge = 0.88 + 0.07 * cos(5.0 * a) + 0.04 * cos(11.0 * a + h.w);
            col = mix(vec3<f32>(0.34, 0.35, 0.2), col * (0.82 + 0.28 * j), floret);
        }
        case 3u: {
            edge = 0.7 + 0.3 * cos(5.0 * a);
            col = mix(col * 1.1, col * 0.7, smoothstep(0.0, 0.3, r) * (1.0 - smoothstep(0.3, 0.9, r)));
        }
        case 5u: {
            let lobe = abs(cos(1.5 * a));
            edge = (0.25 + 0.75 * pow(lobe, 0.6)) * (1.0 - 0.25 * pow(lobe, 40.0));
            let chevron = smoothstep(0.08, 0.0, abs(r - 0.45 - 0.1 * lobe)) * 0.35;
            col = base * (0.9 + 0.2 * r) + vec3<f32>(chevron * 0.5);
        }
        default: {
            edge = 0.86 + 0.14 * cos(13.0 * a);
            col *= 0.8 + 0.3 * r;
        }
    }
    let keep = select(0.0, 1.0, r <= edge);
    return vec4<f32>(col * (0.85 + 0.3 * fract(h.w * 7.0)), keep);
}

// The picture on a flat tuft's card at (x -1..1, y 0..1): 0 where it is cut
// away. Style 6: a tuft of blades with its flowers, 7: a leafy bush.
fn tuft_picture(h: vec4<f32>, base: vec3<f32>) -> vec4<f32> {
    let species = u32(floor(h.w / 8.0));
    let own = h.w - 8.0 * f32(species);
    let own_id = i32(round(own * 512.0));
    if own >= 7.0 {
        let q = vec2<f32>(h.x * 3.1, h.y * 3.3);
        let lumps = value_noise(q + vec2<f32>(f32(own_id) * 0.37, 0.0), 0x51u);
        let leaves = value_noise(q * 2.7 + vec2<f32>(0.0, f32(own_id) * 0.61), 0x52u);
        let edge = sqrt(max(1.0 - h.x * h.x, 0.0)) * 0.86 + 0.12 * lumps - h.y;
        let keep = select(0.0, 1.0, edge + 0.16 * leaves > 0.0 && leaves * 0.5 + edge * 2.2 > -0.1);
        return vec4<f32>(base * (0.95 + 0.4 * leaves + 0.2 * lumps), keep);
    }
    var keep = 0.0;
    var colour = base;
    // Two rows of blades, the second set off by half and lower.
    for (var row = 0; row < 2; row++) {
        let lean = (hash21(own_id, row, 0x61u) - 0.5) * 1.6;
        let u = (h.x * 0.5 + 0.5) * 9.0 + 0.5 * f32(row) + lean * h.y * h.y + h.x * h.y * 0.8;
        let col = i32(floor(u));
        let r = hash21(col, own_id, 0x62u + u32(row));
        let high = (0.5 + 0.5 * r) * (1.0 - 0.6 * h.x * h.x) * (1.0 - 0.15 * f32(row));
        let y = h.y / max(high, 0.05);
        let off = abs(fract(u) - 0.5);
        if y < 1.0 && off < 0.52 * sqrt(1.0 - y) {
            keep = 1.0;
            colour = base * (0.78 + 0.44 * fract(r * 7.3));
            if fract(r * 13.7) < h.z - 2.0 && y > 0.72 {
                colour = flower_species(species);
            }
            break;
        }
    }
    return vec4<f32>(colour, keep);
}

fn shade_grass(in: GrassOut, colour: vec3<f32>) -> vec4<f32> {
    let world_p = in.seen_p + frame.eye;
    here_up = up_here(world_p);
    let v = normalize(-in.seen_p);
    var n = normalize(in.n);
    if dot(n, v) < 0.0 {
        n = normalize(n - v * (2.0 * dot(n, v)));
    }
    let l = normalize(frame.light_dir);
    let ndl = max(dot(n, l), 0.0);
    let wrap = ndl * 0.6 + 0.4;
    let vis = sun_visibility(world_p, n, frame.eye);
    let sun_diffuse = wrap * wrap / max(1.0 - frame.ambient, 0.05);
    var light = frame_light();
    let ao_raw = screen_ao_sample(in.clip.xy, frame.sky_up.w);
    light.ao = mix(1.0, ao_raw.x, frame.sky_up.w) * mix(0.5, 1.0, in.t);
    light.gi = gi_irradiance(world_p, n);
    // Decals on the ground show on the blades growing in them (a ring
    // round a target, a scorch mark), measured as if the blade were the
    // ground under it; they fade up the blade with the decal's depth.
    let ds = apply_decals(world_p, here_up, colour, 0.75, 0.0, frame.eye);
    // Darker in the dense lower part of the sward: deep and a little cooler
    // at the root, the light caught at the tips.
    let deep = 1.0 - in.t;
    // (A flower's head is no blade tip: its colour is its own.)
    let caught = select(1.22, 1.0, in.head.z > 0.99);
    let albedo = ds.base * mix(0.4, caught, in.t * in.t) * mix(vec3<f32>(1.0), vec3<f32>(0.82, 0.96, 1.0), deep * deep);
    var lit = pbr_shade(albedo, n, v, light, 0.75, 0.0, vis, sun_diffuse);
    lit += ds.emit;
    // Sun shining through the blade when it is behind it.
    // Light through a leaf is the leaf's colour twice over: deeper and more
    // saturated than its lit face, not a pale wash.
    let through = pow(max(dot(-v, l), 0.0), 3.0) * vis * in.t;
    lit += albedo * min(albedo * 2.6, vec3<f32>(1.0)) * frame.light_color * (1.0 - frame.ambient) * through * 0.75;
    lit += albedo * torch_light(world_p, n);
    // Lamps light the blades from either side in one pass.
    lit += lamp_light_two_sided(albedo, n, v, world_p, 0.75, 0.0, 0.6);
    return vec4<f32>(hdr_safe(haze(lit, world_p)), 1.0);
}

// Plain grass blades and seed heads: no discard, preserving hardware Early-Z.
@fragment
fn fs_grass_solid(in: GrassOut) -> @location(0) vec4<f32> {
    // The midrib is paler than the leaf on either side of it.
    let rib = 1.0 - smoothstep(0.0, 0.3, abs(in.head.x));
    return shade_grass(in, in.color * mix(vec3<f32>(0.93), vec3<f32>(1.22, 1.16, 1.12), rib));
}

// Wildflower and clover heads: alpha-cutout petal/leaflet shapes.
@fragment
fn fs_grass_cutout(in: GrassOut) -> @location(0) vec4<f32> {
    var colour = in.color;
    if in.head.z > 1.99 {
        let f = tuft_picture(in.head, in.color);
        if f.w < 0.5 {
            discard;
        }
        colour = f.rgb;
    } else if in.head.z > 0.99 {
        let f = flower_head(in.head, in.color);
        if f.w < 0.5 {
            discard;
        }
        colour = f.rgb;
    }
    return shade_grass(in, colour);
}

// ---------------------------------------------------------------- stones
fn build_stone_vertex(vi: u32, s: StoneInstance) -> GrassOut {
    let cell = vec2<i32>(bitcast<i32>(s.cell_yaw.x), bitcast<i32>(s.cell_yaw.y));
    let k = terrain.seed ^ 0x5701u;
    let r = s.pos_r.w;
    let up = s.up_flat.xyz;
    let flat_y = s.up_flat.w;
    let yaw = s.cell_yaw.z;
    let cy = cos(yaw);
    let sy = sin(yaw);
    var ahead = vec3<f32>(sy, 0.0, cy);
    let round = grass.parts.x > 0u;
    if round {
        ahead = frame_at(own_point(s.pos_r.xyz), round_face(own_point(s.pos_r.xyz) - frame.round_at.xyz)) * ahead;
    }
    let side = normalize(cross(up, ahead));
    let fwd = cross(side, up);
    let q = stone_corner(vi, cell, k) * vec3<f32>(1.0, flat_y, 1.0) * r;
    var p = s.pos_r.xyz + side * q.x + up * q.y + fwd * q.z;
    let centre = s.pos_r.xyz + up * (r * flat_y * 0.2);
    let shape = p - centre;
    // The foot goes on into the ground. A stone lies more level than its
    // slope, and one that ended at its foot balanced there on its upper corner.
    if vi < 6u {
        p -= up * (STONE_FOOT_M + r * STONE_FOOT);
    }

    var out: GrassOut;
    out.clip = frame.view_proj * vec4<f32>(land_bend(p, frame.eye, frame.land_curve), 1.0);
    out.seen_p = p - frame.eye;
    out.n = normalize(shape);
    out.color = s.color_g.rgb;
    let over = select(p.y - s.color_g.w, dot(p - s.pos_r.xyz, up), round);
    out.t = clamp(over / max(r * 0.8, 1e-3) + 0.5, 0.0, 1.0);
    out.head = vec4<f32>(s.cell_yaw.w, 0.0, 0.0, 0.0);
    return out;
}

@vertex
fn vs_stone_compact(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GrassOut {
    return build_stone_vertex(vi, compact_stones[ii]);
}

@vertex
fn vs_stone_portal(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GrassOut {
    let c = stone_cell_init(ii);
    if !c.valid {
        return grass_none();
    }
    let ev = eval_stone_from_cell(c);
    if !ev.valid {
        return grass_none();
    }
    return build_stone_vertex(vi, ev.stone);
}

@fragment
fn fs_stone(in: GrassOut) -> @location(0) vec4<f32> {
    let world_p = in.seen_p + frame.eye;
    here_up = up_here(world_p);
    let v = normalize(-in.seen_p);
    // Flat facet normal from screen-space derivatives, oriented outward by the
    // smooth vertex normal so every facet stays crisp with the 8-vertex mesh.
    let smooth_n = normalize(in.n);
    let raw_n = cross(dpdx(in.seen_p), dpdy(in.seen_p));
    var n = smooth_n;
    if dot(raw_n, raw_n) > 1e-12 {
        let fn_n = normalize(raw_n);
        n = select(-fn_n, fn_n, dot(fn_n, smooth_n) >= 0.0);
    }
    let facet_up = dot(n, here_up);
    let grained = stone_grain(world_p, in.seen_p, n, length(in.seen_p));
    n = grained.xyz;
    let l = normalize(frame.light_dir);
    let ndl = max(dot(n, l), 0.0);
    let vis = sun_visibility(world_p, n, frame.eye);
    let sun_diffuse = ndl / max(1.0 - frame.ambient, 0.05);
    var light = frame_light();
    let ao_raw = screen_ao_sample(in.clip.xy, frame.sky_up.w);
    // Darker where it meets the ground, once: darkened in the colour as well,
    // dark stone lost all shape in the shade.
    light.ao = mix(1.0, ao_raw.x, frame.sky_up.w) * mix(0.45, 1.0, in.t);
    light.gi = gi_irradiance(world_p, n);
    var albedo = in.color * grained.w;
    // Snow covers the whole of a face that looks up. By the rounded normal it
    // lay as an oval spot in the middle of each stone.
    let lies = mix(facet_up, dot(n, here_up), 0.3);
    albedo = mix(albedo, snow_colour(world_p, 0.0), snow_lies(snow_here(world_p.xz) * in.head.x, lies, world_p, 0.0));
    var lit = pbr_shade(albedo, n, v, light, 0.85, 0.0, vis, sun_diffuse);
    lit += albedo * torch_light(world_p, n);
    lit += lamp_light(albedo, n, v, world_p, 0.85, 0.0);
    return vec4<f32>(hdr_safe(haze(lit, world_p)), 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proc_terrain::hash21;

    fn cpu_stone_corner(c: u32, cx: i32, cy: i32, k: u32) -> Vec3 {
        let h = |salt: u32| hash21(cx, cy, k ^ salt);
        if c == 12 {
            return Vec3::new(0.0, 0.5, 0.0);
        }
        let i = c % 6;
        let a = (i as f32 + 0.7 * (h(0x80 + i) - 0.5)) * std::f32::consts::FRAC_PI_3;
        let foot = 0.65 + 0.5 * h(0x90 + i);
        if c < 6 {
            return Vec3::new(a.cos() * foot, -0.35, a.sin() * foot);
        }
        let drawn = h(0xA0 + i);
        let reach = foot * (0.55 + 0.37 * drawn);
        let (x, z) = (a.cos() * reach, a.sin() * reach);
        let lean = x * (h(0x71) - 0.5) + z * (h(0x72) - 0.5);
        Vec3::new(x, 0.44 + lean * 0.55 + 0.08 * drawn, z)
    }

    #[test]
    fn stone_indices_have_outward_ccw_winding() {
        assert_eq!(STONE_VERTICES, 13);
        assert_eq!(STONE_INDICES.len(), 54);
        assert!(STONE_INDICES.iter().all(|&i| (i as u32) < STONE_VERTICES));
        for seed in 0..200u32 {
            let cx = seed as i32 * 7 - 500;
            let cy = seed as i32 * -13 + 300;
            let k = seed ^ 0x5701;
            let flat_y = 0.45 + 0.5 * hash21(cx, cy, k ^ 0x67);
            let pts: [Vec3; 13] = std::array::from_fn(|c| {
                let p = cpu_stone_corner(c as u32, cx, cy, k);
                let foot = if c < 6 { 0.45 } else { 0.0 };
                Vec3::new(p.x, p.y * flat_y - foot, p.z)
            });
            let centre = Vec3::new(0.0, flat_y * 0.2, 0.0);
            for (face, tri) in STONE_INDICES.as_chunks::<3>().0.iter().enumerate() {
                let p0 = pts[tri[0] as usize];
                let p1 = pts[tri[1] as usize];
                let p2 = pts[tri[2] as usize];
                let n = (p1 - p0).cross(p2 - p0);
                let centroid = (p0 + p1 + p2) / 3.0;
                assert!(
                    n.dot(centroid - centre) > 0.0,
                    "stone face {face} (seed {seed}, tri {tri:?}) has inward winding"
                );
            }
        }
    }

    #[test]
    fn grids_cover_the_distance_within_budget() {
        let grass = Grass::default();
        let (u, count) = GrassUniform::around(Vec3::new(10.0, 0.0, -5.0), &grass, 1.0, 0.0, 0.5);
        assert!(count > 10_000 && count <= MAX_BLADES, "{count}");
        assert!(u.inner < u.outer);
        // The far grid reaches the end of the grass.
        assert!(u.n1 as f32 * u.spacing * FAR_STEP >= 2.0 * u.outer);
        // Grids snap to their spacing: a small move keeps the origin.
        let (v, _) = GrassUniform::around(Vec3::new(10.01, 0.0, -5.0), &grass, 1.0, 0.0, 0.5);
        assert_eq!(u.origin1, v.origin1);
    }

    #[test]
    fn stones_reach_with_quality_and_stop_when_low() {
        let base = GrassUniform::default();
        let (u, n) = base.with_stones(1.0);
        assert!(n > 10_000 && n < 40_000, "{n} stones");
        assert_eq!(u.extra[1], STONE_REACH);
        // The grid reaches the stones' end.
        assert!(u.extra[3] * u.extra[2] >= 2.0 * u.extra[1]);
        assert_eq!(base.with_stones(0.0).1, 0);
    }

    #[test]
    fn nothing_when_off_and_capped_when_huge() {
        let grass = Grass::default();
        assert_eq!(GrassUniform::around(Vec3::ZERO, &grass, 0.0, 0.0, 0.0).1, 0);
        let dense = Grass {
            density: 4.0,
            distance: 400.0,
            ..Grass::default()
        };
        let (u, count) = GrassUniform::around(Vec3::ZERO, &dense, 1.0, 0.0, 0.0);
        assert!(count <= MAX_BLADES);
        assert!(u.n1 as f32 * u.spacing * FAR_STEP >= 2.0 * u.outer);
        assert!((u.origin1[0] + u.outer).abs() <= u.spacing * FAR_STEP);
    }
}
