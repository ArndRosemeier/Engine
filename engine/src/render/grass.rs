//! Grass blades on the clipmap terrain.
//!
//! Nothing is stored: every blade is made in the vertex shader from its
//! instance number. Two grids follow the camera, a fine one near by and one
//! half as dense further out; both snap to their own spacing so blades stay
//! put in the world as the camera moves. Each blade asks the terrain shader
//! for its height and ground layer, so grass grows only where the ground is
//! painted grass or meadow, takes its colour from that texture, sways with
//! the world wind and thins out with distance.

use crate::proc_terrain::Grass;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// Most blades drawn per frame (both grids), whatever the settings ask.
pub(crate) const MAX_BLADES: u32 = 600_000;

/// The far grid's spacing over the near one's (it has 1/9 of the blades).
pub(crate) const FAR_STEP: f32 = 3.0;

/// Vertices per blade: three quads tapering to a tip (a triangle strip).
pub(crate) const BLADE_VERTICES: u32 = 7;

/// Vertices per loose stone: an uneven six-sided double pyramid (twelve
/// faces, a triangle list).
pub(crate) const STONE_VERTICES: u32 = 36;

/// Loose stones' grid spacing (m): at most one stone per cell.
const STONE_SPACING: f32 = 0.3;

/// Where loose stones end at full quality (m from the camera).
const STONE_REACH: f32 = 18.0;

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
}

const _: () = assert!(std::mem::size_of::<GrassUniform>() == 96);

impl GrassUniform {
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
        let (mut n0, origin0) = grid(inner, spacing);
        let (mut n1, origin1) = grid(outer, spacing * FAR_STEP);
        // Over budget: drop the far grid first, then shrink the near one.
        if n0 * n0 + n1 * n1 > MAX_BLADES {
            n1 = ((MAX_BLADES.saturating_sub(n0 * n0)) as f32).sqrt() as u32;
            if n1 < 2 {
                n1 = 0;
                n0 = n0.min((MAX_BLADES as f32).sqrt() as u32);
            }
        }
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

pub(crate) const GRASS_WGSL: &str = r#"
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
};
@group(0) @binding(3) var<uniform> grass: GrassParams;
// Streamed ground: height (r), green (g) and grain (b) around the camera.
@group(3) @binding(0) var ground_map: texture_2d<f32>;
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

// Wildflower species (albedo, linear): poppy, cornflower, yarrow,
// buttercup, knapweed.
fn flower_species(i: u32) -> vec3<f32> {
    switch i {
        case 0u: { return vec3<f32>(0.72, 0.035, 0.02); }
        case 1u: { return vec3<f32>(0.10, 0.17, 0.72); }
        case 2u: { return vec3<f32>(0.80, 0.78, 0.68); }
        case 3u: { return vec3<f32>(0.88, 0.62, 0.02); }
        default: { return vec3<f32>(0.42, 0.10, 0.46); }
    }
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

struct GrassOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_p: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) color: vec3<f32>,
    // 0 at the root, 1 at the tip.
    @location(3) t: f32,
    // A flower head: x, y across and along it (-1..1 on its diamond), z 1 on
    // the head's triangles, w the species.
    @location(4) head: vec4<f32>,
};

fn grass_none() -> GrassOut {
    var out: GrassOut;
    // Behind the far plane in every API: the triangle is clipped away.
    out.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    out.world_p = vec3<f32>(0.0);
    out.n = vec3<f32>(0.0, 1.0, 0.0);
    out.color = vec3<f32>(0.0);
    out.t = 0.0;
    out.head = vec4<f32>(0.0);
    return out;
}

@vertex
fn vs_grass(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GrassOut {
    // Which grid and cell this blade belongs to.
    var tier = 0u;
    var idx = ii;
    var sp = grass.spacing;
    var origin = grass.origin0;
    var n = grass.n0;
    if ii >= grass.n0 * grass.n0 {
        tier = 1u;
        idx = ii - grass.n0 * grass.n0;
        sp = grass.spacing * 3.0;
        origin = grass.origin1;
        n = grass.n1;
    }
    let cell = vec2<i32>(
        i32(round(origin.x / sp)) + i32(idx % n),
        i32(round(origin.y / sp)) + i32(idx / n),
    );
    let k = terrain.seed ^ (tier * 0x9E3779B9u);
    let r0 = hash21(cell.x, cell.y, k ^ 0x1111u);
    let r1 = hash21(cell.x, cell.y, k ^ 0x2222u);
    let r2 = hash21(cell.x, cell.y, k ^ 0x3333u);
    let r3 = hash21(cell.x, cell.y, k ^ 0x4444u);
    let xz = (vec2<f32>(cell) + vec2<f32>(r0, r1)) * sp;

    // The near grid covers the inner square, the far grid the rest. The
    // near one thins to the far one's density towards its edge, and blades
    // widen to keep the cover.
    let rel = xz - frame.eye.xz;
    let cheb = max(abs(rel.x), abs(rel.y));
    var keep = 1.0;
    var widen = 3.0;
    if tier == 0u {
        if cheb > grass.inner {
            return grass_none();
        }
        keep = mix(1.0, 1.0 / 9.0, smoothstep(grass.inner * 0.5, grass.inner, cheb));
        widen = inverseSqrt(keep);
    } else if cheb <= grass.inner {
        return grass_none();
    }
    let dist = length(rel);
    // The far band: blades thin out (each by its own lot, so the edge is
    // dithered, not a ring) and settle lower, while the ground under them
    // takes the sward's colour (the voxel shader's sward), so the grass
    // fades into the distance.
    let thin_from = gpg.sward_band.x;
    var fade = 1.0 - smoothstep(grass.outer * 0.65, grass.outer, dist);
    var thin = 1.0 - smoothstep(select(grass.outer * 0.45, thin_from, thin_from > 0.0), grass.outer, dist);
    // Near the edge of the ground map (it is made ahead of a moving camera,
    // but may lag a fast one) the blades fade the same way.
    if grass.dry.w > 0.5 {
        let f = (xz - grass.map_origin) / grass.map_cell;
        let top = f32(grass.map_n - 1u);
        let inside = min(min(f.x, f.y), min(top - f.x, top - f.y)) * grass.map_cell;
        let edge = smoothstep(0.0, 10.0, inside);
        fade = min(fade, edge);
        thin = min(thin, edge);
    }
    let lot = hash21(cell.x, cell.y, k ^ 0xD17Eu);
    if r2 > keep || fade <= 0.0 || lot > thin * thin * (3.0 - 2.0 * thin) {
        return grass_none();
    }

    // Ground: height, slope, how much grass grows and of which kind.
    var ground_h = 0.0;
    var ground_n = vec3<f32>(0.0, 1.0, 0.0);
    var cover = 0.0;
    // How green the ground's own grass is (the generator's green): long
    // wild grass on ground that is not green stands as straw (a steppe).
    var leafy = 1.0;
    var heathy = 0.0;
    var patches = 0.0;
    var grain = 0.0;
    var wild = 0.0;
    var alive = 1.0;
    var joint = 0.0;
    var at = xz;
    // Clumps: blades gather round tuft centres (about 0.7 m apart), each
    // tuft its own height and shade, so the sward reads as tussocks, not a
    // comb. A blade joins the nearest centre (cells of irregular shape, not
    // squares), found on a lattice turned off the world axes and bent by
    // noise, so no rows or chequer show from afar. Both grids share the
    // tufts.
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
            let c = q0 + vec2<i32>(dx, dy);
            let centre = vec2<f32>(c) + vec2<f32>(
                0.1 + 0.8 * hash21(c.x, c.y, tk ^ 0x5555u),
                0.1 + 0.8 * hash21(c.x, c.y, tk ^ 0x6666u),
            );
            let d = dot(centre - q, centre - q);
            if d < best {
                best = d;
                tuft_id = c;
                tuft_q = centre;
            }
        }
    }
    // Back to the world (the lattice's turn undone, the bend kept small).
    let tuft = transpose(rot) * tuft_q * 0.7 - warp;
    let tuft_h = hash21(tuft_id.x, tuft_id.y, tk ^ 0x7777u);
    let tuft_hue = hash21(tuft_id.x, tuft_id.y, tk ^ 0x8888u);
    let on_map = grass.dry.w > 0.5;
    if on_map {
        // Streamed ground: the generator's height and green.
        let g0 = ground_map_at(xz);
        if g0.w < 0.5 {
            return grass_none();
        }
        // Sown grain stands in even rows; grass gathers into its tufts.
        // Some blades stand loose between the tufts, and tufts gather their
        // blades more or less tightly, so the turf between them is not bare.
        let loose = step(0.7, hash21(cell.x, cell.y, k ^ 0x10C5u));
        let pull = (0.25 + 0.25 * hash21(tuft_id.x, tuft_id.y, tk ^ 0x9999u)) * (1.0 - loose);
        at = mix(xz, tuft, pull * (1.0 - g0.z));
        let g = ground_map_at(at);
        if g.w < 0.5 {
            return grass_none();
        }
        let e = grass.map_cell;
        let gx = ground_map_at(at + vec2<f32>(e, 0.0)).x;
        let gz = ground_map_at(at + vec2<f32>(0.0, e)).x;
        ground_h = g.x;
        ground_n = normalize(vec3<f32>(g.x - gx, e, g.x - gz));
        // Like the voxel ground: grass on the flat, none on steep faces.
        // Grain stands as thick as grass does; wild ground is thick too.
        grain = g.z;
        wild = ground_wild_at(at) * (1.0 - grain);
        cover = max(max(g.y, g.z), wild) * smoothstep(0.66, 0.8, ground_n.y);
        leafy = smoothstep(0.0, 0.6, g.y);
        patches = sward_patches(at, bitcast<u32>(gpg.sward_dry.w));
        // Wildflowers need living ground: none in a desert's dry grass.
        alive = smoothstep(0.15, 0.4, g.y);
    } else {
        let hf = sample_field(xz);
        if hf.water > 0.5 {
            return grass_none();
        }
        let e = 0.6;
        let gx = sample_field(xz + vec2<f32>(e, 0.0)).ground;
        let gz = sample_field(xz + vec2<f32>(0.0, e)).ground;
        ground_h = hf.ground;
        ground_n = normalize(vec3<f32>(hf.ground - gx, e, hf.ground - gz));
        let m = ground_mix(xz, hf.ground, ground_n.y);
        cover = m.w[0] + m.w[1] * 0.55;
        // Meadow (heather) grows shorter and darker than open grass.
        heathy = m.w[1] / max(m.w[0] + m.w[1], 1e-4);
        patches = m.patches;
    }
    // Where the ground grows no grass of its own, the joints of a painted
    // road or yard may: short grass and clover, no long grass or grain.
    // The blade tries three points of its cell and roots in the one deepest
    // in a joint, so the joints fill as lines rather than a sprinkle.
    var jointed = false;
    if r3 > cover * 1.15 {
        if !on_map || gpg.info.y < 0.5 {
            return grass_none();
        }
        var best_at = xz;
        joint = joint_grass(xz);
        for (var c = 0u; c < 2u; c++) {
            let p = (vec2<f32>(cell) + vec2<f32>(
                hash21(cell.x, cell.y, k ^ (0x9A10u + c)),
                hash21(cell.x, cell.y, k ^ (0x9B20u + c)),
            )) * sp;
            let j = joint_grass(p);
            if j > joint {
                joint = j;
                best_at = p;
            }
        }
        if r3 > joint * 1.15 {
            return grass_none();
        }
        at = best_at;
        ground_h = ground_map_at(at).x;
        jointed = true;
        cover = 1.0;
        wild = 0.0;
        grain = 0.0;
    }

    // What this blade is: grass, a flower on its stem, or a seed head.
    // Flowers stand in drifts of mostly one species (some tens of metres),
    // thick where the ground is wild, a few in the turf.
    let r4 = hash21(cell.x, cell.y, k ^ 0x5A5Au);
    let r5 = hash21(cell.x, cell.y, k ^ 0xA5A5u);
    let drift_w = at + 30.0 * vec2<f32>(value_noise(at * 0.013, terrain.seed ^ 0x1234u), value_noise(at * 0.013, terrain.seed ^ 0x4321u));
    let drift_cell = vec2<i32>(floor(drift_w / 26.0));
    let drift = smoothstep(0.1, 0.6, value_noise(at * 0.045, terrain.seed ^ 0x2468u) * 0.5 + 0.5);
    var species = u32(hash21(drift_cell.x, drift_cell.y, k ^ 0x1357u) * 5.0) % 5u;
    if r5 < 0.3 {
        species = u32(r5 / 0.3 * 5.0) % 5u;
    }
    // Within a drift they gather in small clusters, as wildflowers do.
    let cluster = smoothstep(0.45, 0.8, value_noise(at * 1.3, terrain.seed ^ 0x3579u) * 0.5 + 0.5);
    let flower_p = select(0.0, grass.extra.x * alive * (0.02 + 0.4 * wild) * (0.25 + 0.75 * drift) * (0.2 + 1.3 * cluster), on_map);
    var kind = 0u;
    if r4 < flower_p {
        kind = 1u;
    } else if r4 < flower_p + 0.16 * wild {
        kind = 2u;
    } else if on_map && grain < 0.5 {
        // Clover in the grazed turf: low trefoil leaves in patches, few
        // where the grass grows long.
        var clover_patch = smoothstep(0.35, 0.75, value_noise(at * 0.35, terrain.seed ^ 0x7C10u) * 0.5 + 0.5);
        // In joints, about half the weeds are clover and low rosettes.
        clover_patch = select(clover_patch, 0.9, jointed);
        if r4 > 1.0 - 0.55 * clover_patch * (1.0 - wild) {
            kind = 3u;
        }
    }

    let tall = 0.7 + 0.6 * (value_noise(xz * 0.07, terrain.seed ^ 0x6161u) * 0.5 + 0.5);
    // Grain is sown: stalks of one even height, about twice the grass.
    let even = mix(0.55 + 0.9 * r0 * r1 + 0.25 * r3, 0.9 + 0.2 * r0, grain);
    let tufted = mix(0.7 + 0.6 * tuft_h, 1.0, grain);
    var h = grass.height * even * tufted * mix(tall, 2.0 + 0.2 * tall, grain)
        * mix(1.0, 0.55, heathy) * mix(1.0, 2.1, wild) * fade * clamp(cover * 1.4, 0.35, 1.0);
    // Far off, blades settle into the sward instead of standing out as
    // spikes against the ground; grain keeps its height (fields read as
    // fields).
    h *= mix(1.0, mix(0.5, 1.0, grain), smoothstep(12.0, grass.outer, dist));
    if kind == 1u || kind == 2u {
        // Flowers and seed heads stand above the grass round them.
        h = grass.height * (0.9 + 0.9 * wild) * (0.75 + 0.5 * r0) * fade;
    } else if kind == 3u {
        // Clover leaves stand a hand high on their stalks, under the grass.
        h = (0.05 + 0.06 * r0) * fade;
    }
    if jointed {
        // Joint weeds stay low: trodden and cropped between the stones.
        h *= 0.35 + 0.3 * r0;
    }
    if h < 0.025 {
        return grass_none();
    }

    // Blade frame: a random facing, turned partly towards the camera so
    // blades never vanish edge-on; flower heads face it fully.
    let yaw = r1 * 6.2831853;
    var side = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    let to_eye = normalize(vec3<f32>(frame.eye.x - at.x, 0.0, frame.eye.z - at.y) + vec3<f32>(1e-4, 0.0, 0.0));
    let facing_cam = vec3<f32>(-to_eye.z, 0.0, to_eye.x);
    side = normalize(mix(side, facing_cam * sign(dot(side, facing_cam) + 1e-4), select(0.45, 1.0, kind != 0u)));
    let fwd = vec3<f32>(-side.z, 0.0, side.x);

    // Vertex along the blade: pairs at t = 0, 1/3, 2/3, then the tip. A
    // flower's stem runs to 0.86, its head opens to 0.93 and closes at the
    // tip; a seed head is a slim spike on the last third.
    let seg = min(vi / 2u, 3u);
    var t = f32(seg) / 3.0;
    var flower_t = array<f32, 4>(0.0, 0.86, 0.93, 1.0);
    var seed_t = array<f32, 4>(0.0, 0.66, 0.8, 1.0);
    // A flower head is a diamond as tall as it is wide, cut round (and into
    // petals) in the fragment shader; its size by species, a little bigger
    // further off so it still shows as a dot of colour.
    let head = flower_size(species) * (1.0 + 0.5 * r3) * mix(1.2, 2.2, smoothstep(6.0, 30.0, dist)) * 1.5;
    if kind == 1u {
        let k = clamp(head / max(h, 0.05), 0.02, 0.4);
        flower_t = array<f32, 4>(0.0, 1.0 - k, 1.0 - 0.5 * k, 1.0);
        t = flower_t[seg];
    } else if kind == 2u {
        t = seed_t[seg];
    }
    var across = select(-0.5, 0.5, (vi & 1u) == 1u);
    if vi >= 6u {
        across = 0.0;
    }
    var width = (0.034 + 0.02 * r3) * widen * mix(1.0, 1.6, heathy) * mix(1.0, 0.55, grain)
        * sqrt(max(h / grass.height, 0.2)) * mix(1.0, 0.6, wild);
    var taper = pow(max(1.0 - t, 0.0), 0.7);
    if kind == 1u {
        // Thin stem, then the head.
        width = select(0.006, head, seg == 2u);
        taper = 1.0;
    } else if kind == 2u {
        width = select(0.005, 0.016, seg == 2u);
        taper = 1.0;
    }

    // Lean and wind: gusts roll across the field along the wind direction.
    let wind_dir = vec3<f32>(0.9216, 0.0, 0.3871);
    let wave = sin(dot(at, wind_dir.xz) * 0.18 - grass.time * 1.7 + value_noise(at * 0.05, terrain.seed) * 2.0);
    let flutter = sin(grass.time * 4.3 + r0 * 30.0 + dot(at, vec2<f32>(0.9, 0.4)));
    let gust = grass.wind * (0.35 + 0.4 * (wave * 0.5 + 0.5)) + grass.wind * 0.06 * flutter;
    // Long wild grass flops over more than a grazed sward.
    let lean = (0.15 + 0.25 * r2) * h * mix(1.0, 1.6, wild) * select(1.0, 0.4, kind != 0u);
    var bend = fwd * lean + wind_dir * gust * h * 0.75;
    // Keep the blade's length: a strongly bent blade gets lower.
    let bend_len = length(bend);
    let up_h = h * inverseSqrt(1.0 + (bend_len * bend_len) / max(h * h, 1e-6));
    var p = vec3<f32>(at.x, ground_h - select(0.0, 0.04, on_map), at.y)
        + side * (across * width * taper)
        + vec3<f32>(0.0, up_h * t, 0.0)
        + bend * (t * t);
    // A clover leaf: a stalk, then the trefoil lying open, a diamond in the
    // ground's plane (cut to three leaflets in the fragment shader).
    let leaf = (0.05 + 0.03 * r3) * mix(1.0, 1.8, smoothstep(6.0, 30.0, dist));
    if kind == 3u {
        let top = vec3<f32>(at.x, ground_h - select(0.0, 0.04, on_map) + h, at.y) + wind_dir * gust * h * 0.3;
        if seg == 0u {
            p = vec3<f32>(at.x, ground_h - 0.05, at.y) + side * (across * 0.004);
        } else if seg == 1u {
            p = top - fwd * leaf;
        } else if seg == 2u {
            p = top + side * (across * 2.0 * leaf) + vec3<f32>(0.0, 0.006, 0.0);
        } else {
            p = top + fwd * leaf;
        }
    }

    // Normal: the blade's face, bent towards the sky at the tip so a field
    // reads as one soft surface.
    let tangent = normalize(vec3<f32>(0.0, up_h, 0.0) + bend * (2.0 * t) + vec3<f32>(0.0, 1e-4, 0.0));
    let face = normalize(cross(side, tangent));
    var nrm = normalize(mix(face, ground_n, 0.7 + 0.2 * t));
    if kind == 3u {
        nrm = normalize(ground_n + face * 0.12);
    }

    // Colour: the ground layer's own texture under the blade (a coarse mip),
    // varied per blade, lighter towards the tip.
    var base = terrain.grass.rgb;
    if on_map {
        // The voxel ground's grass, drying to the ground's dry colour.
        // (The same colour the ground beyond the blades wears: sward_green.)
        let sw_seed = bitcast<u32>(gpg.sward_dry.w);
        base = sward_green(at, cover, leafy, grass.dry.rgb, sw_seed);
        // Ripe grain: straw gold, paler towards the ears.
        base = mix(base, sward_straw(at, t, sw_seed), grain);
        // Joint weeds grow in the shade of the stones: a deeper green.
        base *= select(1.0, 0.75, jointed);
    } else {
        let layer = select(0, 1, heathy > 0.5);
        let uv = vec2<f32>(xz.x, -xz.y) * layer_tile(layer);
        if layers.inv_tile_b.y >= 0.5 {
            base = textureSampleLevel(layer_albedo, layer_sampler, uv, layer, 5.0).rgb;
        }
    }
    base *= 0.78 + 0.44 * r2;
    base *= 0.88 + 0.24 * (patches * 0.5 + 0.5);
    // Each tuft its own shade: bluer, yellower, darker.
    base *= mix(vec3<f32>(1.06, 1.04, 0.8), vec3<f32>(0.9, 1.0, 1.08), tuft_hue) * (0.85 + 0.3 * tuft_h);
    // Clumps of drier, yellower grass, and the odd straw-coloured blade;
    // wild grass is going to seed and paler.
    let dry = vec3<f32>(0.62, 0.56, 0.3) * dot(base, vec3<f32>(0.33)) * 2.4;
    let clump = select(
        smoothstep(0.55, 0.9, value_noise(at * 0.11, terrain.seed ^ 0x9191u) * 0.5 + 0.5),
        sward_clump(at, bitcast<u32>(gpg.sward_dry.w)),
        on_map,
    );
    base = mix(base, dry, clamp(0.45 * clump + 0.3 * step(0.93, r3) + 0.1 * wild, 0.0, 0.8));
    if kind == 1u && seg >= 2u {
        base = flower_species(species) * (0.85 + 0.3 * r2);
    } else if kind == 3u {
        // Clover is bluer and darker than the grass round it.
        base = mix(base, vec3<f32>(0.06, 0.15, 0.045), 0.75) * (0.85 + 0.3 * r2);
    } else if kind == 2u && seg >= 2u {
        // Seed heads: straw, some purplish like bents.
        base = mix(vec3<f32>(0.55, 0.45, 0.24), vec3<f32>(0.32, 0.2, 0.24), step(0.6, r5));
    }

    var out: GrassOut;
    out.clip = frame.view_proj * vec4<f32>(p, 1.0);
    out.world_p = p;
    out.n = nrm;
    out.color = base;
    out.t = t;
    out.head = vec4<f32>(0.0);
    if kind == 1u && seg >= 1u {
        // Stem top (y -1), the widest pair (x -1, 1), the tip (y 1).
        let hx = select(0.0, select(-1.0, 1.0, (vi & 1u) == 1u), seg == 2u);
        let hy = select(select(-1.0, 0.0, seg == 2u), 1.0, seg == 3u);
        out.head = vec4<f32>(hx, hy, 1.0, f32(species) + 0.25 + 0.5 * r5);
    }
    if kind == 3u && seg >= 1u {
        // The leaf's diamond: back (y -1), the sides (x -1, 1), the front (y 1).
        let hx = select(0.0, select(-1.0, 1.0, (vi & 1u) == 1u), seg == 2u);
        let hy = select(select(-1.0, 0.0, seg == 2u), 1.0, seg == 3u);
        out.head = vec4<f32>(hx, hy, 1.0, 5.0 + 0.25 + 0.5 * r5);
    }
    return out;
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
            edge = 0.82 + 0.18 * cos(4.0 * a);
            col = mix(vec3<f32>(0.03, 0.02, 0.02), col, smoothstep(0.18, 0.3, r));
        }
        case 1u: {
            edge = 0.72 + 0.28 * abs(cos(4.0 * a)) * (0.7 + 0.3 * cos(17.0 * a));
            col = mix(vec3<f32>(0.18, 0.08, 0.3), col, smoothstep(0.15, 0.3, r));
        }
        case 2u: {
            // Florets: small dots on a jittered grid, the gaps cut away.
            let g = h.xy * 4.5;
            let c = fract(g) - 0.5;
            let j = fract(sin(dot(floor(g), vec2<f32>(12.9898, 78.233)) + h.w) * 43758.5453);
            edge = select(0.0, 0.95, length(c) < 0.32 + 0.12 * j);
            col *= 0.85 + 0.25 * j;
        }
        case 3u: {
            edge = 0.7 + 0.3 * cos(5.0 * a);
            col = mix(col * 1.1, col * 0.7, smoothstep(0.0, 0.3, r) * (1.0 - smoothstep(0.3, 0.9, r)));
        }
        case 5u: {
            // Clover: three heart-shaped leaflets, a pale chevron on each.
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

@fragment
fn fs_grass(in: GrassOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var colour = in.color;
    if in.head.z > 0.99 {
        let f = flower_head(in.head, in.color);
        if f.w < 0.5 {
            discard;
        }
        colour = f.rgb;
    }
    let v = normalize(frame.eye - in.world_p);
    var n = normalize(in.n);
    if dot(n, v) < 0.0 {
        n = normalize(n - v * (2.0 * dot(n, v)));
    }
    let l = normalize(frame.light_dir);
    let ndl = max(dot(n, l), 0.0);
    let wrap = ndl * 0.6 + 0.4;
    let vis = sun_visibility(in.world_p, n, frame.eye);
    let sun_diffuse = wrap * wrap / max(1.0 - frame.ambient, 0.05);
    var light = frame_light();
    let ao_raw = screen_ao_sample(in.clip.xy, frame.sky_up.w);
    light.ao = mix(1.0, ao_raw.x, frame.sky_up.w) * mix(0.5, 1.0, in.t);
    light.gi = gi_irradiance(in.world_p, n);
    // Darker in the dense lower part of the sward.
    let albedo = colour * mix(0.6, 1.35, in.t * in.t);
    var lit = pbr_shade(albedo, n, v, light, 0.75, 0.0, vis, sun_diffuse);
    // Sun shining through the blade when it is behind it.
    let through = pow(max(dot(-v, l), 0.0), 3.0) * vis * in.t;
    lit += albedo * frame.light_color * (1.0 - frame.ambient) * through * 0.45;
    lit += albedo * torch_light(in.world_p, n);
    // Lamps light the blades from either side.
    lit += lamp_light(albedo, n, v, in.world_p, 0.75, 0.0)
        + lamp_light(albedo, -n, v, in.world_p, 0.75, 0.0) * 0.6;
    return vec4<f32>(hdr_safe(lit), 1.0);
}

// ---------------------------------------------------------------- stones
// Loose stones on the painted ground near the camera: one per grid cell at
// most, kept by the amount the painted sets under it ask for, each an
// uneven six-sided double pyramid sunk a little into the ground, lit flat
// so its facets show.

fn stone_corner(c: u32, cell: vec2<i32>, k: u32) -> vec3<f32> {
    // Corners 0..5 ring round the middle, each at its own reach and a
    // little up or down; 6 the top, 7 the bottom.
    if c == 6u {
        return vec3<f32>(0.35 * (hash21(cell.x, cell.y, k ^ 0x71u) - 0.5), 0.8, 0.35 * (hash21(cell.x, cell.y, k ^ 0x72u) - 0.5));
    }
    if c == 7u {
        return vec3<f32>(0.0, -0.4, 0.0);
    }
    let a = (f32(c) + 0.7 * (hash21(cell.x, cell.y, k ^ (0x80u + c)) - 0.5)) * 1.0471976;
    let reach = 0.65 + 0.55 * hash21(cell.x, cell.y, k ^ (0x90u + c));
    let lift = 0.15 + 0.35 * hash21(cell.x, cell.y, k ^ (0xA0u + c));
    return vec3<f32>(cos(a) * reach, lift, sin(a) * reach);
}

@vertex
fn vs_stone(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GrassOut {
    let reach = grass.extra.y;
    let sp = grass.extra.z;
    let n = u32(grass.extra.w);
    if reach <= 0.0 || n == 0u || gpg.info.x < 0.5 {
        return grass_none();
    }
    let base_cell = vec2<i32>(floor((frame.eye.xz - vec2<f32>(reach)) / sp));
    let cell = base_cell + vec2<i32>(i32(ii % n), i32(ii / n));
    let k = terrain.seed ^ 0x5701u;
    let r0 = hash21(cell.x, cell.y, k ^ 0x11u);
    let r1 = hash21(cell.x, cell.y, k ^ 0x22u);
    let r2 = hash21(cell.x, cell.y, k ^ 0x33u);
    let r3 = hash21(cell.x, cell.y, k ^ 0x44u);
    let xz = (vec2<f32>(cell) + vec2<f32>(0.15 + 0.7 * r0, 0.15 + 0.7 * r1)) * sp;
    let dist = length(xz - frame.eye.xz);
    if dist > reach {
        return grass_none();
    }
    // The painted sets under it: how many stones they ask for, and of what
    // colour and size.
    let m = gpg.near;
    if m.w < 2.0 {
        return grass_none();
    }
    let span = m.z * (m.w - 1.0);
    let dm = min(xz - m.xy, m.xy + vec2<f32>(span) - xz);
    if min(dm.x, dm.y) <= 0.0 {
        return grass_none();
    }
    var wt: GpWeights;
    gp_map_add(&wt, gpg_near, m, xz, 1.0, i32(gpg.info.x));
    var amount = 0.0;
    var col = vec3<f32>(0.0);
    var size = 0.0;
    var sw = 0.0;
    for (var j = 0; j < wt.n; j++) {
        let i = wt.id[j];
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
    // Stones gather in drifts and thin out in others.
    let drift = 0.55 + 0.9 * (value_noise(xz * 0.35, k ^ 0x99u) * 0.5 + 0.5);
    // Dithered out towards the reach, so no ring shows.
    let fade = 1.0 - smoothstep(reach * 0.55, reach, dist);
    if sw <= 0.0 || r2 > amount * drift || hash21(cell.x, cell.y, k ^ 0x55u) > fade {
        return grass_none();
    }
    col /= sw;
    size /= sw;
    // Ground under it, and its slope.
    let g = ground_map_at(xz);
    if g.w < 0.5 {
        return grass_none();
    }
    let e = grass.map_cell;
    let gx = ground_map_at(xz + vec2<f32>(e, 0.0)).x;
    let gz = ground_map_at(xz + vec2<f32>(0.0, e)).x;
    let ground_n = normalize(vec3<f32>(g.x - gx, e, g.x - gz));
    // Many small stones, a few big ones.
    let r = size * 0.5 * mix(0.25, 1.0, r3 * r3) * mix(1.0, 0.6, smoothstep(reach * 0.4, reach, dist));
    let rs = vec2<f32>(hash21(cell.x, cell.y, k ^ 0x65u), hash21(cell.x, cell.y, k ^ 0x66u));
    // Round pebbles to blocky stones: height over width.
    let flat_y = 0.45 + 0.5 * hash21(cell.x, cell.y, k ^ 0x67u);
    // Faces: six round the top, six round the bottom.
    let face = vi / 3u;
    let a = face % 6u;
    let b = (face + 1u) % 6u;
    var tri: array<u32, 3>;
    if face < 6u {
        tri = array<u32, 3>(a, 6u, b);
    } else {
        tri = array<u32, 3>(b, 7u, a);
    }
    let yaw = r0 * 6.2831853;
    let cy = cos(yaw);
    let sy = sin(yaw);
    // Lie on the slope: the stone's up is between the ground's and the sky's.
    let up = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), ground_n, 0.7));
    let side = normalize(cross(up, vec3<f32>(sy, 0.0, cy)));
    let fwd = cross(side, up);
    var pts: array<vec3<f32>, 3>;
    for (var c = 0u; c < 3u; c++) {
        let q = stone_corner(tri[c], cell, k) * vec3<f32>(1.0, flat_y, 1.0) * r;
        pts[c] = vec3<f32>(xz.x, g.x + 0.03 - r * 0.1, xz.y) + side * q.x + up * q.y + fwd * q.z;
    }
    let p = pts[vi % 3u];
    let centre = vec3<f32>(xz.x, g.x + 0.03 - r * 0.1, xz.y) + up * (r * flat_y * 0.2);
    var nrm = normalize(cross(pts[1] - pts[0], pts[2] - pts[0]));
    if dot(nrm, (pts[0] + pts[1] + pts[2]) / 3.0 - centre) < 0.0 {
        nrm = -nrm;
    }

    var out: GrassOut;
    out.clip = frame.view_proj * vec4<f32>(p, 1.0);
    out.world_p = p;
    out.n = nrm;
    // Each stone its own shade, a few warmer or greyer.
    let tint = mix(vec3<f32>(1.06, 0.98, 0.9), vec3<f32>(0.92, 0.97, 1.04), rs.x);
    out.color = col * tint * (0.65 + 0.6 * rs.y);
    out.t = clamp((p.y - g.x) / max(r * 0.8, 1e-3) + 0.5, 0.0, 1.0);
    out.head = vec4<f32>(0.0);
    return out;
}

@fragment
fn fs_stone(in: GrassOut) -> @location(0) vec4<f32> {
    let v = normalize(frame.eye - in.world_p);
    let n = normalize(in.n);
    let l = normalize(frame.light_dir);
    let ndl = max(dot(n, l), 0.0);
    let vis = sun_visibility(in.world_p, n, frame.eye);
    let sun_diffuse = ndl / max(1.0 - frame.ambient, 0.05);
    var light = frame_light();
    let ao_raw = screen_ao_sample(in.clip.xy, frame.sky_up.w);
    light.ao = mix(1.0, ao_raw.x, frame.sky_up.w) * mix(0.45, 1.0, in.t);
    light.gi = gi_irradiance(in.world_p, n);
    // Darker where it meets the ground.
    let albedo = in.color * mix(0.55, 1.0, in.t);
    var lit = pbr_shade(albedo, n, v, light, 0.85, 0.0, vis, sun_diffuse);
    lit += albedo * torch_light(in.world_p, n);
    lit += lamp_light(albedo, n, v, in.world_p, 0.85, 0.0);
    return vec4<f32>(hdr_safe(lit), 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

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
        let (_, count) = GrassUniform::around(Vec3::ZERO, &dense, 1.0, 0.0, 0.0);
        assert!(count <= MAX_BLADES);
    }
}
