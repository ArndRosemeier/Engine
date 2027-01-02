//! The painted streamed ground on the GPU (see [`crate::ground_paint`]):
//! the texture sets as arrays, the near and far paint maps as textures, and
//! the numbers the voxel shader needs, in one bind group (group 2 of the
//! voxel pipelines, bindings 8 and up so they never meet a custom
//! material's group 2).

use super::ground_store::{GroundStore, Source, StorePipelines};
use crate::render::gpu_kit as kit;
use crate::view::View;
use std::sync::Arc;

use wgpu::util::DeviceExt;

use crate::ground_paint::{
    GroundLayers, PaintMap, MAX_GLOWS, MAX_GROUND_SETS, MAX_ROCK_AREAS, MAX_UNDER_AREAS,
};
use crate::lands::Pose;
use crate::round::Round;

/// How many cave boxes the shader skips at once when none can hold a point.
const UNDER_BLOCK: usize = 16;

/// Where the stored ground's maps begin in the group (`gs_*` in the shader).
const STORE_BINDING: u32 = 19;

/// Per-layer numbers travel four to a vec4.
const QUADS: usize = MAX_GROUND_SETS / 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParamsUniform {
    /// Near map: origin x, origin z, cell (m), samples per side (0: none).
    near: [f32; 4],
    far: [f32; 4],
    /// The land round the far map ([`PaintMap::outer`]), like `near`. Its
    /// samples lie in the far map's texture, in the rows under that map's.
    outer: [f32; 4],
    /// x: layer count (0: not painted). w: exposed rock layer + 1, or zero.
    info: [f32; 4],
    inv_tile: [[f32; 4]; QUADS],
    normal_scale: [[f32; 4]; QUADS],
    /// Per layer: the crop's colour (linear) and the distance it takes over at (0: none).
    crop: [[f32; 4]; MAX_GROUND_SETS],
    /// Per layer: how thickly grass grows in its joints (0: none).
    joints: [[f32; 4]; QUADS],
    /// The map round the first far view (a portal's far end), like `near`.
    view: [f32; 4],
    /// Per layer: strata bed metres (0: none), strength, gentle-slope
    /// amount, the set's mean linear luma.
    strata: [[f32; 4]; MAX_GROUND_SETS],
    /// Per layer, four bed colours (linear), two to a row ([`halves`]).
    beds: [[[u32; 2]; 2]; MAX_GROUND_SETS * 2],
    /// The sward (see [`Sward`]): the grass map and the coarse far map
    /// (origin x, origin z, cell, samples per side; 0: none), the dry
    /// colour and the noise seed (bits), and the grass's reach: where
    /// blades start to thin, where they end, how strongly the ground takes
    /// the sward's colour.
    sward_near: [f32; 4],
    sward_far: [f32; 4],
    sward_dry: [f32; 4],
    sward_band: [f32; 4],
    /// Per layer: loose stones' colour (linear) and amount (0: none).
    stones: [[f32; 4]; MAX_GROUND_SETS],
    /// Per layer: the largest loose stones' size (m).
    stone_size: [[f32; 4]; QUADS],
    /// Per layer: what its loose stones and broken stone look like from afar:
    /// their colour (linear) and the share of the ground they cover.
    stone_far: [[f32; 4]; MAX_GROUND_SETS],
    /// The rock under the land (crate::ground_paint::UnderLand): walls
    /// layer, floors layer, 1 when set, and how damp it is (0..1).
    under_land: [f32; 4],
    /// Two rows per box, highest priority first. XYZ are world bounds,
    /// W is wall then floor layer + 1 (zero ends the list).
    under_areas: [[f32; 4]; MAX_UNDER_AREAS * 2],
    /// What every [`UNDER_BLOCK`] of them lie in together (min, max; W of the
    /// first 1 when there are any), so a pixel skips those far away.
    under_blocks: [[f32; 4]; MAX_UNDER_AREAS / UNDER_BLOCK * 2],
    /// One row per box: the tint of its walls, then of its floors
    /// (crate::ground_paint::UnderTint), as [`halves`]. The fourth number of
    /// the walls: how much drier it is than caves are (0 no drier, 1 dry).
    under_tints: [[[u32; 2]; 2]; MAX_UNDER_AREAS],
    /// The hex lattice ([`crate::ground_paint::Tiling`]): x lattice steps
    /// per metre, y 1 when any layer is laid in hex cells.
    lattice: [f32; 4],
    /// Per layer: the set's mean normal map texel (relief in w).
    mean_nm: [[f32; 4]; MAX_GROUND_SETS],
    /// Per layer: mean occlusion, mean roughness, 1 for the land's own
    /// rock (kept under the land), laying (0 hex, 1 upright, 2 plain).
    mean_orm: [[f32; 4]; MAX_GROUND_SETS],
    /// Per layer: the set's mean colour (linear), for what lies on it.
    mean_rgb: [[f32; 4]; MAX_GROUND_SETS],
    /// Parts of the world with an exposed rock of their own: min x, min z,
    /// max x, max z; and each one's layer + 1 (0: no more).
    rock_areas: [[f32; 4]; MAX_ROCK_AREAS],
    rock_area_layer: [[f32; 4]; MAX_ROCK_AREAS / 4],
    /// Per layer: the layer + 1 that grows on it where it is exposed rock
    /// facing up under the open sky (0: none).
    rock_cap: [[f32; 4]; QUADS],
    /// Per layer: its glow + 1 in `glows` (0: none).
    glow_of: [[f32; 4]; QUADS],
    /// Each glow ([`crate::ground_paint::Glow`]): colour (linear) times
    /// strength and the crack spacing (m); then crawl (m/s), cover, pulse
    /// (Hz) and 0.
    glows: [[f32; 4]; MAX_GLOWS * 2],
    /// x: how many glows (0: none).
    glow_info: [f32; 4],
    /// A land set down somewhere ([`crate::lands`]): the rows of the way from
    /// the world to its own metres (0: this land is the world), and how it is
    /// round there.
    set_down: [[f32; 4]; 3],
    round: [[f32; 4]; 2],
}

/// Four numbers in half the room, as the shader's `gp_halves` reads them back:
/// the block is nearly as large as a card must take (64 KB).
fn halves(v: [f32; 4]) -> [u32; 2] {
    let [a, b, c, d] = crate::mesh::half4(v).map(u32::from);
    [a | b << 16, c | d << 16]
}

impl ParamsUniform {
    fn set_under_land(&mut self, layers: &GroundLayers) {
        if let Some(u) = layers.under_land() {
            self.under_land = [u.walls as f32, u.floors as f32, 1.0, 0.0];
        }
        self.under_land[3] = layers.under_land_damp();
        for ((pair, tints), area) in self
            .under_areas
            .chunks_exact_mut(2)
            .zip(&mut self.under_tints)
            .zip(layers.under_areas())
        {
            tints[0] = halves(area.tint.walls.extend(1.0 - area.tint.damp).to_array());
            tints[1] = halves(area.tint.floors.extend(0.0).to_array());
            pair[0] = area.min.extend((area.layers.walls + 1) as f32).to_array();
            pair[1] = area.max.extend((area.layers.floors + 1) as f32).to_array();
        }
        let areas: Vec<_> = layers.under_areas().collect();
        for (block, areas) in self
            .under_blocks
            .chunks_exact_mut(2)
            .zip(areas.chunks(UNDER_BLOCK))
        {
            let min = areas.iter().fold(glam::Vec3::INFINITY, |m, a| m.min(a.min));
            let max = areas
                .iter()
                .fold(glam::Vec3::NEG_INFINITY, |m, a| m.max(a.max));
            block[0] = min.extend(1.0).to_array();
            block[1] = max.extend(0.0).to_array();
        }
    }
}

/// The seed of the sward's colour noise, shared by the blades and the
/// ground beyond them.
pub(crate) const SWARD_SEED: u32 = 0x51A7_0D5E;

/// What the ground needs to wear the grass's colour beyond the blades.
pub(crate) struct Sward<'a> {
    pub near: &'a Arc<crate::ground_map::GroundMap>,
    pub far: Option<&'a Arc<crate::ground_map::GroundMap>>,
    /// The dry ground's colour (linear).
    pub dry: [f32; 3],
    /// Where the grass ends (m from the camera).
    pub outer: f32,
    /// How much it flowers (0..1).
    pub flowers: f32,
}

/// [`ParamsUniform`] in WGSL, for the voxel ground and the grass on it. It goes
/// into a shader that has the land's noise already (`land_wgsl`).
pub(crate) fn ground_paint_wgsl() -> &'static str {
    static SOURCE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| format!(
            "const GP_LAYERS = {MAX_GROUND_SETS};\nconst GP_ROCK_AREAS = {MAX_ROCK_AREAS};\nconst GP_UNDER_AREAS = {MAX_UNDER_AREAS};\nconst GP_UNDER_BLOCK = {UNDER_BLOCK};\nconst GP_GLOWS = {MAX_GLOWS};\n{GROUND_PAINT_WGSL}"
        ))
}

/// The sward's mean linear colour where it is seen from afar: `sward_green`
/// at its leafiest, with what the terrain's shader makes of it out there
/// (`SWARD_MATCH`, `SWARD_SUN`). A planet's meadows wear it from above
/// ([`crate::globe::LivingGlobe`]).
pub(crate) const SWARD_FROM_AFAR: glam::Vec3 = glam::Vec3::new(0.150, 0.255, 0.068);

const GROUND_PAINT_WGSL: &str = r#"
// Painted streamed ground (crate::ground_paint): texture sets laid where the
// generator's paint maps say, height-blended.
struct GroundPaint {
    // origin x, origin z, cell metres, samples per side (0: no map).
    near: vec4<f32>,
    far: vec4<f32>,
    // The land round the far map, in the rows under it in its texture.
    outer: vec4<f32>,
    // x: layer count (0: not painted), y: 1 when any layer has joints,
    // z: 1 when any layer has strata.
    info: vec4<f32>,
    inv_tile: array<vec4<f32>, GP_LAYERS / 4>,
    normal_scale: array<vec4<f32>, GP_LAYERS / 4>,
    // Per layer: crop colour (linear) and the distance it takes over at (0: none).
    crop: array<vec4<f32>, GP_LAYERS>,
    // Per layer: grass in the joints (0..1).
    joints: array<vec4<f32>, GP_LAYERS / 4>,
    // The map round the first far view (a portal's far end), like near.
    view: vec4<f32>,
    // Per layer: strata bed metres (0: none), strength, gentle-slope
    // amount, the set's mean linear luma.
    strata: array<vec4<f32>, GP_LAYERS>,
    // Per layer, four bed colours (linear), two to a row (gp_bed_colour).
    beds: array<vec4<u32>, GP_LAYERS * 2>,
    // The grass map and the coarse far map round the camera: origin x,
    // origin z, cell metres, samples per side (0: none).
    sward_near: vec4<f32>,
    sward_far: vec4<f32>,
    // The dry ground's colour (linear); w: the noise seed (bits).
    sward_dry: vec4<f32>,
    // x: where blades start to thin, y: where they end (m from the eye),
    // z: how strongly the ground beyond takes the sward's colour (0: off),
    // w: where it has given way to the painted ground again.
    sward_band: vec4<f32>,
    // Per layer: loose stones' colour (linear) and amount (0: none).
    stones: array<vec4<f32>, GP_LAYERS>,
    // Per layer: the largest loose stones' size (m).
    stone_size: array<vec4<f32>, GP_LAYERS / 4>,
    // Per layer: its loose stones from afar, their colour (linear) and the
    // share of the ground they cover.
    stone_far: array<vec4<f32>, GP_LAYERS>,
    // The rock under the land: walls layer, floors layer, z 1 when set.
    under_land: vec4<f32>,
    under_areas: array<vec4<f32>, GP_UNDER_AREAS * 2>,
    under_blocks: array<vec4<f32>, GP_UNDER_AREAS / GP_UNDER_BLOCK * 2>,
    // Per box: the tint of its walls and how dry it is, then of its floors
    // (gp_halves).
    under_tints: array<vec4<u32>, GP_UNDER_AREAS>,
    // The hex lattice: x lattice steps per metre, y 1 when any layer is
    // laid in hex cells.
    lattice: vec4<f32>,
    // Per layer: the set's mean normal map texel (relief in w), what the
    // far ground shows in its place.
    mean_nm: array<vec4<f32>, GP_LAYERS>,
    // Per layer: mean occlusion, mean roughness, 1 for the land's own rock
    // (kept under the land), laying (0 hex, 1 upright, 2 plain).
    mean_orm: array<vec4<f32>, GP_LAYERS>,
    // Per layer: the set's mean colour (linear).
    mean_rgb: array<vec4<f32>, GP_LAYERS>,
    // Parts of the world with an exposed rock of their own: min x, min z,
    // max x, max z; and each one's layer + 1 (0: no more).
    rock_areas: array<vec4<f32>, GP_ROCK_AREAS>,
    rock_area_layer: array<vec4<f32>, GP_ROCK_AREAS / 4>,
    // Per layer: the layer + 1 that grows on it where it is exposed rock
    // facing up under the open sky (0: none).
    rock_cap: array<vec4<f32>, GP_LAYERS / 4>,
    // Per layer: its glow + 1 (0: none).
    glow_of: array<vec4<f32>, GP_LAYERS / 4>,
    // Each glow: colour (linear) times strength, crack spacing (m); then
    // crawl (m/s), cover, pulse (Hz), 0.
    glows: array<vec4<f32>, GP_GLOWS * 2>,
    // x: how many glows (0: none).
    glow_info: vec4<f32>,
    // A land set down somewhere (crate::lands): the rows of the way from the
    // world to its own metres (0: this land is the world), and how it is
    // round there.
    set_down: array<vec4<f32>, 3>,
    round_at: vec4<f32>,
    round_axis: vec4<f32>,
};

// Four numbers kept in half the room.
fn gp_halves(v: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}

// The blades and their colour on the ground follow the same slope.
// Pass the smooth terrain normal, never a face or normal-map normal.
fn sward_slope(ground_n: vec3<f32>) -> f32 {
    return smoothstep(0.66, 0.8, ground_n.y);
}

// The sward's own colour at xz (linear): the green of living grass, drying
// to the ground's dry colour where it is less green. The blades vary round
// it one by one; the ground beyond them wears it, so the grass does not end
// in a line.
fn sward_green(at: vec2<f32>, cover: f32, leafy: f32, dry: vec3<f32>, seed: u32) -> vec3<f32> {
    let broad = value_noise(at * 0.11, seed ^ 0x7171u) * 0.5 + 0.5;
    let green = mix(vec3<f32>(0.12, 0.29, 0.075), vec3<f32>(0.25, 0.38, 0.12), broad);
    return mix(dry, green, smoothstep(0.0, 1.0, cover) * leafy);
}

// Straw gold of ripe grain at xz, paler towards the ears (t 0..1).
fn sward_straw(at: vec2<f32>, t: f32, seed: u32) -> vec3<f32> {
    let broad = value_noise(at * 0.11, seed ^ 0x7171u) * 0.5 + 0.5;
    return mix(vec3<f32>(0.50, 0.33, 0.10), vec3<f32>(0.72, 0.52, 0.20), broad) * mix(0.85, 1.25, t);
}

// Broad light and dark patches in the sward (-1..1), as the blades show them.
fn sward_patches(at: vec2<f32>, seed: u32) -> f32 {
    return value_noise(at * 0.05, seed ^ 0x5151u);
}

// Drier clumps of grass in the sward (0..1), as the blades show them.
fn sward_clump(at: vec2<f32>, seed: u32) -> f32 {
    return smoothstep(0.55, 0.9, value_noise(at * 0.11, seed ^ 0x9191u) * 0.5 + 0.5);
}

// Wildflower species (albedo, linear): poppy, cornflower, yarrow,
// buttercup, knapweed. A petal throws back half the light, not nearly all of
// it: brighter than that, flowers glowed in the shade of a wood.
fn flower_species(i: u32) -> vec3<f32> {
    switch i {
        case 0u: { return vec3<f32>(0.47, 0.022, 0.012); }
        case 1u: { return vec3<f32>(0.075, 0.12, 0.50); }
        case 2u: { return vec3<f32>(0.62, 0.60, 0.52); }
        case 3u: { return vec3<f32>(0.64, 0.43, 0.012); }
        default: { return vec3<f32>(0.32, 0.075, 0.35); }
    }
}

// Where one kind of flower stands thicker (0..1), which kind that is, and
// its clusters (0..1): the blades and the ground beyond them ask the same.
fn sward_drift(at: vec2<f32>, seed: u32) -> f32 {
    return smoothstep(0.1, 0.6, value_noise(at * 0.045, seed ^ 0x2468u) * 0.5 + 0.5);
}

fn sward_species(at: vec2<f32>, seed: u32) -> u32 {
    let w = at + 30.0 * vec2<f32>(value_noise(at * 0.013, seed ^ 0x1234u), value_noise(at * 0.013, seed ^ 0x4321u));
    let cell = vec2<i32>(floor(w / 26.0));
    return u32(hash21(cell.x, cell.y, seed ^ 0x1357u) * 5.0) % 5u;
}

fn sward_cluster(at: vec2<f32>, seed: u32) -> f32 {
    return smoothstep(0.45, 0.8, value_noise(at * 1.3, seed ^ 0x3579u) * 0.5 + 0.5);
}

// The share of the blades that are flowers. `cover` is that of the sward:
// the last tips on nearly bare ground (snow, scree) carry none.
fn sward_flowers(flowers: f32, green: f32, cover: f32, wild: f32, drift: f32, cluster: f32) -> f32 {
    return flowers * smoothstep(0.15, 0.4, green) * smoothstep(0.06, 0.18, cover)
        * (0.02 + 0.4 * wild) * (0.25 + 0.75 * drift) * (0.2 + 1.3 * cluster);
}

// The share of the ground hidden by what covers `cover` of it from above,
// seen at a slant (`sight`: the sine of the angle between the ground and the
// eye's line). What stands on the ground hides that behind it: thin grass
// closes to a meadow in the distance, and bare ground stays bare.
fn sward_hides(cover: f32, sight: f32) -> f32 {
    let deep = 1.0 + min(SWARD_STANDS * (1.0 / max(sight, 0.02) - 1.0), 3.0);
    return 1.0 - pow(1.0 - clamp(cover, 0.0, 0.98), deep);
}
// How high it stands against how far apart.
const SWARD_STANDS: f32 = 0.12;

// Where the wide ground map gives way to what the land's own points say of
// its cover, metres from the eye (GROUND_FAR_HALF in stream.rs is past it).
const SWARD_MAP_FROM: f32 = 300.0;
const SWARD_MAP_TO: f32 = 370.0;

// The sets present at a point (at most 8), from the paint maps' cells,
// which each keep their 4 heaviest sets: array layer 0 the set ids, layer 1
// their weights (0..255).
struct GpWeights {
    id: array<i32, 8>,
    w: array<f32, 8>,
    n: i32,
};

fn gp_add(o: ptr<function, GpWeights>, id: i32, w: f32) {
    let n = (*o).n;
    for (var k = 0; k < n; k++) {
        if (*o).id[k] == id {
            (*o).w[k] += w;
            return;
        }
    }
    if n < 8 {
        (*o).id[n] = id;
        (*o).w[n] = w;
        (*o).n = n + 1;
        return;
    }
    // Full: the new one takes the lightest's place if it outweighs it.
    var lo = 0;
    for (var k = 1; k < 8; k++) {
        if (*o).w[k] < (*o).w[lo] {
            lo = k;
        }
    }
    if (*o).w[lo] < w {
        (*o).id[lo] = id;
        (*o).w[lo] = w;
    }
}

// How much snow the painted ground wears, by the mean colour of its sets:
// gentle ground has only the snow painted on it, so what is small and lies
// there (stones, litter, tussocks) is as white as the ground round it, not as
// the trees above. A little stays in what stands up from bare ground.
fn gp_snowed(mean_rgb: vec3<f32>) -> f32 {
    return mix(0.25, 1.0, smoothstep(0.25, 0.45, dot(mean_rgb, vec3<f32>(0.2126, 0.7152, 0.0722))));
}

// One paint map's sets at xz, bilinear over its cells, times k, added to o.
// m: origin x, origin z, cell metres, samples per side. Each channel holds
// `id | (weight << 8)` (both 0..255); ids from `count` up are no set.
fn gp_map_add(o: ptr<function, GpWeights>, map: texture_2d<u32>, m: vec4<f32>, xz: vec2<f32>, k: f32, count: i32) {
    gp_map_add_from(o, map, 0, m, xz, k, count);
}

// The same for a map that begins at a row further down in its texture.
fn gp_map_add_from(o: ptr<function, GpWeights>, map: texture_2d<u32>, row: i32, m: vec4<f32>, xz: vec2<f32>, k: f32, count: i32) {
    let top = m.w - 1.0;
    let f = clamp((xz - m.xy) / m.z, vec2<f32>(0.0), vec2<f32>(top));
    let cell = min(floor(f), vec2<f32>(top - 1.0));
    let t = f - cell;
    let i = vec2<i32>(cell) + vec2<i32>(0, row);
    // Well inside a street or a meadow the four cells hold the same sets in
    // the same shares: read them once, as one cell.
    let first = textureLoad(map, i, 0);
    let same = all(first == textureLoad(map, i + vec2<i32>(1, 0), 0))
        && all(first == textureLoad(map, i + vec2<i32>(0, 1), 0))
        && all(first == textureLoad(map, i + vec2<i32>(1, 1), 0));
    let cells = select(4, 1, same);
    for (var c = 0; c < cells; c++) {
        let d = vec2<i32>(c & 1, c >> 1u);
        let share = select(1.0 - t.x, t.x, d.x == 1) * select(1.0 - t.y, t.y, d.y == 1);
        let b = select(share, 1.0, same) * k;
        if b <= 0.0 {
            continue;
        }
        let sets = textureLoad(map, i + d, 0);
        for (var e = 0; e < 4; e++) {
            let packed = sets[e];
            let id = i32(packed & 0xffu);
            let w = packed >> 8u;
            if w > 0u && id < count {
                gp_add(o, id, f32(w) / 255.0 * b);
            }
        }
    }
}
"#;

pub(crate) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let tex = |binding: u32| {
        kit::texture(
            binding,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::D2Array,
        )
    };
    // The paint maps: packed set ids and weights (Rgba16Uint), read whole.
    let map = |binding: u32| {
        kit::texture_of(
            binding,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureSampleType::Uint,
            wgpu::TextureViewDimension::D2,
        )
    };
    let sampler = |binding: u32| {
        kit::sampler(
            binding,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::SamplerBindingType::Filtering,
        )
    };
    let ground_map = |binding: u32| {
        kit::texture(
            binding,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::D2,
        )
    };
    let mut entries = vec![
        tex(8),
        tex(9),
        tex(10),
        sampler(11),
        map(12),
        map(13),
        sampler(14),
        map(16),
        // The sward's grass map and far map (0, green, grain, wild;
        // filterable Rgba8Unorm sampled bilinearly through map_sampler).
        ground_map(17),
        ground_map(18),
        kit::uniform(15, wgpu::ShaderStages::FRAGMENT),
    ];
    entries.extend(GroundStore::layout_entries(STORE_BINDING));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ground-paint-layout"),
        entries: &entries,
    })
}

struct MapTex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    n: u32,
    /// Its rows: those of the map and of the outer one under it.
    rows: u32,
    /// The map uploaded (Arc address), 0 for none.
    for_map: usize,
}

impl MapTex {
    /// The rows a map takes with the outer one under it.
    fn rows_of(map: &PaintMap) -> u32 {
        map.n + map.outer.as_ref().map_or(0, |o| o.n)
    }

    fn new(device: &wgpu::Device, n: u32, rows: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ground-paint-map"),
            size: wgpu::Extent3d {
                width: n,
                height: rows,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            n,
            rows,
            for_map: 0,
        }
    }

    fn upload(&self, queue: &wgpu::Queue, map: &PaintMap) {
        self.upload_at(queue, map, 0);
        if let Some(outer) = &map.outer {
            self.upload_at(queue, outer, map.n);
        }
    }

    fn upload_at(&self, queue: &wgpu::Queue, map: &PaintMap, row: u32) {
        let packed: Vec<[u16; 4]> = map
            .cells
            .iter()
            .map(|c| std::array::from_fn(|e| u16::from(c.ids[e]) | (u16::from(c.weights[e]) << 8)))
            .collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: row, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&packed),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(map.n * 8),
                rows_per_image: Some(map.n),
            },
            wgpu::Extent3d {
                width: map.n,
                height: map.n,
                depth_or_array_layers: 1,
            },
        );
    }
}

/// A ground map's 0..1 sward fields (soil, green, grain, wild) as a filterable
/// `Rgba8Unorm` texture so the shader reads it with one hardware bilinear fetch.
/// The wide map has a second square under the first: the plants on it, as the
/// root of their colour and the share of the ground they cover.
struct SwardTex {
    view: wgpu::TextureView,
    texture: wgpu::Texture,
    n: u32,
    squares: u32,
    /// The map uploaded (Arc address), 0 for none.
    for_map: usize,
}

impl SwardTex {
    fn new(device: &wgpu::Device, n: u32, squares: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ground-paint-sward"),
            size: wgpu::Extent3d {
                width: n,
                height: n * squares,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            view,
            texture,
            n,
            squares,
            for_map: 0,
        }
    }

    /// Upload `map` if it is not the one held; true when the texture was
    /// replaced (the bind group must be made again).
    fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &Arc<crate::ground_map::GroundMap>,
    ) -> bool {
        let key = Arc::as_ptr(map) as usize;
        if key == self.for_map {
            return false;
        }
        let replaced = self.n != map.n;
        if replaced {
            *self = Self::new(device, map.n, self.squares);
        }
        let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        // r: the soil (how much the painted ground keeps its own colour).
        let soil = |i: usize| map.soil.get(i).copied().unwrap_or(0.0);
        let mut bytes: Vec<[u8; 4]> = map
            .data
            .iter()
            .enumerate()
            .map(|(i, g)| [to_u8(soil(i)), to_u8(g[1]), to_u8(g[2]), to_u8(g[3])])
            .collect();
        if self.squares == 2 {
            let root = |v: f32| to_u8(v.max(0.0).sqrt());
            bytes.extend(
                (map.plants.iter()).map(|p| [root(p[0]), root(p[1]), root(p[2]), to_u8(p[3])]),
            );
            bytes.resize(map.data.len() * 2, [0; 4]);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&bytes),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(map.n * 4),
                rows_per_image: Some(map.n * self.squares),
            },
            wgpu::Extent3d {
                width: map.n,
                height: map.n * self.squares,
                depth_or_array_layers: 1,
            },
        );
        self.for_map = key;
        replaced
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SwardStamp {
    near_key: usize,
    near_meta: [u32; 4],
    far_key: usize,
    far_meta: [u32; 4],
    dry: [u32; 3],
    outer: u32,
    flowers: u32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct ParamsStamp {
    layers_rev: u64,
    paint_keys: [usize; 3],
    paint_meta: [[u32; 4]; 3],
    sward: Option<SwardStamp>,
    place: Option<(Pose, Option<Round>)>,
}

impl ParamsStamp {
    fn of(
        layers: Option<&Arc<GroundLayers>>,
        paint: &[Option<Arc<PaintMap>>; 3],
        sward: Option<&Sward<'_>>,
        place: Option<(Pose, Option<Round>)>,
    ) -> Self {
        let map_meta = |m: &Option<Arc<PaintMap>>| {
            m.as_ref().map_or([0; 4], |m| {
                [
                    m.origin.x.to_bits(),
                    m.origin.y.to_bits(),
                    m.cell.to_bits(),
                    m.n,
                ]
            })
        };
        let gm_meta = |m: &crate::ground_map::GroundMap| {
            [
                m.origin.x.to_bits(),
                m.origin.y.to_bits(),
                m.cell.to_bits(),
                m.n,
            ]
        };
        Self {
            place,
            layers_rev: layers.map_or(0, |l| l.rev()),
            paint_keys: std::array::from_fn(|i| {
                paint[i].as_ref().map_or(0, |m| Arc::as_ptr(m) as usize)
            }),
            paint_meta: std::array::from_fn(|i| map_meta(&paint[i])),
            sward: sward.map(|s| SwardStamp {
                near_key: Arc::as_ptr(s.near) as usize,
                near_meta: gm_meta(s.near),
                far_key: s.far.map_or(0, |m| Arc::as_ptr(m) as usize),
                far_meta: s.far.map_or([0; 4], |m| gm_meta(m)),
                dry: [s.dry[0].to_bits(), s.dry[1].to_bits(), s.dry[2].to_bits()],
                outer: s.outer.to_bits(),
                flowers: s.flowers.to_bits(),
            }),
        }
    }
}

#[path = "ground_resolution.rs"]
mod resolution;

pub(crate) struct GroundPaintGpu {
    /// Where the land stands and how it is round; `None`: it is the world.
    pub place: Option<(Pose, Option<Round>)>,
    textures: [wgpu::Texture; 3],
    restoring: Option<resolution::Restore>,
    bind: wgpu::BindGroup,
    /// The sward's grass map and far map.
    swards: [SwardTex; 2],
    arrays: [wgpu::TextureView; 3],
    layer_sampler: wgpu::Sampler,
    map_sampler: wgpu::Sampler,
    maps: [MapTex; 3],
    params: wgpu::Buffer,
    /// The paint kept round the camera.
    store: GroundStore,
    /// Goes up when the sets' textures come at another size.
    resized: u64,
    /// The texture sets uploaded (`GroundLayers::rev`), 0 for none.
    layers_for: u64,
    /// The textures were replaced since `bind` was made.
    bind_stale: bool,
    /// Last inputs uploaded to `params`, to skip rebuilding & uploading the
    /// 8,320-byte uniform when nothing changed.
    params_stamp: Option<ParamsStamp>,
    /// Goes up whenever a texture or map is replaced, so binds made from
    /// them elsewhere (the grass) know to rebuild.
    generation: u64,
}

impl GroundPaintGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout) -> Self {
        let textures = super::clipmap::layer_arrays_from(
            device,
            queue,
            &super::clipmap::layer_mips(&[]),
            "ground-paint-layers",
            0,
        );
        let arrays = textures.each_ref().map(super::clipmap::layer_view);
        let layer_sampler = super::clipmap::layer_sampler(device);
        let map_sampler = kit::bilinear_sampler(device, "ground-paint-map-sampler");
        let maps = [
            MapTex::new(device, 1, 1),
            MapTex::new(device, 1, 1),
            MapTex::new(device, 1, 1),
        ];
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ground-paint-params"),
            contents: bytemuck::bytes_of(&ParamsUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let swards = [SwardTex::new(device, 1, 1), SwardTex::new(device, 1, 2)];
        let store = GroundStore::new(device);
        let bind = Self::make_bind(
            device,
            layout,
            &arrays,
            &layer_sampler,
            &maps,
            &swards,
            &map_sampler,
            &params,
            &store,
        );
        Self {
            place: None,
            store,
            resized: 0,
            bind,
            swards,
            arrays,
            layer_sampler,
            map_sampler,
            maps,
            params,
            textures,
            restoring: None,
            layers_for: 0,
            bind_stale: false,
            params_stamp: None,
            generation: 1,
        }
    }

    /// Take the texture sets of `other` rather than upload them once more,
    /// when it has just those that `layers` asks for.
    pub fn share_layers(&mut self, other: &Self, layers: Option<&Arc<GroundLayers>>) -> bool {
        let rev = layers.map_or(0, |l| l.rev());
        if rev == 0 || other.layers_for != rev || self.textures == other.textures {
            return false;
        }
        self.textures = other.textures.clone();
        self.arrays = other.arrays.clone();
        self.restoring = None;
        self.layers_for = rev;
        self.bind_stale = true;
        true
    }

    /// What the grass needs to find the joints of the painted sets: the
    /// relief (normal array, height in alpha), the near paint map, their
    /// samplers and the parameters.
    pub fn grass_resources(
        &self,
    ) -> (
        &wgpu::TextureView,
        &wgpu::TextureView,
        &wgpu::Sampler,
        &wgpu::Sampler,
        &wgpu::Buffer,
    ) {
        (
            &self.arrays[1],
            &self.maps[0].view,
            &self.layer_sampler,
            &self.map_sampler,
            &self.params,
        )
    }

    /// Far paint map view (`Rgba16Uint`), used by GPU biome scatter beyond the
    /// near paint map's reach.
    pub fn far_map_view(&self) -> &wgpu::TextureView {
        &self.maps[1].view
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        arrays: &[wgpu::TextureView; 3],
        layer_sampler: &wgpu::Sampler,
        maps: &[MapTex; 3],
        swards: &[SwardTex; 2],
        map_sampler: &wgpu::Sampler,
        params: &wgpu::Buffer,
        store: &GroundStore,
    ) -> wgpu::BindGroup {
        fn view(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(v),
            }
        }
        let mut entries = vec![
            view(8, &arrays[0]),
            view(9, &arrays[1]),
            view(10, &arrays[2]),
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::Sampler(layer_sampler),
            },
            view(12, &maps[0].view),
            view(13, &maps[1].view),
            view(16, &maps[2].view),
            view(17, &swards[0].view),
            view(18, &swards[1].view),
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::Sampler(map_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: params.as_entire_binding(),
            },
        ];
        entries.extend(store.bind_entries(STORE_BINDING));
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground-paint-bind"),
            layout,
            entries: &entries,
        })
    }

    /// Video memory of the stored ground.
    pub(crate) fn store_bytes(&self) -> u64 {
        self.store.bytes()
    }

    /// Paint what came into the stored ground's reach
    /// ([`GroundStore::paint`]).
    pub(crate) fn paint_store(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: Option<&StorePipelines>,
        [scene, material]: [&wgpu::BindGroup; 2],
        vw: &View,
    ) {
        let binds = [scene, material, &self.bind];
        self.store.paint(queue, encoder, pipelines, binds, vw);
    }

    /// What the stored ground is painted from; `None` until the ground has
    /// its texture sets and its near and far paint maps.
    fn store_source(
        &self,
        layers: Option<&Arc<GroundLayers>>,
        paint: &[Option<Arc<PaintMap>>; 3],
        seed: Option<f32>,
    ) -> Option<Source> {
        let (layers, near, far) = (layers?, paint[0].as_ref()?, paint[1].as_ref()?);
        let map = |m: &Arc<PaintMap>| {
            let at = [
                m.origin.x.to_bits(),
                m.origin.y.to_bits(),
                m.cell.to_bits(),
                m.n,
            ];
            (Arc::as_ptr(m) as usize, at)
        };
        // Past the soft edge the shader gives the map (`gp_weights`), and
        // the wander of its cells.
        let edge = 14.0;
        let span = near.cell * (near.n as f32 - 1.0);
        Some(Source {
            layers: layers.rev(),
            textures: self.resized,
            maps: [map(near), map(far)],
            near: Some([near.origin + edge, near.origin + span - edge]),
            seed: seed?,
        })
    }

    pub fn bind(&self) -> &wgpu::BindGroup {
        &self.bind
    }

    /// Upload what changed: the texture sets, any paint map.
    #[allow(clippy::too_many_arguments)]
    pub fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        store: Option<&StorePipelines>,
        layers: Option<&Arc<GroundLayers>>,
        paint: &[Option<Arc<PaintMap>>; 3],
        sward: Option<Sward<'_>>,
        world: &crate::World,
        vw: &View,
    ) {
        let mut rebind = std::mem::take(&mut self.bind_stale);
        if let Some(s) = &sward {
            rebind |= self.swards[0].sync(device, queue, s.near);
            if let Some(far) = s.far {
                rebind |= self.swards[1].sync(device, queue, far);
            }
        }
        let layers_rev = layers.map_or(0, |l| l.rev());
        if layers_rev != self.layers_for {
            let sets = layers.map_or(&[][..], |l| l.layers());
            // Made on the loading thread when the layers were; made here
            // only when another sync took them first.
            let mips = layers
                .and_then(|l| l.take_mips())
                .unwrap_or_else(|| super::clipmap::layer_mips(sets));
            self.restoring = None;
            let skip = sets.first().map_or(0, |set| {
                let full = super::texcomp::map_bytes(
                    set.size,
                    set.size,
                    set.size.ilog2() + 1,
                    super::texcomp::wanted(device.features()),
                ) * sets.len() as u64
                    * 3;
                let drop = vw
                    .texture_mip_drop()
                    .max(world.memory_budget.forecast(full).texture_drop());
                resolution::skip(set.size, drop)
            });
            self.textures = super::clipmap::layer_arrays_from(
                device,
                queue,
                &mips,
                "ground-paint-layers",
                skip,
            );
            self.arrays = self.textures.each_ref().map(super::clipmap::layer_view);
            self.layers_for = layers_rev;
            rebind = true;
        } else if let Some(layers) = layers {
            let resized = self.resize_layers(device, queue, layers, world, vw);
            self.resized += u64::from(resized);
            rebind |= resized;
        }
        for (level, map) in paint.iter().enumerate() {
            let key = map.as_ref().map_or(0, |m| Arc::as_ptr(m) as usize);
            if key == self.maps[level].for_map {
                continue;
            }
            if let Some(m) = map {
                let rows = MapTex::rows_of(m);
                if (self.maps[level].n, self.maps[level].rows) != (m.n, rows) {
                    self.maps[level] = MapTex::new(device, m.n, rows);
                    rebind = true;
                }
                self.maps[level].upload(queue, m);
            }
            self.maps[level].for_map = key;
        }
        let stamp = ParamsStamp::of(layers, paint, sward.as_ref(), self.place);
        if self.params_stamp != Some(stamp) {
            let mut p = ParamsUniform::zeroed();
            if let Some((pose, round)) = self.place {
                p.set_down = pose.rows_back();
                p.round = Round::raw(round);
            }
            let painted = layers.filter(|_| paint.iter().any(|m| m.is_some()));
            if let Some(l) = painted {
                p.info[0] = l.len().min(MAX_GROUND_SETS) as f32;
                p.info[3] = l.exposed_rock().map_or(0., |i| (i + 1) as f32);
                for (i, a) in l.rock_areas().iter().enumerate() {
                    p.rock_areas[i] = [a.min.x, a.min.y, a.max.x, a.max.y];
                    p.rock_area_layer[i / 4][i % 4] = (a.layer + 1) as f32;
                }
                for (i, cap) in l.rock_caps().iter().enumerate() {
                    p.rock_cap[i / 4][i % 4] = cap.map_or(0., |c| (c + 1) as f32);
                }
                for (i, t) in l.layers().iter().enumerate() {
                    p.inv_tile[i / 4][i % 4] = 1.0 / t.tile_metres.max(0.01);
                    p.normal_scale[i / 4][i % 4] = t.normal_scale;
                }
                for (i, &j) in l.joints().iter().enumerate() {
                    p.joints[i / 4][i % 4] = j;
                    if j > 0.0 {
                        p.info[1] = 1.0;
                    }
                }
                for (i, st) in l.strata().iter().enumerate() {
                    if let Some(st) = st {
                        let luma = l.strata_luma()[i];
                        p.strata[i] = [st.bed_m, st.strength, st.on_slopes, luma.max(0.01)];
                        for (k, c) in st.beds.iter().enumerate() {
                            p.beds[i * 2 + k / 2][k % 2] = halves([c.r, c.g, c.b, 1.0]);
                        }
                        p.info[2] = 1.0;
                    }
                }
                let mut kinds: Vec<crate::ground_paint::Glow> = vec![];
                for (i, g) in l.glows().iter().enumerate() {
                    let Some(g) = g else { continue };
                    let k = match kinds.iter().position(|o| o == g) {
                        Some(k) => k,
                        None => {
                            kinds.push(*g);
                            kinds.len() - 1
                        }
                    };
                    if k >= MAX_GLOWS {
                        continue; // GroundLayers::with_glow refuses more
                    }
                    p.glow_of[i / 4][i % 4] = (k + 1) as f32;
                    let c = g.color;
                    p.glows[k * 2] = [
                        c.r * g.strength,
                        c.g * g.strength,
                        c.b * g.strength,
                        g.spacing_m,
                    ];
                    p.glows[k * 2 + 1] = [g.crawl, g.cover, g.pulse_hz, 0.0];
                }
                p.glow_info[0] = kinds.len().min(MAX_GLOWS) as f32;
                for (i, st) in l.stones().iter().enumerate() {
                    if let Some(st) = st {
                        let own = [st.color.r, st.color.g, st.color.b];
                        let rgb: [f32; 3] = std::array::from_fn(|k| {
                            own[k] + (l.colours()[i][k] * 1.2 - own[k]) * st.like_ground
                        });
                        p.stones[i] = [rgb[0], rgb[1], rgb[2], st.amount];
                        p.stone_size[i / 4][i % 4] = st.size;
                    }
                    p.stone_far[i] =
                        stones_from_afar(l, i, p.stones[i], st.map_or(0.0, |s| s.size));
                }
                p.set_under_land(l);
                p.lattice[0] = 1.0 / l.hex_cell_metres().max(0.01);
                for (row, c) in p.mean_rgb.iter_mut().zip(l.colours()) {
                    *row = [c[0], c[1], c[2], 0.0];
                }
                for (i, (m, t)) in l.means().iter().zip(l.tiling()).enumerate() {
                    let laying = match t {
                        crate::ground_paint::Tiling::Hex => 0.0,
                        crate::ground_paint::Tiling::Upright => 1.0,
                        crate::ground_paint::Tiling::Bedded => 1.25,
                        crate::ground_paint::Tiling::Plain => 2.0,
                    };
                    p.mean_nm[i] = [m[0], m[1], m[2], m[3]];
                    // Four marks in one number: rock of the land 1, snowed
                    // over 2, level ground only 4, rock of bare walls 8.
                    let own = f32::from(
                        u8::from(l.rock_of_the_land()[i])
                            + 2 * u8::from(l.snowed_over()[i])
                            + 4 * u8::from(l.level_only()[i])
                            + 8 * u8::from(l.wall_rock() == Some(i)),
                    );
                    p.mean_orm[i] = [m[4], m[5], own, laying];
                    if laying < 2.0 && i < l.len() {
                        p.lattice[1] = 1.0;
                    }
                }
                for (i, c) in l.crops().iter().enumerate() {
                    if let Some(c) = c {
                        p.crop[i] = [c.color.r, c.color.g, c.color.b, c.distance];
                    }
                }
                let at = |m: &Option<Arc<PaintMap>>| {
                    m.as_ref()
                        .map_or([0.0; 4], |m| [m.origin.x, m.origin.y, m.cell, m.n as f32])
                };
                p.near = at(&paint[0]);
                p.far = at(&paint[1]);
                p.outer = at(&paint[1].as_ref().and_then(|m| m.outer.clone()));
                p.view = at(&paint[2]);
            }
            if let Some(s) = &sward {
                let at =
                    |m: &crate::ground_map::GroundMap| [m.origin.x, m.origin.y, m.cell, m.n as f32];
                p.sward_near = at(s.near);
                p.sward_far = s.far.map_or([0.0; 4], |m| at(m));
                p.sward_dry = [s.dry[0], s.dry[1], s.dry[2], f32::from_bits(SWARD_SEED)];
                p.sward_band = [
                    s.outer * SWARD_THIN_FROM,
                    s.outer,
                    SWARD_STRENGTH,
                    s.flowers,
                ];
            } else {
                p.sward_dry[3] = f32::from_bits(SWARD_SEED);
            }
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
            self.params_stamp = Some(stamp);
        }
        let seed = world.voxel_terrain().map(|t| t.material().seed);
        let source = self.store_source(layers, paint, seed);
        rebind |= self
            .store
            .sync(device, store, source, &world.memory_budget, vw);
        if rebind {
            self.generation += 1;
            self.bind = Self::make_bind(
                device,
                layout,
                &self.arrays,
                &self.layer_sampler,
                &self.maps,
                &self.swards,
                &self.map_sampler,
                &self.params,
                &self.store,
            );
        }
    }
}

/// Lattice cells along each side of the ground's noise texture.
pub(crate) const NOISE_CELLS: u32 = 64;

/// Random values at the lattice points of the scene's value noise, four
/// independent ones per point (one scalar noise, one three-channel noise),
/// in a repeating 3D texture. Filtered at a smoothstepped coordinate, one
/// fetch gives what eight hashes and a trilinear blend gave before.
/// Seeded, so every run draws the same ground and materials.
pub(crate) fn noise_lattice(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::TextureView, wgpu::Sampler) {
    use wgpu::util::DeviceExt;
    let n = NOISE_CELLS;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || crate::rng::splitmix64(&mut state) as u8;
    let bytes: Vec<u8> = (0..n * n * n * 4).map(|_| next()).collect();
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("ground-noise-lattice"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &bytes,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ground-noise-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (view, sampler)
}

/// Where the blades start to thin, as a share of the grass's reach.
pub(crate) const SWARD_THIN_FROM: f32 = 0.45;
/// How strongly the ground beyond the blades takes the sward's colour.
const SWARD_STRENGTH: f32 = 0.85;

use bytemuck::Zeroable;

/// What lies loose on layer `i` as one sees it from afar: the mean colour of its
/// stones (`near`: colour and amount, the largest `size` metres) and of the
/// broken stone of the scatter rules, and the share of the ground they cover.
fn stones_from_afar(l: &GroundLayers, i: usize, near: [f32; 4], size: f32) -> [f32; 4] {
    use crate::ground_paint::ScatterKind;
    let mut covers = near[3] * (2.9 * size * size).min(0.5);
    let mut sum = [near[0], near[1], near[2]].map(|c| c * covers);
    for r in l.scatter() {
        let across = match r.kind {
            ScatterKind::Pebble => 0.12,
            ScatterKind::Shard => 0.2,
            _ => continue,
        };
        // (A rule kept to one region says nothing of the layer elsewhere.)
        if !r.matches_layer(i) || r.within.0.x > -1.0e8 {
            continue;
        }
        let wide: f32 = across * (r.scale.0 + r.scale.1) * 0.5;
        let share = r.density * (1.0 - 0.5 * r.clump_strength) * (wide / r.spacing).powi(2);
        let (a, b) = (r.color_a, r.color_b);
        for (k, own) in [a.r + b.r, a.g + b.g, a.b + b.b].into_iter().enumerate() {
            let own = own * 0.5;
            sum[k] += share * (own + (l.colours()[i][k] - own) * r.like_ground);
        }
        covers += share;
    }
    let c = sum.map(|c| c / covers.max(1e-6));
    [c[0], c[1], c[2], covers.min(0.6)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ground_map::GroundMap;
    use crate::ground_paint::UnderTint;
    use glam::Vec2;

    #[test]
    fn ground_uniform_matches_shader_and_fits_scene_limits() {
        let module = naga::front::wgsl::parse_str(&format!(
            "{}{}",
            super::super::land_wgsl::land_wgsl!(),
            ground_paint_wgsl()
        ))
        .unwrap();
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("GroundPaint"))
            .unwrap();
        let naga::TypeInner::Struct { span, .. } = ty.inner else {
            panic!("expected GroundPaint struct")
        };
        assert_eq!(span as usize, std::mem::size_of::<ParamsUniform>());
        assert!(span <= wgpu::Limits::default().max_uniform_buffer_binding_size);
        assert!(MAX_GROUND_SETS <= wgpu::Limits::default().max_texture_array_layers as usize);
    }

    #[test]
    #[ignore = "full"]
    fn under_land_boxes_pack_in_shader_order_with_zero_terminator() {
        use crate::ground_paint::UnderLand;
        use glam::Vec3;
        let cave = UnderLand {
            walls: 1,
            floors: 2,
        };
        let brick = UnderLand {
            walls: 0,
            floors: 3,
        };
        let layers = GroundLayers::new((0..4).map(|_| dummy_layer()).collect())
            .unwrap()
            .with_under_land(cave)
            .unwrap()
            .with_damp_under_land(0.6)
            .unwrap()
            .with_under_land_within(cave, Vec3::splat(-5.), Vec3::splat(5.))
            .unwrap()
            .with_tinted_under_land_within(
                brick,
                UnderTint {
                    walls: Vec3::new(1.2, 1., 0.8),
                    damp: 0.25,
                    ..UnderTint::NONE
                },
                Vec3::new(-1., -2., -3.),
                Vec3::new(1., 2., 3.),
            )
            .unwrap();
        let mut p = ParamsUniform::zeroed();
        p.set_under_land(&layers);
        assert_eq!(p.under_land, [1., 2., 1., 0.6]);
        assert_eq!(p.under_areas[0], [-1., -2., -3., 1.]);
        assert_eq!(p.under_areas[1], [1., 2., 3., 4.]);
        assert_eq!(p.under_areas[2], [-5., -5., -5., 2.]);
        assert_eq!(p.under_areas[3], [5., 5., 5., 3.]);
        assert_eq!(p.under_areas[4], [0.; 4]);
        assert_eq!(p.under_blocks[0], [-5., -5., -5., 1.]);
        assert_eq!(p.under_blocks[1], [5., 5., 5., 0.]);
        assert_eq!(p.under_blocks[2], [0.; 4]);
        let plain = halves([1., 1., 1., 0.]);
        assert_eq!(p.under_tints[0], [halves([1.2, 1., 0.8, 0.75]), plain]);
        assert_eq!(p.under_tints[1], [plain; 2]);
    }

    fn dummy_layer() -> crate::texgen::TextureLayer {
        crate::texgen::TextureLayer {
            size: 2,
            tile_metres: 2.0,
            albedo: vec![255; 16].into(),
            normal: vec![128; 16].into(),
            orm: vec![200; 16].into(),
            normal_scale: 1.0,
        }
    }

    fn dummy_ground_map(origin: Vec2) -> Arc<GroundMap> {
        Arc::new(GroundMap {
            origin,
            cell: 1.0,
            n: 2,
            data: vec![[0.0, 1.0, 0.0, 0.0]; 4],
            soil: vec![],
            plants: vec![],
        })
    }

    #[test]
    fn params_stamp_dirty_gate_detects_all_changes_and_skips_unchanged() {
        let layers_a = Arc::new(GroundLayers::new(vec![dummy_layer()]).unwrap());
        let layers_b = Arc::new((*layers_a).clone().with_joints(0, 0.5).unwrap());
        let paint_none: [Option<Arc<PaintMap>>; 3] = [None, None, None];
        let near = dummy_ground_map(Vec2::ZERO);
        let near_moved = dummy_ground_map(Vec2::new(2.0, 0.0));
        let sward_a = Sward {
            near: &near,
            far: None,
            dry: [0.4, 0.3, 0.2],
            outer: 60.0,
            flowers: 0.1,
        };
        let sward_a_same = Sward {
            near: &near,
            far: None,
            dry: [0.4, 0.3, 0.2],
            outer: 60.0,
            flowers: 0.1,
        };
        let sward_outer_changed = Sward {
            near: &near,
            far: None,
            dry: [0.4, 0.3, 0.2],
            outer: 75.0,
            flowers: 0.1,
        };
        let sward_near_moved = Sward {
            near: &near_moved,
            far: None,
            dry: [0.4, 0.3, 0.2],
            outer: 60.0,
            flowers: 0.1,
        };

        let s0 = ParamsStamp::of(Some(&layers_a), &paint_none, Some(&sward_a), None);
        let s1 = ParamsStamp::of(Some(&layers_a), &paint_none, Some(&sward_a_same), None);
        assert_eq!(s0, s1, "identical inputs must skip ParamsUniform upload");

        let s_layers = ParamsStamp::of(Some(&layers_b), &paint_none, Some(&sward_a), None);
        assert_ne!(s0, s_layers, "layers rev bump must trigger upload");

        let s_outer = ParamsStamp::of(
            Some(&layers_a),
            &paint_none,
            Some(&sward_outer_changed),
            None,
        );
        assert_ne!(s0, s_outer, "sward outer change must trigger upload");

        let s_near = ParamsStamp::of(Some(&layers_a), &paint_none, Some(&sward_near_moved), None);
        assert_ne!(s0, s_near, "sward near map replacement must trigger upload");

        let s_no_sward = ParamsStamp::of(Some(&layers_a), &paint_none, None, None);
        assert_ne!(s0, s_no_sward, "removing sward must trigger upload");

        let layers_scatter = Arc::new(
            (*layers_a)
                .clone()
                .with_scatter(crate::ground_paint::ScatterRule::new(
                    crate::ground_paint::ScatterKind::Pebble,
                ))
                .unwrap(),
        );
        let s_scatter = ParamsStamp::of(Some(&layers_scatter), &paint_none, Some(&sward_a), None);
        assert_ne!(
            s0, s_scatter,
            "adding scatter rules must bump rev for dirty gate"
        );
    }
}
