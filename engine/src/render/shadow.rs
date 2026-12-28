//! Hybrid sun shadows: height-field raymarch for terrain, cascaded depth for meshes.
//!
//! Land never enters the depth map. Nearby props and characters do. Shadow depth
//! is conventional 0–1 (`Less`, clear to 1), separate from the scene's reversed-Z.

use crate::anim::MAX_JOINTS;
use crate::contact::ContactSnapshot;
use crate::flat;
use crate::land_curve::LandCurve;
use crate::mesh::{GpuVertex, InstanceRaw};
use crate::render::gpu_kit as kit;
use crate::scene::Scene;
use crate::space::{RenderOrigin, RenderPosition};
use crate::terrain::TerrainRules;
use crate::view::View;
use crate::world::{ShadowSettings, SurfaceMaterialRef};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use super::skinned::{DeformedVertex, SkinnedInstanceRaw, StaticSkinnedVertex};
use super::terrain_shadow::{GroundSource, HorizonMap};

const _: () = assert!(MAX_JOINTS == 128);

/// Sun cascades: three near ones and a far one for big casters (towers,
/// bridges, cliffs of mesh) out to [`ShadowSettings::far_end_m`], and one
/// round the first far view (a portal's far end), so the land seen through
/// a doorway has its shadows.
/// Every shadow map's depth (sun cascades, their static cache, lamp maps):
/// 16-bit steps over each view's depth range, half the memory of 32-bit
/// floats. The constant depth bias counts in these steps, so it grows with
/// them and keeps acne away.
pub const SHADOW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;

pub const CASCADE_COUNT: usize = 5;
/// The far cascade's index.
pub const FAR_CASCADE: usize = 3;
/// The far view's cascade's index.
pub const VIEW_CASCADE: usize = 4;
/// How far the far view's cascade reaches round it (m): like the third
/// near cascade, enough for what shows through a doorway.
const VIEW_CASCADE_M: f32 = 120.0;
/// How often the far view's cascade is drawn (frames), when it stays put.
const VIEW_REFRESH: u32 = 2;

const FLAG_CSM: u32 = 1;
const FLAG_ATLAS: u32 = 2;
const FLAG_FORMULA: u32 = 4;
/// The horizon-height map (`terrain_shadow`) covers `atlas_origin_xz`/`atlas_extent`.
const FLAG_HORIZON: u32 = 8;
/// Light probes from `gi.rs` cover `gi_origin` .. `gi_origin + gi_dims * gi_spacing`,
/// and coarser ones the same round `gi_far` (origin, spacing).
const FLAG_GI: u32 = 16;
/// The far view's cascade is drawn (`light_vp4`, `view_cascade`).
const FLAG_VIEW: u32 = 32;
/// The height atlas holds the land's top (`World::land_top`), plain heights:
/// `land_top` in the shaders. Never together with the atlas or the formula.
const FLAG_LAND: u32 = 64;
const MISSING_HEIGHT: f32 = -10_000.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ShadowUniforms {
    pub light_vp0: [[f32; 4]; 4],
    pub light_vp1: [[f32; 4]; 4],
    pub light_vp2: [[f32; 4]; 4],
    pub light_vp3: [[f32; 4]; 4],
    /// Where each cascade ends (metres from the eye); `w` 0 when the far
    /// cascade is off.
    pub cascade_end: [f32; 4],
    pub atlas_origin_xz: [f32; 2],
    pub atlas_extent: f32,
    pub flags: u32,
    pub light_dir: [f32; 3],
    pub map_texel: f32,
    pub seed: u32,
    /// How many of the frame's first lamps (the most important) light the
    /// air (`air_light` in the scene shader).
    pub air_lamps: u32,
    pub base_height: f32,
    pub hill_height: f32,
    pub hill_scale: f32,
    pub lake_scale: f32,
    pub lake_threshold: f32,
    pub water_level: f32,
    pub gi_origin: [f32; 3],
    pub gi_spacing: f32,
    pub gi_dims: [u32; 3],
    /// The rain view's layer in the lamp shadow maps plus one; 0 for none.
    pub rain_layer: u32,
    /// The far probe box: its origin, and its spacing in `w`.
    pub gi_far: [f32; 4],
    /// Lamp grid origins (see `lights.rs`); `lamp_origin0.w` is the lamp count.
    pub lamp_origin0: [f32; 4],
    pub lamp_origin1: [f32; 4],
    pub lamp_origin2: [f32; 4],
    /// One shadow-map texel of each cascade, in metres.
    pub cascade_texel: [f32; 4],
    /// The clouds' shadow map (`cloud_shadow.rs`): corner x and z on the
    /// plane of the cloud bases, span, and the bases' height.
    pub cloud: [f32; 4],
    /// x how strongly the clouds shade (0 none), y how much wider shadows
    /// blur under thin cloud.
    pub cloud2: [f32; 4],
    /// The far view's cascade (see [`VIEW_CASCADE`]).
    pub light_vp4: [[f32; 4]; 4],
    /// Its centre x and z, radius and one texel (m).
    pub view_cascade: [f32; 4],
    /// Decal grid origin (xyz) and active decal count (w; 0 skips decal grid).
    pub decal_origin: [f32; 4],
    /// The faint light under the land (`World::set_under_land_light`), rgb.
    pub under_fill: [f32; 4],
    /// The mist there: its light (rgb) and how much a metre holds (w; 0 none).
    pub under_mist: [f32; 4],
    /// The light of a glowing floor (`World::set_floor_glow`): its colour
    /// (rgb), and over how many metres it fades upward (w; 0 none).
    pub floor_glow: [f32; 4],
    /// Its middle (x, height, z) and how far it reaches.
    pub floor_at: [f32; 4],
    /// The glow of the air over it a metre (rgb).
    pub floor_air: [f32; 4],
    /// How many frames old the map of each near cascade is (0 when it is
    /// drawn this frame), and in `w` that of the far view's cascade.
    pub cascade_age: [f32; 4],
    /// The same for the lamps' shadow layers, four bits each
    /// (`lights::pack_ages`).
    pub lamp_age: [[u32; 4]; super::lights::AGE_ROWS],
    /// Where each cascade's map takes the land for flat: the bend goes round
    /// this place (xyz), and the map is looked up by it.
    pub cascade_at: [[f32; 4]; CASCADE_COUNT],
    /// How the land curves ([`LandCurve::raw`]) and the eye it is seen from.
    pub land_curve: [f32; 4],
    pub curve_eye: [f32; 4],
}

/// Texel-snapped ortho looking from the sun toward `focus`.
///
/// `focus` is snapped onto the light-space texel grid first so a walk that stays
/// inside one texel does not move the cascade.
///
/// Casters count up to `up_sun` metres farther toward the sun than the
/// cascade's own depth (twice its radius): the hill over a cave, the cliff
/// over a gorge, a tall tree whose shadow reaches the camera. The map's
/// width and its texels do not change with it.
pub fn cascade_view_proj(
    focus: Vec3,
    light_dir: Vec3,
    radius: f32,
    map_size: u32,
    up_sun: f32,
) -> Mat4 {
    let mut light = light_dir.normalize_or_zero();
    if light.length_squared() < 1e-12 {
        light = Vec3::Y;
    }
    let r = radius.max(0.5);
    let back = r * 2.0 + up_sun.max(0.0);
    let up = if light.y.abs() > 0.95 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let view_rot = glam::camera::rh::view::look_at_mat4(light * back, Vec3::ZERO, up);
    let ls = view_rot.transform_point3(focus);
    let texel = (2.0 * r) / map_size.max(1) as f32;
    let snapped_ls = Vec3::new(
        (ls.x / texel).round() * texel,
        (ls.y / texel).round() * texel,
        ls.z,
    );
    let snapped_focus = view_rot.inverse().transform_point3(snapped_ls);
    let view =
        glam::camera::rh::view::look_at_mat4(snapped_focus + light * back, snapped_focus, up);
    let proj = glam::camera::rh::proj::directx::orthographic(-r, r, -r, r, 0.5, back + r * 2.0);
    proj * view
}

/// Rasterise resident contact heights into a world-XZ atlas (render space).
///
/// Missing coverage is [`MISSING_HEIGHT`] so the shader march never hits empty sky.
pub fn fill_height_atlas(
    pixels: &mut [f32],
    size: u32,
    origin_xz: [f32; 2],
    extent: f32,
    render_origin: RenderOrigin,
    snapshot: &ContactSnapshot,
) {
    let size_n = size as usize;
    if pixels.len() != size_n * size_n {
        panic!("height atlas pixels len {} != {size}×{size}", pixels.len());
    }
    if size == 0 {
        panic!("height atlas size must be non-zero");
    }
    let inv = 1.0 / size as f32;
    for z in 0..size_n {
        for x in 0..size_n {
            let wx = origin_xz[0] + (x as f32 + 0.5) * inv * extent;
            let wz = origin_xz[1] + (z as f32 + 0.5) * inv * extent;
            let global = RenderPosition::at(wx, 0.0, wz)
                .to_global(render_origin)
                .horizontal();
            pixels[z * size_n + x] = snapshot.height_at(global).unwrap_or(MISSING_HEIGHT);
        }
    }
}

/// Terrain and water are height-marched, not depth-map casters.
pub fn material_casts_shadow(material: Option<SurfaceMaterialRef>) -> bool {
    !matches!(
        material,
        Some(SurfaceMaterialRef::Terrain(_) | SurfaceMaterialRef::Water(_))
    )
}

macro_rules! shadow_uniforms_wgsl {
    () => {
        r#"
struct ShadowUniforms {
    light_vp0: mat4x4<f32>,
    light_vp1: mat4x4<f32>,
    light_vp2: mat4x4<f32>,
    light_vp3: mat4x4<f32>,
    cascade_end: vec4<f32>,
    atlas_origin_xz: vec2<f32>,
    atlas_extent: f32,
    flags: u32,
    light_dir: vec3<f32>,
    map_texel: f32,
    seed: u32,
    air_lamps: u32,
    base_height: f32,
    hill_height: f32,
    hill_scale: f32,
    lake_scale: f32,
    lake_threshold: f32,
    water_level: f32,
    gi_origin: vec3<f32>,
    gi_spacing: f32,
    gi_dims: vec3<u32>,
    rain_layer: u32,
    gi_far: vec4<f32>,
    lamp_origin0: vec4<f32>,
    lamp_origin1: vec4<f32>,
    lamp_origin2: vec4<f32>,
    cascade_texel: vec4<f32>,
    cloud: vec4<f32>,
    cloud2: vec4<f32>,
    light_vp4: mat4x4<f32>,
    view_cascade: vec4<f32>,
    decal_origin: vec4<f32>,
    under_fill: vec4<f32>,
    under_mist: vec4<f32>,
    floor_glow: vec4<f32>,
    floor_at: vec4<f32>,
    floor_air: vec4<f32>,
    cascade_age: vec4<f32>,
    lamp_age: array<vec4<u32>, 2>,
    cascade_at: array<vec4<f32>, 5>,
    land_curve: vec4<f32>,
    curve_eye: vec4<f32>,
};

// From where the point being shaded is to where it was a frame ago, in
// metres; only the shader of something that moves on its own sets it. A
// shadow map kept from an earlier frame holds a moving body where it stood
// then: looked up with the body's place of now, the body stands in its own
// old shadow in every frame that draws no new map, and flickers.
var<private> shadow_lag: vec3<f32> = vec3<f32>(0.0);

// The point being shaded is given where it is seen, not where it is on the
// flat land: a step along a view ray, a mesh outside the land's curve.
var<private> shadow_seen: bool = false;
"#
    };
}
pub(crate) use shadow_uniforms_wgsl;

pub const SHADOW_UNIFORMS_WGSL: &str = shadow_uniforms_wgsl!();

/// The land's ground from its formula, for a shader with `shadow` bound.
macro_rules! terrain_formula_wgsl {
    () => {
        concat!(
            $crate::render::land_wgsl::land_wgsl!(),
            r#"
fn formula_ground(xz: vec2<f32>) -> f32 {
    let land = LandRules(
        shadow.seed,
        shadow.base_height,
        shadow.hill_height,
        shadow.hill_scale,
        shadow.lake_scale,
        shadow.lake_threshold,
        shadow.water_level,
    );
    return land_field(xz, land).ground;
}

"#
        )
    };
}
pub(crate) use terrain_formula_wgsl;

pub const SCENE_SHADOW_WGSL: &str = concat!(
    r#"
@group(0) @binding(1) var<uniform> shadow: ShadowUniforms;
@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
@group(0) @binding(3) var shadow_samp: sampler_comparison;
@group(0) @binding(4) var height_atlas: texture_2d<f32>;
@group(0) @binding(5) var height_samp: sampler;
@group(0) @binding(6) var ao_tex: texture_2d<f32>;
@group(0) @binding(7) var ao_samp: sampler;
@group(0) @binding(8) var gi_probe_r: texture_3d<f32>;
@group(0) @binding(9) var gi_probe_g: texture_3d<f32>;
@group(0) @binding(10) var gi_probe_b: texture_3d<f32>;
@group(0) @binding(11) var<storage, read> lamps: array<GpuLamp>;
@group(0) @binding(12) var<storage, read> lamp_cells: array<u32>;
@group(0) @binding(13) var<storage, read> lamp_views: array<mat4x4<f32>>;
@group(0) @binding(14) var lamp_shadow_map: texture_depth_2d_array;
@group(0) @binding(23) var cloud_shadow_tex: texture_2d<f32>;

"#,
    terrain_formula_wgsl!(),
    r#"
fn atlas_ground(xz: vec2<f32>) -> f32 {
    if shadow.atlas_extent <= 0.0 {
        return -10000.0;
    }
    let uv = (xz - shadow.atlas_origin_xz) / shadow.atlas_extent;
    if uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 {
        return -10000.0;
    }
    return textureSampleLevel(height_atlas, height_samp, uv, 0.0).r;
}

fn shadow_ground(xz: vec2<f32>) -> f32 {
    if (shadow.flags & 4u) != 0u {
        return formula_ground(xz);
    }
    if (shadow.flags & 2u) != 0u {
        return atlas_ground(xz);
    }
    return -10000.0;
}
"#
);

pub const SHADOW_EVAL_WGSL: &str = concat!(
    r#"
// Pipelines drawing over surfaces they do not occlude (glass, water) set
// this false: the occlusion texture describes what lies behind them.
override SCENE_AO: bool = true;

// Of the light that open ground gets by day, about this share is the
// sky's: what ground in the shade still throws up.
const GROUND_SKY_SHARE: f32 = 0.2;

// The land's top at `xz` where the scene knows it (a streamed world with
// caves: a coarse map that is never above the real ground), else far below
// everything.
fn land_top(xz: vec2<f32>) -> f32 {
    if (shadow.flags & 64u) == 0u {
        return -10000.0;
    }
    return atlas_ground(xz);
}

// How far under the land `p` lies: 0 in the open, 1 from 8 m under the
// land's top (in a cave), where neither the sun nor the sky reaches.
fn under_land_at(p: vec3<f32>) -> f32 {
    return smoothstep(4.0, 8.0, land_top(p.xz) - p.y);
}

// The same for a surface at `p` facing `n`, taken a probe spacing off it,
// so a cliff face reads the low ground in front of it and stays in the open.
fn under_land(p: vec3<f32>, n: vec3<f32>) -> f32 {
    return under_land_at(p + n * shadow.gi_spacing);
}

// How much of the light the open ground throws up reaches `p` from below,
// where the scene knows the land's top: 1 over ground the light shines on,
// the sky's share alone over ground that lies in the shade of the land
// (the floor of a gorge, the foot of a scarp that faces away from the sun).
// For light beyond the probes, which takes the ground under every point
// for lit: without it the underside of every ledge high on a gorge's wall
// glows in the colour of sunlit earth, over a floor the sun never reaches.
// `to_light` points at the sun or the moon. Four steps toward it from the
// ground under the point; the land's top is coarse and never above the
// real ground, so a wall hides the light a little late, not early.
fn ground_light_from_below(p: vec3<f32>, to_light: vec3<f32>) -> f32 {
    if (shadow.flags & 64u) == 0u {
        return 1.0;
    }
    let top = land_top(p.xz);
    if top < -9000.0 {
        return 1.0;
    }
    let ground = min(top, p.y);
    let flat = length(to_light.xz);
    if to_light.y <= 0.0 || flat < 1e-4 {
        return 1.0;
    }
    let way = to_light.xz / flat;
    let climb = to_light.y / flat;
    var lit = 1.0;
    var reach = 8.0;
    for (var i = 0; i < 4; i++) {
        let over = land_top(p.xz + way * reach) - (ground + climb * reach);
        lit = min(lit, 1.0 - smoothstep(0.0, 6.0, over));
        reach *= 2.8;
    }
    return mix(GROUND_SKY_SHARE, 1.0, lit);
}

// The weight of a probe that is not read; the others count by what they have
// above it, so none pops in or out as the point moves.
const GI_LEAST: f32 = 0.015;

// A box of probes: where it begins, how far apart they stand, and where they
// begin along z in the textures both boxes share.
struct GiBox {
    origin: vec3<f32>,
    spacing: f32,
    first_z: i32,
}

// What probes hold for a surface, each part times the probes' weight.
struct GiSum {
    // The light on the side the surface faces. Can lie below nothing (gi_dim_side).
    light: vec3<f32>,
    // The mean of the light from all round.
    mean: vec3<f32>,
    weight: f32,
}

// The light on a side turned away from where the light comes from. A probe
// tells it by a mean and one direction, which goes below nothing as soon as
// most light comes from one half (the sky over a wood's floor, a low sun):
// cut off there, the underside of every bush was a pitch black hole with a
// hard edge. Real light finds its way round, so the last part fades towards a
// tenth of the mean instead. From 0.3 of the mean up nothing changes.
fn gi_dim_side(light: vec3<f32>, mean: vec3<f32>) -> vec3<f32> {
    let share = light / max(mean, vec3<f32>(1e-6));
    let dim = 0.1 + 0.2 * exp((share - 0.3) / 0.2);
    return select(light, dim * mean, share < vec3<f32>(0.3));
}

// The light of the live probes at the corners of the cell `base` (the point
// at `f` in it) whose weight is above `least`.
fn gi_probes(p: vec3<f32>, n: vec3<f32>, at: GiBox, base: vec3<i32>, f: vec3<f32>, least: f32) -> GiSum {
    var sum = GiSum(vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
    for (var i = 0; i < 8; i++) {
        let o = vec3<i32>(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        let corner = vec3<f32>(o);
        let tri = mix(vec3<f32>(1.0) - f, f, corner);
        let id = clamp(base + o, vec3<i32>(0), vec3<i32>(shadow.gi_dims) - vec3<i32>(1));
        let probe_p = at.origin + (vec3<f32>(id) + vec3<f32>(0.5)) * at.spacing;
        let to_probe = normalize(probe_p - p + n * 1e-3);
        // Favour probes in front of the surface.
        let facing = (dot(to_probe, n) + 1.0) * 0.5;
        let w = tri.x * tri.y * tri.z * (facing * facing + 0.05) - least;
        if w <= 0.0 {
            continue;
        }
        let c = id + vec3<i32>(0, 0, at.first_z);
        let r = textureLoad(gi_probe_r, c, 0);
        if r.x < 0.0 {
            continue;
        }
        let gr = textureLoad(gi_probe_g, c, 0);
        let b = textureLoad(gi_probe_b, c, 0);
        // Cosine-convolved linear SH: E/pi = mean + 2/3 lin . n.
        let mean = vec3<f32>(r.x, gr.x, b.x);
        let turned = vec3<f32>(dot(r.yzw, n), dot(gr.yzw, n), dot(b.yzw, n));
        sum.light += (mean + turned * (2.0 / 3.0)) * w;
        sum.mean += mean * w;
        sum.weight += w;
    }
    return sum;
}

// The faint light a cave holds from everywhere at once, on a surface facing
// `n`: a little stronger from above and from one side, so shapes keep their
// form where no lamp reaches (`World::set_under_land_light`).
fn under_land_fill(n: vec3<f32>) -> vec3<f32> {
    return shadow.under_fill.rgb * (0.72 + 0.28 * dot(n, vec3<f32>(0.36, 0.83, 0.43)));
}

// The light that the probes of the box `at` hold for a surface at `p` facing
// `n` (rgb), and how much it counts there (a): 0 outside the box and where no
// live probe is around. It fades in over `band` probes from the box's edge.
//
// Of the eight probes round the point, those that would count for next to
// nothing are not read (GI_LEAST), which spares about a third.
fn gi_box_light(p: vec3<f32>, n: vec3<f32>, at: GiBox, band: vec3<f32>) -> vec4<f32> {
    let size = vec3<f32>(shadow.gi_dims);
    // Half a probe off the surface, so the probes behind it do not count.
    let g = (p + n * at.spacing * 0.5 - at.origin) / at.spacing - vec3<f32>(0.5);
    if any(g < vec3<f32>(-0.5)) || any(g > size - vec3<f32>(0.5)) {
        return vec4<f32>(0.0);
    }
    let edge = min(g + vec3<f32>(0.5), size - vec3<f32>(0.5) - g) / band;
    let fade = smoothstep(0.0, 1.0, min(edge.x, min(edge.y, edge.z)));
    let base = vec3<i32>(floor(g));
    let f = g - floor(g);
    var sum = gi_probes(p, n, at, base, f, GI_LEAST);
    if sum.weight <= 0.0 {
        // Those that count are dead (inside a wall): take what little is left.
        sum = gi_probes(p, n, at, base, f, 0.0);
    }
    if sum.weight < 1e-5 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(gi_dim_side(sum.light, sum.mean) / sum.weight, fade);
}

// Sky and bounce light reaching a surface at `p` facing `n`, from the light
// probes, in the units of `sky_irradiance * ambient`. Alpha is how much of
// the open sky's light it replaces: where the probes do not reach (outside
// their boxes, fading toward the far one's edge, or no live probe around)
// that is 0 in the open, and 1 with only the land's own faint light under the
// land, where no open sky is.
//
// The near box fades into the far one over a quarter of its reach, so no edge
// goes along with the camera. Its band is short up and down, where the ground
// one stands on is never far from the edge.
fn gi_irradiance(p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    if (shadow.flags & 16u) == 0u {
        return vec4<f32>(0.0);
    }
    let under = under_land(p, n);
    let band = vec3<f32>(4.0, 2.0, 4.0);
    let near = gi_box_light(p, n, GiBox(shadow.gi_origin, shadow.gi_spacing, 0), band);
    var light = near.rgb * near.a;
    var cover = near.a;
    // Deep under the land the far probes find no light the near ones miss.
    if cover < 1.0 && under < 1.0 {
        let far = gi_box_light(p, n, GiBox(shadow.gi_far.xyz, shadow.gi_far.w, i32(shadow.gi_dims.z)), band);
        light += far.rgb * far.a * (1.0 - cover);
        cover += far.a * (1.0 - cover);
    }
    // mix(open sky, this, alpha) = open sky * (1 - under) * (1 - cover) + probes * cover.
    let alpha = 1.0 - (1.0 - under) * (1.0 - cover);
    return vec4<f32>((light + under_land_fill(n) * under) / max(alpha, 1e-4), alpha);
}

// Screen-space ambient occlusion (x), outside-edge measure (y) and contact
// shadow visibility (z) at fragment pixel `frag_xy` (@builtin(position).xy),
// fetched in one tap without re-projecting `world_p`. Returns (1, 0, 1) when
// disabled or for views the occlusion pass was not computed from.
fn screen_ao_sample(frag_xy: vec2<f32>, strength: f32) -> vec3<f32> {
    if !SCENE_AO || strength <= 0.0 {
        return vec3<f32>(1.0, 0.0, 1.0);
    }
    let uv = frag_xy * shadow.cloud2.zw;
    let t = textureSampleLevel(ao_tex, ao_samp, uv, 0.0);
    return vec3<f32>(t.r, t.b, t.a);
}

fn horizon_at(texel: vec2<i32>, dims: vec2<i32>) -> f32 {
    return textureLoad(height_atlas, clamp(texel, vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
}

// Terrain shadow from the precomputed horizon-height map: lit above H(xz).
// Bilinear by hand because R32Float is not filterable everywhere.
fn height_visibility(world_p: vec3<f32>) -> f32 {
    if (shadow.flags & 8u) == 0u || shadow.atlas_extent <= 0.0 {
        return 1.0;
    }
    let uv = (world_p.xz - shadow.atlas_origin_xz) / shadow.atlas_extent;
    let edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
    if edge >= 0.5 {
        return 1.0;
    }
    let dims = vec2<i32>(textureDimensions(height_atlas));
    let p = uv * vec2<f32>(dims) - vec2<f32>(0.5);
    let i = vec2<i32>(floor(p));
    let f = p - floor(p);
    let h00 = horizon_at(i, dims);
    let h10 = horizon_at(i + vec2<i32>(1, 0), dims);
    let h01 = horizon_at(i + vec2<i32>(0, 1), dims);
    let h11 = horizon_at(i + vec2<i32>(1, 1), dims);
    let h = mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
    let lit = smoothstep(-0.25, 0.25, world_p.y + 0.12 - h);
    // Terrain self-shadow keeps some sun, as the old march did; fade out at
    // the region edge so the boundary never shows as a line.
    let vis = mix(0.42, 1.0, lit);
    return mix(vis, 1.0, smoothstep(0.45, 0.5, edge));
}

fn cascade_vp(layer: i32) -> mat4x4<f32> {
    if layer == 0 {
        return shadow.light_vp0;
    }
    if layer == 1 {
        return shadow.light_vp1;
    }
    if layer == 2 {
        return shadow.light_vp2;
    }
    if layer == 4 {
        return shadow.light_vp4;
    }
    return shadow.light_vp3;
}

// A point in the map of cascade `layer`. Where the land curves, each map is
// drawn of the land as it is seen from the map's middle: straight there, so
// that light goes straight through it.
fn on_cascade(layer: i32, world_p: vec3<f32>) -> vec4<f32> {
    let c = shadow.land_curve;
    if c.x == 0.0 {
        return cascade_vp(layer) * vec4<f32>(world_p, 1.0);
    }
    var p = world_p;
    if shadow_seen {
        p = land_unbend(p, shadow.curve_eye.xyz, c);
    }
    return cascade_vp(layer) * vec4<f32>(land_bend(p, shadow.cascade_at[layer].xyz, c), 1.0);
}

// Where a point stood when the map of cascade `layer` was drawn (shadow_lag).
// The far one (3) holds nothing that walks.
fn then_in_cascade(layer: i32, world_p: vec3<f32>) -> vec3<f32> {
    if layer == 3 {
        return world_p;
    }
    return world_p + shadow_lag * shadow.cascade_age[min(layer, 3)];
}

// Sun visibility from one cascade: a 3x3 grid of bilinear depth compares
// spread over about six texels, so penumbrae are soft and free of the
// stair-steps and noise that fewer taps or random rotations give.
fn cascade_visibility(layer: i32, world_p: vec3<f32>, n: vec3<f32>, soft: f32) -> f32 {
    // About one texel along the normal (at least 4 cm per cascade), so
    // surfaces do not shadow themselves however coarse the cascade.
    // The far view's cascade (4) is sized like the third near one.
    // Under thin cloud the taps reach farther out, so the point stands off as
    // much farther: else a wall that runs almost along the sun's rays shades
    // itself, one tap after the other, in upright stripes.
    let texel = select(shadow.cascade_texel[min(layer, 3)], shadow.view_cascade.w, layer == 4);
    let off = max(0.04 * f32(min(layer, 2) + 1), texel * 1.2) + texel * 2.2 * (soft - 1.0);
    let bias_p = then_in_cascade(layer, world_p) + n * off;
    // Orthographic cascade: clip.w is always 1.
    let ndc = on_cascade(layer, bias_p).xyz;
    let uv = vec2(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    if uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }
    let step = shadow.map_texel * 1.5 * soft;
    var s = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let offset = vec2<f32>(f32(x), f32(y)) * step;
            s += textureSampleCompareLevel(shadow_map, shadow_samp, uv + offset, layer, ndc.z);
        }
    }
    return s / 9.0;
}

// Cascaded shadow lookup. The last tenth of each cascade blends into the
// next, and the last cascade fades out, so no boundary shows as a line.
fn csm_visibility(world_p: vec3<f32>, n: vec3<f32>, eye: vec3<f32>, soft: f32) -> f32 {
    let d = distance(world_p, eye);
    let ends = shadow.cascade_end;
    // The far cascade (3) only when it reaches past the third.
    let last = select(2, 3, ends.w > ends.z);
    if d >= ends[last] {
        return 1.0;
    }
    var layer = last;
    if d < ends.x {
        layer = 0;
    } else if d < ends.y {
        layer = 1;
    } else if d < ends.z {
        layer = 2;
    }
    let end = ends[layer];
    let start = select(ends[max(layer - 1, 0)], 0.0, layer == 0);
    let blend_from = end - (end - start) * 0.1;
    var vis = cascade_visibility(layer, world_p, n, soft);
    if d > blend_from {
        let t = smoothstep(blend_from, end, d);
        var next = 1.0;
        if layer < last {
            next = cascade_visibility(layer + 1, world_p, n, soft);
        }
        vis = mix(vis, next, t);
    }
    return vis;
}

// Set by what may be what throws the land's shade (World::set_land_shade):
// it must not wear it.
var<private> sheds_land_shade: bool = false;

// How much of the sun the clouds let through to `world_p` (1 without
// cloud shadows): the clouds' shadow map where the sun's ray from the
// point meets the plane of the cloud bases (see cloud_shadow.rs).
fn cloud_light(world_p: vec3<f32>) -> f32 {
    return cloud_map_light(cloud_shadow_tex, ao_samp, world_p, shadow.cloud,
        normalize(shadow.light_dir), shadow.cloud2.x, sheds_land_shade);
}

// The same for a stretch of air on the way to something far (air_cloud_light).
fn cloud_light_in_air(world_p: vec3<f32>) -> f32 {
    return cloud_map_air(cloud_shadow_tex, ao_samp, world_p, shadow.cloud,
        normalize(shadow.light_dir), shadow.cloud2.x);
}

// The far view's cascade (a portal's far end): 1 outside it, fading out
// over the last tenth of its reach so its edge never shows.
fn view_visibility(world_p: vec3<f32>, n: vec3<f32>, soft: f32) -> f32 {
    let r = shadow.view_cascade.z;
    let d = max(abs(world_p.x - shadow.view_cascade.x), abs(world_p.z - shadow.view_cascade.y));
    if r <= 0.0 || d >= r {
        return 1.0;
    }
    return mix(cascade_visibility(4, world_p, n, soft), 1.0, smoothstep(r * 0.9, r, d));
}

fn sun_visibility(world_p: vec3<f32>, n: vec3<f32>, eye: vec3<f32>) -> f32 {
    let cloud = cloud_light(world_p);
    // Deep in a cloud's shadow no cast shadow can show.
    if cloud < 0.003 {
        return cloud;
    }
    // Thin cloud spreads the sun into a wider, softer light.
    let soft = 1.0 + shadow.cloud2.y * (1.0 - cloud);
    var vis = 1.0;
    if (shadow.flags & 1u) != 0u {
        vis = csm_visibility(world_p, n, eye, soft);
        if vis <= 0.0 {
            return 0.0;
        }
    }
    if (shadow.flags & 32u) != 0u {
        vis = min(vis, view_visibility(world_p, n, soft));
        if vis <= 0.0 {
            return 0.0;
        }
    }
    if (shadow.flags & 8u) != 0u {
        vis = min(vis, height_visibility(world_p));
    }
    return vis * cloud;
}

// Single-tap sun visibility for GI probe ray hits (matching `lamp_visibility_tap`):
// probes average many rays over time, so a 3x3 PCF filter per ray hit is wasted.
fn cascade_visibility_tap(layer: i32, world_p: vec3<f32>, n: vec3<f32>) -> f32 {
    let texel = select(shadow.cascade_texel[min(layer, 3)], shadow.view_cascade.w, layer == 4);
    let bias_p = then_in_cascade(layer, world_p) + n * max(0.04 * f32(min(layer, 2) + 1), texel * 1.2);
    let ndc = on_cascade(layer, bias_p).xyz;
    let uv = vec2(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    if uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map, shadow_samp, uv, layer, ndc.z);
}

fn sun_visibility_tap(world_p: vec3<f32>, n: vec3<f32>, eye: vec3<f32>) -> f32 {
    let cloud = cloud_light(world_p);
    if cloud < 0.003 {
        return cloud;
    }
    var vis = 1.0;
    if (shadow.flags & 1u) != 0u {
        let d = distance(world_p, eye);
        let ends = shadow.cascade_end;
        let last = select(2, 3, ends.w > ends.z);
        if d < ends[last] {
            var layer = last;
            if d < ends.x {
                layer = 0;
            } else if d < ends.y {
                layer = 1;
            } else if d < ends.z {
                layer = 2;
            }
            vis = cascade_visibility_tap(layer, world_p, n);
            if vis <= 0.0 {
                return 0.0;
            }
        }
    }
    if (shadow.flags & 8u) != 0u {
        vis = min(vis, height_visibility(world_p));
    }
    return vis * cloud;
}
"#,
    super::cloud_shadow::cloud_map_wgsl!()
);

pub const CLIPMAP_SHADOW_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> shadow: ShadowUniforms;
@group(1) @binding(1) var shadow_map: texture_depth_2d_array;
@group(1) @binding(2) var shadow_samp: sampler_comparison;
@group(1) @binding(3) var height_atlas: texture_2d<f32>;
@group(1) @binding(4) var height_samp: sampler;
@group(1) @binding(5) var ao_tex: texture_2d<f32>;
@group(1) @binding(6) var ao_samp: sampler;
@group(1) @binding(7) var gi_probe_r: texture_3d<f32>;
@group(1) @binding(8) var gi_probe_g: texture_3d<f32>;
@group(1) @binding(9) var gi_probe_b: texture_3d<f32>;
@group(1) @binding(10) var<storage, read> lamps: array<GpuLamp>;
@group(1) @binding(11) var<storage, read> lamp_cells: array<u32>;
@group(1) @binding(12) var<storage, read> lamp_views: array<mat4x4<f32>>;
@group(1) @binding(13) var lamp_shadow_map: texture_depth_2d_array;
@group(1) @binding(22) var cloud_shadow_tex: texture_2d<f32>;

fn atlas_ground(xz: vec2<f32>) -> f32 {
    if shadow.atlas_extent <= 0.0 {
        return -10000.0;
    }
    let uv = (xz - shadow.atlas_origin_xz) / shadow.atlas_extent;
    if uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 {
        return -10000.0;
    }
    return textureSampleLevel(height_atlas, height_samp, uv, 0.0).r;
}

fn shadow_ground(xz: vec2<f32>) -> f32 {
    if (shadow.flags & 4u) != 0u {
        return sample_field(xz).ground;
    }
    if (shadow.flags & 2u) != 0u {
        return atlas_ground(xz);
    }
    return -10000.0;
}
"#;

/// What every shader that draws casters into a sun cascade or a lamp's layer
/// sees of it ([`CasterView`]).
pub(crate) const CASTER_VIEW_WGSL: &str = concat!(
    crate::land_curve::land_curve_wgsl!(),
    r#"
struct Cascade {
    view_proj: mat4x4<f32>,
    // Seconds and wind strength, for swaying vegetation.
    wind: vec4<f32>,
    // How the land curves, the place the map takes it for flat at, the eye.
    curve: vec4<f32>,
    at: vec4<f32>,
    eye: vec4<f32>,
};
@group(0) @binding(0) var<uniform> cascade: Cascade;

// `outside`: it stands outside the land's curve, given where it is seen.
fn cast_from(world: vec4<f32>, outside: bool) -> vec4<f32> {
    if cascade.curve.x == 0.0 {
        return cascade.view_proj * world;
    }
    var p = world.xyz;
    if outside {
        p = land_unbend(p, cascade.eye.xyz, cascade.curve);
    }
    return cascade.view_proj * vec4<f32>(land_bend(p, cascade.at.xyz, cascade.curve), 1.0);
}
"#
);

const MESH_DEPTH_WGSL: &str = r#"

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(6) r0: vec4<f32>,
    @location(7) r1: vec4<f32>,
    @location(8) r2: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> @builtin(position) vec4<f32> {
    let model = instance_model(v.r0, v.r1, v.r2);
    return cast_from(model * vec4<f32>(v.position, 1.0), false);
}

struct MeshIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) surface_row: u32,
    @location(5) vary: vec4<f32>,
    // The instance's model matrix, top three rows (InstanceRaw).
    @location(6) r0: vec4<f32>,
    @location(7) r1: vec4<f32>,
    @location(8) r2: vec4<f32>,
    @location(9) outside: u32,
    @location(14) element: u32,
};

struct MeshOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) profile: f32,
};

// Mesh casters: vegetation sways here exactly as in the scene pass.
@vertex
fn vs_mesh(v: MeshIn) -> MeshOut {
    var out: MeshOut;
    if element_dead(v.element) {
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let model = instance_model(v.r0, v.r1, v.r2);
    var local = v.position;
    let profile = half4(surface_rows[v.surface_row].surface34.xy).w;
    if profile > 7.5 && profile < 10.5 {
        let flutter = select(0.0, 1.0, profile < 8.5);
        local = veg_wind(local, v.normal, v.vary.x, flutter, v.vary.y, model,
            cascade.wind.x, cascade.wind.y);
    } else if profile > 10.5 && profile < 11.5 {
        local = current_sway(local, v.vary.x, v.vary.y, model, cascade.wind.x);
    }
    out.clip = cast_from(model * vec4<f32>(local, 1.0), v.outside != 0u);
    out.uv = v.uv;
    out.profile = profile;
    return out;
}

@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var albedo_sampler: sampler;

// Textured casters: cut-out texels (leaf cards, masked glTF) cast no shadow.
@fragment
fn fs_cutout(in: MeshOut) {
    if in.profile > 8.5 && in.profile < 10.5 {
        return;
    }
    let a = textureSample(albedo_tex, albedo_sampler, in.uv).a;
    if a < select(0.5, 0.45, in.profile > 7.5 && in.profile < 10.5) {
        discard;
    }
}
"#;

const SKINNED_DEPTH_WGSL: &str = r#"

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    return cast_from(model * vec4<f32>(v.position, 1.0), false);
}

struct CutoutIn {
    @location(0) position: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
};

struct CutoutOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

@vertex
fn vs_cutout(v: CutoutIn) -> CutoutOut {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    var out: CutoutOut;
    out.clip = cast_from(model * vec4<f32>(v.position, 1.0), false);
    out.uv = v.uv;
    out.alpha = v.color.a;
    return out;
}

@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var albedo_sampler: sampler;

// Alpha-tested skinned casters (hair cards, lashes, torn cloth): transparent
// regions cast no shadow.
@fragment
fn fs_cutout(in: CutoutOut) {
    let a = in.alpha * textureSample(albedo_tex, albedo_sampler, in.uv).a;
    if a < 0.35 {
        discard;
    }
}
"#;

/// What casters are drawn with, in a sun cascade or a lamp's layer
/// ([`CASTER_VIEW_WGSL`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct CasterView {
    view_proj: [[f32; 4]; 4],
    /// Time, wind, 0, 0.
    wind: [f32; 4],
    curve: [f32; 4],
    at: [f32; 4],
    eye: [f32; 4],
}

impl CasterView {
    /// A view of the land as it lies, flat: a lamp's, or a sun's where the
    /// land does not curve.
    pub(crate) fn flat(m: Mat4, wind: [f32; 4]) -> Self {
        Self {
            view_proj: m.to_cols_array_2d(),
            wind,
            ..Self::zeroed()
        }
    }

    /// The same of land that curves, as it is seen from `at`.
    fn over(mut self, curve: Option<LandCurve>, at: Vec3, eye: Vec3) -> Self {
        self.curve = LandCurve::raw(curve);
        self.at = at.extend(0.0).to_array();
        self.eye = eye.extend(0.0).to_array();
        self
    }
}

fn lamp_storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    kit::storage(
        binding,
        wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        true,
    )
}

fn resource_layout_entries(base: u32) -> [wgpu::BindGroupLayoutEntry; 24] {
    [
        kit::uniform(
            base,
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ),
        kit::texture_of(
            base + 1,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            wgpu::TextureSampleType::Depth,
            wgpu::TextureViewDimension::D2Array,
        ),
        kit::sampler(
            base + 2,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            wgpu::SamplerBindingType::Comparison,
        ),
        kit::texture_of(
            base + 3,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            wgpu::TextureSampleType::Float { filterable: false },
            wgpu::TextureViewDimension::D2,
        ),
        kit::sampler(
            base + 4,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            wgpu::SamplerBindingType::NonFiltering,
        ),
        // Screen-space ambient occlusion (see `ssao.rs`).
        kit::texture(
            base + 5,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            wgpu::TextureViewDimension::D2,
        ),
        kit::sampler(
            base + 6,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            wgpu::SamplerBindingType::Filtering,
        ),
        // Light probes, red/green/blue linear SH (see `gi.rs`).
        gi_probe_entry(base + 7),
        gi_probe_entry(base + 8),
        gi_probe_entry(base + 9),
        // Lamps (see `lights.rs`).
        lamp_storage_entry(base + 10),
        lamp_storage_entry(base + 11),
        lamp_storage_entry(base + 12),
        kit::texture_of(
            base + 13,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            wgpu::TextureSampleType::Depth,
            wgpu::TextureViewDimension::D2Array,
        ),
        element_state_entry(base + 14),
        // Reflections (see `reflect.rs`): last frame's image with depth,
        // its sampler, the probe cube maps and their uniforms.
        kit::texture(
            base + 15,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::D2,
        ),
        kit::sampler(
            base + 16,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::SamplerBindingType::Filtering,
        ),
        kit::texture(
            base + 17,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::CubeArray,
        ),
        kit::uniform(base + 18, wgpu::ShaderStages::FRAGMENT),
        // Decals (see `decals.rs`): the list, its grid, the albedo array.
        kit::uniform(base + 19, wgpu::ShaderStages::FRAGMENT),
        kit::texture_of(
            base + 20,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureSampleType::Uint,
            wgpu::TextureViewDimension::D2,
        ),
        kit::texture(
            base + 21,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::D2Array,
        ),
        // The clouds' shadow map (`cloud_shadow.rs`), read through ao_samp.
        kit::texture(
            base + 22,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            wgpu::TextureViewDimension::D2,
        ),
        // Decal material array (linear Rgba8Unorm: normal xy, roughness, metalness).
        kit::texture(
            base + 23,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::D2Array,
        ),
    ]
}

/// Words in the element state buffer: one bit per breakable element
/// (see `crate::building`), set when the element is gone.
pub const ELEMENT_STATE_WORDS: usize = 1 << 17;

/// The element state bits, readable by vertex shaders so dead elements
/// collapse to nothing without touching the mesh.
pub(crate) fn element_state_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    kit::storage(
        binding,
        wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        true,
    )
}

/// WGSL: is element `e` (1-based; 0 = not an element) gone?
pub(crate) fn element_dead_wgsl(group: u32, binding: u32) -> String {
    format!(
        "@group({group}) @binding({binding}) var<storage, read> element_dead_bits: array<u32>;
fn element_dead(word: u32) -> bool {{
    // Low 28 bits: the element; the top four are the glow channel.
    let e = word & 0x0FFFFFFFu;
    if e == 0u {{ return false; }}
    let w = e >> 5u;
    if w >= arrayLength(&element_dead_bits) {{ return false; }}
    return (element_dead_bits[w] & (1u << (e & 31u))) != 0u;
}}
"
    )
}

fn gi_probe_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    kit::texture(
        binding,
        wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        wgpu::TextureViewDimension::D3,
    )
}

fn upload_atlas(queue: &wgpu::Queue, texture: &wgpu::Texture, pixels: &[f32], size: u32) {
    let row_bytes = size * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = row_bytes.div_ceil(align) * align;
    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(padded_row),
        rows_per_image: Some(size),
    };
    let extent = wgpu::Extent3d {
        width: size,
        height: size,
        depth_or_array_layers: 1,
    };
    let dest = wgpu::TexelCopyTextureInfo {
        texture,
        mip_level: 0,
        origin: wgpu::Origin3d::ZERO,
        aspect: wgpu::TextureAspect::All,
    };
    if padded_row == row_bytes {
        queue.write_texture(dest, bytemuck::cast_slice(pixels), layout, extent);
        return;
    }
    let mut padded = vec![0u8; (padded_row * size) as usize];
    for y in 0..size as usize {
        let src = &pixels[y * size as usize..(y + 1) * size as usize];
        let dst = (y as u32 * padded_row) as usize;
        padded[dst..dst + row_bytes as usize].copy_from_slice(bytemuck::cast_slice(src));
    }
    queue.write_texture(dest, &padded, layout, extent);
}

/// Identity of the terrain formula, so the horizon map rebuilds when it changes.
fn formula_epoch(u: &ShadowUniforms) -> u64 {
    let words = [
        u.seed,
        u.base_height.to_bits(),
        u.hill_height.to_bits(),
        u.hill_scale.to_bits(),
        u.lake_scale.to_bits(),
        u.lake_threshold.to_bits(),
        u.water_level.to_bits(),
    ];
    crate::rng::hash_bytes(0, words.into_iter().flat_map(u32::to_le_bytes))
}

pub(crate) fn apply_terrain_rules(u: &mut ShadowUniforms, rules: &TerrainRules) {
    u.seed = rules.seed;
    u.base_height = rules.base_height;
    u.hill_height = rules.hill_height;
    u.hill_scale = rules.hill_scale;
    u.lake_scale = rules.lake_scale;
    u.lake_threshold = rules.lake_threshold;
    u.water_level = rules.water_level;
}

struct ResourceViews<'a> {
    gi: &'a [wgpu::TextureView; 3],
    uniform: &'a wgpu::Buffer,
    map: &'a wgpu::TextureView,
    comparison: &'a wgpu::Sampler,
    atlas: &'a wgpu::TextureView,
    atlas_sampler: &'a wgpu::Sampler,
    ao: &'a wgpu::TextureView,
    ao_sampler: &'a wgpu::Sampler,
    lamps: &'a super::lights::LampResources,
    elements: &'a wgpu::Buffer,
    reflect: &'a ReflectResources,
    decals: &'a super::decals::DecalGpu,
    cloud: &'a wgpu::TextureView,
}

fn decal_entries(
    d: &super::decals::DecalGpu,
    base: u32,
    material_binding: u32,
) -> [wgpu::BindGroupEntry<'_>; 4] {
    [
        wgpu::BindGroupEntry {
            binding: base,
            resource: d.uniform.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: base + 1,
            resource: wgpu::BindingResource::TextureView(&d.grid_view),
        },
        wgpu::BindGroupEntry {
            binding: base + 2,
            resource: wgpu::BindingResource::TextureView(&d.albedo_view),
        },
        wgpu::BindGroupEntry {
            binding: material_binding,
            resource: wgpu::BindingResource::TextureView(&d.material_view),
        },
    ]
}

/// What the lit shaders read for reflections; see `reflect.rs`.
pub struct ReflectResources {
    pub ssr_view: wgpu::TextureView,
    pub ssr_depth_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub probe_view: wgpu::TextureView,
    pub uniform: wgpu::Buffer,
}

impl ReflectResources {
    fn entries(&self, base: u32) -> [wgpu::BindGroupEntry<'_>; 4] {
        [
            wgpu::BindGroupEntry {
                binding: base,
                resource: wgpu::BindingResource::TextureView(&self.ssr_view),
            },
            wgpu::BindGroupEntry {
                binding: base + 1,
                resource: wgpu::BindingResource::Sampler(&self.sampler),
            },
            wgpu::BindGroupEntry {
                binding: base + 2,
                resource: wgpu::BindingResource::TextureView(&self.probe_view),
            },
            wgpu::BindGroupEntry {
                binding: base + 3,
                resource: self.uniform.as_entire_binding(),
            },
        ]
    }
}

fn create_resource_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    v: ResourceViews<'_>,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow-resource-bind"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: v.uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(v.map),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(v.comparison),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(v.atlas),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(v.atlas_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(v.ao),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(v.ao_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&v.gi[0]),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&v.gi[1]),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&v.gi[2]),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: v.lamps.lamps.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: v.lamps.cells.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: v.lamps.views.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: wgpu::BindingResource::TextureView(&v.lamps.array_view),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: v.elements.as_entire_binding(),
            },
        ]
        .into_iter()
        .chain(v.reflect.entries(15))
        .chain(decal_entries(v.decals, 19, 23))
        .chain([wgpu::BindGroupEntry {
            binding: 22,
            resource: wgpu::BindingResource::TextureView(v.cloud),
        }])
        .collect::<Vec<_>>(),
    })
}

pub struct ShadowGpu {
    pub uniform_buf: wgpu::Buffer,
    /// One bit per breakable element, set when it is gone.
    pub element_states: wgpu::Buffer,
    pub surfaces: super::surface_rows::SurfaceTable,
    pub resource_layout: wgpu::BindGroupLayout,
    resource_binds: [wgpu::BindGroup; 2],
    #[allow(dead_code)]
    pub cascade_layout: wgpu::BindGroupLayout,
    pub cascade_binds: [wgpu::BindGroup; CASCADE_COUNT],
    pub mesh_pipeline: wgpu::RenderPipeline,
    /// Textured mesh casters with an alpha test; built by [`Self::init_cutout`]
    /// once the mesh material layout exists.
    pub cutout_pipeline: Option<wgpu::RenderPipeline>,
    mesh_shader: wgpu::ShaderModule,
    pub(crate) depth_state: wgpu::DepthStencilState,
    pub voxel_pipeline: wgpu::RenderPipeline,
    pub skinned_pipeline: wgpu::RenderPipeline,
    /// Alpha-tested skinned casters (hair cards, lashes, torn cloth); built by
    /// [`Self::init_cutout`] once the mesh material layout exists.
    pub skinned_cutout_pipeline: Option<wgpu::RenderPipeline>,
    skinned_shader: wgpu::ShaderModule,
    pub layer_views: [wgpu::TextureView; CASCADE_COUNT],
    #[allow(dead_code)]
    pub(crate) depth_texture: wgpu::Texture,
    /// The sun cascades' static casters, drawn once and copied into the
    /// live maps while nothing static changes (made on first use).
    pub(crate) static_cache: Option<StaticShadowCache>,
    #[allow(dead_code)]
    cascade_bufs: [wgpu::Buffer; CASCADE_COUNT],
    map_array_view: wgpu::TextureView,
    horizon: HorizonMap,
    comparison_sampler: wgpu::Sampler,
    atlas_sampler: wgpu::Sampler,
    ao_view: wgpu::TextureView,
    ao_sampler: wgpu::Sampler,
    /// The clouds' shadow map; drawn by `cloud_shadow::CloudShadowPass`.
    pub cloud_texture: wgpu::Texture,
    pub cloud_view: wgpu::TextureView,
    /// Shared 64^3 value-noise lattice texture and repeating linear sampler
    /// bound in scene group 0 (bindings 25 & 26).
    noise: (wgpu::TextureView, wgpu::Sampler),
    /// Ping-pong GI probe view sets (0 and 1); `gi_phase` selects the active one.
    gi_views: [[wgpu::TextureView; 3]; 2],
    gi_phase: usize,
    pub reflect: ReflectResources,
    pub decals: super::decals::DecalGpu,
    pub lamps: super::lights::LampResources,
    /// Probe box for this frame, from the renderer; None switches GI off.
    gi: Option<[super::gi::GiPlacement; super::gi::LEVELS]>,
    /// Where the clouds' shadow map lies this frame, from the renderer.
    cloud_map: Option<super::cloud_shadow::CloudPlacement>,
    map_size: u32,
    atlas_size: u32,
    atlas_pixels: Vec<f32>,
    atlas_origin_xz: [f32; 2],
    atlas_extent: f32,
    last_contact_epoch: u64,
    /// Which land top (`World::land_top_epoch`) the atlas holds.
    land_top_key: Option<u64>,
    last_origin: RenderOrigin,
    last_focus_xz: [f32; 2],
    atlas_wrote: bool,
    /// Bumped on every atlas refill so the horizon map knows to rebuild.
    atlas_generation: u64,
    atlas_max_ground: f32,
    /// Frames prepared so far (staggers the cascade redraws).
    cascade_frame: u64,
    /// How many frames old each cascade's map is.
    cascade_age: [u32; CASCADE_COUNT],
    /// Render origin the cached cascades were drawn in (rebasing invalidates them).
    cascade_origin: RenderOrigin,
    /// The curve they were drawn with.
    cascade_curve: Option<LandCurve>,
    /// What each sun cascade's map was last drawn with.
    cascade_drawn: [Option<DrawnCascade>; CASCADE_COUNT],
}

/// What a cached static layer was drawn from: equal keys mean the layer
/// still holds exactly what drawing its static casters would give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StaticShadowKey {
    /// The cascade's view-projection, bit for bit.
    pub vp: [u32; 16],
    /// Renderer-side changes to static content (building elements, ...).
    pub epoch: u64,
    pub voxel_epoch: u64,
    /// Whether swaying vegetation is baked into the static layer (true when
    /// wind is zero or on far cascades where sway is sub-texel).
    pub still_sway: bool,
    /// Which casters are static, and how they are drawn.
    pub casters: u64,
}

/// One depth layer per sun cascade, holding only its static casters.
pub(crate) struct StaticShadowCache {
    pub texture: wgpu::Texture,
    pub views: [wgpu::TextureView; CASCADE_COUNT],
    pub keys: [Option<StaticShadowKey>; CASCADE_COUNT],
    /// Key currently held cleanly (no dynamic overlay) in the live shadow array
    /// layer. When a subsequent hit has zero dynamic casters for the same key,
    /// both the depth copy and the dynamic render pass can be skipped.
    pub active_clean: [Option<StaticShadowKey>; CASCADE_COUNT],
}

impl StaticShadowCache {
    pub fn new(device: &wgpu::Device, map_size: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow-static-array"),
            size: wgpu::Extent3d {
                width: map_size,
                height: map_size,
                depth_or_array_layers: CASCADE_COUNT as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let views = std::array::from_fn(|i| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("shadow-static-layer"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        Self {
            texture,
            views,
            keys: [None; CASCADE_COUNT],
            active_clean: [None; CASCADE_COUNT],
        }
    }

    pub fn invalidate_all(&mut self) {
        self.keys = [None; CASCADE_COUNT];
        self.active_clean = [None; CASCADE_COUNT];
    }
}

/// Action to take for one sun cascade when static shadow caching is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CacheAction {
    /// Draw every caster straight into the live cascade (`LoadOp::Clear`).
    Plain,
    /// Reuse the cached static layer (copy to live cascade; draw dynamic casters if any).
    Hit,
    /// Reuse the live cascade as-is (already holds the exact clean static layer and
    /// zero dynamic casters exist this frame): skip both copy and render pass.
    HitSkip,
    /// Render static casters into the cache layer, copy to live cascade, then draw
    /// dynamic casters if any.
    Miss,
}

/// Per-cascade static shadow cache policy: fills immediately on cold start and
/// normal anchor re-centers (1 static render per anchor instead of 2), while
/// automatically degrading to [`CacheAction::Plain`] if a cascade's key churns
/// on every consecutive draw (e.g. high-speed camera flythrough).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CascadeCachePolicy {
    last_key: [Option<StaticShadowKey>; CASCADE_COUNT],
    streak: [u32; CASCADE_COUNT],
}

impl CascadeCachePolicy {
    pub fn reset_all(&mut self) {
        self.last_key = [None; CASCADE_COUNT];
        self.streak = [0; CASCADE_COUNT];
    }

    pub fn decide(
        &mut self,
        slot: usize,
        key: StaticShadowKey,
        worth_caching: bool,
        has_dynamic: bool,
        cached_key: Option<StaticShadowKey>,
        active_clean: Option<StaticShadowKey>,
    ) -> CacheAction {
        if !worth_caching {
            self.last_key[slot] = None;
            self.streak[slot] = 0;
            return CacheAction::Plain;
        }
        let same_as_last = self.last_key[slot] == Some(key);
        let prev_streak = self.streak[slot];
        if same_as_last {
            self.streak[slot] = prev_streak.saturating_add(1);
        } else {
            self.last_key[slot] = Some(key);
            self.streak[slot] = 1;
        }
        if cached_key == Some(key) {
            if !has_dynamic && active_clean == Some(key) {
                CacheAction::HitSkip
            } else {
                CacheAction::Hit
            }
        } else if same_as_last || prev_streak != 1 {
            // Either held steady for a second draw, or cold start (0), or
            // previous anchor lasted >= 2 draws (normal walk re-center).
            CacheAction::Miss
        } else {
            // Key changed on two consecutive draws: avoid wasting copy + LoadOp::Load.
            CacheAction::Plain
        }
    }
}

/// Copy cascade `layer` of `src` into the same layer of `dst` (whole
/// depth layers of equal size).
pub(crate) fn copy_layer(
    encoder: &mut wgpu::CommandEncoder,
    src: &wgpu::Texture,
    dst: &wgpu::Texture,
    layer: u32,
) {
    let at = |texture| wgpu::TexelCopyTextureInfo {
        texture,
        mip_level: 0,
        origin: wgpu::Origin3d {
            x: 0,
            y: 0,
            z: layer,
        },
        aspect: wgpu::TextureAspect::All,
    };
    encoder.copy_texture_to_texture(
        at(src),
        at(dst),
        wgpu::Extent3d {
            width: dst.width(),
            height: dst.height(),
            depth_or_array_layers: 1,
        },
    );
}

/// The view one sun cascade's map holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DrawnCascade {
    pub vp: Mat4,
    pub light: Vec3,
    pub focus: Vec3,
    pub radius: f32,
}

/// The sun may turn this far (~0.15 degrees) before every cascade is drawn
/// again, whatever its refresh interval. Stored as squared chord length
/// `|a - b|^2` rather than `dot(a, b)` so `f32` keeps full precision at
/// tiny angles.
const CASCADE_LIGHT_MAX_ANGLE_RAD: f32 = 0.15 * std::f32::consts::PI / 180.0;
const CASCADE_LIGHT_MAX_DIFF_SQ: f32 = CASCADE_LIGHT_MAX_ANGLE_RAD * CASCADE_LIGHT_MAX_ANGLE_RAD;
/// Near cascade (0): tight margin so texel sharpness stays untouched.
const CASCADE_FOCUS_SHARE_NEAR: f32 = 0.1;
/// Mid/far cascades (1..=4): 1/8 of the cascade radius so walking short
/// distances or rotating 360 degrees keeps static caches hot.
const CASCADE_FOCUS_SHARE_FAR: f32 = 0.125;

/// Share of a cascade's radius the camera focus may move before re-centering.
pub(crate) fn cascade_focus_share(index: usize) -> f32 {
    if index == 0 {
        CASCADE_FOCUS_SHARE_NEAR
    } else {
        CASCADE_FOCUS_SHARE_FAR
    }
}

/// World-space point around which sun cascades anchor.
///
/// For first-person cameras (`target = eye + forward` at 1 m), returns `eye`
/// so rotating 360 degrees in place never shifts the anchor or invalidates
/// cached cascades. For third-person/orbit cameras, returns `target` so
/// orbiting around the character never shifts the anchor either.
///
/// A target farther off than the nearest cascade (`near_m`) serves draws the
/// anchor back toward the eye: which cascade a point asks goes by its distance
/// from the eye, so with the map round a far target the ground before the
/// camera lay off its map and stood in full sun, in a cave as well.
pub(crate) fn cascade_focus(camera: &crate::camera::Camera, near_m: f32) -> Vec3 {
    let eye = camera.eye();
    let target = camera.target();
    if eye.distance_squared(target) <= 1.5 * 1.5 {
        eye
    } else {
        // Three quarters of the reach still hold everything within it that a
        // view 68 degrees to either side can see.
        eye + (target - eye).clamp_length_max(near_m * 0.75)
    }
}

/// Whether sun cascade `index` drawn as `last` still serves for this light,
/// camera focus and radius (its map is kept; only moving casters are redrawn).
pub(crate) fn cascade_holds_for(
    index: usize,
    last: &DrawnCascade,
    light: Vec3,
    focus: Vec3,
    radius: f32,
) -> bool {
    (last.radius - radius).abs() <= 1e-3
        && (last.light - light).length_squared() <= CASCADE_LIGHT_MAX_DIFF_SQ
        && last.focus.distance(focus) <= radius * cascade_focus_share(index)
}

/// Casters this high above a cascade's centre still count, however small
/// the cascade: the hill over a cave, the cliff over a gorge, a tower.
const CASTER_HEIGHT_M: f32 = 300.0;
/// The farthest toward the sun a cascade looks for casters (a low sun).
const CASTER_REACH_M: f32 = 800.0;

/// How much farther toward the sun than its own depth (twice `reach`) a
/// cascade takes casters from, so that it sees [`CASTER_HEIGHT_M`] above
/// its centre. Without it a camera in a cave got the sun through the hill
/// (the hilltop lies outside a 12 m cascade's own depth), and a tall tree's
/// shadow ended where its crown left the cascade.
pub(crate) fn casters_up_sun(light: Vec3, reach: f32) -> f32 {
    let along = CASTER_HEIGHT_M / light.y.abs().max(0.2);
    (along.min(CASTER_REACH_M) - 2.0 * reach).max(0.0)
}

/// The half-size a cascade of `radius` is drawn with: padded by its anchor
/// share plus half a texel for texel snapping, guaranteeing every point within
/// `radius` of `focus` projects inside `[-1, 1]` while [`cascade_holds_for`]
/// is true.
pub(crate) fn cascade_reach_for(index: usize, radius: f32, map_size: u32) -> f32 {
    let pad = 1.0 + cascade_focus_share(index);
    let snap = 1.0 - 1.0 / map_size.max(4) as f32;
    radius * pad / snap
}

/// Whether sun cascade `index` is drawn this frame. `every` is its refresh
/// interval; cascades past the first are staggered (the middle one on even
/// frames, the far one on odd frames for an interval of 2), so they do not
/// all fall on the same frame.
pub(crate) fn cascade_due(
    frame: u64,
    index: usize,
    every: u32,
    last: Option<&DrawnCascade>,
    light: Vec3,
    focus: Vec3,
    radius: f32,
) -> bool {
    let Some(last) = last else {
        return true;
    };
    if every <= 1 || !cascade_holds_for(index, last, light, focus, radius) {
        return true;
    }
    let offset = index.saturating_sub(1) as u64;
    (frame + offset).is_multiple_of(u64::from(every))
}

/// How often the far cascade is drawn (frames), when it stays put.
const FAR_REFRESH: u32 = 4;

/// `ENGINE_FAR_SHADOWS=0` turns the far cascade off, to compare.
fn far_env_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::flag("ENGINE_FAR_SHADOWS", true))
}

/// `ENGINE_SHADOW_MAP=1024` draws the sun's cascades at that size (256 ..
/// 8192) instead of the default, to compare.
pub(crate) fn map_size_env() -> Option<u32> {
    crate::env::number::<u32>("ENGINE_SHADOW_MAP").map(|n| n.clamp(256, 8192))
}

/// `ENGINE_SHADOW_REFRESH=1` draws every cascade every frame.
pub(super) fn refresh_override() -> Option<u32> {
    static ON: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::number::<u32>("ENGINE_SHADOW_REFRESH").map(|n| n.clamp(1, 8)))
}

impl ShadowGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, settings: ShadowSettings) -> Self {
        let map_size = settings.map_size.max(1);
        let atlas_size = settings.atlas_size.max(1);

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow-depth-array"),
            size: wgpu::Extent3d {
                width: map_size,
                height: map_size,
                depth_or_array_layers: CASCADE_COUNT as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_DEPTH_FORMAT,
            // Copy destination: cached static casters are copied in.
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let map_array_view = depth_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow-map-array"),
            format: Some(SHADOW_DEPTH_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: Some(CASCADE_COUNT as u32),
            usage: None,
        });
        let layer_views = std::array::from_fn(|i| {
            depth_texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("shadow-cascade-layer"),
                format: Some(SHADOW_DEPTH_FORMAT),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::DepthOnly,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                usage: None,
            })
        });

        let atlas_pixels = vec![MISSING_HEIGHT; atlas_size as usize * atlas_size as usize];

        let comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-comparison"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::Less),
            ..Default::default()
        });
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-atlas-nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: None,
            ..Default::default()
        });

        let uniforms = ShadowUniforms::zeroed();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow-uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let horizon = HorizonMap::new(device, &uniform_buf, atlas_size);
        upload_atlas(queue, &horizon.ground_texture, &atlas_pixels, atlas_size);
        let atlas_view = &horizon.view;

        // No occlusion until the renderer hands over its SSAO target.
        let ao_view = device
            .create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("ssao-none"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &[255, 255, 255, 255],
            )
            .create_view(&wgpu::TextureViewDescriptor::default());
        let ao_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ssao-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // No probes until the renderer hands over the GI volume.
        let gi_views_0: [wgpu::TextureView; 3] = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("gi-none"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let gi_views = [gi_views_0.clone(), gi_views_0];

        let element_states = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("element-states"),
            size: (ELEMENT_STATE_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cascade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-cascade-layout"),
            entries: &[
                kit::uniform(0, wgpu::ShaderStages::VERTEX),
                element_state_entry(1),
                super::surface_rows::layout_entry(2),
            ],
        });
        let surfaces = super::surface_rows::SurfaceTable::new(device);
        let lamps =
            super::lights::LampResources::new(device, &cascade_layout, &element_states, &surfaces);
        let (cloud_texture, cloud_view) = super::cloud_shadow::create_map(device);
        let noise = super::ground_paint::noise_lattice(device, queue);
        let resource_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-resource-layout"),
            entries: &resource_layout_entries(0),
        });
        let reflect = ReflectResources::placeholder(device, queue);
        let decals = super::decals::DecalGpu::new(device, queue);
        let resource_binds = std::array::from_fn(|phase| {
            create_resource_bind(
                device,
                &resource_layout,
                ResourceViews {
                    reflect: &reflect,
                    decals: &decals,
                    uniform: &uniform_buf,
                    map: &map_array_view,
                    comparison: &comparison_sampler,
                    atlas: atlas_view,
                    atlas_sampler: &atlas_sampler,
                    ao: &ao_view,
                    ao_sampler: &ao_sampler,
                    gi: &gi_views[phase],
                    lamps: &lamps,
                    elements: &element_states,
                    cloud: &cloud_view,
                },
            )
        });

        let ident = CasterView::flat(Mat4::IDENTITY, [0.0; 4]);
        let cascade_bufs = std::array::from_fn(|i| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(if i == 0 {
                    "shadow-cascade-0"
                } else if i == 1 {
                    "shadow-cascade-1"
                } else {
                    "shadow-cascade-2"
                }),
                contents: bytemuck::bytes_of(&ident),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let cascade_binds = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow-cascade-bind"),
                layout: &cascade_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cascade_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: element_states.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: surfaces.buffer.as_entire_binding(),
                    },
                ],
            })
        });

        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow-mesh-depth"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}{}{}{}{}{}",
                    super::pipeline::VEG_WIND_WGSL,
                    CASTER_VIEW_WGSL,
                    crate::mesh::INSTANCE_MODEL_WGSL,
                    element_dead_wgsl(0, 1),
                    super::surface_rows::wgsl(0, 2),
                    MESH_DEPTH_WGSL
                )
                .into(),
            ),
        });
        let skinned_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow-skinned-depth"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{CASTER_VIEW_WGSL}{SKINNED_DEPTH_WGSL}").into(),
            ),
        });

        let mesh_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-mesh-depth-layout"),
            bind_group_layouts: &[&cascade_layout],
            push_constant_ranges: &[],
        });

        let depth_state = wgpu::DepthStencilState {
            format: SHADOW_DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        };

        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow-mesh-depth"),
            layout: Some(&mesh_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &mesh_shader,
                entry_point: Some("vs_mesh"),
                buffers: &[
                    GpuVertex::LAYOUT,
                    InstanceRaw::LAYOUT,
                    GpuVertex::EXTRA_LAYOUT,
                ],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_state.clone()),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });
        let voxel_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow-voxel-depth"),
            layout: Some(&mesh_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &mesh_shader,
                entry_point: Some("vs_main"),
                buffers: &super::voxel_terrain::VOXEL_BUFFERS,
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_state.clone()),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });

        let skinned_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow-skinned-depth"),
            layout: Some(&mesh_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &skinned_shader,
                entry_point: Some("vs_main"),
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
            depth_stencil: Some(depth_state.clone()),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });

        Self {
            uniform_buf,
            element_states,
            surfaces,
            resource_layout,
            resource_binds,
            cascade_layout,
            cascade_binds,
            mesh_pipeline,
            cutout_pipeline: None,
            mesh_shader,
            depth_state,
            voxel_pipeline,
            skinned_pipeline,
            skinned_cutout_pipeline: None,
            skinned_shader,
            layer_views,
            depth_texture,
            static_cache: None,
            cascade_bufs,
            map_array_view,
            horizon,
            comparison_sampler,
            atlas_sampler,
            ao_view,
            ao_sampler,
            cloud_texture,
            cloud_view,
            noise,
            gi_views,
            gi_phase: 0,
            reflect,
            decals,
            lamps,
            gi: None,
            cloud_map: None,
            map_size,
            atlas_size,
            atlas_pixels,
            atlas_origin_xz: [0.0, 0.0],
            atlas_extent: settings.atlas_extent_m,
            cascade_frame: 0,
            cascade_age: [0; CASCADE_COUNT],
            cascade_origin: RenderOrigin::default(),
            cascade_curve: None,
            cascade_drawn: [None; CASCADE_COUNT],
            last_contact_epoch: u64::MAX,
            land_top_key: None,
            last_origin: RenderOrigin::default(),
            last_focus_xz: [f32::MAX, f32::MAX],
            atlas_wrote: false,
            atlas_generation: 0,
            atlas_max_ground: MISSING_HEIGHT,
        }
    }

    /// Rebuild the terrain horizon map if the sun, region or terrain changed.
    /// Returns whether a rebuild was encoded.
    pub fn encode_horizon(&mut self, encoder: &mut wgpu::CommandEncoder) -> bool {
        self.horizon.encode(encoder)
    }

    pub fn atlas_wrote(&self) -> bool {
        self.atlas_wrote
    }

    pub fn scene_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = vec![kit::uniform(
            0,
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        )];
        entries.extend(resource_layout_entries(1));
        entries.push(kit::texture(
            25,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::D3,
        ));
        entries.push(kit::sampler(
            26,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::SamplerBindingType::Filtering,
        ));
        entries.push(kit::texture_of(
            27,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureSampleType::Float { filterable: false },
            wgpu::TextureViewDimension::D2,
        ));
        entries.push(super::surface_rows::layout_entry(28));
        entries
    }

    /// Point the lit shaders at a new occlusion texture. Bind groups made from
    /// [`Self::scene_bind_entries`] must be rebuilt afterwards.
    pub fn set_ao_view(&mut self, device: &wgpu::Device, view: wgpu::TextureView) {
        self.ao_view = view;
        self.rebuild_resource_bind(device);
    }

    /// Current shadow/GI resource bind group for the active GI ping-pong phase.
    pub fn resource_bind(&self) -> &wgpu::BindGroup {
        &self.resource_binds[self.gi_phase]
    }

    /// Point the lit shaders at both ping-pong GI probe texture sets. Bind
    /// groups made from [`Self::scene_bind_entries_for_phase`] must be rebuilt
    /// afterwards.
    pub fn set_gi_views(&mut self, device: &wgpu::Device, views: [[wgpu::TextureView; 3]; 2]) {
        self.gi_views = views;
        self.rebuild_resource_bind(device);
    }

    /// Select which GI probe ping-pong set (`0` or `1`) shaders read from.
    pub fn set_gi_phase(&mut self, phase: usize) {
        self.gi_phase = phase & 1;
    }

    /// This frame's probe boxes, near and far, or None when GI is off.
    pub fn set_gi(&mut self, boxes: Option<[super::gi::GiPlacement; super::gi::LEVELS]>) {
        self.gi = boxes;
    }

    /// Where this frame's cloud shadow map lies, or None without one.
    pub fn set_cloud_map(&mut self, map: Option<super::cloud_shadow::CloudPlacement>) {
        self.cloud_map = map;
    }

    fn rebuild_resource_bind(&mut self, device: &wgpu::Device) {
        self.resource_binds = std::array::from_fn(|phase| {
            create_resource_bind(
                device,
                &self.resource_layout,
                ResourceViews {
                    uniform: &self.uniform_buf,
                    map: &self.map_array_view,
                    comparison: &self.comparison_sampler,
                    atlas: &self.horizon.view,
                    atlas_sampler: &self.atlas_sampler,
                    ao: &self.ao_view,
                    ao_sampler: &self.ao_sampler,
                    gi: &self.gi_views[phase],
                    lamps: &self.lamps,
                    elements: &self.element_states,
                    reflect: &self.reflect,
                    decals: &self.decals,
                    cloud: &self.cloud_view,
                },
            )
        });
    }

    pub fn scene_bind_entries_for_phase<'a>(
        &'a self,
        scene_uniforms: wgpu::BindingResource<'a>,
        gi_phase: usize,
    ) -> Vec<wgpu::BindGroupEntry<'a>> {
        let gi = &self.gi_views[gi_phase & 1];
        let mut out = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniforms,
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: self.uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&self.map_array_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&self.comparison_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&self.horizon.view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&self.atlas_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&self.ao_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(&self.ao_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&gi[0]),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&gi[1]),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(&gi[2]),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: self.lamps.lamps.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: self.lamps.cells.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: self.lamps.views.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(&self.lamps.array_view),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: self.element_states.as_entire_binding(),
            },
        ];
        out.extend(self.reflect.entries(16));
        out.extend(decal_entries(&self.decals, 20, 24));
        out.push(wgpu::BindGroupEntry {
            binding: 23,
            resource: wgpu::BindingResource::TextureView(&self.cloud_view),
        });
        out.push(wgpu::BindGroupEntry {
            binding: 25,
            resource: wgpu::BindingResource::TextureView(&self.noise.0),
        });
        out.push(wgpu::BindGroupEntry {
            binding: 26,
            resource: wgpu::BindingResource::Sampler(&self.noise.1),
        });
        out.push(wgpu::BindGroupEntry {
            binding: 27,
            resource: wgpu::BindingResource::TextureView(&self.reflect.ssr_depth_view),
        });
        out.push(wgpu::BindGroupEntry {
            binding: 28,
            resource: self.surfaces.buffer.as_entire_binding(),
        });
        out
    }

    /// Point the lit shaders at the reflection images. Bind groups made
    /// from [`Self::scene_bind_entries`] must be rebuilt afterwards.
    pub fn set_reflection_views(
        &mut self,
        device: &wgpu::Device,
        ssr_view: wgpu::TextureView,
        ssr_depth_view: wgpu::TextureView,
        probe_view: wgpu::TextureView,
    ) {
        self.reflect.ssr_view = ssr_view;
        self.reflect.ssr_depth_view = ssr_depth_view;
        self.reflect.probe_view = probe_view;
        self.rebuild_resource_bind(device);
    }

    /// Build the alpha-tested caster pipelines (static meshes and non-solid
    /// skinned meshes) over the shared mesh material layout.
    pub fn init_cutout(&mut self, device: &wgpu::Device, albedo_layout: &wgpu::BindGroupLayout) {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-cutout-layout"),
            bind_group_layouts: &[&self.cascade_layout, albedo_layout],
            push_constant_ranges: &[],
        });
        self.cutout_pipeline = Some(device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("shadow-cutout-depth"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.mesh_shader,
                    entry_point: Some("vs_mesh"),
                    buffers: &[
                        GpuVertex::LAYOUT,
                        InstanceRaw::LAYOUT,
                        GpuVertex::EXTRA_LAYOUT,
                    ],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.mesh_shader,
                    entry_point: Some("fs_cutout"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(self.depth_state.clone()),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            },
        ));
        self.skinned_cutout_pipeline = Some(device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("shadow-skinned-cutout-depth"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.skinned_shader,
                    entry_point: Some("vs_cutout"),
                    buffers: &[
                        DeformedVertex::POS_LAYOUT,
                        SkinnedInstanceRaw::CUR_LAYOUT,
                        StaticSkinnedVertex::SHADED_LAYOUT,
                    ],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.skinned_shader,
                    entry_point: Some("fs_cutout"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(self.depth_state.clone()),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            },
        ));
    }

    /// The size of one texel of a sun cascade's map, in metres, as it was
    /// last drawn (None for a cascade not drawn).
    pub fn cascade_texel(&self, slot: usize) -> Option<f32> {
        let drawn = self.cascade_drawn.get(slot)?.as_ref()?;
        Some(
            2.0 * cascade_reach_for(slot, drawn.radius, self.map_size)
                / self.map_size.max(1) as f32,
        )
    }

    /// Where the far view's cascade was last drawn round, if it is on.
    pub fn view_cascade_focus(&self) -> Option<Vec3> {
        self.cascade_drawn[VIEW_CASCADE].map(|c| c.focus)
    }

    /// What sun cascade `c` sees, drawn with `vp`: of land that curves, the
    /// land as it is from the cascade's middle.
    pub(crate) fn cascade_frustum(&self, c: usize, vp: Mat4) -> super::frustum::Frustum {
        let at = self.cascade_drawn[c].map_or(Vec3::ZERO, |d| d.focus);
        super::frustum::Frustum::sun(vp, self.depth_texture.width()).over(self.cascade_curve, at)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        sc: Scene<'_>,
        vw: &View,
        eye: Vec3,
        views: &[super::frustum::Frustum],
        scene_size: [u32; 2],
        frame_no: u64,
    ) -> ([Mat4; CASCADE_COUNT], [bool; CASCADE_COUNT]) {
        let wind = [vw.time(), vw.wind(), 0.0, 0.0];
        self.atlas_wrote = false;
        let mut uniforms = ShadowUniforms::zeroed();
        // Lamps light the GI probes too (`lamp_bounce`): one behind the
        // camera still bounces onto the floor in view. Leaving it off the
        // list because it is out of view made bounce light change as the
        // camera turned (Arnd: floors and ceilings flickering in a gallery).
        let gi_box = vw
            .global_illumination()
            .filter(|gi| gi.lamp_bounce() > 0.0)
            .map(|gi| super::gi::GiPlacement::around(eye, gi.probe_spacing_m()).bounds());
        let lamp_frame = super::lights::build_frame(
            // The camera's space's lamps; one riding on a character is
            // already set not to be blocked by it.
            sc.lamps()
                .iter()
                .map(|(id, lamp, carrier)| (id.0, *lamp, *carrier)),
            eye,
            vw.time(),
            lamp_shadow_budget_env().unwrap_or(vw.lamp_shadow_budget()),
            // Wet and snowy surfaces ask the rain view whether they are
            // under a roof.
            (vw.wetness() > 0.0 || vw.snow_cover().is_some())
                .then(|| super::lights::rain_view(vw.camera().target())),
            // A lamp counts when the camera sees it directly or through a
            // doorway, or when it reaches the GI box.
            |p, r| super::lights::lamp_counts(p, r, views, gi_box),
        );
        uniforms.lamp_age = self.lamps.age_layers(
            &lamp_frame.shadow_views,
            frame_no,
            refresh_override().unwrap_or(vw.lamp_shadow_refresh()),
        );
        let count = self.lamps.upload(queue, &lamp_frame, wind);
        uniforms.decal_origin = self.decals.upload(queue, sc, eye);
        if let Some(under) = vw.under_land_light() {
            uniforms.under_fill = under.fill_rgb().extend(0.0).into();
            uniforms.under_mist = under.mist_rgb().extend(under.mist_per_m).into();
        }
        if let Some(glow) = vw.floor_glow() {
            let rgb = glow.rgb();
            uniforms.floor_glow = rgb.extend(glow.rise_m).into();
            uniforms.floor_at = glow.center.extend(glow.radius_m).into();
            uniforms.floor_air = (rgb * glow.air_per_m).extend(0.0).into();
        }
        let [near, mid, outer] = lamp_frame.origins;
        uniforms.lamp_origin0 = near.extend(count as f32).into();
        uniforms.lamp_origin1 = mid.extend(0.0).into();
        uniforms.lamp_origin2 = outer.extend(0.0).into();
        uniforms.rain_layer = lamp_frame.rain_layer.map_or(0, |l| l + 1);
        uniforms.air_lamps = count.min(super::lights::AIR_LAMPS) as u32;
        uniforms.land_curve = LandCurve::raw(vw.land_curve());
        uniforms.curve_eye = eye.extend(0.0).to_array();
        let light = vw.light().direction.normalize_or_zero();
        uniforms.light_dir = [light.x, light.y, light.z];
        uniforms.map_texel = 1.0 / self.map_size as f32;
        (uniforms.cloud, uniforms.cloud2) =
            super::cloud_shadow::shadow_uniforms(self.cloud_map.as_ref());
        uniforms.cloud2[2] = 1.0 / scene_size[0].max(1) as f32;
        uniforms.cloud2[3] = 1.0 / scene_size[1].max(1) as f32;
        if let Some([gi, far]) = self.gi {
            uniforms.flags |= FLAG_GI;
            uniforms.gi_origin = gi.origin.into();
            uniforms.gi_spacing = gi.spacing;
            uniforms.gi_dims = gi.dims.into();
            uniforms.gi_far = far.origin.extend(far.spacing).into();
        }

        let Some(settings) = vw.shadows() else {
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
            let ident = CasterView::flat(Mat4::IDENTITY, wind);
            for buf in &self.cascade_bufs {
                queue.write_buffer(buf, 0, bytemuck::bytes_of(&ident));
            }
            self.cascade_drawn = [None; CASCADE_COUNT];
            if let Some(cache) = self.static_cache.as_mut() {
                cache.invalidate_all();
            }
            return ([Mat4::IDENTITY; CASCADE_COUNT], [false; CASCADE_COUNT]);
        };

        // Rebasing the render origin shifts every mesh in render space, and a
        // new curve of the land bends them otherwise: drop all
        // anchored cascades and cached static maps immediately.
        let origin = vw.render_origin();
        let curve = vw.land_curve();
        if origin != self.cascade_origin || curve != self.cascade_curve {
            self.cascade_origin = origin;
            self.cascade_curve = curve;
            self.cascade_drawn = [None; CASCADE_COUNT];
            if let Some(cache) = self.static_cache.as_mut() {
                cache.invalidate_all();
            }
        }

        uniforms.flags |= FLAG_CSM;
        let focus = cascade_focus(vw.camera(), settings.cascade_end_m[0]);
        let near = settings.cascade_end_m;
        let far = if far_env_enabled() {
            settings.far_reach()
        } else {
            0.0
        };
        uniforms.cascade_end = [near[0], near[1], near[2], far];
        // The far view's cascade, round the first far view in this space.
        let live = vw.living_in();
        let view_at = sc
            .far_views()
            .iter()
            .find(|(_, space)| *space == live)
            .map(|(p, _)| *p);
        let ends = [
            near[0],
            near[1],
            near[2],
            far,
            if view_at.is_some() {
                VIEW_CASCADE_M
            } else {
                0.0
            },
        ];
        // Each cascade is drawn anew when due; otherwise it keeps its map
        // and is shaded with the matrix that map was drawn with. The far
        // one holds big, mostly still casters: every fourth frame.
        let [a, b, c] = vw.shadow_cascade_refresh();
        let every = [a, b, c, FAR_REFRESH, VIEW_REFRESH].map(|n| refresh_override().unwrap_or(n));
        let frame = self.cascade_frame;
        self.cascade_frame += 1;
        let mut draw = [false; CASCADE_COUNT];
        let mut mats = [Mat4::IDENTITY; CASCADE_COUNT];
        for i in 0..CASCADE_COUNT {
            let radius = ends[i];
            let reach = cascade_reach_for(i, radius, self.map_size);
            let texel = 2.0 * reach / self.map_size as f32;
            if i < VIEW_CASCADE {
                uniforms.cascade_texel[i] = texel;
            }
            if radius <= 0.0 {
                self.cascade_drawn[i] = None;
                continue;
            }
            let focus = match (i, view_at) {
                (VIEW_CASCADE, Some(at)) => {
                    uniforms.flags |= FLAG_VIEW;
                    uniforms.view_cascade = [at.x, at.z, radius, texel];
                    at
                }
                _ => focus,
            };
            let last = self.cascade_drawn[i].as_ref();
            // Up turns along with the land: the light as it falls where the
            // map lies flat.
            let light_at = |at: Vec3| curve.map_or(light, |c| c.turn(eye, at, light));
            let kept_light = last.map_or(light, |l| light_at(l.focus));
            if cascade_due(frame, i, every[i], last, kept_light, focus, radius) {
                // A cascade that still covers the view keeps its matrix, so
                // its static casters come from the cache and only moving
                // ones are drawn; it is re-centred once the camera has moved
                // a share of its radius (or the sun has turned).
                let kept = last
                    .copied()
                    .filter(|l| cascade_holds_for(i, l, kept_light, focus, radius));
                let light = light_at(focus);
                let up_sun = casters_up_sun(light, reach);
                let drawn = kept.unwrap_or_else(|| DrawnCascade {
                    vp: cascade_view_proj(focus, light, reach, self.map_size, up_sun),
                    light,
                    focus,
                    radius,
                });
                self.cascade_drawn[i] = Some(drawn);
                let view = CasterView::flat(drawn.vp, wind).over(curve, drawn.focus, eye);
                queue.write_buffer(&self.cascade_bufs[i], 0, bytemuck::bytes_of(&view));
                draw[i] = true;
                self.cascade_age[i] = 0;
            } else {
                self.cascade_age[i] = self.cascade_age[i].saturating_add(1);
            }
            let drawn = self.cascade_drawn[i].expect("cascade drawn above");
            mats[i] = drawn.vp;
            uniforms.cascade_at[i] = drawn.focus.extend(0.0).to_array();
        }
        let [a, b, c, _, view] = self.cascade_age.map(|n| n as f32);
        uniforms.cascade_age = [a, b, c, view];
        uniforms.light_vp0 = mats[0].to_cols_array_2d();
        uniforms.light_vp1 = mats[1].to_cols_array_2d();
        uniforms.light_vp2 = mats[2].to_cols_array_2d();
        uniforms.light_vp3 = mats[3].to_cols_array_2d();
        uniforms.light_vp4 = mats[4].to_cols_array_2d();

        if settings.raymarch_height {
            if let Some(rules) = sc.land_rules() {
                uniforms.flags |= FLAG_FORMULA | FLAG_HORIZON;
                apply_terrain_rules(&mut uniforms, rules);
                let max_ground =
                    (rules.base_height + rules.hill_height.abs()).max(rules.water_level);
                self.horizon.prepare(
                    queue,
                    focus,
                    settings.atlas_extent_m,
                    None,
                    light,
                    GroundSource::Formula,
                    formula_epoch(&uniforms),
                    max_ground,
                    curve.map(|c| (c, eye)),
                );
            } else if !vw.shadow_contact().is_empty() {
                uniforms.flags |= FLAG_ATLAS | FLAG_HORIZON;
                let extent = settings.atlas_extent_m.max(1.0);
                let focus_xz = [focus.x, focus.z];
                let origin = vw.render_origin();
                let epoch = vw.shadow_contact_epoch();
                let moved = flat::dist(focus_xz, self.last_focus_xz);
                let refresh = epoch != self.last_contact_epoch
                    || origin != self.last_origin
                    || moved > extent / 16.0
                    || (self.atlas_extent - extent).abs() > 1e-3;
                if refresh {
                    self.atlas_wrote = true;
                    self.atlas_generation += 1;
                    let origin_xz = [focus.x - extent * 0.5, focus.z - extent * 0.5];
                    fill_height_atlas(
                        &mut self.atlas_pixels,
                        self.atlas_size,
                        origin_xz,
                        extent,
                        origin,
                        vw.shadow_contact(),
                    );
                    upload_atlas(
                        queue,
                        &self.horizon.ground_texture,
                        &self.atlas_pixels,
                        self.atlas_size,
                    );
                    self.atlas_max_ground = self
                        .atlas_pixels
                        .iter()
                        .copied()
                        .fold(MISSING_HEIGHT, f32::max);
                    self.atlas_origin_xz = origin_xz;
                    self.atlas_extent = extent;
                    self.last_contact_epoch = epoch;
                    self.last_origin = origin;
                    self.last_focus_xz = focus_xz;
                }
                self.horizon.prepare(
                    queue,
                    focus,
                    self.atlas_extent,
                    Some(self.atlas_origin_xz),
                    light,
                    GroundSource::Atlas,
                    self.atlas_generation,
                    self.atlas_max_ground,
                    curve.map(|c| (c, eye)),
                );
            }
            let (origin_xz, extent) = self.horizon.region();
            uniforms.atlas_origin_xz = origin_xz;
            uniforms.atlas_extent = extent;
        }
        // A streamed world with caves: the land's top goes into the atlas,
        // for `land_top` only (no terrain shadow is read from it).
        if uniforms.flags & (FLAG_ATLAS | FLAG_FORMULA) == 0 {
            // (A map resampled for another atlas size is on its way out: the
            // stream makes the next one for this size.)
            if let Some(top) = vw.land_top().filter(|t| t.atlas_size == self.atlas_size) {
                let key = vw.land_top_epoch();
                if self.land_top_key != Some(key) {
                    self.land_top_key = Some(key);
                    self.atlas_generation += 1;
                    // Resampled on the stream's worker: only the upload here.
                    upload_atlas(
                        queue,
                        &self.horizon.ground_texture,
                        &top.atlas,
                        self.atlas_size,
                    );
                    self.atlas_origin_xz = [top.origin.x, top.origin.y];
                    self.atlas_extent = top.extent();
                }
                // A sun straight overhead: the map of horizon heights is the
                // ground itself.
                self.horizon.prepare(
                    queue,
                    focus,
                    self.atlas_extent,
                    Some(self.atlas_origin_xz),
                    Vec3::Y,
                    GroundSource::Atlas,
                    self.atlas_generation,
                    0.0,
                    None,
                );
                let (origin_xz, extent) = self.horizon.region();
                uniforms.atlas_origin_xz = origin_xz;
                uniforms.atlas_extent = extent;
                uniforms.flags |= FLAG_LAND;
            } else {
                self.land_top_key = None;
            }
        }

        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        (mats, draw)
    }
}

/// `ENGINE_LAMP_SHADOWS=N`: how many lamps cast shadows, whatever the game
/// set (0 to compare frame times without lamp shadows).
fn lamp_shadow_budget_env() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::env::number::<usize>("ENGINE_LAMP_SHADOWS")
            .map(|n| n.min(crate::lamps::MAX_SHADOW_LAMPS))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_far_cascade_reaches_past_the_third_or_is_off() {
        let high = crate::quality::Quality::High.settings().shadows.unwrap();
        assert_eq!(high.far_reach(), 1500.0);
        let low = crate::quality::Quality::Low.settings().shadows.unwrap();
        assert_eq!(low.far_reach(), 0.0);
        let short = ShadowSettings {
            far_end_m: 100.0,
            ..ShadowSettings::default()
        };
        assert_eq!(short.far_reach(), 0.0, "not past the third cascade: off");
        let bad = ShadowSettings {
            far_end_m: f32::NAN,
            ..ShadowSettings::default()
        };
        assert_eq!(bad.far_reach(), 0.0);
    }
    use crate::contact::ContactGrid;
    use crate::fast_map::HashMap;
    use crate::space::{ChunkCoord, ChunkSpan, GlobalXZ};
    use crate::texture::{MaterialId, WaterMaterialId};
    use std::sync::Arc;

    #[test]
    fn far_cascades_take_turns_and_redraw_when_the_view_changes() {
        let light = Vec3::new(0.3, -1.0, 0.2).normalize();
        let focus = Vec3::ZERO;
        let drawn = |radius| DrawnCascade {
            vp: Mat4::IDENTITY,
            light,
            focus,
            radius,
        };
        let (mid, far) = (drawn(40.0), drawn(120.0));
        // Near every frame; middle and far on alternate frames.
        for frame in 0..6u64 {
            let near = cascade_due(frame, 0, 1, Some(&drawn(12.0)), light, focus, 12.0);
            let m = cascade_due(frame, 1, 2, Some(&mid), light, focus, 40.0);
            let f = cascade_due(frame, 2, 2, Some(&far), light, focus, 120.0);
            assert!(near);
            assert_ne!(m, f, "frame {frame}: one of the far two");
        }
        // No map yet, a turned sun, a moved camera or a new radius: at once.
        assert!(cascade_due(1, 1, 2, None, light, focus, 40.0));
        let turned = Vec3::new(0.35, -1.0, 0.2).normalize();
        assert!(cascade_due(1, 1, 2, Some(&mid), turned, focus, 40.0));
        assert!(cascade_due(1, 1, 2, Some(&mid), light, Vec3::X * 5.5, 40.0));
        assert!(!cascade_due(
            1,
            1,
            2,
            Some(&mid),
            light,
            Vec3::X * 4.9,
            40.0
        ));
        assert!(cascade_due(1, 1, 2, Some(&mid), light, focus, 50.0));
    }

    #[test]
    #[ignore = "full"]
    fn a_small_cascade_under_a_hill_takes_the_hilltop_as_a_caster() {
        // A camera in a cave 60 m under the hilltop, the sun 30 degrees up.
        let light = Vec3::new(0.6, 0.5, 0.3).normalize();
        let focus = Vec3::new(700.0, 340.0, -3200.0);
        let reach = cascade_reach_for(0, 12.0, 2048);
        let hilltop = focus + light * (60.0 / light.y);
        let on_map = |vp: Mat4| {
            let ndc = vp.project_point3(hilltop);
            ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 && (0.0..=1.0).contains(&ndc.z)
        };
        // The cascade's own depth stops well short of it ...
        assert!(!on_map(cascade_view_proj(focus, light, reach, 2048, 0.0)));
        // ... and reaching up-sun takes it in.
        let up_sun = casters_up_sun(light, reach);
        assert!(up_sun > 60.0 / light.y - 2.0 * reach);
        assert!(on_map(cascade_view_proj(focus, light, reach, 2048, up_sun)));
        // A big cascade is deep enough by itself.
        assert_eq!(casters_up_sun(light, 1000.0), 0.0);
        // The map is as wide as before: a point at its edge stays at its edge.
        let side = light.cross(Vec3::Y).normalize() * reach;
        let a = cascade_view_proj(focus, light, reach, 2048, 0.0).project_point3(focus + side);
        let b = cascade_view_proj(focus, light, reach, 2048, up_sun).project_point3(focus + side);
        assert!((a.x - b.x).abs() < 1e-3 && (a.y - b.y).abs() < 1e-3);
    }

    #[test]
    fn a_kept_cascade_still_covers_its_radius_round_the_moved_camera() {
        let light = Vec3::new(0.2, -1.0, 0.1).normalize();
        let at = Vec3::new(10.0, 2.0, -4.0);
        let side = light.cross(Vec3::Z).normalize();
        let up = light.cross(side).normalize();
        for (index, radius) in [(0, 12.0), (1, 40.0), (2, 120.0), (3, 1500.0)] {
            let share = cascade_focus_share(index);
            let reach = cascade_reach_for(index, radius, 2048);
            let drawn = DrawnCascade {
                vp: cascade_view_proj(at, light, reach, 2048, casters_up_sun(light, reach)),
                light,
                focus: at,
                radius,
            };
            // Walking right up to the anchor boundary keeps full 100% coverage
            // of the cascade sphere around the moved camera.
            for dir in [
                Vec3::X,
                Vec3::NEG_X,
                Vec3::Z,
                Vec3::new(1.0, 0.5, -1.0).normalize(),
            ] {
                let moved = at + dir * (radius * share * 0.999);
                assert!(
                    cascade_holds_for(index, &drawn, light, moved, radius),
                    "cascade {index} should hold at 99.9% of share"
                );
                for (a, b) in [
                    (1.0, 0.0),
                    (-1.0, 0.0),
                    (0.0, 1.0),
                    (0.0, -1.0),
                    (0.707, 0.707),
                    (-0.707, -0.707),
                ] {
                    let p = moved + (side * a + up * b) * radius;
                    let ndc = drawn.vp.project_point3(p);
                    assert!(
                        ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 && (0.0..=1.0).contains(&ndc.z),
                        "cascade {index}: {p} clipped at {ndc}"
                    );
                }
            }
            // Stepping past the anchor boundary triggers a cache miss / re-center.
            let far = at + Vec3::X * (radius * share * 1.01);
            assert!(!cascade_holds_for(index, &drawn, light, far, radius));
            // Sudden sun rotation (> 0.15 deg) immediately invalidates.
            let turned = glam::Quat::from_axis_angle(side, 0.25_f32.to_radians()) * light;
            assert!(!cascade_holds_for(index, &drawn, turned, at, radius));
            // Tiny sub-threshold drift (< 0.1 deg) holds.
            let slight = glam::Quat::from_axis_angle(side, 0.05_f32.to_radians()) * light;
            assert!(cascade_holds_for(index, &drawn, slight, at, radius));
        }
    }

    #[test]
    fn terrain_edit_epoch_and_wind_changes_invalidate_cached_static_cascade() {
        let base = StaticShadowKey {
            vp: [1; 16],
            epoch: 10,
            voxel_epoch: 20,
            still_sway: true,
            casters: 30,
        };
        let mut policy = CascadeCachePolicy::default();
        // Warm cache (fill + hit-skip).
        assert_eq!(
            policy.decide(2, base, true, false, None, None),
            CacheAction::Miss
        );
        assert_eq!(
            policy.decide(2, base, true, false, Some(base), Some(base)),
            CacheAction::HitSkip
        );
        // Voxel terrain edit bumps voxel_epoch -> immediate cache miss.
        let terrain_edited = StaticShadowKey {
            voxel_epoch: 21,
            ..base
        };
        assert_eq!(
            policy.decide(2, terrain_edited, true, false, Some(base), Some(base)),
            CacheAction::Miss
        );
        // Static epoch bump (room visibility / building elements / batch rebuild) -> immediate miss.
        assert_eq!(
            policy.decide(
                2,
                terrain_edited,
                true,
                false,
                Some(terrain_edited),
                Some(terrain_edited)
            ),
            CacheAction::HitSkip
        );
        let epoch_bumped = StaticShadowKey {
            epoch: 11,
            ..terrain_edited
        };
        assert_eq!(
            policy.decide(
                2,
                epoch_bumped,
                true,
                false,
                Some(terrain_edited),
                Some(terrain_edited)
            ),
            CacheAction::Miss
        );
        // Wind turning on flips still_sway on near cascades -> immediate miss.
        assert_eq!(
            policy.decide(
                2,
                epoch_bumped,
                true,
                false,
                Some(epoch_bumped),
                Some(epoch_bumped)
            ),
            CacheAction::HitSkip
        );
        let wind_changed = StaticShadowKey {
            still_sway: false,
            ..epoch_bumped
        };
        assert_eq!(
            policy.decide(
                2,
                wind_changed,
                true,
                true,
                Some(epoch_bumped),
                Some(epoch_bumped)
            ),
            CacheAction::Miss
        );
    }

    #[test]
    fn rotating_camera_360_degrees_keeps_cascade_focus_fixed() {
        let mut world = crate::world::World::new();
        let eye = Vec3::new(25.0, 1.7, -14.0);
        // First-person 360° yaw + pitch sweep: focus stays pinned at `eye`.
        world.look_first_person(eye, 0.0, 0.0);
        let base_fp = cascade_focus(world.camera(), 12.0);
        for deg in (0..360).step_by(15) {
            for pitch in [-45.0, 0.0, 45.0] {
                world.look_first_person(eye, deg as f32, pitch);
                assert_eq!(
                    cascade_focus(world.camera(), 12.0),
                    base_fp,
                    "first-person yaw={deg} pitch={pitch} must not shift cascade anchor"
                );
            }
        }
        // Third-person orbit 360°: focus stays pinned at `target`.
        let target = Vec3::new(-10.0, 2.0, 42.0);
        world.look_orbit(target, 8.0, 0.0, 20.0);
        let base_tp = cascade_focus(world.camera(), 12.0);
        for deg in (0..360).step_by(15) {
            world.look_orbit(target, 8.0, deg as f32, 20.0);
            assert_eq!(
                cascade_focus(world.camera(), 12.0),
                base_tp,
                "third-person orbit yaw={deg} must not shift cascade anchor"
            );
        }
    }

    #[test]
    fn what_stands_before_a_camera_lies_on_the_nearest_map_however_far_it_looks() {
        let mut world = crate::world::World::new();
        let (near, light) = (12.0, Vec3::new(0.3, 0.8, -0.2).normalize());
        let reach = cascade_reach_for(0, near, 2048);
        for look in [3.0, 6.0, 10.0, 40.0, 400.0] {
            world.look_orbit(Vec3::new(5.0, 2.0, -9.0), look, 30.0, 12.0);
            let camera = world.camera();
            let (eye, ahead) = (camera.eye(), camera.target() - camera.eye());
            let focus = cascade_focus(camera, near);
            let up_sun = casters_up_sun(light, reach);
            let vp = cascade_view_proj(focus, light, reach, 2048, up_sun);
            for turn in [-60.0_f32, -30.0, 0.0, 30.0, 60.0] {
                for d in [0.5, 4.0, 8.0, 11.9] {
                    let way = glam::Quat::from_rotation_y(turn.to_radians()) * ahead.normalize();
                    let at = vp.project_point3(eye + way * d);
                    assert!(
                        at.x.abs() <= 1.0 && at.y.abs() <= 1.0 && (0.0..=1.0).contains(&at.z),
                        "looking {look} m ahead, {d} m off at {turn} degrees: {at}"
                    );
                }
            }
        }
    }

    #[test]
    fn cache_policy_hits_skips_and_handles_thrashing_and_walking() {
        let make_key = |vp0: u32, epoch: u64, casters: u64| StaticShadowKey {
            vp: [vp0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            epoch,
            voxel_epoch: 1,
            still_sway: true,
            casters,
        };
        let mut policy = CascadeCachePolicy::default();
        let mut cached: Option<StaticShadowKey> = None;
        let mut clean: Option<StaticShadowKey> = None;
        let mut step = |key: StaticShadowKey, worth: bool, has_dyn: bool| -> CacheAction {
            let act = policy.decide(1, key, worth, has_dyn, cached, clean);
            match act {
                CacheAction::Miss => {
                    cached = Some(key);
                    clean = (!has_dyn).then_some(key);
                }
                CacheAction::Hit => {
                    clean = (!has_dyn).then_some(key);
                }
                CacheAction::HitSkip => {}
                CacheAction::Plain => {
                    clean = None;
                }
            }
            act
        };

        // Stationary without dynamic casters: fill once on frame 0, then HitSkip forever.
        let k0 = make_key(1, 0, 100);
        assert_eq!(step(k0, true, false), CacheAction::Miss);
        assert_eq!(step(k0, true, false), CacheAction::HitSkip);
        assert_eq!(step(k0, true, false), CacheAction::HitSkip);

        // Dynamic caster enters -> Hit (copy + draw dynamic), then leaves -> Hit (copy clean once), then HitSkip.
        assert_eq!(step(k0, true, true), CacheAction::Hit);
        assert_eq!(step(k0, true, false), CacheAction::Hit);
        assert_eq!(step(k0, true, false), CacheAction::HitSkip);

        // Static entity starts moving (key changes) -> immediate Miss (zero ghost shadows!),
        // then stays Hit while the entity continues moving dynamically.
        let k_moved = make_key(1, 0, 101);
        assert_eq!(step(k_moved, true, true), CacheAction::Miss);
        assert_eq!(step(k_moved, true, true), CacheAction::Hit);
        assert_eq!(step(k_moved, true, true), CacheAction::Hit);

        // Supersonic thrashing (key changes every single draw): degrades to Plain after 1 draw.
        let mut thrash_policy = CascadeCachePolicy::default();
        let mut thrash_cached = None;
        assert_eq!(
            thrash_policy.decide(0, make_key(1, 0, 1), true, false, thrash_cached, None),
            CacheAction::Miss
        );
        thrash_cached = Some(make_key(1, 0, 1));
        for f in 2..10u32 {
            assert_eq!(
                thrash_policy.decide(0, make_key(f, 0, 1), true, false, thrash_cached, None),
                CacheAction::Plain
            );
        }
        // Once the camera stops at key 10, 2nd draw fills and 3rd hits!
        assert_eq!(
            thrash_policy.decide(0, make_key(10, 0, 1), true, false, thrash_cached, None),
            CacheAction::Plain
        );
        assert_eq!(
            thrash_policy.decide(0, make_key(10, 0, 1), true, false, thrash_cached, None),
            CacheAction::Miss
        );
        thrash_cached = Some(make_key(10, 0, 1));
        assert_eq!(
            thrash_policy.decide(
                0,
                make_key(10, 0, 1),
                true,
                false,
                thrash_cached,
                Some(make_key(10, 0, 1))
            ),
            CacheAction::HitSkip
        );

        // Not worth caching (e.g. zero static casters): always Plain.
        assert_eq!(step(k_moved, false, false), CacheAction::Plain);
    }

    #[test]
    fn walking_simulation_achieves_high_hit_rate_on_mid_and_far_cascades() {
        let light = Vec3::new(0.3, -1.0, 0.2).normalize();
        let radii = [12.0_f32, 40.0, 120.0, 1500.0];
        let every = [1_u32, 2, 2, 4];
        let mut drawn: [Option<DrawnCascade>; 4] = [None; 4];
        let mut policy = CascadeCachePolicy::default();
        let mut cached: [Option<StaticShadowKey>; 4] = [None; 4];
        let mut clean: [Option<StaticShadowKey>; 4] = [None; 4];
        let mut hits = [0u32; 4];
        let mut misses = [0u32; 4];

        // Walk 25 m over 300 frames (5 m/s at 60 FPS) while sweeping yaw 360°.
        for frame in 0..300u64 {
            let focus = Vec3::new(frame as f32 * (5.0 / 60.0), 1.7, 0.0);
            for i in 0..4 {
                if !cascade_due(
                    frame,
                    i,
                    every[i],
                    drawn[i].as_ref(),
                    light,
                    focus,
                    radii[i],
                ) {
                    continue;
                }
                let reach = cascade_reach_for(i, radii[i], 2048);
                let kept = drawn[i].filter(|l| cascade_holds_for(i, l, light, focus, radii[i]));
                let d = kept.unwrap_or_else(|| DrawnCascade {
                    vp: cascade_view_proj(focus, light, reach, 2048, casters_up_sun(light, reach)),
                    light,
                    focus,
                    radius: radii[i],
                });
                drawn[i] = Some(d);
                let key = StaticShadowKey {
                    vp: d.vp.to_cols_array().map(f32::to_bits),
                    epoch: 0,
                    voxel_epoch: 0,
                    still_sway: i >= 2,
                    casters: 42,
                };
                let has_dyn = i < 3;
                let act = policy.decide(i, key, true, has_dyn, cached[i], clean[i]);
                match act {
                    CacheAction::Hit | CacheAction::HitSkip => {
                        hits[i] += 1;
                        clean[i] = (!has_dyn).then_some(key);
                    }
                    CacheAction::Miss => {
                        misses[i] += 1;
                        cached[i] = Some(key);
                        clean[i] = (!has_dyn).then_some(key);
                    }
                    CacheAction::Plain => {
                        misses[i] += 1;
                        clean[i] = None;
                    }
                }
            }
        }
        // Cascade 0: 25 m / 1.2 m ≈ 21 re-centers out of 300 draws (>90% hit rate).
        // Cascades 1, 2, 3: >= 95% hit rate while walking!
        for i in 0..4 {
            let total = hits[i] + misses[i];
            let rate = hits[i] as f32 / total as f32;
            assert!(
                rate >= 0.90,
                "cascade {i} hit rate too low while walking: {rate:.2} ({}/{total})",
                hits[i]
            );
        }
        // Cascade 3 (1500 m) never re-centered during a 25 m walk: only 1 initial fill!
        assert_eq!(misses[3], 1);
    }

    #[test]
    fn texel_snap_is_stable_inside_one_texel() {
        let light = Vec3::Y;
        let radius = 40.0;
        let map_size = 1024;
        let texel = (2.0 * radius) / map_size as f32;
        let a = cascade_view_proj(Vec3::ZERO, light, radius, map_size, 0.0);
        let b = cascade_view_proj(
            Vec3::new(texel * 0.25, 0.0, 0.0),
            light,
            radius,
            map_size,
            0.0,
        );
        assert_eq!(a, b);
        let c = cascade_view_proj(
            Vec3::new(texel * 3.0, 0.0, 0.0),
            light,
            radius,
            map_size,
            0.0,
        );
        assert_ne!(a, c);
    }

    #[test]
    fn terrain_and_water_materials_do_not_cast() {
        assert!(!material_casts_shadow(Some(SurfaceMaterialRef::Terrain(
            MaterialId(1)
        ))));
        assert!(!material_casts_shadow(Some(SurfaceMaterialRef::Water(
            WaterMaterialId(1)
        ))));
        assert!(material_casts_shadow(None));
    }

    #[test]
    fn height_atlas_samples_a_known_contact_point() {
        let verts = 3;
        let step = 10.0;
        let mut heights = vec![0.0; verts * verts];
        heights[verts + 1] = 42.0;
        let grid = ContactGrid::new(GlobalXZ::ORIGIN, step, verts, heights).unwrap();
        let span = ChunkSpan::new(20.0).unwrap();
        let mut grids = HashMap::default();
        grids.insert(ChunkCoord::new(0, 0), Arc::new(grid));
        let snapshot = ContactSnapshot::new(span, grids);

        let mut pixels = vec![0.0; 1];
        fill_height_atlas(
            &mut pixels,
            1,
            [9.5, 9.5],
            1.0,
            RenderOrigin::default(),
            &snapshot,
        );
        assert!(
            (pixels[0] - 42.0).abs() < 1e-3,
            "expected 42.0 at the centre vertex, got {}",
            pixels[0]
        );
    }

    #[test]
    fn skinned_depth_shader_is_valid_wgsl() {
        assert!(SKINNED_DEPTH_WGSL.contains("fn vs_cutout"));
        assert!(SKINNED_DEPTH_WGSL.contains("fn fs_cutout"));
        crate::render::assert_valid_wgsl(&format!("{CASTER_VIEW_WGSL}{SKINNED_DEPTH_WGSL}"));
    }

    /// Runs a function of the scene's shader over numbers on the card:
    /// `call` answers for `x`.
    fn on_card(name: &str, call: &str, points: &[f32]) -> Vec<f32> {
        use wgpu::util::DeviceExt;
        let from = SHADOW_EVAL_WGSL.find(&format!("fn {name}(")).expect(name);
        let text = &SHADOW_EVAL_WGSL[from..];
        let text = &text[..text.find("\n}\n").expect("its end") + 3];
        let code = format!(
            "@group(0) @binding(0) var<storage, read_write> points: array<f32>;
            {text}
            @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
                let x = points[id.x];
                points[id.x] = {call};
            }}"
        );
        let adapter =
            pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default()))
                .expect("adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("device");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let inout = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(points),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: inout.as_entire_binding(),
            }],
        });
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: inout.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(points.len() as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&inout, 0, &back, 0, inout.size());
        queue.submit([encoder.finish()]);
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("mapped"));
        let _ = device.poll(wgpu::PollType::Wait);
        let answers = bytemuck::cast_slice(&back.slice(..).get_mapped_range()).to_vec();
        answers
    }

    /// The underside of a bush was a black hole with a hard edge: what a
    /// probe tells of a side turned away from the light lies below nothing,
    /// and was cut off there.
    #[test]
    #[ignore = "full"]
    fn a_side_turned_from_the_light_is_dim_and_never_black() {
        // Shares of the mean light, from far below nothing to twice as much.
        let shares: Vec<f32> = (-40..=80).map(|i| i as f32 * 0.025).collect();
        let mean = 0.4;
        let call = format!("gi_dim_side(vec3<f32>(x * {mean}), vec3<f32>({mean})).y / {mean}");
        let lit = on_card("gi_dim_side", &call, &shares);
        for (pair, s) in lit.windows(2).zip(&shares) {
            assert!(pair[0] >= 0.0999, "{} of the mean at {s}", pair[0]);
            let step = pair[1] - pair[0];
            assert!((-1e-5..0.0255).contains(&step), "a step of {step} at {s}");
        }
        for (got, s) in lit.iter().zip(&shares).filter(|(_, s)| **s > 0.301) {
            assert!((got - s).abs() < 1e-4, "{got} at {s}: a lit side changed");
        }
    }
}
