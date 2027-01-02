use crate::mesh::{GpuVertex, InstanceRaw};
use crate::render::gpu_kit as kit;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 3],
    pub ambient: f32,
    pub light_color: [f32; 3],
    /// Wind strength for swaying vegetation: 0 calm, 1 breeze, 2 storm.
    pub wind: f32,
    pub eye: [f32; 3],
    /// Seconds since start, for materials that animate.
    pub time: f32,
    pub haze_color: [f32; 3],
    /// Reciprocal metres; zero switches the haze off.
    pub haze_density: f32,
    /// Scale height of the air: every this many metres it thins by `1/e`.
    pub haze_height_m: f32,
    /// Altitude the air starts thinning from.
    pub haze_base_y: f32,
    /// Metres at which the torch contribution reaches zero.
    pub torch_radius_m: f32,
    pub torch_curve: f32,
    /// Viewer-carried point light (lantern / headlamp); rgb, alpha unused.
    /// Radius 0 switches it off.
    pub torch_color: [f32; 4],
    pub camera_right: [f32; 3],
    /// Strength of screen-space AO for this view; 0 where it does not apply.
    pub ao_strength: f32,
    pub camera_up: [f32; 3],
    /// 1 where the GI probes describe this view, 0 for views through portals.
    pub gi_strength: f32,
    /// Sky light from straight above, as a tint whose sky average is 1
    /// (the brightness itself is `ambient`).
    pub sky_up: [f32; 3],
    /// Scales sky reflections on glossy surfaces; 1 is physically balanced.
    pub env_strength: f32,
    pub sky_horizon: [f32; 3],
    /// Frame counter (mod 64) that shifts the LOD dither each frame, so
    /// temporal anti-aliasing averages it into a smooth fade.
    pub dither_frame: f32,
    /// Light bounced up from the ground, same scale as `sky_up`.
    pub sky_down: [f32; 3],
    /// 0 summer green, 0.5 early autumn, 1 full autumn colours.
    pub season: f32,
    /// Rain on surfaces: x wetness, y puddles, z rain falling now (rings on
    /// puddles), all 0..1; w how much the air scatters lamplight (1/m).
    pub weather: [f32; 4],
    /// Weathering ([`crate::world::Weathering`]): x edge wear, y cavity dirt,
    /// both 0..1; z the air's scatter for light shafts; w the texture LOD
    /// bias while TAA upscales (log2 of the render scale, else 0).
    pub weathering: [f32; 4],
    /// Extra sky light on the side facing the sun (rgb, same scale as
    /// `sky_up`; less on the side facing away); w the share of a doorway's
    /// far side drawn (portal openings only; 1 in every other slot).
    pub sky_side: [f32; 4],
    /// Physically based air ([`crate::atmosphere`]): the sun's light at the
    /// eye (rgb) and w 1 while it is on.
    pub atmo_sun: [f32; 4],
    /// Rayleigh scattering per metre at y = 0, times the distance scale
    /// (rgb); w the Mie scattering likewise.
    pub atmo_scatter: [f32; 4],
    /// The light of all higher scattering orders (rgb); w Mie's asymmetry g.
    pub atmo_ambient: [f32; 4],
    /// x Rayleigh and y Mie scale heights (m), z Mie extinction over its
    /// scattering; w is the current distance LOD bias.
    pub atmo_shape: [f32; 4],
    /// How grey the clouds make the air, as they do the sky
    /// ([`crate::sky::SkyWeather::grey`]): x the share, y the brightness.
    /// z is 1 on a globe without air, where the sun's light comes hard.
    pub atmo_grey: [f32; 4],
    /// Snow under the open sky ([`crate::snow_cover::SnowCover`]): the map's
    /// corner (x, z), points per metre, 1 while there is any; then its
    /// points, a byte each.
    pub snow_at: [f32; 4],
    pub snow_map: [[u32; 4]; 4],
    /// Leaves that hide what the camera looks at
    /// (`World::set_leaf_clearance`): xyz that point, w how many metres
    /// round the eye are cleared (0: no leaf goes).
    pub leaves_clear: [f32; 4],
    /// How the land curves ([`crate::land_curve::LandCurve::raw`]).
    pub land_curve: [f32; 4],
    /// The round place everything stands on ([`crate::round::Round::raw`]).
    pub round: [[f32; 4]; 2],
    /// Glow channels ([`crate::mesh::SurfaceMaterial::glow_channel`]):
    /// rgb is the channel's glow colour (r below 0: the surface's own
    /// colour), a its strength.
    pub glow: [[f32; 4]; crate::mesh::GLOW_CHANNELS],
    /// The lands set down in the world ([`crate::lands::raw`]).
    pub lands: crate::lands::LandsRaw,
    /// The fog that stands in banks ([`crate::local_fog::banks_raw`]).
    pub fog: crate::local_fog::BanksRaw,
}

const _: () = assert!(
    std::mem::size_of::<Uniforms>()
        == 512
            + 16 * crate::mesh::GLOW_CHANNELS
            + std::mem::size_of::<crate::lands::LandsRaw>()
            + std::mem::size_of::<crate::local_fog::BanksRaw>()
);

impl Uniforms {
    pub fn empty() -> Self {
        Self {
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            light_dir: [0.0, 1.0, 0.0],
            ambient: 0.2,
            light_color: [1.0, 1.0, 1.0],
            wind: 0.0,
            eye: [0.0, 0.0, 0.0],
            time: 0.0,
            haze_color: [1.0, 1.0, 1.0],
            haze_density: 0.0,
            haze_height_m: 1.0,
            haze_base_y: 0.0,
            torch_radius_m: 0.0,
            torch_curve: 2.0,
            torch_color: [0.0, 0.0, 0.0, 0.0],
            camera_right: [1.0, 0.0, 0.0],
            ao_strength: 0.0,
            camera_up: [0.0, 1.0, 0.0],
            gi_strength: 0.0,
            sky_up: [1.0, 1.0, 1.0],
            env_strength: 1.0,
            sky_horizon: [1.0, 1.0, 1.0],
            dither_frame: 0.0,
            sky_down: [1.0, 1.0, 1.0],
            season: 0.0,
            weather: [0.0; 4],
            weathering: [0.0; 4],
            sky_side: [0.0, 0.0, 0.0, 1.0],
            atmo_sun: [0.0; 4],
            atmo_scatter: [0.0; 4],
            atmo_ambient: [0.0; 4],
            atmo_shape: [8000.0, 1200.0, 1.1, 0.0],
            atmo_grey: [0.0; 4],
            snow_at: [0.0; 4],
            snow_map: [[0; 4]; 4],
            leaves_clear: [0.0; 4],
            land_curve: [0.0; 4],
            round: [[0.0; 4]; 2],
            glow: [[-1.0, 0.0, 0.0, 1.0]; crate::mesh::GLOW_CHANNELS],
            lands: [[0.0; 4]; 1 + 3 * crate::lands::MAX_LANDS],
            fog: [[0.0; 4]; 5],
        }
    }
}

/// The frame uniforms every shader on the scene bind group reads (surfaces,
/// particles).
///
/// One copy, because shaders drifting apart on the layout of a single
/// uniform buffer is a class of bug that only shows up as garbage on screen.
pub const SCENE_UNIFORMS_WGSL: &str = concat!(
    crate::land_curve::land_curve_wgsl!(),
    crate::round::round_wgsl!(),
    crate::lands::lands_wgsl!("u"),
    r#"
struct Lands {
    n: vec4<f32>,
    rows: array<vec4<f32>, 24>,
};

struct Uniforms {
    view_proj: mat4x4<f32>,
    light_dir: vec3<f32>,
    ambient: f32,
    light_color: vec3<f32>,
    wind: f32,
    eye: vec3<f32>,
    time: f32,
    haze_color: vec3<f32>,
    haze_density: f32,
    haze_height_m: f32,
    haze_base_y: f32,
    torch_radius_m: f32,
    torch_curve: f32,
    torch_color: vec4<f32>,
    camera_right: vec3<f32>,
    ao_strength: f32,
    camera_up: vec3<f32>,
    gi_strength: f32,
    sky_up: vec3<f32>,
    env_strength: f32,
    sky_horizon: vec3<f32>,
    dither_frame: f32,
    sky_down: vec3<f32>,
    season: f32,
    weather: vec4<f32>,
    weathering: vec4<f32>,
    sky_side: vec4<f32>,
    atmo_sun: vec4<f32>,
    atmo_scatter: vec4<f32>,
    atmo_ambient: vec4<f32>,
    atmo_shape: vec4<f32>,
    atmo_grey: vec4<f32>,
    snow_at: vec4<f32>,
    snow_map: array<vec4<u32>, 4>,
    leaves_clear: vec4<f32>,
    land_curve: vec4<f32>,
    round_at: vec4<f32>,
    round_axis: vec4<f32>,
    glow: array<vec4<f32>, 16>,
    lands: Lands,
    fog: array<vec4<f32>, 5>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

// How much of the sun a side takes that stands at cosine `ndl` to it: soft
// round the edge, as air and haze spread the light, and hard without air.
fn wrapped(ndl: f32) -> f32 {
    let wrap = ndl * 0.65 + 0.35;
    return mix(wrap * wrap, ndl, u.atmo_grey.z);
}

// Where a point of the world is on the screen. Everything that stands in the
// world goes through here, or it parts from the land where that curves.
fn on_screen(world: vec4<f32>) -> vec4<f32> {
    return u.view_proj * bent(world);
}

// Which way is up at a point, and how high it is: +Y and y, or what the
// round place says (crate::round).
fn up_at(world_p: vec3<f32>) -> vec3<f32> {
    let land = land_at(world_p);
    if land >= 0 {
        return round_up(world_p, u.lands.rows[land], u.lands.rows[land + 1]);
    }
    return round_up(world_p, u.round_at, u.round_axis);
}

fn height_of(world_p: vec3<f32>) -> f32 {
    let land = land_at(world_p);
    if land >= 0 {
        return round_altitude(world_p, u.lands.rows[land], u.lands.rows[land + 1]);
    }
    return round_altitude(world_p, u.round_at, u.round_axis);
}

// Its true place where the land curves (crate::land_curve).
fn bent(world: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(land_bend(world.xyz, u.eye, u.land_curve), world.w);
}

// Set by a mesh that stands outside the curve (World::set_outside_curve).
var<private> outside_curve: bool = false;

// Where a place on the flat land is seen from the eye.
fn seen_at(world_p: vec3<f32>) -> vec3<f32> {
    return select(land_bend(world_p, u.eye, u.land_curve), world_p, outside_curve);
}

// A direction of the world as one standing at a place of the flat land sees
// it, whose up has turned along with the land. Light and view go through here
// and meet the normals of the flat land.
fn from_there(dir: vec3<f32>, world_p: vec3<f32>) -> vec3<f32> {
    if u.land_curve.x == 0.0 || outside_curve {
        return dir;
    }
    return land_turn(dir, world_p, u.eye, u.land_curve);
}

// The way back: a direction worked out from the normals of the flat land.
fn from_here(dir: vec3<f32>, world_p: vec3<f32>) -> vec3<f32> {
    if u.land_curve.x == 0.0 || outside_curve {
        return dir;
    }
    return land_turn(dir, world_p, u.eye, -u.land_curve * vec4<f32>(1.0, 0.0, -1.0, 0.0));
}

fn sun_from(world_p: vec3<f32>) -> vec3<f32> {
    return from_there(normalize(u.light_dir), world_p);
}

fn to_eye_from(world_p: vec3<f32>) -> vec3<f32> {
    return from_there(normalize(u.eye - seen_at(world_p)), world_p);
}

// Timing trials (`ENGINE_GPU_TRIALS`, crate::render::gpu_profile): each leaves
// one piece of the shading out or does it another way, so the profiler's
// lines say what that piece costs. Off, the test is a constant and the
// compiler drops it with everything behind it.
const TRIALS: bool = false;
fn trial(id: u32) -> bool {
    return TRIALS && (u32(u.torch_color.w + 0.5) >> 17u) == id;
}
"#
);

/// Surface code every lit surface shader shares, after
/// [`SCENE_UNIFORMS_WGSL`]: debug shading, the sun and torch, the air.
pub const SCENE_WGSL: &str = r#"
// Debug shading (World::set_debug_shading): flags ride in torch_color.w.
fn dbg(bit: u32) -> bool {
    return (u32(u.torch_color.w + 0.5) & bit) != 0u;
}

fn not_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

// Sun plus sky lighting for a surface, with the frame's light and sky.
// `sun_diffuse` is the caller's diffuse shape for the sun (each surface keeps
// its own wrap), `vis` the sun shadow term.
fn shade_surface(
    base: vec3<f32>,
    n: vec3<f32>,
    world_p: vec3<f32>,
    roughness: f32,
    metallic: f32,
    vis: f32,
    sun_diffuse: f32,
    frag_xy: vec2<f32>,
) -> vec3<f32> {
    let ao_raw = screen_ao_sample(frag_xy, u.ao_strength);
    return shade_surface_ao(base, n, world_p, roughness, metallic, vis, sun_diffuse, 1.0, frag_xy, ao_raw);
}

// `shade_surface` with baked ambient occlusion (an occlusion map), which
// dims sky and probe light but not the sun.
fn shade_surface_occluded(
    base_in: vec3<f32>,
    n_in: vec3<f32>,
    world_p: vec3<f32>,
    roughness_in: f32,
    metallic_in: f32,
    vis: f32,
    sun_diffuse: f32,
    occlusion: f32,
    frag_xy: vec2<f32>,
) -> vec3<f32> {
    let ao_raw = screen_ao_sample(frag_xy, u.ao_strength);
    return shade_surface_ao(
        base_in,
        n_in,
        world_p,
        roughness_in,
        metallic_in,
        vis,
        sun_diffuse,
        occlusion,
        frag_xy,
        ao_raw,
    );
}

// Core shading using a pre-fetched `ao_raw` (raw AO, edge, contact shadow) so
// callers that also run `weather_surface` or a snow overlay fetch `ao_tex` once.
fn shade_surface_ao(
    base_in: vec3<f32>,
    n_in: vec3<f32>,
    world_p: vec3<f32>,
    roughness_in: f32,
    metallic_in: f32,
    vis: f32,
    sun_diffuse: f32,
    occlusion: f32,
    frag_xy: vec2<f32>,
    ao_raw: vec3<f32>,
) -> vec3<f32> {
    if trial(2u) {
        return base_in * (max(dot(n_in, u.light_dir), 0.0) + 0.2);
    }
    var ds: DecalSurface;
    if !trial(12u) {
        ds = apply_decals(world_p, n_in, base_in, roughness_in, metallic_in, u.eye);
    }
    if dbg(512u) || trial(12u) {
        ds.base = base_in;
        ds.n = n_in;
        ds.roughness = roughness_in;
        ds.metallic = metallic_in;
        ds.emit = vec3<f32>(0.0);
    }
    let base = ds.base;
    let n = ds.n;
    let roughness = ds.roughness;
    let metallic = ds.metallic;
    var light: SceneLight;
    here_up = up_at(world_p);
    light.dir = sun_from(world_p);
    light.color = u.light_color;
    light.ambient = u.ambient;
    light.sky_up = u.sky_up;
    light.sky_horizon = u.sky_horizon;
    light.sky_down = u.sky_down;
    light.sky_side = u.sky_side.rgb;
    light.env_strength = u.env_strength;
    light.ao = mix(1.0, ao_raw.x, u.ao_strength) * occlusion;
    if u.gi_strength > 0.0 && !dbg(1024u) && !trial(15u) {
        light.gi = gi_irradiance(world_p, n * own_side);
        light.gi.a *= u.gi_strength;
    } else {
        light.gi = vec4<f32>(0.0);
    }
    // Beyond the probes the light from below is the open ground's: none
    // of the sun's where the ground under the point lies in shade.
    if light.gi.a < 1.0 && u.round_at.w == 0.0 && n.y < 0.5 && land_at(world_p) < 0 {
        light.sky_down *= ground_light_from_below(world_p, light.dir);
    }
    let v = to_eye_from(world_p);
    if !trial(14u) {
        light.reflection = scene_reflection(world_p, n, v, roughness, base, metallic, frag_xy);
    }
    if dbg(128u) {
        light.reflection = vec4<f32>(0.0);
    }
    var lamps = vec3<f32>(0.0);
    if !trial(13u) {
        lamps = lamp_light(base, n, v, world_p, roughness, metallic);
    }
    if dbg(256u) {
        lamps = vec3<f32>(0.0);
    }
    let sun_vis = vis * ao_raw.z;
    return pbr_shade(base, n, v, light, roughness, metallic, sun_vis, sun_diffuse)
        + lamps + ds.emit;
}

// The sun's light on a surface of the scene.
fn surface_sun(world_p: vec3<f32>, n: vec3<f32>) -> f32 {
    if trial(9u) || trial(2u) {
        return 1.0;
    }
    return sun_visibility(world_p, n, u.eye);
}

// Light from the viewer's own lantern. A point light at the eye with a
// distance falloff that stays gentle near the holder and dies at `reach`:
//   1 - (d/reach)^2  clamped — quadratic near, linear tail, zero past reach.
// The 1/(1+d*d) term keeps a hand's-breadth wall from blowing out.
fn torch_light(world_p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if u.torch_radius_m <= 0.0 {
        return vec3<f32>(0.0);
    }
    let to_p = world_p - u.eye;
    let d = length(to_p);
    let reach = max(u.torch_radius_m, 0.5);
    let fall = pow(clamp(1.0 - d / reach, 0.0, 1.0), max(u.torch_curve, 0.05));
    // Surfaces facing away get only the wrap spill, never a hard black edge.
    let ndl = max(dot(n, -to_p / max(d, 1e-4)), 0.0);
    let wrap = ndl * 0.7 + 0.3;
    return u.torch_color.rgb * (2.2 * fall * wrap);
}
"#;

/// The air between the eye and a surface: haze, aerial perspective, light
/// shafts and the glow round lamps, all in [`haze`](self). Whatever is drawn
/// into the world ends with `haze(lit, world_p)`, or it stands out of the
/// mist as a dark speck. For every shader with [`SCENE_UNIFORMS_WGSL`] and
/// the shadows' declarations.
pub const AIR_WGSL: &str = r#"
// Fade a surface into the sky by how much air the view ray crossed.
//
// Without this the ground simply ends at the last chunk. Air thins with height,
// so the amount crossed is the integral of exp(-(y - base) / H) along the ray,
// which has a closed form: a summit looks out over tens of kilometres while the
// valley below it is milk within five. Taking the density at the midpoint
// instead — the obvious shortcut — all but switches the haze off as soon as the
// eye climbs a mountain, and the view from up there is the one that matters.
// The air along the view ray to `world_p`: `xyz` a point as far off as the
// sun and the sky light the air before `world_p`, `w` the metres of dark air
// under the land. All light in the open; all dark when both ends lie under
// the land (the far wall of a cave seen from inside it); with one end under
// it the light air ends, or begins, where the ray goes in or comes out. (Lit
// all the way, a city deep in the rock stood in bright fog with the sun's
// glow under its roof, seen from its gate, and the wall round the gate was a
// flat pale blue, seen from the city.) The lit stretch is measured from the
// eye whichever end it lies at: haze asks how much air there is, not where.
fn air_on_the_way(world_p: vec3<f32>) -> vec4<f32> {
    let eye_under = under_land_at(u.eye) > 0.5;
    let far_under = under_land_at(world_p) > 0.5;
    if !eye_under && !far_under {
        return vec4<f32>(world_p, 0.0);
    }
    let way = distance(u.eye, world_p);
    if eye_under && far_under {
        return vec4<f32>(u.eye, way);
    }
    // Where the ray crosses the land's skin, by halves.
    var a = 0.0;
    var b = 1.0;
    for (var i = 0; i < 6; i++) {
        let t = 0.5 * (a + b);
        if (under_land_at(mix(u.eye, world_p, t)) > 0.5) == eye_under {
            a = t;
        } else {
            b = t;
        }
    }
    let lit = select(b, 1.0 - b, eye_under);
    return vec4<f32>(mix(u.eye, world_p, lit), way * (1.0 - lit));
}

// The mist of a cave over `dark` metres of it (`World::set_under_land_light`).
fn under_land_mist(color: vec3<f32>, dark: f32) -> vec3<f32> {
    let thick = shadow.under_mist.w;
    if thick <= 0.0 || dark <= 0.0 {
        return color;
    }
    return mix(color, shadow.under_mist.rgb, 1.0 - exp(-thick * dark));
}

fn haze(color_in: vec3<f32>, world_p: vec3<f32>) -> vec3<f32> {
    var color = color_in;
    if trial(11u) || trial(2u) {
        return color;
    }
    let way = air_on_the_way(world_p);
    let day = way.xyz;
    // Seen from under the land the sun's shadows alone say where it shines
    // in: a shaft through a hole in the roof stands in dark air.
    let beams = select(day, world_p, under_land_at(u.eye) > 0.5);
    color = under_land_mist(color, way.w);
    if u.atmo_sun.w > 0.5 {
        color = air_perspective(color, day);
    }
    if u.haze_density <= 0.0 {
        if u.atmo_sun.w > 0.5 {
            return color + air_light(world_p) + shaft_light(beams);
        }
        return color;
    }
    return mix(color, u.haze_color, haze_share(day)) + air_light(world_p) + shaft_light(beams);
}

// Sun- or moonlight scattered toward the eye by the air in front of
// `world_p`: light shafts. The view ray's first SHAFT_MAX_M are marched
// through the sun's shadow cascades (one filtered tap per step, the steps
// jittered per pixel and frame so TAA smooths them into a gradient), so a
// tower or a tree in the light's way casts a shadow through the lit air.
// A short ray takes fewer steps: it holds less light, so each step still
// weighs no more than one of a long ray, and no grain shows.
// The phase is Henyey-Greenstein: the air glows most looking towards the
// light, which is where shafts show in the real world too.
fn shaft_light(world_p: vec3<f32>) -> vec3<f32> {
    let sigma = u.weathering.z;
    if sigma <= 0.0 || (shadow.flags & 1u) == 0u || trial(17u) {
        return vec3<f32>(0.0);
    }
    let ray = world_p - u.eye;
    let full = length(ray);
    if full < 1e-3 {
        return vec3<f32>(0.0);
    }
    let dir = ray / full;
    let len = min(full, SHAFT_MAX_M);
    let l = normalize(u.light_dir);
    let cos_t = dot(dir, l);
    let g = SHAFT_G;
    let phase = (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * cos_t, 1e-4), 1.5));
    let clip = u.view_proj * vec4<f32>(world_p, 1.0);
    let px = floor(clip.xy / max(clip.w, 1e-4) * vec2<f32>(960.0, 540.0));
    let jitter = fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))) + u.dither_frame * 0.618034);
    let steps = clamp(i32(ceil(len / SHAFT_STEP_M)), 2, SHAFT_STEPS);
    var lit = 0.0;
    for (var k = 0; k < steps; k++) {
        let t = len * (f32(k) + jitter) / f32(steps);
        lit += shaft_visibility(u.eye + dir * t, t);
    }
    if lit <= 0.0 {
        return vec3<f32>(0.0);
    }
    // A cloud's shadow is far wider than the shafts' reach: one look.
    lit *= cloud_light(u.eye + dir * len * 0.5);
    return u.light_color * (sigma * phase * len * lit / f32(steps));
}

// One filtered compare in the cascade that covers a point `d` metres away
// (no blending between cascades: the march's jitter hides the seams).
fn shaft_visibility(p: vec3<f32>, d: f32) -> f32 {
    let ends = shadow.cascade_end.xyz;
    if ends.z > 0.0 && d >= ends.z {
        return 1.0;
    }
    var layer = 2;
    if d < ends.x {
        layer = 0;
    } else if d < ends.y {
        layer = 1;
    }
    shadow_seen = true;
    let clip = on_cascade(layer, p);
    shadow_seen = outside_curve;
    let ndc = clip.xyz / max(clip.w, 1e-6);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    if uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map, shadow_samp, uv, layer, ndc.z);
}

// How far along the view ray the air is marched for shafts (m), the most
// steps and how far apart they are on a ray too short for all of them (m),
// and the forward bias of the scattering (0 even, towards 1 all forward).
const SHAFT_MAX_M: f32 = 80.0;
const SHAFT_STEPS: i32 = 12;
const SHAFT_STEP_M: f32 = 2.5;
const SHAFT_G: f32 = 0.6;

// Lamplight scattered toward the eye by the air between it and `world_p`
// (haze, fog, rain), from the frame's most important lamps: the glow round a
// torch in the rain. Each lamp's light along the ray, falling off with the
// inverse square, integrates to an angle (Sun et al. 2005, without the
// extinction): radiance = sigma / (4 pi) * I * (atan(b / h) - atan(a / h)) / h,
// h the ray's closest distance to the lamp, a and b the ray's ends from
// there, clipped to the lamp's reach. A spotlight's cone
// is taken at the closest point; its shadow at points along the ray, so a
// lamp behind a wall lights no air in front of it and a figure in front of
// a torch casts a shaft of shadow into the glow.
fn air_light(world_p: vec3<f32>) -> vec3<f32> {
    return floor_air_light(world_p) + lamp_air_light(world_p);
}

// The glow of the air over a glowing floor (`World::set_floor_glow`): it thins
// upward as the floor's light does, so the way through it has a closed form.
fn floor_air_light(world_p: vec3<f32>) -> vec3<f32> {
    let rise = shadow.floor_glow.w;
    if rise <= 0.0 {
        return vec3<f32>(0.0);
    }
    // The part of the view ray that lies over the floor.
    let ray = world_p - u.eye;
    let off = u.eye.xz - shadow.floor_at.xz;
    let a = max(dot(ray.xz, ray.xz), 1e-6);
    let b = dot(off, ray.xz) / a;
    let inside = b * b - (dot(off, off) - shadow.floor_at.w * shadow.floor_at.w) / a;
    if inside <= 0.0 {
        return vec3<f32>(0.0);
    }
    let enter = clamp(-b - sqrt(inside), 0.0, 1.0);
    let leave = clamp(-b + sqrt(inside), 0.0, 1.0);
    let up = (u.eye.y + ray.y * vec2<f32>(enter, leave) - shadow.floor_at.y) / rise;
    let least = max(min(up.x, up.y), 0.0);
    let most = max(max(up.x, up.y), 0.0);
    var mean = exp(-0.5 * (least + most));
    if most - least > 0.01 {
        mean = (exp(-least) - exp(-most)) / (most - least);
    }
    return shadow.floor_air.rgb * mean * length(ray) * (leave - enter);
}

fn lamp_air_light(world_p: vec3<f32>) -> vec3<f32> {
    let sigma = u.weather.w;
    if sigma <= 0.0 || shadow.air_lamps == 0u {
        return vec3<f32>(0.0);
    }
    let ray = world_p - u.eye;
    let len = length(ray);
    if len < 1e-3 {
        return vec3<f32>(0.0);
    }
    let dir = ray / len;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < shadow.air_lamps; i++) {
        let lamp = lamps[i];
        let reach = lamp.pos_range.w;
        let to = lamp.pos_range.xyz - u.eye;
        let t0 = dot(to, dir);
        let h2 = max(dot(to, to) - t0 * t0, AIR_BULB_M * AIR_BULB_M);
        if h2 >= reach * reach {
            continue;
        }
        let h = sqrt(h2);
        let half = sqrt(reach * reach - h2);
        let ta = max(0.0, t0 - half);
        let tb = min(len, t0 + half);
        if tb <= ta {
            continue;
        }
        let near = u.eye + dir * clamp(t0, ta, tb);
        // The cone and the windowed reach, at the closest point (the
        // inverse square itself is in the integral).
        let falloff = lamp_falloff(lamp, near, 0.0);
        let d2 = max(dot(lamp.pos_range.xyz - near, lamp.pos_range.xyz - near), 1e-4);
        var shape = falloff.w * (d2 + 0.25);
        if shape <= 1e-4 {
            continue;
        }
        let qa = atan((ta - t0) / h);
        let qb = atan((tb - t0) / h);
        if lamp.color.w >= 0.0 {
            // Shadowed lamps: the integral is even in the angle seen from
            // the lamp, so points spread evenly in that angle weigh the same.
            // A ray that turns past the lamp by less takes fewer of them; the
            // last one weighs what is left, so no line shows where one more
            // comes in.
            let parts = (qb - qa) / AIR_SHADOW_STEP;
            var lit = 0.0;
            // Counted in whole numbers: where a ray is no number, a loop that
            // ends when `left` is no longer above 0 may never end. A compiler
            // may turn that question round, and some drivers' do.
            let points = clamp(i32(ceil(parts)), 0, AIR_SHADOW_MOST);
            for (var k = 0; k < points; k++) {
                let left = parts - f32(k);
                let part = min(left, 1.0);
                let q = qa + (parts - left + 0.5 * part) * AIR_SHADOW_STEP;
                let at = u.eye + dir * (t0 + h * tan(q));
                lit += part * lamp_visibility_tap(lamp.color.w, lamp.extra.y > 0.5, lamp.pos_range.xyz, at);
            }
            shape *= lit / parts;
        }
        let angle = qb - qa;
        sum += lamp.color.rgb * (shape * angle / h);
    }
    return sum * (sigma / (4.0 * PI));
}

// The glowing part of a lamp, which caps the glow right next to it (m).
const AIR_BULB_M: f32 = 0.12;
// The angle, seen from a shadowed lamp, between the points of a view ray where
// its shadow is read: six of them for a ray that passes from end to end.
const AIR_SHADOW_STEP: f32 = PI / 6.0;
// The most points of one ray (six, and one for what rounding leaves).
const AIR_SHADOW_MOST: i32 = 7;
"#;

/// Physically based sun and sky lighting, independent of any uniform layout.
///
/// Sun: GGX specular with Smith visibility and Schlick Fresnel, next to the
/// caller's diffuse shape. Sky: a three-colour dome (zenith, horizon, ground
/// bounce) for diffuse light and, sharpened by roughness, for reflections, so
/// shaded sides pick up blue from above and warm bounce from below and glossy
/// or metal surfaces reflect the sky instead of going black.
/// Aerial perspective from the physically based atmosphere: the scene
/// shader's, shared with passes that draw lit air (local fog).
pub const AIR_PERSPECTIVE_WGSL: &str = r#"
// Air depth from the eye to `world_p` for air thinning every `h` metres
// with height (y = 0 is sea level): metres of air at ground density.
fn air_column(h: f32, y0: f32, y1: f32, d: f32) -> f32 {
    let a0 = exp(-max(y0, 0.0) / h);
    let a1 = exp(-max(y1, 0.0) / h);
    let rise = y1 - y0;
    if abs(rise) > 1.0 {
        return d * h * (a0 - a1) / rise;
    }
    return d * a0;
}

// Aerial perspective from the physically based atmosphere
// (crate::atmosphere): the scene fades by the air's transmittance and
// gains the light the air scatters toward the eye: sunlight through the
// Rayleigh and Mie phase functions (bluish away from the sun, a warm glow
// toward it) plus the higher orders as an even glow. Single scattering with
// the sun's light taken at the eye (Hoffman and Preetham 2002, with the
// air thinning by height).
fn air_perspective(color: vec3<f32>, world_p: vec3<f32>) -> vec3<f32> {
    let at = seen_at(world_p);
    let ray = at - u.eye;
    let d = length(ray);
    if d < 1e-3 {
        return color;
    }
    let dir = ray / d;
    let m_r = air_column(u.atmo_shape.x, u.eye.y, at.y, d);
    let m_m = air_column(u.atmo_shape.y, u.eye.y, at.y, d);
    let tau_r = u.atmo_scatter.rgb * m_r;
    let s_m = u.atmo_scatter.w * m_m;
    let tau = tau_r + vec3<f32>(s_m * u.atmo_shape.z);
    let trans = exp(-tau);
    let c = dot(dir, normalize(u.light_dir));
    let p_r = 3.0 / (16.0 * PI) * (1.0 + c * c);
    let g = u.atmo_ambient.w;
    let p_m = (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5));
    let share = (vec3<f32>(1.0) - trans) / max(tau, vec3<f32>(1e-6));
    // Radiance times pi, the engine's unit (see crate::atmosphere).
    let sun = (tau_r * p_r + vec3<f32>(s_m * p_m)) * share * u.atmo_sun.rgb * PI
        * air_cloud_light(world_p, d, dir);
    let ms = (tau_r + vec3<f32>(s_m)) * share * u.atmo_ambient.rgb;
    // Under a closed sky the air greys as the sky does (sky_pipeline.rs), else
    // the sea ends in a bright white line before it.
    let air = sun + ms;
    let lum = dot(air, vec3<f32>(0.2126, 0.7152, 0.0722));
    return color * trans + mix(air, vec3<f32>(lum * u.atmo_grey.y), u.atmo_grey.x);
}

// How much of what stands at `world_p` the haze hides: 0 none .. 1 all.
fn haze_share(world_p: vec3<f32>) -> f32 {
    let at = seen_at(world_p);
    if u.haze_density <= 0.0 {
        return 0.0;
    }
    let d = distance(u.eye, at);
    let h = max(u.haze_height_m, 1.0);
    let eye_y = height_of(u.eye);
    let to = height_of(at);
    let a0 = exp(-max(eye_y - u.haze_base_y, 0.0) / h);
    let a1 = exp(-max(to - u.haze_base_y, 0.0) / h);
    let rise = to - eye_y;
    var air = d * a0;
    if abs(rise) > 1.0 {
        air = d * h * (a0 - a1) / rise;
    }
    let optical = air * u.haze_density;
    return clamp(1.0 - exp(-optical * optical), 0.0, 1.0);
}

// The colour `color` (not premultiplied) of something airy at `world_p`,
// smoke or fog, seen through the atmosphere and the haze before it. Without
// the atmosphere a column of smoke stood black in the sky where the hill
// under it had long faded away. Close by there is no air to speak of.
// A fog that stands in banks hides it too: these are drawn over the fog.
fn through_air(color: vec3<f32>, world_p: vec3<f32>) -> vec3<f32> {
    let hidden = banks_hide(world_p);
    let c = through_haze(color, world_p);
    if hidden <= 0.0 {
        return c;
    }
    return mix(c, banks_colour(), hidden);
}

// The wide shapes of a fog's banks, -1 to 1: LocalFog::bank_noise.
fn fog_bank_noise(at: vec2<f32>, way: vec2<f32>, size: f32, seed: u32) -> f32 {
    let b = (at - way) / size;
    let small = vec2<f32>(b.x * 0.8 - b.y * 0.6, b.x * 0.6 + b.y * 0.8) - way * 0.5 / size;
    return value_noise(b, seed) * 0.65 + value_noise(small * 2.3, seed ^ 77u) * 0.35;
}

// How much of the fog stands `up` metres over its bottom: banks with torn
// tops, and lanes between them. `shape`: clear, lane, height, foot (see
// FogBanks); `torn`: the patches there, about -0.5 to 0.5.
fn fog_banks(shape: vec4<f32>, noise: f32, up: f32, torn: f32) -> f32 {
    let edge = (shape.x - 0.5) * 1.1;
    let bank = smoothstep(edge - 0.04, edge + 0.14, noise + torn * 0.3);
    let top = shape.w + shape.z * (0.45 + 0.55 * bank + torn * 0.5);
    return mix(shape.y, 1.0, bank) * smoothstep(0.0, shape.z * 0.3, top - up);
}

// Sunlight in a wall of fog goes from drop to drop until it comes from
// everywhere and has lost most of its colour: that is what makes it white.
fn banks_white() -> vec3<f32> {
    let grey = vec3<f32>(dot(u.light_color, vec3<f32>(0.2126, 0.7152, 0.0722)));
    return (1.0 - u.ambient) * mix(grey, u.light_color, 0.3) * 0.5
        * smoothstep(-0.02, 0.2, normalize(u.light_dir).y);
}
fn banks_sky() -> vec3<f32> {
    return u.ambient * (u.sky_up * 0.6 + u.sky_down * 0.4) * 1.2;
}
fn banks_colour() -> vec3<f32> {
    return u.fog[4].rgb * (banks_white() * 0.8 + banks_sky());
}

// How much of what stands at `world_p` the banks before it hide, 0 to 1.
fn banks_hide(world_p: vec3<f32>) -> f32 {
    let size = u.fog[0].w;
    if size <= 0.0 {
        return 0.0;
    }
    var lost = 0.0;
    let ray = world_p - u.eye;
    for (var i = 0; i < 8; i++) {
        let p = u.eye + ray * ((f32(i) + 0.5) / 8.0);
        let q = p - u.fog[0].xyz;
        if all(abs(q) < u.fog[1].xyz) {
            let noise = fog_bank_noise(p.xz, u.fog[2].xy, size, bitcast<u32>(u.fog[2].z));
            lost += fog_banks(u.fog[3], noise, q.y + u.fog[1].y, 0.0);
        }
    }
    return 1.0 - exp(-lost * u.fog[1].w * length(ray) / 8.0);
}

fn through_haze(color: vec3<f32>, world_p: vec3<f32>) -> vec3<f32> {
    var c = color;
    if u.atmo_sun.w > 0.5 && distance(u.eye, world_p) > 30.0 {
        c = air_perspective(c, world_p);
    }
    return mix(c, u.haze_color, haze_share(world_p));
}

// The share of the sun the air between the eye and `world_p` gets past the
// clouds (1 without cloud shadows, see cloud_light): where the air lies in
// a cloud's shadow it scatters no sunlight, so looking towards the sun
// rays fan out from the gaps and the hazy distance is dappled like the
// land. The first AIR_CLOUD_REACH_M are sampled, jittered per pixel and
// frame so TAA smooths the steps. A step every AIR_CLOUD_STEP_M at the
// most, up to AIR_CLOUD_STEPS: the cloud shadow map's texels are about
// 16 m (cloud_shadow::MAP_EXTENT_M / MAP_SIZE), so a near pixel's short stretch
// of air reads the same few texels however often it is sampled.
fn air_cloud_light(world_p: vec3<f32>, d: f32, dir: vec3<f32>) -> f32 {
    if shadow.cloud2.x <= 0.0 || trial(10u) {
        return 1.0;
    }
    let len = min(d, AIR_CLOUD_REACH_M);
    let clip = u.view_proj * vec4<f32>(world_p, 1.0);
    let px = floor(clip.xy / max(clip.w, 1e-4) * vec2<f32>(960.0, 540.0));
    let jitter = fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))) + u.dither_frame * 0.618034);
    let steps = clamp(i32(ceil(len / AIR_CLOUD_STEP_M)), 1, AIR_CLOUD_STEPS);
    var sum = 0.0;
    for (var k = 0; k < steps; k++) {
        let t = len * (f32(k) + jitter) / f32(steps);
        sum += cloud_light_in_air(u.eye + dir * t);
    }
    return sum / f32(steps);
}

const AIR_CLOUD_REACH_M: f32 = 12000.0;
const AIR_CLOUD_STEPS: i32 = 8;
const AIR_CLOUD_STEP_M: f32 = 32.0;
"#;

pub const LIGHTING_WGSL: &str = r#"
// The half vector between a light and the eye. When they point exactly
// opposite ways the sum is zero and normalize() gives NaN; then this is zero
// (no highlight) instead.
fn safe_half(l: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let s = l + v;
    return s * inverseSqrt(max(dot(s, s), 1e-12));
}
// A unit normal from one that may be zero (a model vertex without a normal,
// or two that cancel between vertices): normalize() of zero is NaN, which
// would spread from that pixel. Zero becomes straight up.
fn safe_normal(n: vec3<f32>) -> vec3<f32> {
    let d = dot(n, n);
    if !(d > 1e-12 && d < 1e30) { return vec3<f32>(0.0, 1.0, 0.0); }
    return n * inverseSqrt(d);
}
const PI: f32 = 3.14159265;
// Brightest a sun highlight gets (times the sun's colour); see pbr_shade.
const SUN_SPEC_MAX: f32 = 120.0;
// Brightest colour the half-float scene image is given.
const HDR_MAX: f32 = 60000.0;

// A colour fit to store in the scene image: NaN or infinite (tested on the
// bits) becomes black, and nothing is brighter than HDR_MAX, which a half
// float would store as infinity. Every pass that writes lit colour ends
// with this: reflections and probes read the image back, so one broken
// pixel would otherwise spread.
fn hdr_safe(c: vec3<f32>) -> vec3<f32> {
    let e = bitcast<vec3<u32>>(c) & vec3<u32>(0x7f800000u);
    if any(e == vec3<u32>(0x7f800000u)) {
        return vec3<f32>(0.0);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(HDR_MAX));
}

struct SceneLight {
    dir: vec3<f32>,
    color: vec3<f32>,
    ambient: f32,
    sky_up: vec3<f32>,
    sky_horizon: vec3<f32>,
    // Extra sky light toward the sun's side (less away from it); zero
    // unless the atmosphere is on.
    sky_side: vec3<f32>,
    sky_down: vec3<f32>,
    env_strength: f32,
    // Screen-space ambient occlusion, 1 = open sky. Sky light only.
    ao: f32,
    // Probe light (rgb, same units as sky_irradiance * ambient) and how much
    // of it to use (a); see gi_irradiance.
    gi: vec4<f32>,
    // Reflected light from screen-space reflections and reflection probes
    // (rgb) and how much it replaces the sky's (a); see scene_reflection.
    reflection: vec4<f32>,
};

// Which way is up where the light falls. A shader that draws on a round
// place says so before it shades; for the others up is +Y.
var<private> here_up: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);

// How much of its own side a surface is lit from, of the light from all
// round. A wall is lit from the side it faces alone (1). A thin leaf lets
// light through, so its shaded side gets some of what falls on the other
// (less than 1): the top of a crown gives a little and its underside takes it.
var<private> own_side: f32 = 1.0;

// Cosine-weighted sky light arriving at a surface facing `n`.
fn sky_irradiance(n: vec3<f32>, light: SceneLight) -> vec3<f32> {
    let t = clamp(dot(n, here_up) * 0.5 + 0.5, 0.0, 1.0);
    let s = 1.0 - t;
    return light.sky_down * (s * s) + light.sky_horizon * (2.0 * s * t) + light.sky_up * (t * t)
        + sky_toward_sun(n, light);
}

// The sun's side of the sky is brighter (and warmer): surfaces facing it
// get more sky light, those facing away less.
fn sky_toward_sun(n: vec3<f32>, light: SceneLight) -> vec3<f32> {
    let flat = vec2<f32>(light.dir.x, light.dir.z);
    let len = length(flat);
    if len < 1e-4 {
        return vec3<f32>(0.0);
    }
    return light.sky_side * dot(n.xz, flat / len);
}

// Sky seen along `dir`, blurred toward the irradiance as roughness grows.
fn sky_radiance(dir: vec3<f32>, roughness: f32, light: SceneLight) -> vec3<f32> {
    let y = clamp(dot(dir, here_up), -1.0, 1.0);
    var sharp = mix(light.sky_horizon, light.sky_up, sqrt(max(y, 0.0)));
    if y < 0.0 {
        sharp = mix(light.sky_horizon, light.sky_down, sqrt(-y));
    }
    sharp = max(sharp + sky_toward_sun(dir, light) * 2.0, vec3<f32>(0.0));
    return mix(sharp, sky_irradiance(dir, light), roughness * roughness);
}

// How light behaves in the surface being shaded beyond plain PBR: skin, hair,
// cloth. A shader sets it before shading (the skinned characters' does, from
// their material); private globals start at zero, so every other surface is
// plain. One place for all three, so the sun, sky and every lamp agree.
struct SurfaceLook {
    // Skin: how far each colour channel's light wraps past the shadow line
    // (rgb, red furthest: light scattered under the skin comes out red), and
    // light through thin parts lit from behind, ears and nostrils (a).
    scatter: vec4<f32>,
    // Cloth: sheen colour (rgb) and its roughness (a), the soft glow velvet,
    // wool and cotton show at grazing angles. Black: none.
    sheen: vec4<f32>,
    // Hair: the strands' direction in the world (xyz, zero: no strands) and
    // the strength of their highlights (w).
    strand: vec4<f32>,
    // Hair: deterministic cross-strand tangent shift from card UV so specular
    // lobes break up into individual fibres instead of one flat stripe.
    strand_shift: f32,
    // Multiplies the sun's diffuse for skin's wrap the way the caller's
    // `sun_diffuse` does (characters keep their full-strength sun); 0 is 1.
    sun_boost: f32,
    // Eyes: gain on the wet cornea's reflections (sun, lamps, sky); 0 is 1.
    coat: f32,
    // 1 on an animated character: a lamp that lights its carrier evenly
    // (Lamp::even_on_carrier) does so on such a surface near the carrier.
    character: f32,
};
var<private> look: SurfaceLook;

// Light that wraps past the shadow line in skin, per channel: an
// energy-normalised wrap less plain Lambert, so the lit side is unchanged and
// the terminator turns soft and warm. Zero for every other surface.
fn look_wrap(nl: f32) -> vec3<f32> {
    let w = look.scatter.rgb;
    if max(w.r, max(w.g, w.b)) <= 0.0 {
        return vec3<f32>(0.0);
    }
    let wrapped = clamp((vec3<f32>(nl) + w) / ((vec3<f32>(1.0) + w) * (vec3<f32>(1.0) + w)), vec3<f32>(0.0), vec3<f32>(1.0));
    return max(wrapped - vec3<f32>(max(nl, 0.0)), vec3<f32>(0.0));
}

// Skin lit from behind: light through ears, nostrils and fingers, strongest
// looking into the light along the silhouette. Tinted like the scatter.
fn look_through(base: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    if look.scatter.a <= 0.0 {
        return vec3<f32>(0.0);
    }
    // Only from behind (the light on the far side of the skin from the eye),
    // and only along the silhouette, where the skin is thin enough.
    let back = pow(clamp(dot(v, -l), 0.0, 1.0), 3.0);
    let rim = 1.0 - max(dot(n, v), 0.0);
    let tint = look.scatter.rgb / max(look.scatter.r, 1e-3);
    return base * tint * (look.scatter.a * back * rim * rim);
}

// Cloth sheen from one light (Charlie distribution, Neubelt visibility), in
// the same units as the specular term: radiance per unit of light colour.
fn look_sheen(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, nl: f32) -> vec3<f32> {
    if look.sheen.a <= 0.0 || nl <= 0.0 {
        return vec3<f32>(0.0);
    }
    let a = max(look.sheen.a * look.sheen.a, 0.005);
    let h = safe_half(l, v);
    let nh = max(dot(n, h), 0.0);
    let sin2 = max(1.0 - nh * nh, 0.0078125);
    let d = (2.0 + 1.0 / a) * pow(sin2, 0.5 / a) / (2.0 * PI);
    let nv = max(dot(n, v), 1e-4);
    let vis = 1.0 / (4.0 * (nl + nv - nl * nv));
    return min(look.sheen.rgb * (d * vis * nl * PI), vec3<f32>(SUN_SPEC_MAX));
}

// Hair highlights from one light (Kajiya-Kay along the strand, two lobes as
// Scheuermann's: a white one shifted toward the root, a longer one in the
// hair's own colour toward the tip, broken up across fibres by `strand_shift`,
// plus soft backlit transmission along the silhouette), in the specular term's
// units. Zero whenever `look.strand.w <= 0`.
fn look_strands(base: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let t = look.strand.xyz;
    if dot(t, t) < 0.25 || look.strand.w <= 0.0 {
        return vec3<f32>(0.0);
    }
    let h = safe_half(l, v);
    let shift = look.strand_shift;
    let t1 = normalize(t + n * (0.08 + shift));
    let t2 = normalize(t + n * (-0.16 + shift * 1.3));
    let th1 = dot(t1, h);
    let th2 = dot(t2, h);
    let s1 = pow(sqrt(max(1.0 - th1 * th1, 0.0)), 110.0);
    let s2 = pow(sqrt(max(1.0 - th2 * th2, 0.0)), 26.0);
    // Cards face every way: light from behind the head still reaches the
    // strands on top, so fade on the wrapped facing, not plain n.l.
    let facing = smoothstep(-0.2, 0.4, dot(n, l));
    let lobes = (vec3<f32>(s1 * 0.14) + base * (s2 * 0.38)) * facing;
    // Soft backlit transmission / rim glow through thin sunlit strands.
    let back = smoothstep(0.15, 0.95, dot(-l, v));
    let rim = 1.0 - max(dot(n, v), 0.0);
    let transmit = base * (back * back * (0.14 + 0.36 * rim * rim));
    return (lobes + transmit) * look.strand.w;
}

fn pbr_shade(
    base: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    light: SceneLight,
    roughness_in: f32,
    metallic_in: f32,
    vis: f32,
    sun_diffuse: f32,
) -> vec3<f32> {
    let roughness = clamp(roughness_in, 0.045, 1.0);
    let metallic = clamp(metallic_in, 0.0, 1.0);
    let diffuse_color = base * (1.0 - metallic);
    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let nv = max(dot(n, v), 1e-4);
    let sun = light.color * vis * (1.0 - light.ambient);

    // Sun specular. Radiance from the sun's irradiance E = PI * light.color,
    // matching the unnormalised diffuse term below.
    var spec = vec3<f32>(0.0);
    let nl = dot(n, light.dir);
    if nl > 0.0 {
        let h = safe_half(light.dir, v);
        let nh = max(dot(n, h), 0.0);
        let lh = max(dot(light.dir, h), 0.0);
        let a = roughness * roughness;
        let a2 = a * a;
        let d_den = nh * nh * (a2 - 1.0) + 1.0;
        let d = a2 / (PI * d_den * d_den);
        let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
        let g = (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
        let f = f0 + (vec3<f32>(1.0) - f0) * pow(max(1.0 - lh, 0.0), 5.0);
        // The sun is a disc, not a point, so its mirror image has a finite
        // brightness. Without the cap, chrome seen from above (normal, sun
        // and eye lined up) blew past half-float range: white glare
        // speckled with NaN black.
        spec = min(d * g * f / (4.0 * nv) * PI, vec3<f32>(SUN_SPEC_MAX));
    }
    let coat = select(look.coat, 1.0, look.coat <= 0.0);
    spec *= coat;
    // Hair cards carry anisotropic Kajiya-Kay lobes; damping the flat isotropic
    // GGX lobe avoids plastic rectangular glare on card quads. Untouched for
    // non-hair materials (`look.strand.w == 0`).
    let strand_w = clamp(look.strand.w, 0.0, 1.0);
    if strand_w > 0.0 {
        spec *= 1.0 - strand_w * 0.65;
    }
    // The caller's sun diffuse is already soft (characters wrap it), so skin
    // only moves its colour at the shadow line toward red, at the same
    // brightness, rather than adding light there (lamps add it: see lamp_light).
    let boost = select(look.sun_boost, 1.0, look.sun_boost <= 0.0);
    let sw = look_wrap(nl);
    let warm = (sw - vec3<f32>(dot(sw, vec3<f32>(0.2126, 0.7152, 0.0722)))) * boost;
    let sun_rgb = max(vec3<f32>(sun_diffuse) + warm, vec3<f32>(0.0));
    let direct = diffuse_color * sun_rgb * sun + spec * sun
        + look_through(base, n, v, light.dir) * sun
        + (look_sheen(n, v, light.dir, nl) + look_strands(base, n, v, light.dir)) * sun;

    // Sky light. Pre-integrated GGX reflectance (Karis' analytic fit of the
    // split-sum lookup), so rough surfaces do not pick up a grazing sheen.
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let rr = roughness * c0 + c1;
    let a004 = min(rr.x * rr.x, exp2(-9.28 * nv)) * rr.x + rr.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + rr.zw;
    let fr = f0 * ab.x + vec3<f32>(ab.y);
    let r = reflect(-v, n);
    // Open-sky light, replaced by the probes' where they cover the point:
    // they know about walls, roofs and caves, and carry light bounced off
    // nearby surfaces. Reflections dim by the same amount the sky is hidden.
    let open_sky = sky_irradiance(n * own_side, light) * light.ambient;
    var sky_e = open_sky;
    var reflect_scale = light.ambient;
    if light.gi.a > 0.0 {
        sky_e = mix(open_sky, light.gi.rgb, light.gi.a);
        let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
        let seen = clamp(dot(sky_e, lum) / max(dot(open_sky, lum), 1e-4), 0.0, 1.0);
        reflect_scale = light.ambient * seen;
    }
    var env_rad = sky_radiance(r, roughness, light) * reflect_scale;
    if light.reflection.a > 0.0 {
        env_rad = mix(env_rad, light.reflection.rgb, light.reflection.a);
    }
    var env_spec = fr * env_rad * light.env_strength * coat;
    let env_diffuse = diffuse_color * sky_e * (vec3<f32>(1.0) - fr);
    // Sheen in sky light: a soft rim (a fit of the sheen's directional albedo).
    let env_sheen = look.sheen.rgb * sky_e * select(0.0, 0.1 + 0.35 * pow(1.0 - nv, 3.0), look.sheen.a > 0.0);
    if strand_w > 0.0 {
        env_spec *= 1.0 - strand_w * 0.55;
        let t = look.strand.xyz;
        if dot(t, t) >= 0.25 {
            // Subtle sky/hemisphere anisotropic sheen so shaded hair stays silky.
            let sky_dir = normalize(vec3<f32>(0.0, 1.0, 0.0) + n * 0.35);
            let h_sky = safe_half(sky_dir, v);
            let t_sky = normalize(t + n * (0.08 + look.strand_shift));
            let th_sky = dot(t_sky, h_sky);
            let lobe_sky = pow(sqrt(max(1.0 - th_sky * th_sky, 0.0)), 18.0);
            let env_strand = mix(base, vec3<f32>(1.0), 0.25) * sky_e * (lobe_sky * 0.32 * strand_w);
            return direct + (env_diffuse + env_spec + env_sheen + env_strand) * light.ao;
        }
    }
    return direct + (env_diffuse + env_spec + env_sheen) * light.ao;
}
"#;

/// Vegetation wind (shared by the scene and shadow shaders): sways a vertex
/// in its instance's own space. `w` is the sway weight (0 root, 1 twig tip),
/// `flutter` 1 for leaves, `seed` a per-tuft random for the flutter phase.
/// Port of AssetGenerator's `vegWind`.
pub(crate) const VEG_WIND_WGSL: &str = r#"
fn veg_wind(p: vec3<f32>, n: vec3<f32>, w: f32, flutter: f32, seed: f32,
        model: mat4x4<f32>, t: f32, strength: f32) -> vec3<f32> {
    let org = model[3].xyz;
    let ph = dot(org.xz, vec2<f32>(0.137, 0.213));
    let dir_w = vec3<f32>(0.9216, 0.0, 0.3871);
    let sc = max(1e-3, length(model[0].xyz));
    // The world wind direction in the instance's space (any yaw, uniform scale).
    let dir = vec3<f32>(dot(model[0].xyz, dir_w), dot(model[1].xyz, dir_w), dot(model[2].xyz, dir_w)) / sc;
    let gust = 0.55 + 0.45 * sin(t * 0.37 + ph * 0.5) * sin(t * 0.23 + ph * 0.9 + 1.3);
    let s = strength * (0.35 + gust);
    let w2 = w * w;
    let sway = 0.55 + 0.45 * sin(t * 1.05 + ph);
    var off = dir * (s * w2 * 0.42 * sway);
    let bp = ph * 3.0 + dot(p, vec3<f32>(0.45, 0.31, 0.38));
    let osc = vec3<f32>(sin(t * 2.1 + bp), 0.35 * sin(t * 2.7 + bp * 1.3), sin(t * 1.8 + bp * 0.8 + 1.7));
    off += osc * (s * w2 * w * 0.13);
    off += n * (sin(t * 9.0 + seed * 40.0 + bp * 2.0) * flutter * s * w * 0.05);
    off.y -= dot(off.xz, off.xz) * 0.12;
    return p + off;
}

// What grows under water (`Mesh::sway_in_current`): `reach` is how far this
// point swings, metres. The surge of the waves above carries it to and fro,
// and a slower bend runs up its length after it.
fn current_sway(p: vec3<f32>, reach: f32, seed: f32, model: mat4x4<f32>, t: f32) -> vec3<f32> {
    let ph = dot(model[3].xz, vec2<f32>(0.171, 0.113)) + seed * 1.9;
    let surge_w = vec3<f32>(0.94, 0.0, 0.34);
    let across_w = vec3<f32>(-0.34, 0.0, 0.94);
    let sc = max(1e-3, length(model[0].xyz));
    let surge = (vec4<f32>(surge_w, 0.0) * model).xyz / sc;
    let across = (vec4<f32>(across_w, 0.0) * model).xyz / sc;
    let to_and_fro = 0.62 * sin(t * 0.9 + ph - p.y * 0.5) + 0.3 * sin(t * 0.41 + ph * 1.7 - p.y * 0.8);
    let bend = 0.3 * sin(t * 1.27 + ph * 2.3 - p.y * 2.6);
    var off = (surge * to_and_fro + across * bend) * reach;
    off.y -= dot(off.xz, off.xz) * 0.35;
    return p + off;
}
"#;

const SCENE_NOISE_WGSL: &str = r#"
@group(0) @binding(25) var gnoise_tex: texture_3d<f32>;
@group(0) @binding(26) var gnoise_smp: sampler;

// Value noise from the repeating 64^3 lattice texture: one hardware trilinear
// fetch instead of eight hashes. Four independent channels (.r scalar, .gba 3D).
fn gvalue4(p: vec3<f32>) -> vec4<f32> {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let c = i - 64.0 * floor(i / 64.0);
    return textureSampleLevel(gnoise_tex, gnoise_smp, (c + u + 0.5) / 64.0, 0.0);
}
"#;

pub fn scene_shader_prefix() -> String {
    super::gpu_profile::with_trials(format!(
        "{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}",
        crate::mesh::INSTANCE_MODEL_WGSL,
        super::shadow::element_dead_wgsl(0, 15),
        super::surface_rows::wgsl(0, 28),
        VEG_WIND_WGSL,
        crate::lod::LOD_DITHER_WGSL,
        LIGHTING_WGSL,
        SCENE_UNIFORMS_WGSL,
        SCENE_WGSL,
        AIR_WGSL,
        AIR_PERSPECTIVE_WGSL,
        super::shadow::SHADOW_UNIFORMS_WGSL,
        super::shadow::SCENE_SHADOW_WGSL,
        SCENE_NOISE_WGSL,
        super::shadow::SHADOW_EVAL_WGSL,
        super::lights::LAMP_EVAL_WGSL,
        super::reflect::reflect_wgsl(),
        super::decals::decal_wgsl(0, 20, 24, 17, false),
    ))
}

/// What a custom material function gets and gives back (see
/// `crate::custom_material`). The part between the markers is replaced by
/// the game's own code in a custom material's shader.
pub(crate) const MATERIAL_HOOK_WGSL: &str = r#"
// Set to 1 in a custom material's pipelines.
override CUSTOM_MATERIAL: f32 = 0.0;

struct MaterialIn {
    world_pos: vec3<f32>,
    seen_pos: vec3<f32>,
    object_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    uv: vec2<f32>,
    time: f32,
    params: array<vec4<f32>, 4>,
};

struct MaterialOut {
    color: vec4<f32>,
    normal: vec3<f32>,
    roughness: f32,
    metallic: f32,
    emission: vec3<f32>,
    soft: f32,
};
"#;

/// The stand-in when no custom material is set: changes nothing.
pub(crate) const MATERIAL_STUB_WGSL: &str = r#"
fn custom_params() -> array<vec4<f32>, 4> {
    return array<vec4<f32>, 4>();
}
fn custom_material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    return base;
}
"#;

/// The lit mesh shader, with `custom` as the material code (the stub when
/// `None`). Custom code defines `fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut`.
pub(crate) fn lit_shader_source(custom: Option<&str>) -> String {
    let vertex = if custom.is_some_and(|s| s.starts_with(crate::custom_material::MOVING_SHEET)) {
        "fn material_position(p: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, c: vec4<f32>, t: f32) -> vec3<f32> { return p + vertex_offset(p,n,uv,c,t); }"
    } else {
        "fn material_position(p: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, c: vec4<f32>, t: f32) -> vec3<f32> { return p; }"
    };
    let hook = match custom {
        None => MATERIAL_STUB_WGSL.to_owned(),
        Some(code) => format!(
            "struct CustomParams {{ p: array<vec4<f32>, 4> }}\n\
             @group(2) @binding(0) var<uniform> custom_material_params: CustomParams;\n\
             fn custom_params() -> array<vec4<f32>, 4> {{ return custom_material_params.p; }}\n\
             fn custom_material(m: MaterialIn, base: MaterialOut) -> MaterialOut {{ return material(m, base); }}\n\
             {CUSTOM_CODE_MARK}\n{code}\n"
        ),
    };
    format!(
        "{}{MATERIAL_HOOK_WGSL}{vertex}\n{hook}{}{}{}{SHADER}{}",
        scene_shader_prefix(),
        super::snow_wgsl::snow_wgsl("u", "value3"),
        super::ground_store::numbers_wgsl(),
        super::ground_paint::ground_paint_wgsl(),
        super::material::material_wgsl(1)
    )
}

/// The line before a game's material code in [`lit_shader_source`]: error
/// lines are counted from here.
pub(crate) const CUSTOM_CODE_MARK: &str = "// ---- custom material code ----";

const SHADER: &str = r#"
@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var albedo_sampler: sampler;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    // The instance's model matrix, top three rows (InstanceRaw).
    @location(6) r0: vec4<f32>,
    @location(7) r1: vec4<f32>,
    @location(8) r2: vec4<f32>,
    @location(10) tint: vec4<f32>,
    // Its row in the table of surfaces, and what stands in for the row's
    // surface2 in vegetation (crate::mesh::GpuVertex).
    @location(4) surface_row: u32,
    @location(5) vary: vec4<f32>,
    @location(14) element: u32,
    // 1: stands outside the land's curve (InstanceRaw::outside_curve).
    @location(9) outside: u32,
};

// Voxel ground has one surface per instance (VoxelInstance).
struct VoxelVsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(6) r0: vec4<f32>,
    @location(7) r1: vec4<f32>,
    @location(8) r2: vec4<f32>,
    @location(10) tint: vec4<f32>,
    @location(4) surface: vec4<f32>,
    @location(5) surface2: vec4<f32>,
    @location(11) surface3: vec4<f32>,
    @location(12) surface4: vec4<f32>,
    @location(13) surface5: vec4<f32>,
    @location(14) element: u32,
};

// A vertex of either kind with its surface, as scene_vertex draws it.
struct SceneVertex {
    position: vec3<f32>,
    normal: vec3<f32>,
    color: vec4<f32>,
    uv: vec2<f32>,
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    m3: vec4<f32>,
    tint: vec4<f32>,
    surface: vec4<f32>,
    surface2: vec4<f32>,
    surface3: vec4<f32>,
    surface4: vec4<f32>,
    surface5: vec4<f32>,
    element: u32,
    material: u32,
    outside: u32,
};

struct VsOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world_n: vec3<f32>,
    @location(1) color: vec4<f32>,
    // Where the point is, seen from the eye: the place in the world is
    // `seen_p + u.eye`. Take differences between pixels (dpdx, dpdy) of this
    // and never of the place in the world. A few kilometres from the world's
    // middle that is known to half a millimetre or a whole one only, about
    // the size of a pixel close by, and slopes worked out of it are noise.
    @location(2) seen_p: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) surface: vec4<f32>,
    @location(5) surface2: vec4<f32>,
    // Object-space position scaled to world size, and the object's x and y
    // axes in world space: triplanar texturing that moves with the mesh.
    @location(6) obj_p: vec3<f32>,
    @location(7) @interpolate(flat) obj_x: vec4<f32>, // w carries the missing Z scale
    @location(8) @interpolate(flat) obj_y: vec4<f32>, // w is 1 outside the land's curve
    @location(11) surface3: vec4<f32>,
    @location(12) surface4: vec4<f32>,
    @location(13) surface5: vec4<f32>,
    // Instance tint alpha: below 0 it is a LOD cross-fade code (crate::lod).
    @location(14) @interpolate(flat) lod_fade: f32,
    // The vertex's glow channel: colour (r < 0: the surface's own) and strength.
    @location(15) @interpolate(flat) glow: vec4<f32>,
};

fn hash31(p: vec3<f32>) -> f32 {
    let q = fract(p * 0.1031);
    let r = q + dot(q, q.yzx + 33.33);
    return fract((r.x + r.y) * r.z);
}

fn value3(p: vec3<f32>) -> f32 {
    return gvalue4(p).r;
}

fn fbm3(p: vec3<f32>, gain: f32) -> f32 {
    var q = p;
    var amplitude = 0.5;
    var total = 0.0;
    for (var octave = 0; octave < 4; octave++) {
        total += value3(q) * amplitude;
        q = q * 2.03 + vec3<f32>(17.1, 9.4, 3.7);
        amplitude *= gain;
    }
    return total / 0.5;
}

// Three independent hashes per cell (used for lichen rosette and rain ring placement).
fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn value3v(p: vec3<f32>) -> vec3<f32> {
    return gvalue4(p).gba;
}

// fbm3-like noise that stops at octaves finer than the pixel (`foot`: pixel
// size in noise units). Skipped octaves add their mean, so the brightness
// matches; distant surfaces then cost one or two octaves instead of four.
fn fbm3_lod(p: vec3<f32>, gain: f32, foot: f32) -> f32 {
    var q = p;
    var amplitude = 0.5;
    var total = 0.0;
    var freq = 1.0;
    for (var octave = 0; octave < 4; octave++) {
        let keep = 1.0 - smoothstep(0.25, 0.5, freq * foot);
        if keep <= 0.0 {
            total += 0.5 * amplitude * (1.0 - pow(gain, f32(4 - octave))) / (1.0 - gain);
            break;
        }
        total += mix(0.5, value3(q), keep) * amplitude;
        q = q * 2.03 + vec3<f32>(17.1, 9.4, 3.7);
        amplitude *= gain;
        freq *= 2.03;
    }
    return total / 0.5;
}

fn fbm3v_lod(p: vec3<f32>, gain: f32, foot: f32) -> vec3<f32> {
    var q = p;
    var amplitude = 0.5;
    var total = vec3<f32>(0.0);
    var freq = 1.0;
    for (var octave = 0; octave < 4; octave++) {
        let keep = 1.0 - smoothstep(0.25, 0.5, freq * foot);
        if keep <= 0.0 {
            total += vec3<f32>(0.5 * amplitude * (1.0 - pow(gain, f32(4 - octave))) / (1.0 - gain));
            break;
        }
        total += mix(vec3<f32>(0.5), value3v(q), keep) * amplitude;
        q = q * 2.03 + vec3<f32>(17.1, 9.4, 3.7);
        amplitude *= gain;
        freq *= 2.03;
    }
    return total / 0.5;
}

fn ridged3(p: vec3<f32>, gain: f32) -> f32 {
    let ridge = 1.0 - abs(fbm3(p, gain) * 2.0 - 1.0);
    return ridge * ridge;
}

// Signed, energy-weighted detail in the spirit of Musgrave fBm.
fn musgrave3(p: vec3<f32>, gain: f32, lacunarity: f32) -> f32 {
    var q = p;
    var amplitude = 1.0;
    var total = 0.0;
    var weight = 0.0;
    for (var octave = 0; octave < 5; octave++) {
        total += (value3(q) * 2.0 - 1.0) * amplitude;
        weight += amplitude;
        amplitude *= gain;
        q = q * lacunarity + vec3<f32>(7.1, 13.7, 3.9);
    }
    return total / max(weight, 0.001);
}

fn rotate2(p: vec2<f32>, angle: f32) -> vec2<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec2<f32>(c * p.x + s * p.y, -s * p.x + c * p.y);
}

fn sand_gradient(x: f32, offset: f32) -> f32 {
    let repeated = abs(fract(x / 6.2831855 + offset - 0.25) - 0.5) * 2.0;
    let peaked = clamp(repeated * repeated * (-1.0 + 2.0 * repeated), 0.0, 1.0);
    let smoothed = repeated * repeated * (3.0 - 2.0 * repeated);
    return mix(smoothed, peaked, 0.15);
}

fn sand_layer(p: vec2<f32>, seed: f32) -> f32 {
    var q = rotate2(p, 3.1415927 / 18.0);
    q.y += (fbm3(vec3<f32>(q * 18.0, seed), 0.5) - 0.5) * 0.05;
    let first = sand_gradient(q.y * 80.0, 0.0);
    q = rotate2(p, -3.1415927 / 20.0);
    q.y += (fbm3(vec3<f32>(q * 12.0, seed + 7.0), 0.5) - 0.5) * 0.05;
    let second = sand_gradient(q.y * 80.0, 0.5);
    q = rotate2(p, 3.1415927 / 4.0);
    let blend = dot(sin(q * 12.0 - cos(q.yx * 12.0)), vec2<f32>(0.25)) + 0.5;
    return 1.0 - (1.0 - first * (1.0 - blend)) * (1.0 - second * blend);
}


fn dirt_profile(p: vec3<f32>, seed: f32, gain: f32) -> vec3<f32> {
    let broad = fbm3(p * 0.24 + vec3<f32>(seed, 3.0, 11.0), gain);
    let clumps = ridged3(p * 0.9 + vec3<f32>(5.0, seed, 17.0), gain);
    let grit = musgrave3(p * 5.5 + vec3<f32>(seed * 0.7, 23.0, 2.0), 0.54, 2.35);
    let organic = smoothstep(0.48, 0.73, broad + clumps * 0.22);
    return vec3<f32>(organic, clumps, grit);
}

fn grass_profile(p: vec3<f32>, seed: f32, gain: f32) -> vec3<f32> {
    let cell = floor(p.xz * 1.8);
    let jitter = vec2<f32>(
        hash31(vec3<f32>(cell, seed)),
        hash31(vec3<f32>(cell + vec2<f32>(31.0, 17.0), seed + 7.0)));
    let local = fract(p.xz * 1.8) - 0.5 - (jitter - vec2<f32>(0.5)) * 0.22;
    let blade_axis = normalize(vec2<f32>(
        hash31(vec3<f32>(cell + 11.0, seed + 13.0)),
        hash31(vec3<f32>(cell + 23.0, seed + 29.0))) * 2.0 - 1.0);
    let along = dot(local, blade_axis);
    let across = abs(dot(local, vec2<f32>(-blade_axis.y, blade_axis.x)));
    let blade = smoothstep(0.34, 0.0, across) * smoothstep(0.46, 0.0, abs(along));
    let patch_noise = fbm3(p * 0.32 + vec3<f32>(seed, 41.0, 9.0), gain);
    let fine = musgrave3(p * 6.0 + vec3<f32>(seed * 0.4, 7.0, 19.0), 0.52, 2.25);
    return vec3<f32>(blade, patch_noise, fine);
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let row = surface_rows[v.surface_row];
    let surface3 = half4(row.surface34.xy);
    let surface2 = select(row.surface2, v.vary, surface3.w > 7.5 && surface3.w < 11.5);
    let material = 0u;
    let model = instance_model(v.r0, v.r1, v.r2);
    let tint = select(v.tint, vec4<f32>(1.0, 1.0, 1.0, v.tint.a), row.surface5.w != 0u);
    return scene_vertex(SceneVertex(v.position, v.normal, v.color, v.uv,
        model[0], model[1], model[2], model[3], tint, row.surface, surface2, surface3,
        half4(row.surface34.zw), half4(row.surface5.xy),
        v.element | (row.surface5.z << 28u), material, v.outside));
}

// The height field always faces up, exposed stone never has a negative
// edit weight. Only FarFoliage::pack uses both signs. Restore the normal
// before interpolation and use four spare terrain varyings for the
// premultiplied leaf colour and cover. Both depth and colour call this.
@vertex
fn vs_voxel(i: VoxelVsIn) -> VsOut {
    let model = instance_model(i.r0, i.r1, i.r2);
    var v = SceneVertex(i.position, i.normal, i.color, i.uv,
        model[0], model[1], model[2], model[3], i.tint, i.surface, i.surface2, i.surface3,
        i.surface4, i.surface5, i.element, 0u, 0u);
    var leaves = vec4<f32>(0.0);
    var stands = 0.0;
    if v.normal.y < 0.0 && v.uv.y < 0.0 {
        let rgb = u32(round(-v.normal.y * 32767.0));
        let fields = u32(round(-v.uv.y * 32767.0));
        let c = vec3<f32>(vec3<u32>(rgb, rgb >> 5u, rgb >> 10u) & vec3<u32>(31u)) / 31.0;
        var tone = c * c;
        let cover = f32((fields >> 5u) & 15u) / 15.0;
        // `height_code` in stream/foliage.rs.
        let k = f32((fields >> 9u) & 31u);
        let height = k * k / 16.0;
        let at = v.m3.xyz + v.position;
        // Blend on the ground plane so high viewpoints and skirt
        // vertices see the same transition. Individual crown heights
        // must never move its start or adjacent samples form spikes.
        // (Land set down at a tilt has no ground plane of the world's.)
        let level = v.m1.y > 0.9999;
        let d = select(distance((model * vec4<f32>(v.position, 1.0)).xyz, u.eye), distance(at.xz, u.eye.xz), level);
        let end = clamp(900.0 * u.atmo_shape.w, 440.0, 1200.0);
        let wood = smoothstep(end * 0.46, end * 0.96, d);
        // Low plants carry on from where the wide ground map ends, seen at a
        // slant as they are there (far_growth).
        let meadow = smoothstep(SWARD_MAP_FROM, SWARD_MAP_TO, d);
        let sight = abs(u.eye.y - at.y) / max(length(u.eye - at), 1.0);
        let amount = select(sward_hides(cover, sight) * meadow, cover * wood, height > 0.0);
        tone *= select(PLANTS_MATCH, 1.0, height > 0.0);
        if (fields & 16384u) != 0u {
            let gold = vec3<f32>(0.43, 0.145, 0.023);
            tone = mix(tone, gold, clamp(u.season, 0.0, 1.0));
        }
        leaves = vec4<f32>(tone * amount, amount);
        stands = height * amount;
        // Keep the terrain intact at close range. At the horizon the
        // colour stays while the projected height becomes negligible.
        let relief = smoothstep(max(365.0, end * 0.69), max(540.0, end), d) * (1.0 - smoothstep(1800.0, 3500.0, d));
        v.position.y += height * cover * relief;
        v.normal.y = sqrt(max(0.0, 1.0 - dot(v.normal.xz, v.normal.xz)));
        // (Under 0 for full green too: FarTileMesh::from_land.)
        v.uv.y = min(f32(fields & 31u) / 31.0 - 1.0, -1.0 / 32767.0);
    }
    var out = scene_vertex(v);
    out.uv.x = leaves.a;
    out.surface.z = leaves.r;
    out.obj_p.y = leaves.g;
    out.color.a = leaves.b;
    // How high the wood stands (premultiplied as well), for its crowns: in the
    // fraction of the surface's kind, for `surface3.xyz` is the soil's colour.
    out.surface3.w = round(out.surface3.w) + stands / 150.0;
    return out;
}

fn scene_vertex(v: SceneVertex) -> VsOut {
    var out: VsOut;
    if element_dead(v.element) && !dbg(2u) {
        // A broken element: every corner outside the view, so nothing draws.
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    var local = material_position(v.position, v.normal, v.uv, v.color, u.time);
    if v.surface3.w > 7.5 && v.surface3.w < 10.5 {
        let flutter = select(0.0, 1.0, v.surface3.w < 8.5);
        local = veg_wind(local, v.normal, v.surface2.x, flutter, v.surface2.y, model, u.time, u.wind);
    }
    let in_current = v.surface3.w > 10.5 && v.surface3.w < 11.5;
    if in_current {
        local = current_sway(local, v.surface2.x, v.surface2.y, model, u.time);
    }
    let world = model * vec4<f32>(local, 1.0);
    if v.outside != 0u {
        out.clip = u.view_proj * world;
    } else {
        out.clip = on_screen(world);
    }
    // Assume uniform scale for normals (friendly default).
    out.world_n = normalize((model * vec4<f32>(v.normal, 0.0)).xyz);
    out.color = v.color * vec4<f32>(v.tint.rgb, select(v.tint.a, 1.0, v.tint.a < 0.0));
    out.lod_fade = v.tint.a;
    out.seen_p = world.xyz - u.eye;
    out.uv = v.uv;
    // A plant in the current keeps its texture where it grew.
    out.obj_p = select(local, v.position, in_current) * vec3<f32>(length(v.m0.xyz), length(v.m1.xyz), length(v.m2.xyz));
    out.obj_x = vec4<f32>(v.m0.xyz, length(v.m2.xyz));
    out.obj_y = vec4<f32>(v.m1.xyz, f32(v.outside));
    out.surface = v.surface;
    out.surface2 = v.surface2;
    out.surface3 = v.surface3;
    if in_current {
        // Past its movement it is a prop like any other, but thin: below
        // zero here says that light comes through it.
        out.surface2 = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        out.surface3.w = 0.0;
    }
    out.surface4 = v.surface4;
    out.surface5 = v.surface5;
    out.glow = u.glow[v.element >> 28u];
    return out;
}

// ---- Vegetation (crate::vegetation): leaf cards, bark, plain far wood and cores ----
// surface2 = (wind weight, per-tuft random, crown occlusion, far part kind),
// surface3.xyz = linear autumn (or bloom) colour, surface4.w = turns in autumn
// (1) or wears the colour all year (2 + share of the tufts),
// surface.w = leaf translucency.
const VEG_ATLAS: vec2<f32> = vec2<f32>(2048.0, 8192.0);
const VEG_LEAF_V: f32 = 0.75;
const VEG_LEAF_ROWS: f32 = 12.0;
const TUFT_TILT: f32 = 0.55;
// A leaf turns back about half of the light it gets and lets a third through,
// so of the light from all round it shows some of what falls on either side.
// At a translucency of 1: how much of the difference between its two sides is
// gone (own_side), and how much more light there is of the two together.
const LEAF_LETS_THROUGH: f32 = 0.6;
const LEAF_FROM_BOTH_SIDES: f32 = 0.35;

// How far a leaf's own tilt turns the crown's normal.
const LEAF_RELIEF: f32 = 1.1;
const VEG_ALPHA_TEST: f32 = 0.45;
// How much a leaf's alpha gains per mip level, so thin sprays don't vanish.
const VEG_MIP_GAIN: f32 = 0.1;
// Half a level finer than the screen asks for, so a crown's outline stays
// ragged with leaves some way off instead of closing into smooth lumps.
const VEG_BIAS: f32 = -0.5;

fn veg_noise(x: vec3<f32>) -> f32 {
    return gvalue4(x).r;
}

// How much of a leaf is left between the eye and what it follows
// (World::set_leaf_clearance): all round the eye the leaves go, and from
// there along a cone that narrows to a third at that point. What grows
// beside or behind it stays.
fn veg_out_of_sight_line(world_p: vec3<f32>) -> f32 {
    let clear_m = u.leaves_clear.w;
    if clear_m <= 0.0 {
        return 1.0;
    }
    let line = u.leaves_clear.xyz - u.eye;
    let along = dot(world_p - u.eye, line) / max(dot(line, line), 1e-4);
    let off = distance(world_p, u.eye + line * clamp(along, 0.0, 1.0));
    let r = clear_m * mix(1.0, 0.35, clamp(along, 0.0, 1.0));
    return max(smoothstep(r * 0.55, r, off), smoothstep(0.8, 0.95, along));
}

// Leaf colour (rgb) and coverage 0..1 (a) for alpha-to-coverage: the atlas
// alpha (boosted in small mips so thin leaves don't vanish), faded where a
// card is seen edge-on, cut at the alpha test with a one-pixel soft edge.
fn veg_leaf_coverage(uv: vec2<f32>, seen_p: vec3<f32>) -> vec4<f32> {
    let tex = textureSampleBias(albedo_tex, albedo_sampler, uv, VEG_BIAS);
    let dx = dpdx(uv * VEG_ATLAS);
    let dy = dpdy(uv * VEG_ATLAS);
    let lod = max(0.0, 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-8)));
    let a = clamp(tex.a * (1.0 + max(lod - 1.0, 0.0) * VEG_MIP_GAIN), 0.0, 1.0);
    let face_n = normalize(cross(dpdx(seen_p), dpdy(seen_p)));
    let edge_on = abs(dot(face_n, normalize(seen_p)));
    let alpha = a * (smoothstep(0.04, 0.32, edge_on) * 0.55 + 0.45);
    let cov = clamp((alpha - VEG_ALPHA_TEST) / max(fwidth(alpha), 1e-4) + 0.5, 0.0, 1.0);
    return vec4<f32>(tex.rgb, cov * veg_out_of_sight_line(seen_p + u.eye));
}

// The relief of the leaves in a card's own plane, as a turn of the normal:
// every leaf of a spray hangs its own way. Seen from the back the picture's
// relief is the other way round.
fn veg_leaf_relief(uv: vec2<f32>, seen_p: vec3<f32>) -> vec3<f32> {
    let t = textureSample(normal_tex, albedo_sampler, uv).xy * 2.0 - 1.0;
    let dp1 = dpdx(seen_p);
    let dp2 = dpdy(seen_p);
    let duv1 = dpdx(uv * VEG_ATLAS);
    let duv2 = dpdy(uv * VEG_ATLAS);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    let across = (dp1 * duv2.y - dp2 * duv1.y) * sign(det);
    let down = (dp2 * duv1.x - dp1 * duv2.x) * sign(det);
    let l = max(length(across), length(down));
    if l < 1e-12 {
        return vec3<f32>(0.0);
    }
    let turned = (across * t.x - down * t.y) / l;
    // Mirrored on the screen: we look at the card's back.
    let front = dot(cross(across, down), seen_p) > 0.0;
    return select(-turned, turned, front);
}

fn veg_far_noise(world_p: vec3<f32>) -> f32 {
    return veg_noise(world_p * 2.2) * 0.6 + veg_noise(world_p * 5.1) * 0.4;
}

// A plain core of foliage (a hedge's) dissolves towards its silhouette, so
// a smooth form reads as a ragged one.
fn veg_far_cut(in: VsOut) -> bool {
    let world_p = in.seen_p + u.eye;
    if in.surface2.w > 0.6 && veg_out_of_sight_line(world_p) < veg_far_noise(world_p) {
        return true;
    }
    if in.surface2.w < 0.75 {
        return false;
    }
    let edge = 1.0 - abs(dot(normalize(in.world_n), normalize(-in.seen_p)));
    return edge * edge * 1.25 > veg_far_noise(world_p) + 0.12;
}

// The inside of a hedge, seen between its leaf cards: more leaves, lying in
// shade. A light and dark from the middle of the hazel picture, laid over the
// core along the axis it faces and mirrored so it repeats without a seam. It
// fades out where the picture would blur into its neighbours. Only for meshes
// that carry the leaf sheet (kind 0.7).
fn veg_inner_leaves(p: vec3<f32>, n: vec3<f32>, seen_p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> f32 {
    let show = 1.0 - smoothstep(18.0, 34.0, length(seen_p));
    if show <= 0.0 {
        return 1.0;
    }
    let a = abs(n);
    let up = a.y > max(a.x, a.z);
    let side = a.x > a.z;
    let q = select(select(p.xy, p.zy, side), p.xz, up);
    let qx = select(select(dx.xy, dx.zy, side), dx.xz, up);
    let qy = select(select(dy.xy, dy.zy, side), dy.xz, up);
    // Hazel stands in column 2, row 4 of the leaf cells; half a metre a turn.
    let cell = vec2<f32>(1.0 / 4.0, VEG_LEAF_V / VEG_LEAF_ROWS);
    let turn = 1.0 - abs(fract(q) * 2.0 - 1.0);
    let at = (vec2<f32>(2.0, 4.0) + 0.16 + turn * 0.68) * cell;
    let k = cell * 1.36;
    let tex = textureSampleGrad(albedo_tex, albedo_sampler, at, qx * k, qy * k);
    let light = dot(tex.rgb, vec3<f32>(0.3, 0.59, 0.11)) / 0.14;
    return mix(1.0, mix(0.3, clamp(light, 0.3, 2.2), tex.a), show);
}

// Sun shining through the leaves towards the eye. Light that crossed a leaf
// is the leaf's colour twice over (deeper, more saturated: the glow of a
// backlit crown), strongest on the outer leaves, with a wider soft lobe so
// the crown's rim lights up before the sun is straight behind it.
fn veg_sun_through_leaves(base: vec3<f32>, n: vec3<f32>, world_p: vec3<f32>, vis: f32, trans: f32, occ: f32) -> vec3<f32> {
    let l = sun_from(world_p);
    let to_eye = to_eye_from(world_p);
    let facing = clamp(dot(to_eye, -l), 0.0, 1.0);
    let back = pow(facing, 6.0) * 0.8 + pow(facing, 2.0) * 0.22;
    let wrap = clamp(0.5 - 0.5 * dot(n, l), 0.0, 1.0);
    let leaf_light = base * min(base * 2.4, vec3<f32>(1.0));
    let outer = 1.0 - occ;
    return u.light_color * leaf_light * (back * 2.2 + wrap * 0.4) * trans * outer * vis;
}

// How deep in its plant a blade in the current counts as (0 outermost).
const BLADE_DEEP: f32 = 0.35;

// Where a leaf asks the shadow map for the sun. Leaf cards are opaque to
// the shadow map, but real leaves let light through and stand in a loose
// crown, so asking at the leaf itself puts nearly the whole crown in its own
// shadow (flat and dark). The question goes a little towards the sun, the
// farther the nearer the leaf is to the crown's skin; looking towards the
// sun (where light through the crown matters) it goes past the crown, so a
// backlit crown glows when the sun reaches it and stays dark in a house's
// or a hill's shadow. Still one lookup.
fn veg_sun_probe(world_p: vec3<f32>, occ: f32) -> vec3<f32> {
    let l = sun_from(world_p);
    let facing = clamp(dot(to_eye_from(world_p), -l), 0.0, 1.0);
    let reach = mix(0.25 + 0.75 * (1.0 - occ), 2.8, facing * facing);
    return world_p + l * reach;
}

// Each tuft of leaves turned a little its own way (from its random): the
// crown catches the light in clumps instead of shading as one smooth ball.
// The random is rounded to one of 1024 whole seeds before it is hashed, so
// a value the GPU blends across a card can never turn into noise that
// differs from frame to frame; the tilt stays gentle, so neighbouring
// tufts never jump from lit to dark as the camera moves.
fn veg_tuft_normal(crown_n: vec3<f32>, seed: f32) -> vec3<f32> {
    let k = floor(clamp(seed, 0.0, 1.0) * 1023.0 + 0.5);
    var h = fract(vec3<f32>(k) * vec3<f32>(0.1031, 0.1030, 0.0973));
    h += dot(h, h.yzx + 33.33);
    let j = fract((h.xxy + h.yzz) * h.zyx) - 0.5;
    return normalize(crown_n + j * TUFT_TILT);
}

// Sunlit leaves read warm yellow-green, leaves in the crown's shade cool
// blue-green: by how much of the sun reaches the leaf (0..1).
fn veg_warm_cool(c: vec3<f32>, sunlit: f32, occ: f32) -> vec3<f32> {
    let warm = mix(vec3<f32>(1.0), vec3<f32>(1.05, 1.04, 0.86), sunlit);
    let cool = mix(vec3<f32>(1.0), vec3<f32>(0.86, 0.97, 1.06), occ * (1.0 - sunlit));
    return c * warm * cool;
}

// The screen's shade for a leaf. It and the crown's own (`occ`, 0 at the skin)
// both tell how much of the light from all round gets in, so the darker one
// counts, never the two multiplied: a bush in the shade was a black hole that
// way. The screen takes leaves for solid; a third of the light comes through.
fn veg_light_between_leaves(screen: vec3<f32>, occ: f32) -> vec3<f32> {
    return vec3<f32>(min(mix(1.0, screen.x, 0.67), 1.0 - occ * 0.35), screen.yz);
}

// Set where a pixel shows nothing: fs_main throws it away once the shading is
// through. Thrown away before the light's loops, it may be what hangs AMD's
// RDNA 4 cards (Radeon RX 9060 XT, Windows): they hung in this shader alone.
// Return early with it only where no dpdx, fwidth or textureSample follows: a
// pixel that has returned gives its neighbours rubbish for those (bushes
// glowed while they faded in, 0.651), one thrown away by `discard` did not.
var<private> gone: bool = false;

fn vegetation_shade(in: VsOut) -> vec4<f32> {
    let world_p = in.seen_p + u.eye;
    let snow_foot = pixel_foot(in.seen_p);
    let occ = in.surface2.z;
    let geo_n = normalize(in.world_n);
    let l = sun_from(world_p);
    if in.surface3.w < 8.5 {
        // Leaf card: crown normal on both faces (not flipped on the back).
        let leaf = veg_leaf_coverage(in.uv, in.seen_p);
        let relief = veg_leaf_relief(in.uv, in.seen_p);
        let coverage = leaf.a;
        if coverage <= 0.0 {
            gone = true;
            return vec4<f32>(0.0);
        }
        var c = leaf.rgb * in.color.rgb;
        let tv = in.surface2.y - 0.5;
        c *= 1.0 + tv * 0.42;
        c = mix(c, c * vec3<f32>(1.12, 1.06, 0.7), max(tv, 0.0) * 0.5);
        let lum = dot(c, vec3<f32>(0.3, 0.59, 0.11));
        // surface4.w: 0 evergreen, 1 turns in autumn, 2 + share in bloom
        // (that share of the tufts wears the colour all year).
        var turn = clamp(u.season * 1.6 - in.surface2.y * 0.6, 0.0, 1.0) * min(in.surface4.w, 1.0);
        if in.surface4.w >= 2.0 {
            turn = step(in.surface2.y, in.surface4.w - 2.0);
        }
        // Blossom is lighter than a turned leaf.
        let glow = select(vec2<f32>(3.2, 0.015), vec2<f32>(6.0, 0.16), in.surface4.w >= 2.0);
        c = mix(c, in.surface3.xyz * (lum * glow.x + glow.y), turn);
        // Snow lies on tuft after tuft, more of them at the top of the
        // crown than on its flanks, few inside it. (Not where the mesh sheds it.)
        let snow = snow_here(world_p.xz);
        if snow > 0.0 && mat.growth.w < 0.5 {
            let up = geo_n.y * 0.3 + 0.42 + (in.surface2.y - 0.5) * 0.8 - occ * 0.3;
            c = mix(c, snow_colour(world_p, snow_foot), snow_lies(snow, up, world_p, snow_foot) * 0.92);
        }
        c *= 1.0 - occ * 0.5;
        let vis = surface_sun(veg_sun_probe(world_p, occ), geo_n);
        let tuft_n = normalize(veg_tuft_normal(geo_n, in.surface2.y) + relief * LEAF_RELIEF);
        let ndl = max(dot(tuft_n, l), 0.0);
        c = veg_warm_cool(c, ndl * vis, occ);
        own_side = 1.0 - LEAF_LETS_THROUGH * in.surface.w;
        let both = 1.0 + LEAF_FROM_BOTH_SIDES * in.surface.w;
        let lit = shade_surface_ao(c, tuft_n, world_p, in.surface.x, 0.0, vis, ndl, both, in.clip.xy,
                veg_light_between_leaves(screen_ao_sample(in.clip.xy, u.ao_strength), occ))
            + veg_sun_through_leaves(c, geo_n, world_p, vis, in.surface.w, occ)
            + c * torch_light(world_p, geo_n);
        return vec4<f32>(haze(lit, world_p), coverage);
    }
    if in.surface3.w < 9.5 {
        // Bark: uv.x = strip * 16 + u (around), uv.y along; the strip's
        // cell of the bark atlas under the leaves (8 across, 2 rows),
        // sampled with the gradients of the unwrapped uv so the wrap
        // seams stay clean.
        let strip = floor(in.uv.x / 16.0);
        let col = strip - floor(strip / 8.0) * 8.0;
        let row = floor(strip / 8.0);
        let bu = vec2<f32>(in.uv.x - strip * 16.0, in.uv.y);
        let cell = vec2<f32>(1.0 / 8.0, (1.0 - VEG_LEAF_V) * 0.5);
        let span = cell * vec2<f32>(0.976, 0.992);
        let corner = vec2<f32>(col, row) * cell + vec2<f32>(0.0, VEG_LEAF_V);
        var gx = dpdx(bu) * span * exp2(u.weathering.w);
        var gy = dpdy(bu) * span * exp2(u.weathering.w);
        // Farther off a texel of the small picture is wider than the margin
        // round a strip, and the strip next door drew bright lines down the
        // trunk: the point keeps as far from the strip's rim as one reads.
        let wide = max(length(gx * VEG_ATLAS), length(gy * VEG_ATLAS)) * 1.5;
        let shrink = min(1.0, 0.4 * cell.x * VEG_ATLAS.x / max(wide, 1e-6));
        gx *= shrink;
        gy *= shrink;
        let rim = min(vec2<f32>(wide * shrink) / VEG_ATLAS, cell * 0.5);
        let at = corner + clamp((vec2<f32>(0.012, 0.004) + fract(bu) * vec2<f32>(0.976, 0.992)) * cell,
            rim, cell - rim);
        let tex = textureSampleGrad(albedo_tex, albedo_sampler, at, gx, gy).rgb;
        var t = textureSampleGrad(normal_tex, albedo_sampler, at, gx, gy).xyz * 2.0 - 1.0;
        t = vec3<f32>(t.xy * 1.1, t.z);
        // Cotangent frame from the continuous bark uv (see mapped_normal).
        let dp1 = dpdx(in.seen_p);
        let dp2 = dpdy(in.seen_p);
        let duv1 = dpdx(bu);
        let duv2 = dpdy(bu);
        let dp2perp = cross(dp2, geo_n);
        let dp1perp = cross(geo_n, dp1);
        let tangent = -(dp2perp * duv1.x + dp1perp * duv2.x);
        let bitangent = dp2perp * duv1.y + dp1perp * duv2.y;
        let scale = max(dot(tangent, tangent), dot(bitangent, bitangent));
        var n = geo_n;
        if scale > 1e-20 {
            let inv = inverseSqrt(scale);
            n = normalize(tangent * (t.x * inv) + bitangent * (t.y * inv) + geo_n * t.z);
        }
        var c = tex * in.color.rgb;
        let snow = snow_here(world_p.xz);
        if snow > 0.0 {
            c = mix(c, snow_colour(world_p, snow_foot), snow_lies(snow, n.y * 0.6 + geo_n.y * 0.5, world_p, snow_foot));
        }
        c *= 1.0 - occ * 0.3; // damp and grime; the shade itself is in the light
        let vis = surface_sun(world_p, geo_n);
        let ndl = max(dot(n, l), 0.0);
        var screen = veg_light_between_leaves(screen_ao_sample(in.clip.xy, u.ao_strength), 0.0);
        screen.x = min(screen.x, 1.0 - occ * 0.5); // both tell the same shade
        let lit = shade_surface_ao(c, n, world_p, in.surface.x, 0.0, vis, ndl, 1.0, in.clip.xy, screen)
            + c * torch_light(world_p, n);
        return vec4<f32>(haze(lit, world_p), 1.0);
    }
    // Plain colour, no picture: far wood (kind 0), palm frond ribbons and a far
    // hedge's bank (0.5), a hedge's inside with leaves on it (0.7), cores of
    // foliage (1).
    let seen_dx = dpdx(in.seen_p); // before anyone returns
    let seen_dy = dpdy(in.seen_p);
    if veg_far_cut(in) {
        gone = true;
        return vec4<f32>(0.0);
    }
    let kind = in.surface2.w;
    let nz = veg_far_noise(world_p);
    var c = in.color.rgb;
    var n = geo_n;
    let dist = length(in.seen_p);
    if kind < 0.25 {
        // Far trunks stand in the wood's shade.
        c *= mix(1.0, 0.25, smoothstep(55.0, 130.0, dist));
    } else {
        // Clumps: the core's normal bent by noise, so the crown catches the
        // light in lumps instead of shading as one smooth ball.
        let q = world_p;
        let lump1 = gvalue4(q * 0.9).gba - 0.5;
        let lump2 = gvalue4(q * 2.4).gba - 0.5;
        n = normalize(geo_n + lump1 * 1.5 + lump2 * 0.7);
        let tint = veg_noise(floor(q * 0.08) + 0.5);
        c = c * (0.62 + nz * 0.5) * vec3<f32>(0.84 + tint * 0.3, 0.9 + tint * 0.18, 0.92);
        c = mix(c, in.surface3.xyz * (0.78 + nz * 0.45), clamp(u.season * 1.4 - nz * 0.4, 0.0, 1.0) * in.surface4.w);
        if kind > 0.6 && kind < 0.75 {
            c *= veg_inner_leaves(world_p, geo_n, in.seen_p, seen_dx, seen_dy);
        }
    }
    let snow = snow_here(world_p.xz);
    if snow > 0.0 {
        // As the near crown shows it: caps on the lumps, green between.
        let up = select(geo_n.y, n.y * 0.3 + 0.42 + (nz - 0.5) * 0.9, kind >= 0.25);
        c = mix(c, snow_colour(world_p, snow_foot), snow_lies(snow, up, world_p, snow_foot) * 0.85);
    }
    let vis = surface_sun(world_p, geo_n);
    let ndl = max(dot(n, l), 0.0);
    var lit_c = c;
    var glow = vec3<f32>(0.0);
    if kind >= 0.25 {
        // The near crown's light at a distance: warm where the sun is on
        // it, cool in its own shade, its rim glowing when backlit.
        let shade_k = 1.0 - smoothstep(0.0, 0.5, dot(geo_n, l));
        lit_c = veg_warm_cool(c, ndl * vis, shade_k * 0.7);
        let to_eye = normalize(-in.seen_p);
        let rim = pow(1.0 - abs(dot(geo_n, to_eye)), 2.0);
        let back = pow(clamp(dot(to_eye, -l), 0.0, 1.0), 2.0);
        glow = u.light_color * c * min(c * 2.4, vec3<f32>(1.0)) * back * (0.25 + rim) * 0.5 * vis;
    }
    var screen = screen_ao_sample(in.clip.xy, u.ao_strength);
    if kind > 0.6 {
        screen = veg_light_between_leaves(screen, 0.0);
    }
    let lit = shade_surface_ao(lit_c, n, world_p, in.surface.x, 0.0, vis, ndl * 0.8 + 0.2 * ndl * ndl, 1.0, in.clip.xy, screen) + glow;
    return vec4<f32>(haze(lit, world_p), 1.0);
}

// Depth prepass: only texels the shaded pass will cover on every sample.
@fragment
fn fs_depth(in: VsOut) {
    let world_p = in.seen_p + u.eye;
    if dbg(8192u) && length(in.seen_p) > 60.0 {
        discard;
    }
    if dbg(4u) {
        return;
    }
    if !lod_dither_keep(in.lod_fade, in.clip.xy, u.dither_frame) && !dbg(1u) {
        discard;
    }
    if in.surface3.w > 7.5 {
        if in.surface3.w < 8.5 {
            if veg_leaf_coverage(in.uv, in.seen_p).a < 0.999 {
                discard;
            }
        } else if in.surface3.w > 9.5 && veg_far_cut(in) {
            discard;
        }
        return;
    }
    let texel = textureSample(albedo_tex, albedo_sampler, in.uv);
    let foliage = in.surface3.w > 5.5 && in.surface3.w < 7.5;
    if foliage || in.color.a * texel.a < 0.999 {
        discard;
    }
}

// ---- Triplanar texturing (MaterialMaps::triplanar) ----
struct TriSurface {
    albedo: vec4<f32>,
    n: vec3<f32>,
    orm: vec3<f32>,
    // The normal map's height (alpha), 0 deepest; 1 without a normal map.
    height: f32,
};

// Close detail (MaterialMaps::close_detail): a grain of small bumps, about
// this many per metre at its coarsest, finer octaves fading out as they get
// smaller than a pixel. It has no rows or joints of its own, so it adds to
// bricks and flagstones without drawing a second pattern over them.
const TRI_GRAIN_PER_METRE: f32 = 160.0;

// Tangent-space normal of one projection, and its height (w).
fn tri_normal_grad(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> vec4<f32> {
    let s = textureSampleGrad(normal_tex, albedo_sampler, uv, gx, gy);
    let t = s.xyz * 2.0 - 1.0;
    return vec4<f32>(t.xy * mat.normal_scale, t.z, s.a);
}

// Large patches of tone a few tiles across (MaterialMaps::breakup): a tiled
// texture then no longer shows the same light and dark stones in a grid.
// `p` is in tiles. Returns (colour factor, roughness factor).
fn tri_breakup(p: vec3<f32>) -> vec2<f32> {
    let k = mat.triplanar.z;
    let a = value3(p * 0.43 + vec3<f32>(3.1, 7.7, 1.3));
    let b = value3(p * 0.13 + vec3<f32>(11.0, 2.0, 5.0));
    let tone = (a * 0.55 + b * 0.45) - 0.5;
    return vec2<f32>(1.0 + tone * 0.38 * k, 1.0 - tone * 0.3 * k);
}

// Steps of the relief march (MaterialMaps::relief), and the flattest angle
// it follows a view ray at: flatter rays would slide the texture far along
// the surface.
const RELIEF_STEPS: i32 = 16;
const RELIEF_MIN_RISE: f32 = 0.25;

// Parallax occlusion on one projection: where the view ray, entering at `uv`,
// first meets the height in the normal map's alpha (0 deepest). `view_t` is
// the direction to the eye in the projection's frame (u, v, out of the
// surface); `depth` the relief's depth in tiles. Returns the shifted uv.
fn relief_uv(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, view_t: vec3<f32>, depth: f32) -> vec2<f32> {
    // Seen almost edge on, the front of every bump hides all behind it: the
    // picture falls into strips. There the surface goes flat.
    let deep = depth * smoothstep(0.08, 0.4, view_t.z);
    if deep <= 0.0 {
        return uv;
    }
    let step = -view_t.xy / max(view_t.z, RELIEF_MIN_RISE) * deep / f32(RELIEF_STEPS);
    // Where the surface is at its highest the ray meets it as it enters.
    var gap_before = 1.0 - textureSampleGrad(normal_tex, albedo_sampler, uv, gx, gy).a;
    if gap_before <= 0.0 {
        return uv;
    }
    var at = uv + step;
    var ray = 1.0 / f32(RELIEF_STEPS);
    var gap = 0.0;
    for (var i = 0; i < RELIEF_STEPS; i++) {
        // How far below the top the surface is here, against how far the ray is.
        gap = (1.0 - textureSampleGrad(normal_tex, albedo_sampler, at, gx, gy).a) - ray;
        if gap <= 0.0 {
            break;
        }
        gap_before = gap;
        at += step;
        ray += 1.0 / f32(RELIEF_STEPS);
    }
    if gap > 0.0 {
        return at;
    }
    // Between the last step above the surface and the first below it.
    let t = gap_before / max(gap_before - gap, 1e-4);
    return at - step * (1.0 - t);
}

// Albedo, normal and occlusion-roughness-metallic projected along the
// object's three axes and blended by the normal. Normals use the whiteout
// blend (after Ben Golus); maps follow the glTF convention, so the sample
// v is negated to make +v run up the image like the projected axis.
fn triplanar_surface(in: VsOut, geo_n: vec3<f32>) -> TriSurface {
    let ax = normalize(in.obj_x.xyz);
    let ay = normalize(in.obj_y.xyz);
    let az = cross(ax, ay);
    let on = vec3<f32>(dot(geo_n, ax), dot(geo_n, ay), dot(geo_n, az));
    var w = pow(abs(on), vec3<f32>(4.0));
    w = w / max(w.x + w.y + w.z, 1e-5);
    let sg = select(vec3<f32>(-1.0), vec3<f32>(1.0), on >= vec3<f32>(0.0));
    // Restore the original projection in the fragment stage. Solid
    // depth passes share the vertex shader without binding any material.
    let scale = vec3<f32>(length(in.obj_x.xyz), length(in.obj_y.xyz), in.obj_x.w);
    let obj = in.obj_p + scale * mat.triplanar_offset.xyz;
    let p = obj * mat.triplanar.x;
    // Precompute gradients once in uniform control flow before skipping low-weight axes.
    let dpx = dpdx(p);
    let dpy = dpdy(p);
    let q = obj * TRI_GRAIN_PER_METRE;
    let foot = max(length(dpdx(q)), length(dpdy(q)));
    var uvx = vec2<f32>(p.z * sg.x, -p.y);
    var uvy = vec2<f32>(p.x * sg.y, -p.z);
    var uvz = vec2<f32>(-p.x * sg.z, -p.y);
    let rx_x = vec2<f32>(dpx.z * sg.x, -dpx.y);
    let rx_y = vec2<f32>(dpy.z * sg.x, -dpy.y);
    let ry_x = vec2<f32>(dpx.x * sg.y, -dpx.z);
    let ry_y = vec2<f32>(dpy.x * sg.y, -dpy.z);
    let rz_x = vec2<f32>(-dpx.x * sg.z, -dpx.y);
    let rz_y = vec2<f32>(-dpy.x * sg.z, -dpy.y);

    // Relief on the projection that shows most, where it shows almost alone
    // (on a box's faces, not round its edges) and its texture is still near
    // enough to have more pixels than the screen.
    let main_x = w.x >= w.y && w.x >= w.z;
    let main_y = !main_x && w.y >= w.z;
    let uv_main = select(select(uvz, uvy, main_y), uvx, main_x);
    let gx_main = select(select(rz_x, ry_x, main_y), rx_x, main_x);
    let gy_main = select(select(rz_y, ry_y, main_y), rx_y, main_x);
    let size = vec2<f32>(textureDimensions(normal_tex, 0));
    let texels = max(length(gx_main * size), length(gy_main * size));
    let w_main = max(w.x, max(w.y, w.z));
    let relief = mat.triplanar.w * mat.triplanar.x * mat.has_normal
        * smoothstep(0.8, 0.97, w_main) * (1.0 - smoothstep(1.0, 4.0, texels));
    if relief > 0.0 && !trial(20u) {
        let v = normalize(-in.seen_p);
        let vo = vec3<f32>(dot(v, ax), dot(v, ay), dot(v, az));
        let view_t = select(select(
            vec3<f32>(-vo.x * sg.z, -vo.y, vo.z * sg.z),
            vec3<f32>(vo.x * sg.y, -vo.z, vo.y * sg.y), main_y),
            vec3<f32>(vo.z * sg.x, -vo.y, vo.x * sg.x), main_x);
        let shift = relief_uv(uv_main, gx_main, gy_main, view_t, relief) - uv_main;
        uvx += select(vec2<f32>(0.0), shift, main_x);
        uvy += select(vec2<f32>(0.0), shift, main_y);
        uvz += select(vec2<f32>(0.0), shift, !main_x && !main_y);
    }

    // Preserve TAA upscaling LOD bias (`u.weathering.w`) on explicit gradients.
    let lod_k = exp2(u.weathering.w);
    let xx = rx_x * lod_k;
    let xy = rx_y * lod_k;
    let yx = ry_x * lod_k;
    let yy = ry_y * lod_k;
    let zx = rz_x * lod_k;
    let zy = rz_y * lod_k;

    let use_x = w.x >= 0.005;
    let use_y = w.y >= 0.005;
    let use_z = w.z >= 0.005;
    w = vec3<f32>(select(0.0, w.x, use_x), select(0.0, w.y, use_y), select(0.0, w.z, use_z));
    w = w / max(w.x + w.y + w.z, 1e-5);

    // The reads stay inline here: moved into a helper that returned them as
    // one struct, the roughness map came back as the colour map under Mesa's
    // lavapipe (the driver the verify runs use).
    var out: TriSurface;
    let breakup = tri_breakup(p);
    var albedo = vec4<f32>(0.0);
    var orm = vec3<f32>(0.0);
    if use_x {
        albedo += textureSampleGrad(albedo_tex, albedo_sampler, uvx, xx, xy) * w.x;
        orm += material_orm_grad(uvx, xx, xy) * w.x;
    }
    if use_y {
        albedo += textureSampleGrad(albedo_tex, albedo_sampler, uvy, yx, yy) * w.y;
        orm += material_orm_grad(uvy, yx, yy) * w.y;
    }
    if use_z {
        albedo += textureSampleGrad(albedo_tex, albedo_sampler, uvz, zx, zy) * w.z;
        orm += material_orm_grad(uvz, zx, zy) * w.z;
    }
    out.orm = vec3<f32>(orm.x, orm.y * breakup.y, orm.z);
    var tone = breakup.x;

    // Close detail: the grain tilts the normal and shades the colour a
    // little. Measured in the mesh's own metres, so it moves with the mesh.
    var grain = vec3<f32>(0.0);
    if mat.triplanar.y > 0.0 {
        // fbm3v_lod averages about 1 at this gain.
        grain = (fbm3v_lod(q, 0.55, foot) - vec3<f32>(1.0)) * 0.5 * mat.triplanar.y;
    }
    tone *= 1.0 + grain.x * 0.22;
    out.albedo = vec4<f32>(albedo.rgb * tone, albedo.a);
    if mat.has_normal < 0.5 {
        out.height = 1.0;
        out.n = normalize(geo_n + (grain - geo_n * dot(grain, geo_n)) * 0.9);
        return out;
    }
    var n_obj = vec3<f32>(0.0);
    var height = 0.0;
    if use_x {
        let sx = tri_normal_grad(uvx, xx, xy);
        var tx = sx.xyz;
        tx.x *= sg.x;
        tx = vec3<f32>(tx.xy + on.zy, abs(tx.z) * on.x);
        n_obj += tx.zyx * w.x;
        height += sx.w * w.x;
    }
    if use_y {
        let sy = tri_normal_grad(uvy, yx, yy);
        var ty = sy.xyz;
        ty.x *= sg.y;
        ty = vec3<f32>(ty.xy + on.xz, abs(ty.z) * on.y);
        n_obj += ty.xzy * w.y;
        height += sy.w * w.y;
    }
    if use_z {
        let sz = tri_normal_grad(uvz, zx, zy);
        var tz = sz.xyz;
        tz.x *= -sg.z;
        tz = vec3<f32>(tz.xy + on.xy, abs(tz.z) * on.z);
        n_obj += tz.xyz * w.z;
        height += sz.w * w.z;
    }
    out.height = height;
    n_obj = normalize(n_obj);
    let n_world = normalize(ax * n_obj.x + ay * n_obj.y + az * n_obj.z);
    // The grain's tilt, kept in the surface's plane.
    let tilt = grain - n_world * dot(grain, n_world);
    out.n = normalize(n_world + tilt * 0.9);
    return out;
}

// ---- Growth (Growth on MaterialMaps: moss, lichen, rain stains) ----

// Lichen: round rosettes on a jittered grid of `cell` metres, one at most
// per cell, each its own size and colour. Returns (cover, rim, colour pick);
// cover 0 where none stands. Only the 2x2x2 cells round the point can reach
// it: rosettes sit in the middle half of their cell and are smaller than it.
fn lichen_spots(p: vec3<f32>, cell: f32, amount: f32) -> vec3<f32> {
    let q = p / cell;
    let base = floor(q - 0.5);
    var best = vec3<f32>(0.0);
    for (var i = 0; i < 8; i++) {
        let c = base + vec3<f32>(f32(i & 1), f32((i >> 1) & 1), f32((i >> 2) & 1));
        let h = hash33(c + vec3<f32>(41.0, 7.0, 13.0));
        if h.x > amount {
            continue;
        }
        let at = c + 0.25 + 0.5 * hash33(c);
        let r = 0.15 + 0.35 * h.y * h.y;
        // Lobed, ragged outlines: the distance wobbles with two noises.
        let lobes = (value3(q * 4.0 + h * 17.0) - 0.5) * 0.5 + (value3(q * 11.0) - 0.5) * 0.25;
        let d = length(q - at) / r * (1.0 + lobes);
        if d < 1.0 {
            // Crust thins and breaks up towards the middle of old rosettes.
            let worn = smoothstep(0.55, 0.0, d) * smoothstep(0.45, 0.75, value3(q * 9.0 + 3.0)) * h.y;
            let cover = (1.0 - smoothstep(0.45, 1.0, d)) * (1.0 - worn * 0.8);
            let rim = smoothstep(0.55, 0.9, d) * cover;
            if cover > best.x {
                best = vec3<f32>(cover, rim, h.z);
            }
        }
    }
    return best;
}

// Age on a surface: moss on what faces up and in the joints (more on the
// side away from the sun), lichen rosettes on the faces, dark streaks where
// rain runs down standing faces. All measured in the world, so every piece
// of a ruin ages alike however it lies.
fn grow_surface(surf: MaterialOut, world_p: vec3<f32>, foot: f32, geo_n: vec3<f32>, height: f32) -> MaterialOut {
    var o = surf;
    let g = mat.growth;
    var rgb = o.color.rgb;
    // How far the face looks up.
    let lifts = dot(geo_n, up_at(world_p));

    // Rain stains: long streaks down standing faces, darkest under the tops.
    if g.z > 0.0 {
        let standing = 1.0 - smoothstep(0.35, 0.75, abs(lifts));
        // Each run wanders a little and lies where the wall sheds its water,
        // in groups with clean wall between them: ruled from side to side a
        // plain wall looks like corrugated iron.
        let run = world_p + vec3<f32>(1.0, 0.0, 1.0) * (value3(world_p * vec3<f32>(1.1, 0.7, 1.1)) - 0.5) * 0.28;
        let streak = value3(vec3<f32>(run.x * 4.0, run.y * 0.3, run.z * 4.0));
        let fine = value3(vec3<f32>(run.x * 15.0, run.y * 0.9, run.z * 15.0));
        let broad = value3(world_p * 0.3 + vec3<f32>(5.0, 1.0, 3.0));
        let shed = smoothstep(0.42, 0.68, value3(world_p * vec3<f32>(0.55, 0.28, 0.55) + vec3<f32>(8.0, 2.0, 6.0)));
        let dark = standing * smoothstep(0.42, 0.8, streak * 0.55 + fine * 0.2 + broad * 0.35) * shed * g.z;
        rgb *= 1.0 - 0.6 * dark;
        o.roughness = max(o.roughness, mix(o.roughness, 0.9, dark));
    }

    // Lichen: crusts on faces that are not turned to the ground.
    if g.y > 0.0 && lifts > -0.4 {
        // In colonies, with bare stone between them: strewn evenly the crusts
        // are polka dots.
        let patchy = smoothstep(0.42, 0.75, value3(world_p * 0.7 + vec3<f32>(2.0, 9.0, 4.0)) * 0.7 + value3(world_p * 2.6) * 0.3);
        let amount = g.y * (0.04 + 0.96 * patchy);
        // Far off the rosettes are smaller than a pixel: show their mean.
        let far = smoothstep(0.012, 0.04, foot);
        // Soot and rain darken the crusts with their stone: at full
        // brightness they look like confetti on a dark wall.
        let kin = mix(0.32, 1.0, smoothstep(0.02, 0.2, dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722))));
        var cover = 0.0;
        var tint = vec3<f32>(0.0);
        if far < 1.0 {
            // Many small crusts (a few centimetres), now and then a big old one.
            var s = lichen_spots(world_p, 0.13, amount);
            let big = lichen_spots(world_p + vec3<f32>(3.1, 7.7, 1.3), 0.42, amount * 0.22);
            if big.x > s.x {
                s = big;
            }
            if s.x > 0.0 {
                // Mottled crust: grains a finger wide, darker in the cracks
                // between them. Towards its rim the crust breaks up into
                // single grains: a clean outline reads as a splash of paint.
                let mottle = fbm3_lod(world_p * 45.0, 0.6, foot * 45.0) - 1.09;
                tint = lichen_colour(s.z) * kin * saturate(0.95 + 0.75 * mottle) * (1.0 + 0.2 * s.y);
                // A thin crust: the stone's own colour and shade show through.
                tint = mix(tint, rgb * 1.35, 0.45);
                cover = smoothstep(0.3, 0.55, s.x + mottle * 1.1) * saturate(0.62 + 0.5 * mottle);
            }
        }
        // Far off: blotches of crust, not an even wash.
        let mean = amount * 0.5 * smoothstep(0.25, 0.75, value3(world_p * 1.6 + vec3<f32>(1.0, 4.0, 2.0)));
        let mean_tint = vec3<f32>(0.50, 0.44, 0.27) * kin;
        rgb = mix(mix(rgb, tint, cover), mix(rgb, mean_tint, mean), far);
        o.roughness = mix(o.roughness, 0.95, max(cover, mean) * (1.0 - far * 0.5));
    }

    // Moss: cushions on tops and ledges and in the joints.
    if g.x > 0.0 {
        let up = smoothstep(0.2, 0.85, lifts);
        let joint = 1.0 - smoothstep(0.04, 0.2, height);
        let away = 1.0 - 0.6 * saturate(dot(normalize(geo_n.xz + vec2<f32>(1e-4, 0.0)), normalize(u.light_dir.xz + vec2<f32>(1e-4, 0.0)))) * (1.0 - abs(lifts));
        let patches = value3(world_p * 0.55 + vec3<f32>(7.0, 3.0, 1.0)) * 0.6 + value3(world_p * 2.3) * 0.4;
        // Tops grow moss in cushions and drifts, not as an even green lid.
        let drift = smoothstep(0.25, 0.7, value3(world_p * 3.1 + vec3<f32>(2.0, 5.0, 8.0)) * 0.6 + patches * 0.4);
        let reach = up * 0.85 * (0.55 + 0.45 * drift) + joint * select(0.0, 0.3, mat.has_normal > 0.5) * patches + patches * 0.55;
        // A level floor reaches far whatever the amount: a trace of moss
        // (below 0.2) must stay a trace there, not a carpet.
        let trace = 0.5 * (1.0 - smoothstep(0.0, 0.2, g.x));
        let edge = 0.95 - 0.55 * g.x;
        let level = reach * away - trace;
        // (The lumps below hardly ever move the border by more than 0.3.)
        if level > edge - 0.3 {
            // Cushions as wide as a hand with a fine lumpy texture on them.
            // They break the drifts' border up, and moss keeps to the hollows
            // of the stone: a smooth outline reads as camouflage paint.
            let lump = fbm3_lod(world_p * 7.0, 0.5, foot * 7.0) - 0.94;
            let fine = fbm3_lod(world_p * 28.0, 0.55, foot * 28.0) - 1.0;
            let hollow = select(0.0, 0.5 - height, mat.has_normal > 0.5);
            let thick = level + lump * 0.34 + fine * 0.2 + clamp(hollow * 0.2, -0.1, 0.1) - edge;
            // Round the cushions the stone only wears a thin green film that
            // lets it show through. A border from bare stone to moss within
            // a hand's width is what makes camouflage of a mossy floor.
            let film = smoothstep(-0.3, 0.1, thick) * 0.75;
            let moss = smoothstep(-0.02, 0.34, thick);
            // Thin and dark at the rim, paler on the crowns of the cushions.
            let crown = saturate(0.35 + lump * 1.3 + fine * 1.2 + min(thick, 0.3) * 0.7);
            let green = mix(vec3<f32>(0.026, 0.040, 0.011), vec3<f32>(0.105, 0.140, 0.034), crown);
            let gold = vec3<f32>(0.16, 0.15, 0.04) * (0.4 + 0.8 * crown);
            let colour = mix(green, gold, smoothstep(0.6, 0.9, patches) * 0.5);
            rgb = mix(rgb * mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.68, 0.40), film), colour, moss);
            o.roughness = mix(o.roughness, 1.0, moss);
            // Soft cushions round off the stone's own bumps.
            let bump = (vec3<f32>(fbm3_lod(world_p * 19.0, 0.5, foot * 19.0), 0.0, fbm3_lod(world_p * 19.0 + 5.0, 0.5, foot * 19.0)) - vec3<f32>(0.94, 0.0, 0.94)) * 0.6;
            o.normal = normalize(mix(o.normal, normalize(geo_n + bump), moss * 0.8));
        }
    }
    o.color = vec4<f32>(rgb, o.color.a);
    return o;
}

fn lichen_colour(pick: f32) -> vec3<f32> {
    // Pale grey-green crusts most, a few yellow-ochre, rare muted orange.
    if pick < 0.5 {
        return vec3<f32>(0.52, 0.54, 0.46);
    }
    if pick < 0.75 {
        return vec3<f32>(0.46, 0.50, 0.34);
    }
    if pick < 0.92 {
        return vec3<f32>(0.62, 0.52, 0.24);
    }
    return vec3<f32>(0.58, 0.34, 0.10);
}

// ---- Weathering (World::set_weathering) ----

// Worn outside edges and grime in inside corners. The screen's occlusion
// and edge measure say where; centimetre noise and the material's own
// height (1 without a height map) break the bands up into chips and smears.
fn weather_surface(surf: MaterialOut, world_p: vec3<f32>, height: f32, ao_raw: vec3<f32>) -> MaterialOut {
    var o = surf;
    let s = ao_raw.xy;
    let rgb = o.color.rgb;
    if u.weathering.x > 0.0 && s.y > 0.0 {
        // Long stretches that took more knocks, and chips along them: the
        // worn band reaches further in where the noise is low. It fades into
        // the surface and gives way altogether where nothing knocked: a hard
        // border all round a frame reads as cut paper.
        let knocks = value3(world_p * 4.0);
        let chips = value3(world_p * 29.0) * 0.65 + value3(world_p * 83.0) * 0.35;
        let reach = 0.1 + 0.55 * chips + 0.35 * knocks - (height - 0.5) * 0.3;
        let wear = u.weathering.x * smoothstep(reach, reach + 0.35, s.y)
            * mix(0.4, 1.0, smoothstep(0.3, 0.6, value3(world_p * 1.7 + vec3<f32>(5.0, 9.0, 2.0))));
        // Under the patina: paler and greyer stone or wood, brighter and
        // smoother bare metal.
        let grey = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let fresh = min(mix(rgb, vec3<f32>(grey), 0.3) * 1.36 + vec3<f32>(0.018), vec3<f32>(1.0));
        let bare = min(rgb * 1.3, vec3<f32>(1.0));
        o.color = vec4<f32>(mix(rgb, mix(fresh, bare, o.metallic), wear), o.color.a);
        o.roughness = mix(o.roughness, o.roughness * mix(1.0, 0.6, o.metallic), wear);
    }
    if u.weathering.y > 0.0 && s.x < 1.0 {
        let smear = value3(world_p * 3.1) * 0.5 + value3(world_p * 11.0) * 0.5;
        let dirt = u.weathering.y
            * smoothstep(0.03, 0.4, (1.0 - s.x) * (0.5 + smear) + (0.5 - height) * 0.15);
        o.color = vec4<f32>(o.color.rgb * mix(vec3<f32>(1.0), vec3<f32>(0.42, 0.37, 0.3), dirt), o.color.a);
        o.roughness = mix(o.roughness, max(o.roughness, 0.85), dirt * 0.6);
    }
    return o;
}

// ---- Rain on surfaces (World::set_wetness, or the weather's rain) ----

// How open `p` is to the rain: 1 under the sky, 0 under a roof. The rain
// view is a depth map looking straight down; what it does not see is
// sheltered. Asked a little out from the surface and above it, so a wall
// asks about the ground in front of it rather than about its own top.
fn rain_exposure(p: vec3<f32>, geo_n: vec3<f32>) -> f32 {
    if shadow.rain_layer == 0u {
        return 1.0;
    }
    let layer = i32(shadow.rain_layer) - 1;
    let q = p + vec3<f32>(geo_n.x, 0.0, geo_n.z) * 0.35 + vec3<f32>(0.0, 0.2, 0.0);
    let clip = lamp_views[layer] * vec4<f32>(q, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }
    var s = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let o = vec2<f32>(f32(x), f32(y)) * RAIN_VIEW_TEXEL * 0.6;
            s += textureSampleCompareLevel(lamp_shadow_map, shadow_samp, uv + o, layer, ndc.z);
        }
    }
    return s / 9.0;
}

// Rings where drops land on standing water: cells of RAIN_RING_CELL metres,
// each with one ring that grows and fades on its own beat. Returns the slope
// the rings give the water (along x, along z).
fn rain_rings(xz: vec2<f32>, t: f32) -> vec2<f32> {
    let g = xz / RAIN_RING_CELL;
    let base = floor(g);
    var slope = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let c = base + vec2<f32>(f32(i), f32(j));
            let h = hash33(vec3<f32>(c, 7.0));
            let centre = (c + h.xy) * RAIN_RING_CELL;
            let age = fract(t * (0.9 + h.z * 0.6) + h.x * 7.0);
            let d = xz - centre;
            let r = length(d);
            let x = (r - age * 0.16) / 0.012;
            if abs(x) < 3.0 && r > 1e-4 {
                // A small travelling wave: the slope of a sine under a
                // narrow window, fading as the ring grows.
                let fade = (1.0 - age) * (1.0 - age);
                slope += d / r * (-sin(x * 2.0) * exp(-x * x * 0.5) * fade);
            }
        }
    }
    return slope;
}

// Where water stands on an upward face, 0..1: in the low parts of the
// height map (when there is one) and in broad dips of a few metres, which
// keep puddles in patches. `level` is how full puddles are there.
fn puddle_water(xz: vec2<f32>, height: f32, has_height: bool, level: f32) -> f32 {
    let basin = value3(vec3<f32>(xz * 0.3, 3.7)) * 0.65 + value3(vec3<f32>(xz * 1.1, 9.1)) * 0.35;
    let ground = select(basin, height * 0.35 + basin * 0.65, has_height);
    return smoothstep(0.0, 0.04, level * 0.56 - ground);
}

const RAIN_VIEW_TEXEL: f32 = 1.0 / 512.0;
const RAIN_RING_CELL: f32 = 0.22;

// Without MSAA there is no alpha-to-coverage: opaque pipelines then turn
// partial coverage (leaf edges, cut-out texels) into a per-pixel dither that
// changes every frame, and TAA blends it back into a soft edge.
override SCENE_ALPHA_DITHER: f32 = 0.0;

// Level beds of rock (GroundLayers::with_strata), on the ground's walls and on
// the blocks that stand in them (Mesh::set_rock_beds): each bed one colour
// along the whole face. `st` is (bed metres, strength, share on slopes, mean
// brightness of the texture). Returns which of the four colours the bed has
// (x), which the next one up (y), the blend (z) and how much shows (w): full
// on cliffs, a little on slopes.
fn level_beds(st: vec4<f32>, layer: f32, wp: vec3<f32>, geo: vec3<f32>) -> vec4<f32> {
    if st.x <= 0.0 {
        return vec4<f32>(0.0);
    }
    let steep = 1.0 - smoothstep(0.35, 0.8, geo.y);
    let gentle = (1.0 - smoothstep(0.9, 0.995, geo.y)) * st.z;
    let amount = max(steep, gentle) * st.y;
    if amount <= 0.0 {
        return vec4<f32>(0.0);
    }
    // Beds undulate a little along the face and vary in thickness.
    let wob = (gfbm3_lod(vec3<f32>(wp.x * 0.004, 3.0, wp.z * 0.004), 0.5, 0.0) - 0.5) * st.x * 2.5;
    var y = (wp.y + wob) / st.x;
    y = y + 0.45 * sin(y * 0.61);
    let band = floor(y);
    let s = layer * 7.13;
    let h1 = fract(sin(band * 12.9898 + s) * 43758.5453);
    let h2 = fract(sin((band + 1.0) * 12.9898 + s) * 43758.5453);
    return vec4<f32>(min(floor(h1 * 4.0), 3.0), min(floor(h2 * 4.0), 3.0), smoothstep(0.86, 1.0, fract(y)), amount);
}

// The colour of a bed on a texture that keeps its own brightness for its
// cracks and grain.
fn in_bed(albedo: vec3<f32>, here: vec3<f32>, above: vec3<f32>, bed: vec4<f32>, mean: f32) -> vec3<f32> {
    let luma = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    return mix(albedo, mix(here, above, bed.z) * (luma / mean), bed.w);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var c = shade_main(in);
    if gone {
        discard;
    }
    if not_finite(c.r) || not_finite(c.g) || not_finite(c.b) || not_finite(c.a) {
        if dbg(64u) {
            return vec4<f32>(0.0, 1.0, 0.0, 1.0);
        }
        // A broken shading input (NaN or infinite) must not reach the
        // image: reflections read last frame's image and would carry it
        // to every glossy surface, frame after frame.
        c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    // The image holds half floats (largest 65504): anything brighter would
    // be stored as infinity, which probes and reflections turn into NaN.
    c = vec4<f32>(min(c.rgb, vec3<f32>(HDR_MAX)), c.a);
    if dbg(32u) {
        c.a = 1.0;
    }
    if SCENE_ALPHA_DITHER > 0.5 {
        let q = floor(in.clip.xy) + vec2<f32>(5.588238 * u.dither_frame);
        let h = fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715))));
        if c.a <= h * 0.98 + 0.01 {
            discard;
        }
        c.a = 1.0;
    }
    return c;
}

fn shade_main(in: VsOut) -> vec4<f32> {
    outside_curve = in.obj_y.w > 0.5;
    sheds_land_shade = outside_curve;
    shadow_seen = outside_curve;
    let world_p = in.seen_p + u.eye;
    if trial(18u) {
        return vec4<f32>(in.color.rgb, 1.0);
    }
    if dbg(8192u) && length(in.seen_p) > 60.0 {
        gone = true;
        return vec4<f32>(0.0);
    }
    if !lod_dither_keep(in.lod_fade, in.clip.xy, u.dither_frame) && !dbg(1u) {
        // Shaded all the same while a pixel beside it shows (see `gone`).
        gone = true;
        if lod_dither_block_gone(in.lod_fade, in.clip.xy, u.dither_frame) {
            return vec4<f32>(0.0);
        }
    }
    if dbg(32768u) {
        // The depth this pixel was given, against the depth its own position
        // has under the frame's camera: green where they agree, red where not.
        let c = u.view_proj * vec4<f32>(world_p, 1.0);
        let want = c.z / c.w;
        let off = abs(want - in.clip.z) / max(abs(want), 1e-7);
        if off > 0.02 || c.w <= 0.0 {
            return vec4<f32>(1.0, 0.0, 0.0, 1.0);
        }
        return vec4<f32>(0.1, 0.6 + 0.4 * fract(log2(max(in.clip.z, 1e-12)) * 0.5), 0.1, 1.0);
    }
    if dbg(4096u) {
        // Depth bands: each doubling of the stored depth value is one band.
        let z = max(in.clip.z, 1e-12);
        let band = fract(log2(z) * 0.5);
        return vec4<f32>(band, fract(band * 3.0), 1.0 - band, 1.0);
    }
    if dbg(8u) && in.surface3.w < 0.001 && mat.triplanar.x > 0.0 {
        return vec4<f32>(1.0, 0.0, 1.0, 1.0);
    }
    if dbg(16u) && in.surface3.w < 0.001 && mat.triplanar.x <= 0.0 {
        return vec4<f32>(0.0, 1.0, 1.0, 1.0);
    }
    if in.surface3.w > 7.5 {
        return vegetation_shade(in);
    }
    // Most world props use the default material. Keep them on the cheap,
    // conventional path; authored wood/dirt/grass/sand/snow/cave profiles
    // continue through the full procedural material evaluation below.
    if in.surface3.w < 0.001 || CUSTOM_MATERIAL > 0.5 {
        let geo_n = normalize(in.world_n);
        // Normal, occlusion-roughness-metallic and emissive maps; neutral
        // 1x1 texels for meshes without them.
        var n: vec3<f32>;
        var orm: vec3<f32>;
        var texel: vec4<f32>;
        var height = 1.0;
        if mat.triplanar.x > 0.0 {
            let t = triplanar_surface(in, geo_n);
            n = t.n;
            orm = t.orm;
            texel = t.albedo;
            height = t.height;
            if dbg(2048u) {
                n = geo_n;
                orm = vec3<f32>(1.0);
            }
        } else {
            let mn = mapped_normal(geo_n, in.seen_p, in.uv);
            n = mn.xyz;
            height = mn.w;
            orm = material_orm(in.uv);
            texel = textureSample(albedo_tex, albedo_sampler, in.uv);
            if u.weathering.w < 0.0 {
                // Upscaling: the colour from a sharper mip; the alpha as the
                // depth prepass read it, so cutouts cover the same pixels.
                texel = vec4<f32>(textureSampleBias(albedo_tex, albedo_sampler, in.uv, u.weathering.w).rgb, texel.a);
            }
        }
        if mat.beds.x > 0.0 {
            let bed = level_beds(mat.beds, mat.bed_colors[0].w, world_p, geo_n);
            texel = vec4<f32>(in_bed(texel.rgb, mat.bed_colors[i32(bed.x)].rgb,
                mat.bed_colors[i32(bed.y)].rgb, bed, mat.beds.w), texel.a);
        }
        var surf: MaterialOut;
        surf.color = in.color * texel;
        surf.normal = n;
        surf.roughness = in.surface.x * orm.y;
        surf.metallic = in.surface.y * orm.z;
        surf.emission = vec3<f32>(0.0);
        surf.soft = 1.0;
        if CUSTOM_MATERIAL > 0.5 {
            // A game's own material function (World::add_material).
            var m: MaterialIn;
            m.world_pos = world_p;
            m.seen_pos = in.seen_p;
            m.object_pos = in.obj_p;
            m.normal = n;
            m.view_dir = normalize(-in.seen_p);
            m.uv = in.uv;
            m.time = u.time;
            m.params = custom_params();
            surf = custom_material(m, surf);
            surf.normal = normalize(surf.normal);
        }
        let ao_raw = screen_ao_sample(in.clip.xy, u.ao_strength);
        if u.weathering.x + u.weathering.y > 0.0 && !dbg(2048u) && !trial(19u) {
            surf = weather_surface(surf, world_p, height, ao_raw);
        }
        if mat.growth.x + mat.growth.y + mat.growth.z > 0.0 && !dbg(2048u) && !trial(19u) {
            surf = grow_surface(surf, world_p, length(fwidth(in.seen_p)), geo_n, height);
        }
        // Snow: on what looks up under the open sky, over the finest bumps.
        let up = up_at(world_p);
        let lifts = dot(geo_n, up);
        let snow = snow_here(world_p.xz);
        if snow > 0.0 && CUSTOM_MATERIAL < 0.5 && mat.growth.w < 0.5 && in.surface.z <= 0.0 && !dbg(2048u) {
            let foot = pixel_foot(in.seen_p);
            var lies = snow_lies(snow, lifts * 0.6 + dot(surf.normal, up) * 0.4, world_p, foot);
            if lies > 0.0 {
                lies *= rain_exposure(world_p, geo_n);
                surf.color = vec4<f32>(mix(surf.color.rgb, snow_colour(world_p, foot), lies), surf.color.a);
                surf.roughness = mix(surf.roughness, 0.82, lies);
                surf.metallic *= 1.0 - lies;
                surf.normal = normalize(mix(surf.normal, geo_n, lies * 0.75));
            }
        }
        // Rain: a film that darkens porous surfaces and makes them glossy,
        // and on faces that look up, puddles with rings where drops land.
        if u.weather.x > 0.0 && !dbg(2048u) {
            let exposure = rain_exposure(world_p, geo_n);
            let facing = smoothstep(-0.2, 0.3, lifts) * mix(0.85, 1.0, saturate(lifts));
            let wet = u.weather.x * exposure * facing;
            let porous = smoothstep(0.2, 0.6, surf.roughness) * (1.0 - surf.metallic);
            surf.color = vec4<f32>(surf.color.rgb * mix(1.0, 0.45, wet * porous), surf.color.a);
            // The film fills the finest bumps: smoother, and a little flatter.
            surf.roughness = mix(surf.roughness, min(surf.roughness, 0.3), wet);
            surf.normal = normalize(mix(surf.normal, geo_n, wet * 0.35));
            let level = u.weather.y * exposure * smoothstep(0.88, 0.98, lifts);
            if level > 0.0 {
                let water = puddle_water(world_p.xz, height, mat.has_normal > 0.5, level);
                if water > 0.0 {
                    var slope = vec2<f32>(0.0);
                    if u.weather.z > 0.0 {
                        slope = rain_rings(world_p.xz, u.time) * 0.35 * u.weather.z;
                    }
                    let still = normalize(up + vec3<f32>(-slope.x, 0.0, -slope.y));
                    surf.normal = normalize(mix(surf.normal, still, water));
                    surf.roughness = mix(surf.roughness, 0.02, water);
                    surf.color = vec4<f32>(surf.color.rgb * mix(1.0, 0.8, water), surf.color.a);
                }
            }
        }
        let l = sun_from(world_p);
        let ndl = max(dot(surf.normal, l), 0.0);
        let sunned_side = mix(ndl, wrapped(ndl), surf.soft);
        let base = surf.color;
        // Blades in the current let the light through, like a tree's leaves.
        let blade = in.surface2.w < -0.5;
        var sunned = world_p;
        if blade {
            sunned = veg_sun_probe(world_p, BLADE_DEEP);
        }
        let vis = surface_sun(sunned, geo_n);
        var through = vec3<f32>(0.0);
        if blade {
            through = veg_sun_through_leaves(base.rgb, surf.normal, world_p, vis, 1.0, 0.0);
        }
        let lit = shade_surface_ao(base.rgb, surf.normal, world_p, surf.roughness,
                surf.metallic, vis, sunned_side, orm.x, in.clip.xy, ao_raw)
            + through
            + base.rgb * torch_light(world_p, surf.normal)
            + select(in.glow.rgb, base.rgb, in.glow.r < 0.0) * (in.surface.z * 3.0 * in.glow.a)
            + material_emission(in.uv)
            + surf.emission;
        return vec4<f32>(haze(lit, world_p), base.a);
    }

    let seed = in.surface2.y;
    let leaf_tex = textureSample(albedo_tex, albedo_sampler, in.uv);    // Imported cutouts own the visible silhouette for SpeedTree-style foliage.
    if leaf_tex.a < 0.08 {
        gone = true; // no return: `silhouette` and `material_dx` below read the neighbours
    }
    // Foliage cards stay on the opaque path. Each card is a compact proxy for
    // many leaves: one deterministic leaf is evaluated per UV cell, so the
    // mesh can remain cheap without presenting large rectangular panels.
    let is_broadleaf = in.surface3.w > 5.5 && in.surface3.w < 6.5;
    let is_needled = in.surface3.w > 6.5 && in.surface3.w < 7.5;
    if is_broadleaf || is_needled {
        // A deliberately overlapping field: cells are only a sampling lattice,
        // not visible tiles. Warped coordinates and generous silhouettes hide
        // the lattice while keeping the fragment cost constant.
        let grid = select(vec2<f32>(7.0, 6.0), vec2<f32>(6.0, 9.0), is_broadleaf);
        let leaf_uv = in.uv * grid;
        let cell = floor(leaf_uv + vec2<f32>(0.37, 0.19));
        let cell_hash = hash31(vec3<f32>(cell, seed));
        let cell_hash2 = hash31(vec3<f32>(cell + vec2<f32>(19.0, 7.0), seed + 13.0));
        let local = fract(leaf_uv + vec2<f32>(0.37, 0.19)) - vec2<f32>(0.5);
        let offset = (vec2<f32>(cell_hash, cell_hash2) - vec2<f32>(0.5)) * 0.34;
        let angle = (cell_hash * 2.0 - 1.0) * 1.7;
        let leaf_local = rotate2(local - offset, angle);
        var silhouette = 0.0;
        if is_broadleaf {
            let length = 0.48 + cell_hash2 * 0.14;
            let width = 0.25 + cell_hash * 0.10;
            let taper = max(1.0 - abs(leaf_local.y) / max(length, 0.01), 0.0);
            silhouette = taper * taper - abs(leaf_local.x) / max(width, 0.01);
        } else {
            let length = 0.52 + cell_hash2 * 0.16;
            let width = 0.085 + cell_hash * 0.045;
            silhouette = 1.0 - abs(leaf_local.x) / width - abs(leaf_local.y) / length;
        }
        // Smooth the analytic cutout over a pixel footprint. Hard, high-frequency
        // discard edges were the source of the close-range shimmer/noise.
        let edge = max(fwidth(silhouette), 0.015);
        if silhouette <= -edge {
            gone = true;
            return vec4<f32>(0.0);
        }
        let vein = select(0.0, exp(-abs(leaf_local.x) * 24.0) * 0.10, is_broadleaf);
        let base_leaf = in.color * leaf_tex;
        let coverage = smoothstep(-edge, edge, silhouette);
        let variation = 0.90 + cell_hash * 0.15 + cell_hash2 * 0.07;
        let leaf_tone = select(vec3<f32>(0.22, 0.38, 0.15), vec3<f32>(0.40, 0.58, 0.20), is_broadleaf);
        let leaf_base = base_leaf.rgb * leaf_tone * variation + base_leaf.rgb * vein;
        let n = normalize(in.world_n);
        let l = sun_from(world_p);
        let ndl = dot(n, l);
        let front = max(ndl, 0.0);
        let transmission = max(-ndl, 0.0) * select(0.10, 0.24, is_broadleaf);
        let wrap = front * 0.55 + 0.45;
        let vis = surface_sun(world_p, n);
        var sky: SceneLight;
        sky.sky_up = u.sky_up;
        sky.sky_horizon = u.sky_horizon;
        sky.sky_down = u.sky_down;
        sky.dir = sun_from(world_p);
        sky.sky_side = u.sky_side.rgb;
        // Cards stand in for leaves facing every way: light them with the
        // sky's average rather than the card's own normal.
        let sky_fill = (sky_irradiance(n, sky) + sky_irradiance(vec3<f32>(0.0, 1.0, 0.0), sky)) * 0.5;
        let light = u.ambient * sky_fill + wrap * wrap * (1.0 - u.ambient) * u.light_color * vis + transmission;
        return vec4<f32>(haze(leaf_base * light, world_p), coverage);
    }

    // Default-material meshes have no authored orientation and carry a zero
    // vector. Never normalize that sentinel: NaNs here contaminate every
    // procedural sample and turn otherwise valid houses/props into black.
    let orientation_raw = in.surface3.xyz;
    let has_orientation = dot(orientation_raw, orientation_raw) > 0.001;
    let axis = normalize(select(vec3<f32>(0.0, 1.0, 0.0), orientation_raw, has_orientation));
    let orientation_use = select(1.0, abs(axis.y) + abs(axis.x) * 0.5 + abs(axis.z) * 0.5, has_orientation);
    let oriented_p = world_p + axis * dot(world_p, axis) * (orientation_use - 1.0);
    let warped = oriented_p * in.surface.w + vec3<f32>(seed * 1.37, seed * 0.71, seed * 2.11);
    let warp = vec3<f32>(
        fbm3(warped * 0.17 + vec3<f32>(11.0, 3.0, 7.0), in.surface2.w),
        fbm3(warped * 0.17 + vec3<f32>(2.0, 17.0, 5.0), in.surface2.w),
        fbm3(warped * 0.17 + vec3<f32>(7.0, 5.0, 19.0), in.surface2.w));
    let sample_p = warped + (warp - vec3<f32>(0.5)) * in.surface2.z * 3.0;
    let ridge = ridged3(sample_p * 0.65, in.surface2.w);
    let seen_oriented = in.seen_p + axis * dot(in.seen_p, axis) * (orientation_use - 1.0);
    let material_dx = dpdx(seen_oriented * in.surface.w);
    let material_dy = dpdy(seen_oriented * in.surface.w);
    let footprint = max(length(material_dx), length(material_dy));
    let lod = log2(max(footprint, 0.0001));
    let fine_visibility = 1.0 - smoothstep(-4.0, -0.35, lod);
    let medium_visibility = 1.0 - smoothstep(-1.4, 1.8, lod);

    // Evaluate only the profile this surface uses. Profiles are per material,
    // so neighbouring pixels take the same branch and the GPU skips the rest.
    // 1 wood, 2 sand, 3 dirt, 4 grass, 5 snow (grass base under a snow cover).
    let profile = i32(round(in.surface3.w));
    var material_grain = 0.0;
    var material_strata = 0.0;
    var fine_detail = 0.0;
    var wood_tone = 1.0;
    var fine_color = 1.0;
    var wood_fine = 0.0;
    switch profile {
        case 1: {
            // A separate, much finer directional fiber field. Narrow valleys
            // darken the wood and also perturb the normal, so grain remains
            // readable at distance.
            let axis_coord = dot(world_p, axis);
            let cross_coord = world_p - axis * axis_coord;
            let wood_bands = 0.5 + 0.5 * sin(axis_coord * in.surface.w * 2.6
                + fbm3(cross_coord * 0.75 + vec3<f32>(seed, 4.0, 9.0), in.surface2.w) * 3.8);
            let wood_grain = pow(clamp(wood_bands, 0.0, 1.0), 1.7);
            let wood_fine_signed = musgrave3(
                axis * axis_coord * in.surface.w * 18.0
                    + cross_coord * vec3<f32>(7.0, 3.0, 11.0)
                    + vec3<f32>(seed * 2.3, seed * 0.37, seed * 1.71),
                0.52,
                2.5);
            wood_fine = smoothstep(-0.18, 0.42, wood_fine_signed);
            material_grain = wood_grain * 0.72 + wood_fine * 0.28;
            material_strata = wood_grain - 0.5;
            fine_detail = (wood_fine - 0.5) * fine_visibility;
            wood_tone = 0.56 + material_grain * 0.78;
            fine_color = 0.82 + wood_fine * 0.34;
        }
        case 2: {
            let sand_plane_a = select(world_p.yz, world_p.xy, abs(axis.z) > 0.5);
            let sand_plane = select(sand_plane_a, world_p.xz, abs(axis.y) > 0.5);
            let sand_base = sand_plane * in.surface.w * 0.22 + vec2<f32>(seed * 0.031, seed * 0.071);
            let sand_a = sand_layer(sand_base, seed);
            let sand_b = sand_layer(rotate2(sand_base, 0.19) * 1.27, seed + 19.0);
            let sand_pattern = mix(sand_a, sand_b, smoothstep(0.18, 0.82,
                fbm3(vec3<f32>(sand_base * 1.8, seed + 41.0), 0.5)));
            var sand_grit = 0.0;
            if fine_visibility > 0.0 {
                sand_grit = musgrave3(vec3<f32>(sand_plane * in.surface.w * 7.5, seed + 67.0), 0.52, 2.35);
            }
            material_grain = sand_pattern;
            material_strata = sand_pattern - 0.5;
            fine_detail = sand_grit * fine_visibility;
            wood_tone = 0.72 + material_grain * 0.55;
        }
        case 3: {
            let dirt = dirt_profile(oriented_p * 0.75, seed, in.surface2.w);
            material_grain = dirt.x * 0.62 + dirt.y * 0.38;
            material_strata = dirt.y - 0.5;
            fine_detail = dirt.z * fine_visibility;
            wood_tone = 0.72 + material_grain * 0.45;
            fine_color = 0.82 + fine_detail * 0.25;
        }
        default: {
            let grass = grass_profile(oriented_p * 0.62, seed, in.surface2.w);
            material_grain = grass.x * 0.52 + grass.y * 0.30 + grass.z * 0.18;
            material_strata = grass.y - 0.5;
            fine_detail = (grass.z - 0.5) * fine_visibility;
            wood_tone = 0.74 + material_grain * 0.48;
            fine_color = 0.78 + fine_detail * 0.38;
        }
    }
    let detail = (in.surface.x * 0.13 + 0.045) * fine_detail;
    let n = normalize(in.world_n + vec3<f32>(detail, detail * 0.35, -detail));
    let l = sun_from(world_p);
    let ndl = max(dot(n, l), 0.0);
    let texel = textureSample(albedo_tex, albedo_sampler, in.uv);
    let layer = 1.0 + (material_strata * in.surface2.x * medium_visibility + (ridge - 0.5) * 0.55) * 0.32;
    // Tone and layering shade the colour only. Scaling alpha with them made
    // opaque surfaces partly transparent once alpha-to-coverage was enabled.
    let base = vec4<f32>(in.color.rgb * texel.rgb * layer * wood_tone * fine_color, in.color.a * texel.a);
    // Soft wrap lighting — enough contrast for smooth heightfields to read as
    // hills. Sky and sun share one budget, so raising ambient fills the shadows
    // instead of blowing out everything the sun already reaches.
    let sunned_side = wrapped(ndl);
    let vis = surface_sun(world_p, n);
    let ao_raw = screen_ao_sample(in.clip.xy, u.ao_strength);
    var lit = shade_surface_ao(base.rgb, n, world_p, in.surface.x, in.surface.y, vis, sunned_side, 1.0, in.clip.xy, ao_raw);
    lit += base.rgb * torch_light(world_p, n);
    let glint = smoothstep(0.92, 0.99, material_grain) * in.surface.z
        + smoothstep(0.72, 0.98, wood_fine) * select(0.0, 0.025, profile == 1);
    lit += vec3<f32>(1.0, 0.86, 0.62) * glint * 0.08;
    // Cave formations carry restrained mineral emission: pale calcite and
    // green/blue bioluminescent polish remain readable beyond the headlamp's
    // hot spot without turning the whole cave into a self-lit scene.
    let calcite = smoothstep(0.62, 0.86, min(in.color.r, min(in.color.g, in.color.b)));
    let bio = smoothstep(1.15, 1.75, in.color.g - in.color.r + in.color.b * 0.25);
    lit += vec3<f32>(1.0, 0.78, 0.52) * calcite * 0.055;
    lit += vec3<f32>(0.18, 0.95, 0.72) * bio * 0.12;
    // Soft fresnel rim for translucent surfaces (keep grazing alpha modest so
    // water stays see-through from typical third-person angles).
    var alpha = base.a;
    if alpha < 0.999 {
        let view = normalize(-in.seen_p);
        let fresnel = pow(max(1.0 - max(dot(n, view), 0.0), 0.0), 2.0);
        alpha = mix(alpha, min(alpha + 0.18, 0.55), fresnel * 0.65);
    } else {
        alpha = 1.0;
    }
    let coverage_dir = normalize(in.surface4.xyz);
    let facing = dot(n, coverage_dir);
    let directional = smoothstep(in.surface4.w - in.surface5.x,
        in.surface4.w + in.surface5.x, facing);
    // Normal-weighted triplanar breakup keeps deposits natural on arbitrary
    // rocks and avoids privileging the XZ plane on walls or overhangs. Skipped
    // entirely where no cover can land (most surfaces, and every downward face).
    var overlay_mix = 0.0;
    var snow_fine = 0.0;
    if in.surface5.y > 0.0 && directional > 0.0 {
        let tri_weights = abs(n) / max(dot(abs(n), vec3<f32>(1.0)), 0.001);
        let tri_noise = fbm3(world_p.yzx * 0.55 + vec3<f32>(seed, 37.0, 11.0), 0.5) * tri_weights.x
            + fbm3(world_p.zxy * 0.55 + vec3<f32>(seed + 17.0, 7.0, 19.0), 0.5) * tri_weights.y
            + fbm3(world_p.xyz * 0.55 + vec3<f32>(seed + 31.0, 13.0, 5.0), 0.5) * tri_weights.z;
        let breakup = smoothstep(0.30, 0.72, tri_noise);
        overlay_mix = clamp(directional * breakup * in.surface5.y, 0.0, 1.0);
        if overlay_mix > 0.0 {
            snow_fine = musgrave3(world_p * in.surface.w * 4.5 + vec3<f32>(seed, 61.0, 23.0), 0.52, 2.25);
        }
    }
    if overlay_mix > 0.0 {
        let overlay_color = vec3<f32>(0.78 + snow_fine * 0.12, 0.84 + snow_fine * 0.10, 0.94 + snow_fine * 0.06);
        let overlay_base = mix(base.rgb, overlay_color, overlay_mix);
        let overlay_lit = shade_surface_ao(overlay_base, n, world_p, in.surface5.z, in.surface5.w, vis, sunned_side, 1.0, in.clip.xy, ao_raw);
        let snow_bump = snow_fine * overlay_mix * select(0.0, 0.055, in.surface3.w > 4.5);
        let snow_sparkle = snow_bump * smoothstep(0.55, 0.95, dot(n, normalize(u.light_dir)))
            * vec3<f32>(0.32, 0.48, 0.72);
        let overlay_specular = mix(0.0, 0.06 * (1.0 - in.surface5.z), overlay_mix)
            + snow_bump * 0.22;
        lit = mix(lit, overlay_lit, overlay_mix) + overlay_specular + snow_sparkle;
    }
    let emission = base.rgb * in.surface.z * 3.0;
    return vec4<f32>(haze(lit + emission, world_p), alpha);
}

// Wildflowers (VoxelTerrain::with_flowers): the same numbers as
// voxel_terrain::flower_field on the CPU, so planted flowers stand in the
// coloured fields. Integer hashing, exact on both sides.
fn flower_hash(x: i32, z: i32, salt: u32) -> f32 {
    var h = (u32(x) * 0x9E3779B1u) ^ (u32(z) * 0x85EBCA77u) ^ (salt * 0xC2B2AE3Du);
    h = h ^ (h >> 15u);
    h = h * 0x2C1B3C6Du;
    h = h ^ (h >> 12u);
    h = h * 0x297A2D39u;
    h = h ^ (h >> 15u);
    return f32(h >> 8u) / 16777216.0;
}

fn flower_noise(q: vec2<f32>, salt: u32) -> f32 {
    let f = floor(q);
    let i = vec2<i32>(f);
    let t = q - f;
    let s = t * t * (3.0 - 2.0 * t);
    let a = flower_hash(i.x, i.y, salt);
    let b = flower_hash(i.x + 1, i.y, salt);
    let c = flower_hash(i.x, i.y + 1, salt);
    let d = flower_hash(i.x + 1, i.y + 1, salt);
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn flower_color(i: i32) -> vec3<f32> {
    // voxel_terrain::FLOWER_COLORS, linear.
    switch i {
        case 0 { return vec3<f32>(0.847, 0.033, 0.010); }
        case 1 { return vec3<f32>(0.956, 0.571, 0.010); }
        case 2 { return vec3<f32>(0.233, 0.073, 0.787); }
        case 3 { return vec3<f32>(0.956, 0.171, 0.420); }
        default { return vec3<f32>(0.934, 0.871, 0.604); }
    }
}

// (amount 0..1, colour) of the flowers at ground position q.
fn flower_field(q: vec2<f32>) -> vec4<f32> {
    let b = q + 34.0 * (vec2<f32>(flower_noise(q / 47.0, 7u), flower_noise(q / 47.0, 8u)) - 0.5);
    let field = 0.58 * flower_noise(b / 64.0, 1u) + 0.3 * flower_noise(b / 23.0, 2u)
        + 0.12 * flower_noise(b / 9.0, 6u);
    let amount = smoothstep(0.55, 0.75, field);
    let w = q + 60.0 * (vec2<f32>(flower_noise(q / 90.0, 3u), flower_noise(q / 90.0, 4u)) - 0.5);
    let c = vec2<i32>(floor(w / 170.0));
    let i = min(i32(flower_hash(c.x, c.y, 5u) * 5.0), 4);
    return vec4<f32>(flower_color(i), amount);
}

// Painted streamed ground: struct GroundPaint comes from
// render::ground_paint::ground_paint_wgsl. Group 2 of the voxel pipelines.
@group(2) @binding(8) var gp_albedo: texture_2d_array<f32>;
@group(2) @binding(9) var gp_normal: texture_2d_array<f32>;
@group(2) @binding(10) var gp_orm: texture_2d_array<f32>;
@group(2) @binding(11) var gp_sampler: sampler;
@group(2) @binding(12) var gp_near: texture_2d<u32>;
@group(2) @binding(13) var gp_far: texture_2d<u32>;
@group(2) @binding(14) var gp_map_sampler: sampler;
@group(2) @binding(16) var gp_view: texture_2d<u32>;
@group(2) @binding(15) var<uniform> gp: GroundPaint;
@group(2) @binding(17) var sward_near_map: texture_2d<f32>;
@group(2) @binding(18) var sward_far_map: texture_2d<f32>;
// The stored ground (crate::render::ground_store): its paint kept in square
// rings round the camera, a layer a ring. Colour and roughness; bumps (the
// inner rings); broad and fine noise, whether it may be used, beds on slopes;
// and how far each tile has come in.
@group(2) @binding(19) var gs_color: texture_2d_array<f32>;
@group(2) @binding(20) var gs_bumps: texture_2d_array<f32>;
@group(2) @binding(21) var gs_aux: texture_2d_array<f32>;
@group(2) @binding(22) var gs_tiles: texture_2d_array<f32>;
struct GroundStore {
    // xz: the middle of the rings, y: the ground's noise seed, w: 1 when on.
    at: vec4<f32>,
};
@group(2) @binding(23) var<uniform> gs: GroundStore;

fn gfbm3_lod(p: vec3<f32>, gain: f32, foot: f32) -> f32 {
    return fbm3_lod(p, gain, foot);
}

fn gfbm3v_lod(p: vec3<f32>, gain: f32, foot: f32) -> vec3<f32> {
    return fbm3v_lod(p, gain, foot);
}

// How much brighter the blades read than flat ground of the same albedo.
const SWARD_MATCH: f32 = 0.78;
// The sward's floor under the blades: how dark, and how much of the ground.
const SWARD_FLOOR: f32 = 0.45;
// Blades lit through by the sun read a little warmer than flat ground.
const SWARD_SUN: vec3<f32> = vec3<f32>(1.05, 1.0, 0.86);
const SWARD_FLOOR_AMOUNT: f32 = 0.6;

// How much of the plants' colour is seen from afar, and where it takes over
// from the plants themselves: flowers end at 50 to 70 m, bushes at 120.
const PLANTS_MATCH: f32 = 0.85;
const PLANTS_FROM: f32 = 45.0;
const PLANTS_TO: f32 = 125.0;

// The sward at a point, as a ground map has it (crate::ground_map).
struct SwardAt {
    cover: f32,
    green: f32,
    grain: f32,
    wild: f32,
    // How much painted ground keeps its own colour under thin grass.
    soil: f32,
    // How far inside the map: 1 more than four cells in, 0 outside, so the
    // next map takes over smoothly.
    w: f32,
};

fn sward_at(tex: texture_2d<f32>, m: vec4<f32>, xz: vec2<f32>) -> SwardAt {
    var o: SwardAt;
    if m.w < 2.0 {
        return o;
    }
    let f = (xz - m.xy) / m.z;
    let top = m.w - 1.0;
    let inside = min(min(f.x, f.y), min(top - f.x, top - f.y));
    if inside <= 0.0 {
        return o;
    }
    let g = textureSampleLevel(tex, gp_map_sampler, (f + 0.5) / vec2<f32>(textureDimensions(tex)), 0.0);
    o.green = g.g;
    o.grain = g.b;
    o.wild = g.a * (1.0 - g.b);
    o.cover = max(max(g.g, g.b), o.wild);
    o.soil = g.r;
    o.w = smoothstep(0.0, 4.0, inside);
    return o;
}

fn sward_mix(a: SwardAt, b: SwardAt, k: f32) -> SwardAt {
    var o: SwardAt;
    o.cover = mix(a.cover, b.cover, k);
    o.green = mix(a.green, b.green, k);
    o.grain = mix(a.grain, b.grain, k);
    o.wild = mix(a.wild, b.wild, k);
    o.soil = mix(a.soil, b.soil, k);
    return o;
}

// The plants on the wide map (its second square): their colour and the share
// of the ground they cover. Only inside it.
fn sward_plants(m: vec4<f32>, xz: vec2<f32>) -> vec4<f32> {
    let f = (xz - m.xy) / m.z + vec2<f32>(0.5, m.w + 0.5);
    let g = textureSampleLevel(sward_far_map, gp_map_sampler, f / vec2<f32>(textureDimensions(sward_far_map)), 0.0);
    return vec4<f32>(g.rgb * g.rgb, g.a);
}

struct GpSample {
    albedo: vec3<f32>,
    n: vec3<f32>,
    // x: occlusion, y: roughness, z: relief height (0 deepest).
    orh: vec3<f32>,
};

struct GpFlatOut {
    sample: GpSample,
    albedo0: vec3<f32>,
    nm: vec4<f32>,
    orm: vec4<f32>,
};

fn gp_tile(i: i32) -> f32 {
    return gp.inv_tile[i / 4][i % 4];
}

fn gp_nscale(i: i32) -> f32 {
    return gp.normal_scale[i / 4][i % 4];
}

// How far inside a map a point is, faded over `fade` metres at its edge.
fn gp_inside(m: vec4<f32>, xz: vec2<f32>, fade: f32) -> f32 {
    if m.w < 2.0 {
        return 0.0;
    }
    let span = m.z * (m.w - 1.0);
    let d = min(xz - m.xy, m.xy + vec2<f32>(span) - xz);
    return smoothstep(0.0, fade, min(d.x, d.y));
}

fn gp_weights(xz: vec2<f32>) -> GpWeights {
    var o: GpWeights;
    let count = i32(gp.info.x);
    let near = gp_inside(gp.near, xz, 12.0);
    if near > 0.0 {
        gp_map_add(&o, gp_near, gp.near, xz, near, count);
    }
    // Round a portal's far end: its own fine map (see GroundPaint.view).
    var view = 0.0;
    if near < 1.0 {
        view = gp_inside(gp.view, xz, 12.0) * (1.0 - near);
        if view > 0.0 {
            gp_map_add(&o, gp_view, gp.view, xz, view, count);
        }
    }
    if near + view < 1.0 {
        let far = gp_inside(gp.far, xz, 200.0) * (1.0 - near - view);
        if far > 0.0 {
            gp_map_add(&o, gp_far, gp.far, xz, far, count);
        }
        // On to the horizon by a coarser map: unpainted, a far mountain showed
        // the plain colours of its rock, and others as one came nearer.
        let outer = gp_inside(gp.outer, xz, 200.0) * (1.0 - near - view - far);
        if outer > 0.0 {
            gp_map_add_from(&o, gp_far, i32(gp.far.w), gp.outer, xz, outer, count);
        }
    }
    return o;
}

// What a steep face wears instead of the layers that lie on level ground
// only (GroundLayers::with_level_only). The rock of a wall stands out over
// the ground at its foot and the paint is looked up from above: there it is
// the meadow's, which then ran up the rock. The other layers painted a little
// way behind the face take their place, in the shares they have there.
fn gp_on_a_wall(wt: ptr<function, GpWeights>, xz: vec2<f32>, n: vec3<f32>) {
    let steep = 1.0 - smoothstep(0.6, 0.78, n.y);
    var level = 0.0;
    if steep > 0.0 {
        for (var k = 0; k < (*wt).n; k++) {
            level += select(0.0, (*wt).w[k], gp_level_only((*wt).id[k]));
        }
    }
    if level <= 0.0 {
        return;
    }
    var behind: GpWeights;
    var total = 0.0;
    // Past the fine map a cell is wider than all three steps: one look tells
    // the same as three.
    let coarse = gp_inside(gp.near, xz, 12.0) <= 0.0 && gp_inside(gp.view, xz, 12.0) <= 0.0;
    for (var s = select(1, 2, coarse); s <= select(3, 2, coarse); s++) {
        let there = gp_weights(xz - normalize(n.xz) * 0.8 * f32(s));
        for (var k = 0; k < there.n; k++) {
            if !gp_level_only(there.id[k]) {
                gp_add(&behind, there.id[k], there.w[k]);
                total += there.w[k];
            }
        }
    }
    if total < 0.02 {
        // Nothing but meadow far and wide: the land's rock for walls.
        for (var i = 0; i < i32(gp.info.x); i++) {
            if (u32(gp.mean_orm[i].z) & 8u) != 0u {
                gp_add(&behind, i, 1.0);
                total = 1.0;
            }
        }
        if total < 0.02 {
            return;
        }
    }
    for (var k = 0; k < (*wt).n; k++) {
        if gp_level_only((*wt).id[k]) {
            (*wt).w[k] *= 1.0 - steep;
        }
    }
    for (var k = 0; k < behind.n; k++) {
        gp_add(wt, behind.id[k], behind.w[k] / total * level * steep);
    }
}

fn gp_level_only(i: i32) -> bool {
    return (u32(gp.mean_orm[i].z) & 4u) != 0u;
}

// Hex-tile sampling (after Mikkelsen, "Practical Real-Time Hex-Tiling",
// 2022): the texture is laid down in hex cells, each at its own random place
// and turn, and the cells blend at their edges by the relief height, so no
// square grid of repeats is left. Use it on BOTH upright projections of
// painted terrain (including distant banks), and all axes underground.
struct GpHex {
    albedo: vec3<f32>,
    nm: vec4<f32>,
    orm: vec4<f32>,
};

fn gp_pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn gp_hash3(c: vec2<i32>) -> vec3<f32> {
    let a = gp_pcg(bitcast<u32>(c.x) ^ gp_pcg(bitcast<u32>(c.y) + 0x9e3779b9u));
    let b = gp_pcg(a);
    let d = gp_pcg(b);
    return vec3<f32>(f32(a >> 8u), f32(b >> 8u), f32(d >> 8u)) * (1.0 / 16777216.0);
}

// The layer exposed rock is drawn in at a place (-1: none): that of its
// part of the world (GroundLayers::with_exposed_rock_within), or the
// world's one.
fn gp_exposed_layer(xz: vec2<f32>) -> i32 {
    for (var k = 0; k < GP_ROCK_AREAS; k++) {
        let layer = gp.rock_area_layer[k / 4][k % 4];
        if layer < 0.5 {
            break;
        }
        let a = gp.rock_areas[k];
        if all(xz >= a.xy) && all(xz <= a.zw) {
            return i32(layer) - 1;
        }
    }
    return i32(gp.info.w) - 1;
}

// Wall and floor indices, a presence flag and which box (-1: the default).
// Boxes are in priority order. Only called for cave surfaces, before
// sampling the selected layers.
fn gp_under_at(p: vec3<f32>) -> vec4<f32> {
    for (var b = 0; b < GP_UNDER_AREAS / GP_UNDER_BLOCK; b++) {
        let block = gp.under_blocks[b * 2];
        if block.w == 0.0 { break; }
        if any(p < block.xyz) || any(p > gp.under_blocks[b * 2 + 1].xyz) { continue; }
        let first = b * GP_UNDER_BLOCK * 2;
        for (var k = first; k < first + GP_UNDER_BLOCK * 2; k += 2) {
            let lo = gp.under_areas[k];
            if lo.w == 0.0 { break; }
            let hi = gp.under_areas[k + 1];
            if all(p >= lo.xyz) && all(p <= hi.xyz) {
                return vec4<f32>(lo.w - 1.0, hi.w - 1.0, 1.0, f32(k));
            }
        }
    }
    return vec4<f32>(gp.under_land.xyz, -1.0);
}

// Only the default cave pair forces hex cells. Other layers keep their
// own tiling so a wall of masonry can have continuous courses.
fn gp_under_layer(i: i32) -> bool {
    return gp.under_land.z > 0.5 && (i == i32(gp.under_land.x) || i == i32(gp.under_land.y));
}

// A set with a direction (Tiling::Upright, Tiling::Bedded) on a steep face: its cells move along the
// wall only, so a bed runs level from one end of the cliff to the other.
// Moved up and down and turned as well, pale beds in dark rock became torn
// stripes.
fn gp_level_beds(i: i32) -> bool {
    return gp.mean_orm[i].w > 0.5;
}

// A set whose pale beds are rare (Tiling::Bedded).
fn gp_rare_beds(i: i32) -> bool {
    return gp.mean_orm[i].w > 1.1 && gp.mean_orm[i].w < 1.4;
}

// One hex cell's sample: moved and turned by the cell's hash. The normal's
// xy are turned back into the frame of `uv` (x along +u, y along -v).
fn gp_hex_one(i: i32, uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, cell: vec2<i32>, turn: f32, detail: f32) -> GpHex {
    var h = gp_hash3(cell);
    let level = gp_level_beds(i);
    let a = select((h.z - 0.5) * turn * 6.2831853, 0.0, level);
    let c = cos(a);
    let sn = sin(a);
    let r = mat2x2<f32>(c, sn, -sn, c);
    // Vary the size of exposed outcrops too. Keep the authored scale
    // underground. Rotate the tangent normal without the scale factor.
    let scale = select(0.64 + 0.72 * fract(17.31 * h.x), 1.0, level || gp_under_layer(i));
    if level {
        h.y = 0.0;
    }
    let m = r * scale;
    let uv2 = m * uv + h.xy;
    var o: GpHex;
    o.albedo = textureSampleGrad(gp_albedo, gp_sampler, uv2, i, m * gx, m * gy).rgb;
    // Far off (gp_detail) the normal and ORM maps are their set's means.
    if detail <= 0.0 {
        o.orm = vec4<f32>(gp.mean_orm[i].xy, 0.0, 0.0);
        o.nm = gp.mean_nm[i];
        return o;
    }
    o.orm = textureSampleGrad(gp_orm, gp_sampler, uv2, i, m * gx, m * gy);
    let nm = textureSampleGrad(gp_normal, gp_sampler, uv2, i, m * gx, m * gy);
    let t = r * (nm.xy * 2.0 - 1.0);
    o.nm = vec4<f32>(t * 0.5 + 0.5, nm.z, nm.a);
    return o;
}

// How far a pixel tells cells apart: 1 while it is small beside one, 0 from
// the size of a cell on. `cells`: how many lie side by side across a pixel.
// Every cell shows its own piece of the picture, so beyond that each pixel
// takes the colour of whichever cell its middle falls into: far mountains
// were grainy and flickered at every step. They wear the set's mean instead.
fn gp_cells_seen(cells: f32) -> f32 {
    return 1.0 - smoothstep(0.35, 1.0, cells);
}

// `turn`: how far a cell may turn, as a share of a full circle (0 keeps the
// texture upright, for rock beds on walls). `detail` (gp_detail): how much
// of the normal and ORM maps shows; at 0 they are not fetched.
fn gp_hex(i: i32, laid: vec2<f32>, lx: vec2<f32>, ly: vec2<f32>, turn: f32, detail: f32) -> GpHex {
    var uv = laid;
    var gx = lx;
    var gy = ly;
    let level = gp_level_beds(i);
    if level {
        // Beds of uneven thickness: the picture is stretched here and pressed
        // there up the wall, or its few beds return at even steps as in a
        // striped cloth. The slope stays between a half and one and a half.
        let grow = 1.0 + 0.294 * cos(2.1 * laid.y) + 0.2365 * cos(4.73 * laid.y + 1.0);
        uv.y += 0.14 * sin(2.1 * laid.y) + 0.05 * sin(4.73 * laid.y + 1.0);
        gx.y *= grow;
        gy.y *= grow;
    }
    // A set laid plain (paving, bedded rock) keeps its one repeat on a
    // steep face too: cells would break its joints and seams into pieces.
    if gp.mean_orm[i].w > 1.5 && !gp_under_layer(i) {
        var plain: GpHex;
        plain.albedo = textureSampleGrad(gp_albedo, gp_sampler, uv, i, gx, gy).rgb;
        plain.orm = vec4<f32>(gp.mean_orm[i].xy, 0.0, 0.0);
        plain.nm = gp.mean_nm[i];
        if detail > 0.0 {
            plain.orm = mix(plain.orm, textureSampleGrad(gp_orm, gp_sampler, uv, i, gx, gy), detail);
            plain.nm = mix(plain.nm, textureSampleGrad(gp_normal, gp_sampler, uv, i, gx, gy), detail);
        }
        return plain;
    }
    let seen = gp_cells_seen(sqrt(abs(gx.x * gy.y - gx.y * gy.x)) * 3.4641016);
    if seen <= 0.0 {
        return GpHex(gp.mean_rgb[i].rgb, gp.mean_nm[i], vec4<f32>(gp.mean_orm[i].xy, 0.0, 0.0));
    }
    let st = uv * 3.4641016;
    let sk = vec2<f32>(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
    let base = vec2<i32>(floor(sk));
    let f = fract(sk);
    let fz = 1.0 - f.x - f.y;
    let s = step(0.0, -fz);
    let s2 = 2.0 * s - 1.0;
    let w = vec3<f32>(-fz * s2, s - f.y * s2, s - f.x * s2);
    let si = i32(s);
    let cells = array<vec2<i32>, 3>(base + vec2<i32>(si, si), base + vec2<i32>(si, 1 - si), base + vec2<i32>(1 - si, si));
    var o: GpHex;
    o.albedo = vec3<f32>(0.0);
    o.nm = vec4<f32>(0.0);
    o.orm = vec4<f32>(0.0);
    var total = 0.0;
    for (var k = 0; k < 3; k++) {
        // After the seventh power, a third of the strongest weight
        // contributes less than 0.05% before relief. Always keep the winner.
        if w[k] < max(w.x, max(w.y, w.z)) / 3.0 {
            continue;
        }
        let one = gp_hex_one(i, uv, gx, gy, cells[k], turn, detail);
        // Sharpened, and the higher relief wins at the seam.
        let wk = pow(w[k], 7.0) * mix(1.0, 0.05 + one.nm.a, 0.6);
        o.albedo += one.albedo * wk;
        o.nm += one.nm * wk;
        o.orm += one.orm * wk;
        total += wk;
    }
    let inv = 1.0 / max(total, 1e-6);
    let mean = gp.mean_rgb[i].rgb;
    var color = o.albedo * inv;
    if gp_rare_beds(i) {
        // Most of the picture's pale beds are dark rock here: a cliff has a
        // few of them, and one runs out along the wall as another sets in.
        // (The beds bow a little, or they would end in one line.)
        let bed = laid.y * 1.7 + 0.2 * sin(laid.x * 0.8);
        let run = value_noise(vec2<f32>(laid.x * 0.09, bed), 0x6bedu);
        let over = dot(color - mean, vec3<f32>(1.0)) / max(dot(mean, vec3<f32>(1.0)), 1e-3);
        color = mix(color, mean * 0.45, 0.92 * smoothstep(0.35, 1.1, over) * smoothstep(-0.45, -0.15, run));
    }
    o.albedo = mix(mean, color, seen);
    o.nm = mix(gp.mean_nm[i], o.nm * inv, detail);
    o.orm = mix(vec4<f32>(gp.mean_orm[i].xy, 0.0, 0.0), o.orm * inv, detail);
    return o;
}

// The painted ground's hex lattice (crate::ground_paint::Tiling): one in
// world space for every layer of a pixel, so its cells, their hashes and
// their weights are worked out once, not once per layer. Each cell moves,
// turns and resizes the layer's picture its own way.
struct GpLattice {
    // Cells left out (a third of the strongest weight or less, under 1%
    // after sharpening) weigh 0.
    w: vec3<f32>,
    // cos and sin of each cell's turn.
    r0: vec2<f32>,
    r1: vec2<f32>,
    r2: vec2<f32>,
    o0: vec2<f32>,
    o1: vec2<f32>,
    o2: vec2<f32>,
    scale: vec3<f32>,
    // The strongest cell, whose relief the layers' height blend reads.
    top: i32,
};

fn gp_lattice(xz: vec2<f32>) -> GpLattice {
    let st = xz * gp.lattice.x;
    let sk = vec2<f32>(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
    let base = vec2<i32>(floor(sk));
    let f = fract(sk);
    let fz = 1.0 - f.x - f.y;
    let s = step(0.0, -fz);
    let s2 = 2.0 * s - 1.0;
    let w = vec3<f32>(-fz * s2, s - f.y * s2, s - f.x * s2);
    let si = i32(s);
    let h0 = gp_hash3(base + vec2<i32>(si, si));
    let h1 = gp_hash3(base + vec2<i32>(si, 1 - si));
    let h2 = gp_hash3(base + vec2<i32>(1 - si, si));
    let a = (vec3<f32>(h0.z, h1.z, h2.z) - 0.5) * 6.2831853;
    let c = cos(a);
    let sn = sin(a);
    var o: GpLattice;
    let top_w = max(w.x, max(w.y, w.z));
    // Sharpened: the seam between two cells is narrow.
    let w7 = pow(w, vec3<f32>(7.0));
    o.w = select(vec3<f32>(0.0), w7, w >= vec3<f32>(top_w * 0.5));
    o.r0 = vec2<f32>(c.x, sn.x);
    o.r1 = vec2<f32>(c.y, sn.y);
    o.r2 = vec2<f32>(c.z, sn.z);
    o.o0 = h0.xy;
    o.o1 = h1.xy;
    o.o2 = h2.xy;
    o.scale = 0.8 + 0.4 * fract(17.31 * vec3<f32>(h0.x, h1.x, h2.x));
    o.top = select(select(2, 1, w.y >= w.z), 0, w.x >= w.y && w.x >= w.z);
    return o;
}

// One lattice cell's turn (identity for an upright layer) and offset.
fn gp_cell_rot(lat: GpLattice, k: i32, upright: bool) -> vec2<f32> {
    if upright {
        return vec2<f32>(1.0, 0.0);
    }
    return select(select(lat.r2, lat.r1, k == 1), lat.r0, k == 0);
}

fn gp_cell_off(lat: GpLattice, k: i32) -> vec2<f32> {
    return select(select(lat.o2, lat.o1, k == 1), lat.o0, k == 0);
}

// Layer i's normal map texel in lattice cell k, its xy turned back into the
// frame of `uv` (x along +u, y along -v).
fn gp_cell_nm(i: i32, uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, lat: GpLattice, k: i32, upright: bool) -> vec4<f32> {
    let cs = gp_cell_rot(lat, k, upright);
    let r = mat2x2<f32>(cs.x, cs.y, -cs.y, cs.x);
    let m = r * lat.scale[k];
    let nm = textureSampleGrad(gp_normal, gp_sampler, m * uv + gp_cell_off(lat, k), i, m * gx, m * gy);
    let t = r * (nm.xy * 2.0 - 1.0);
    return vec4<f32>(t * 0.5 + 0.5, nm.z, nm.a);
}

// How much of the normal and ORM maps a pixel at `eye_d` metres shows: far
// off a pixel spans many texels and the filtered maps are their mean anyway,
// so they fade to each set's mean and are not fetched at all.
fn gp_detail(eye_d: f32) -> f32 {
    return 1.0 - smoothstep(45.0, 75.0, eye_d);
}

fn gp_laid_in_cells(i: i32) -> bool {
    return gp.lattice.y > 0.5 && gp.mean_orm[i].w < 1.5 && !gp_under_layer(i);
}

// Seen from above, laid in the lattice's cells. `key_nm`: the strongest
// cell's normal texel, when the height blend already fetched it.
fn gp_flat_lat(i: i32, xz: vec2<f32>, geo: vec3<f32>, lat: GpLattice, detail: f32, dx: vec3<f32>, dy: vec3<f32>, has_key: bool, key_nm: vec4<f32>) -> GpFlatOut {
    let inv_tile = gp_tile(i);
    let uv = vec2<f32>(xz.x, -xz.y) * inv_tile;
    let gx = vec2<f32>(dx.x, -dx.z) * inv_tile;
    let gy = vec2<f32>(dy.x, -dy.z) * inv_tile;
    let upright = gp.mean_orm[i].w > 0.5;
    let mean_nm = gp.mean_nm[i];
    let mean_orm = vec4<f32>(gp.mean_orm[i].xy, 0.0, 0.0);
    var albedo = vec3<f32>(0.0);
    var nm = vec4<f32>(0.0);
    var orm = vec4<f32>(0.0);
    var total = 0.0;
    let seen = gp_cells_seen(sqrt(abs(dx.x * dy.z - dx.z * dy.x)) * gp.lattice.x);
    for (var k = 0; k < 3; k++) {
        if lat.w[k] <= 0.0 || seen <= 0.0 {
            continue;
        }
        let cs = gp_cell_rot(lat, k, upright);
        let r = mat2x2<f32>(cs.x, cs.y, -cs.y, cs.x);
        let m = r * lat.scale[k];
        let uv2 = m * uv + gp_cell_off(lat, k);
        let a = textureSampleGrad(gp_albedo, gp_sampler, uv2, i, m * gx, m * gy).rgb;
        var n1 = mean_nm;
        var o1 = mean_orm;
        if detail > 0.0 {
            if has_key && k == lat.top {
                n1 = key_nm;
            } else {
                let t = textureSampleGrad(gp_normal, gp_sampler, uv2, i, m * gx, m * gy);
                let tr = r * (t.xy * 2.0 - 1.0);
                n1 = vec4<f32>(tr * 0.5 + 0.5, t.z, t.a);
            }
            if !trial(6u) {
                o1 = textureSampleGrad(gp_orm, gp_sampler, uv2, i, m * gx, m * gy);
            }
        }
        // The higher relief wins at the seam.
        let wk = lat.w[k] * mix(1.0, 0.05 + n1.a, 0.6);
        albedo += a * wk;
        nm += n1 * wk;
        orm += o1 * wk;
        total += wk;
    }
    let inv = 1.0 / max(total, 1e-6);
    albedo = mix(gp.mean_rgb[i].rgb, albedo * inv, seen);
    nm = mix(mean_nm, nm * inv, detail);
    orm = mix(mean_orm, orm * inv, detail);
    var t = nm.xyz * 2.0 - 1.0;
    t = vec3<f32>(t.xy * gp_nscale(i), t.z);
    // Whiteout blend onto the ground normal.
    let n = normalize(vec3<f32>(t.x + geo.x, abs(t.z) * geo.y, t.y + geo.z));
    var res: GpFlatOut;
    res.sample = GpSample(albedo, n, vec3<f32>(orm.r, orm.g, nm.a));
    res.albedo0 = albedo;
    res.nm = nm;
    res.orm = orm;
    return res;
}

// Seen from above: u along +x, v along -z. `far` fades in a second, larger
// and turned sample that hides the tiling in the distance. Reuses `nm_in`
// when `has_nm` is true (already sampled by the height-blend relief pass).
fn gp_flat_ex(i: i32, xz: vec2<f32>, geo: vec3<f32>, far: f32, dx: vec3<f32>, dy: vec3<f32>, has_nm: bool, nm_in: vec4<f32>) -> GpFlatOut {
    let inv_tile = gp_tile(i);
    let k = gp_nscale(i);
    let uv = vec2<f32>(xz.x, -xz.y) * inv_tile;
    let gx = vec2<f32>(dx.x, -dx.z) * inv_tile;
    let gy = vec2<f32>(dy.x, -dy.z) * inv_tile;
    let hex = gp_under_layer(i);
    var hx: GpHex;
    if hex {
        hx = gp_hex(i, uv, gx, gy, select(1.0, 0.0, i == i32(gp.under_land.x)), 1.0);
    }
    var albedo0: vec3<f32>;
    if hex {
        albedo0 = hx.albedo;
    } else {
        albedo0 = textureSampleGrad(gp_albedo, gp_sampler, uv, i, gx, gy).rgb;
    }
    var albedo = albedo0;
    if far > 0.0 && !hex {
        let r = mat2x2<f32>(0.8 * 0.27, 0.6 * 0.27, -0.6 * 0.27, 0.8 * 0.27);
        let uv2 = r * uv + vec2<f32>(0.37, 0.71);
        albedo = mix(albedo, textureSampleGrad(gp_albedo, gp_sampler, uv2, i, r * gx, r * gy).rgb, far * 0.5);
    }
    var nm = nm_in;
    if hex {
        nm = hx.nm;
    } else if !has_nm {
        nm = textureSampleGrad(gp_normal, gp_sampler, uv, i, gx, gy);
    }
    var t = nm.xyz * 2.0 - 1.0;
    t = vec3<f32>(t.xy * k, t.z);
    // Whiteout blend onto the ground normal.
    let n = normalize(vec3<f32>(t.x + geo.x, abs(t.z) * geo.y, t.y + geo.z));
    var orm: vec4<f32>;
    if hex {
        orm = hx.orm;
    } else {
        orm = textureSampleGrad(gp_orm, gp_sampler, uv, i, gx, gy);
    }
    let albedo_t = albedo0;
    let n_out = n;
    var res: GpFlatOut;
    res.sample = GpSample(albedo, n_out, vec3<f32>(orm.r, orm.g, nm.a));
    res.albedo0 = albedo_t;
    res.nm = nm;
    res.orm = orm;
    return res;
}

// World-space triplanar for banks and cliffs. Skips projection axes with
// weight < 0.005 and reuses top-down samples when already fetched on slopes.
// `detail` (gp_detail): far off the side views' normal and ORM maps are
// their set's means, as on flat ground; the tiling cells stay.
fn gp_tri_ex(
    i: i32,
    wp: vec3<f32>,
    geo: vec3<f32>,
    detail: f32,
    dx: vec3<f32>,
    dy: vec3<f32>,
    has_y_full: bool,
    y_albedo: vec3<f32>,
    y_orm: vec4<f32>,
    has_y_nm: bool,
    y_nm: vec4<f32>,
) -> GpSample {
    let inv_tile = gp_tile(i);
    let k = gp_nscale(i);
    var w = pow(abs(geo), vec3<f32>(4.0));
    w = w / max(w.x + w.y + w.z, 1e-5);
    let use_x = w.x >= 0.005;
    let use_y = w.y >= 0.005;
    let use_z = w.z >= 0.005;
    w = vec3<f32>(select(0.0, w.x, use_x), select(0.0, w.y, use_y), select(0.0, w.z, use_z));
    w = w / max(w.x + w.y + w.z, 1e-5);
    let sg = select(vec3<f32>(-1.0), vec3<f32>(1.0), geo >= vec3<f32>(0.0));
    let p = wp * inv_tile;
    let ax = dx * inv_tile;
    let ay = dy * inv_tile;
    let hex = gp_under_layer(i);
    // Rock beds on cave walls and roofs keep their direction: the walls
    // layer moves its cells but does not turn them (turned beds swirl).
    // Modest tilt breaks up rows in ordinary rock. Keep strata level.
    let bedded = gp.strata[i].x > 0.0 || (hex && i == i32(gp.under_land.x));
    let side_turn = select(select(0.16, 1.0, hex), 0.0, bedded);

    var albedo = vec3<f32>(0.0);
    var n_acc = vec3<f32>(0.0);
    var o_acc = vec4<f32>(0.0);
    var h_acc = 0.0;

    if use_x {
        let uvx = vec2<f32>(p.z * sg.x, -p.y);
        let xx = vec2<f32>(ax.z * sg.x, -ax.y);
        let xy = vec2<f32>(ay.z * sg.x, -ay.y);
        let hx = gp_hex(i, uvx, xx, xy, side_turn, detail);
        albedo += hx.albedo * w.x;
        o_acc += hx.orm * w.x;
        let nx = hx.nm;
        var tx = nx.xyz * 2.0 - 1.0;
        tx = vec3<f32>(tx.x * k * sg.x, tx.y * k, tx.z);
        tx = vec3<f32>(tx.xy + geo.zy, abs(tx.z) * geo.x);
        n_acc += tx.zyx * w.x;
        h_acc += nx.a * w.x;
    }
    if use_y {
        let top_match = geo.y >= 0.0;
        let uvy = vec2<f32>(p.x * sg.y, -p.z);
        let yx = vec2<f32>(ax.x * sg.y, -ax.z);
        let yy = vec2<f32>(ay.x * sg.y, -ay.z);
        var ny: vec4<f32>;
        if has_y_full && top_match {
            albedo += y_albedo * w.y;
            o_acc += y_orm * w.y;
            ny = y_nm;
        } else if hex {
            let hx = gp_hex(i, uvy, yx, yy, side_turn, detail);
            albedo += hx.albedo * w.y;
            o_acc += hx.orm * w.y;
            ny = hx.nm;
        } else {
            albedo += textureSampleGrad(gp_albedo, gp_sampler, uvy, i, yx, yy).rgb * w.y;
            o_acc += textureSampleGrad(gp_orm, gp_sampler, uvy, i, yx, yy) * w.y;
            if has_y_nm && top_match {
                ny = y_nm;
            } else {
                ny = textureSampleGrad(gp_normal, gp_sampler, uvy, i, yx, yy);
            }
        }
        var ty = ny.xyz * 2.0 - 1.0;
        ty = vec3<f32>(ty.x * k * sg.y, ty.y * k, ty.z);
        ty = vec3<f32>(ty.xy + geo.xz, abs(ty.z) * geo.y);
        n_acc += ty.xzy * w.y;
        h_acc += ny.a * w.y;
    }
    if use_z {
        let uvz = vec2<f32>(-p.x * sg.z, -p.y);
        let zx = vec2<f32>(-ax.x * sg.z, -ax.y);
        let zy = vec2<f32>(-ay.x * sg.z, -ay.y);
        let hz = gp_hex(i, uvz, zx, zy, side_turn, detail);
        albedo += hz.albedo * w.z;
        o_acc += hz.orm * w.z;
        let nz = hz.nm;
        var tz = nz.xyz * 2.0 - 1.0;
        tz = vec3<f32>(tz.x * k * -sg.z, tz.y * k, tz.z);
        tz = vec3<f32>(tz.xy + geo.xy, abs(tz.z) * geo.z);
        n_acc += tz.xyz * w.z;
        h_acc += nz.a * w.z;
    }
    return GpSample(albedo, normalize(n_acc), vec3<f32>(o_acc.r, o_acc.g, h_acc));
}

// Colour k (0 to 3) of layer i's beds.
fn gp_bed_colour(i: i32, k: i32) -> vec3<f32> {
    let row = gp.beds[i * 2 + k / 2];
    return gp_halves(select(row.xy, row.zw, (k & 1) == 1)).rgb;
}

fn gp_strata(i: i32, wp: vec3<f32>, geo: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    let bed = level_beds(gp.strata[i], f32(i), wp, geo);
    if bed.w <= 0.0 {
        return albedo;
    }
    return in_bed(albedo, gp_bed_colour(i, i32(bed.x)), gp_bed_colour(i, i32(bed.y)), bed, gp.strata[i].w);
}

// One layer, from above on gentle ground and from the side on steep.
fn gp_flat_any(i: i32, xz: vec2<f32>, geo: vec3<f32>, far: f32, lat: GpLattice, detail: f32, dx: vec3<f32>, dy: vec3<f32>, has_nm: bool, flat_nm: vec4<f32>) -> GpFlatOut {
    if gp_laid_in_cells(i) {
        return gp_flat_lat(i, xz, geo, lat, detail, dx, dy, has_nm, flat_nm);
    }
    return gp_flat_ex(i, xz, geo, far, dx, dy, has_nm, flat_nm);
}

fn gp_layer(i: i32, wp: vec3<f32>, geo: vec3<f32>, far: f32, lat: GpLattice, detail: f32, dx: vec3<f32>, dy: vec3<f32>, has_nm: bool, flat_nm: vec4<f32>) -> GpSample {
    let side = 1.0 - smoothstep(0.55, 0.75, geo.y);
    var out: GpSample;
    if side <= 0.0 {
        out = gp_flat_any(i, wp.xz, geo, far, lat, detail, dx, dy, has_nm, flat_nm).sample;
    } else if side >= 1.0 {
        // The side view's own hex cells (gp_tri_ex) take no reused texel
        // from a lattice layer's height blend: that one is turned.
        let reuse = has_nm && !gp_laid_in_cells(i);
        out = gp_tri_ex(i, wp, geo, detail, dx, dy, false, vec3<f32>(0.0), vec4<f32>(0.0), reuse, flat_nm);
    } else {
        let a = gp_flat_any(i, wp.xz, geo, far, lat, detail, dx, dy, has_nm, flat_nm);
        let b = gp_tri_ex(i, wp, geo, detail, dx, dy, true, a.albedo0, a.orm, true, a.nm);
        out.albedo = mix(a.sample.albedo, b.albedo, side);
        out.n = normalize(mix(a.sample.n, b.n, side));
        out.orh = mix(a.sample.orh, b.orh, side);
    }
    if gp.info.z > 0.5 {
        out.albedo = gp_strata(i, wp, geo, out.albedo);
    }
    return out;
}

// Normal + relief height of one layer from above: fetched once for the height
// blend and reused by `gp_flat_ex` / `gp_tri_ex` for layers that show through.
fn gp_relief_nm(i: i32, xz: vec2<f32>, dx: vec3<f32>, dy: vec3<f32>, lat: GpLattice, detail: f32) -> vec4<f32> {
    let inv_tile = gp_tile(i);
    let uv = vec2<f32>(xz.x, -xz.y) * inv_tile;
    let gx = vec2<f32>(dx.x, -dx.z) * inv_tile;
    let gy = vec2<f32>(dy.x, -dy.z) * inv_tile;
    if gp_laid_in_cells(i) {
        // Far off the relief is the set's mean: nothing to fetch.
        if detail <= 0.0 {
            return gp.mean_nm[i];
        }
        return gp_cell_nm(i, uv, gx, gy, lat, lat.top, gp.mean_orm[i].w > 0.5);
    }
    return textureSampleGrad(gp_normal, gp_sampler, uv, i, gx, gy);
}

// The painted surface: the relief of every present layer picks the one on
// top, then only the layers that show through are sampled in full.
fn gp_surface(wp: vec3<f32>, geo: vec3<f32>, wt: GpWeights, eye_d: f32, dx: vec3<f32>, dy: vec3<f32>) -> GpSample {
    let count = wt.n;
    if trial(4u) {
        var top = 0;
        for (var k = 1; k < count; k++) {
            if wt.w[k] > wt.w[top] {
                top = k;
            }
        }
        return gp_layer(wt.id[top], wp, geo, 0.0, gp_lattice(wp.xz), gp_detail(eye_d), dx, dy, false, vec4<f32>(0.0));
    }
    let far = smoothstep(25.0, 90.0, eye_d);
    var detail = gp_detail(eye_d);
    if trial(16u) {
        detail = 0.0;
    }
    var lat: GpLattice;
    if gp.lattice.y > 0.5 {
        lat = gp_lattice(wp.xz);
        if trial(21u) {
            lat.w = select(vec3<f32>(0.0), lat.w, vec3<i32>(0, 1, 2) == vec3<i32>(lat.top));
        }
    }
    if count == 1 {
        return gp_layer(wt.id[0], wp, geo, far, lat, detail, dx, dy, false, vec4<f32>(0.0));
    }
    // A layer this far behind the strongest cannot show through, whatever
    // the relief of either (a key is the weight plus at most a half, and one
    // more than 0.18 behind the best adds nothing): its map is not read.
    var most = 0.0;
    for (var k = 0; k < count; k++) {
        most = max(most, wt.w[k]);
    }
    let least = max(0.004, most - 0.68);
    var key: array<f32, 8>;
    var rel_nm: array<vec4<f32>, 8>;
    var best = 0.0;
    for (var k = 0; k < count; k++) {
        key[k] = -1.0;
        if wt.w[k] > least {
            let nm = gp_relief_nm(wt.id[k], wp.xz, dx, dy, lat, detail);
            rel_nm[k] = nm;
            key[k] = wt.w[k] + nm.a * 0.5;
            best = max(best, key[k]);
        }
    }
    var out: GpSample;
    out.albedo = vec3<f32>(0.0);
    out.n = vec3<f32>(0.0);
    out.orh = vec3<f32>(0.0);
    var total = 0.0;
    for (var k = 0; k < count; k++) {
        let b = key[k] - best + 0.18;
        if wt.w[k] > least && b > 0.0 {
            let s = gp_layer(wt.id[k], wp, geo, far, lat, detail, dx, dy, true, rel_nm[k]);
            out.albedo += s.albedo * b;
            out.n += s.n * b;
            out.orh += s.orh * b;
            total += b;
        }
    }
    let inv = 1.0 / max(total, 1e-5);
    out.albedo *= inv;
    out.n = normalize(out.n + geo * 1e-4);
    out.orh *= inv;
    return out;
}

// The means of `crack`, `rim` and `runs` in gp_glow.
const GLOW_CRACK: f32 = 0.06;
const GLOW_RIM: f32 = 0.09;
const GLOW_RUNS: f32 = 0.4;

// Molten rock in a layer's cracks (crate::ground_paint::Glow, glow `gi`):
// a network of cracks in world space (the edges of jittered 3D cells, so it
// holds on any face), glowing in veins over part of the layer; the heat
// crawls downhill through them and breathes. Returns the emission (linear,
// rgb) and how much of the pixel is hot crack (a): the crust beside it is
// darker. A crack is never thinner than about a pixel, and as it widens
// with distance its glow is spread over the width. Where the cells of the
// network come near the size of a pixel the cracks and the runs that are hot
// give way to their mean: a crack thinner than a pixel is hit or missed
// by chance, and its glow jumps at every step of the camera.
fn gp_glow(gi: i32, p: vec3<f32>, foot: f32) -> vec4<f32> {
    let a = gp.glows[gi * 2];
    let b = gp.glows[gi * 2 + 1];
    let vein_at = value3(p / (a.w * 7.0) + vec3<f32>(3.1, 7.7, 1.3));
    let cover = b.y;
    // Heat crawling downhill: the noise slides down as time goes on.
    let flow = value3(p / (a.w * 2.2) + vec3<f32>(0.0, u.time * b.x / (a.w * 2.2), 0.0));
    let breath = 0.78 + 0.22 * sin(u.time * b.z * 6.2831853 + flow * 5.0);
    let hot = smoothstep(1.0 - cover - 0.12, 1.0 - cover + 0.12, vein_at);
    let warmth = (0.25 + 1.1 * flow * flow) * breath;
    let seen = 1.0 - smoothstep(0.2, 0.6, foot / a.w);
    if seen <= 0.0 {
        return vec4<f32>(a.rgb * ((GLOW_CRACK + 0.08 * GLOW_RIM) * hot * GLOW_RUNS * warmth), GLOW_CRACK * 1.5 * hot * GLOW_RUNS);
    }
    // The cracks wander, as rock splits, instead of running straight
    // from corner to corner.
    let q = p / a.w + (value3v(p / (a.w * 1.3) + vec3<f32>(5.3, 1.1, 8.9)) - 0.5) * 0.9;
    let c = floor(q);
    var f1 = 9.0;
    var f2 = 9.0;
    for (var x = -1; x <= 1; x++) {
        for (var y = -1; y <= 1; y++) {
            for (var z = -1; z <= 1; z++) {
                let cell = c + vec3<f32>(f32(x), f32(y), f32(z));
                let d = length(cell + hash33(cell) - q);
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
    }
    // Crack width in cells: a few centimetres, at least about a pixel.
    let thin = 0.045;
    let width = max(thin, foot / a.w * 1.5);
    let edge = f2 - f1;
    let crack = mix(GLOW_CRACK, (1.0 - smoothstep(0.0, width, edge)) * (thin / width), seen);
    // A soft rim of heat round the crack, and the veins that are hot at all.
    let rim = mix(GLOW_RIM, (1.0 - smoothstep(0.0, width * 6.0, edge)) * (thin / width), seen);
    // Hot veins over part of the layer, and in them only some of the
    // cracks, in broken runs: never a glowing net over the whole face.
    let runs = mix(GLOW_RUNS, smoothstep(0.42, 0.62, value3(p / (a.w * 1.1) + vec3<f32>(9.2, 4.4, 2.6))), seen);
    let veins = hot * runs;
    let glow = a.rgb * (crack + 0.08 * rim) * veins * warmth;
    return vec4<f32>(glow, clamp(crack * 1.5, 0.0, 1.0) * veins);
}

// The ground's noise is read on one level where the ground lies flat enough
// to be painted from above, so what is stored of it holds at any height.
// 0 on steep ground (noise in all three directions) to 1.
fn ground_level(n: vec3<f32>) -> f32 {
    return smoothstep(0.55, 0.75, n.y);
}

const GROUND_LEVEL_Y: f32 = 2.7;

fn ground_broad(p: vec3<f32>, seed: f32, foot: f32) -> f32 {
    return gfbm3_lod(p * 0.11 + vec3<f32>(seed, 5.0, 9.0), 0.5, foot * 0.11);
}

fn ground_grain(p: vec3<f32>, seed: f32, foot: f32) -> vec3<f32> {
    return gfbm3v_lod(p * 1.7 + vec3<f32>(3.0, seed, 1.0), 0.5, foot * 1.7);
}

// How far the paint maps' edges wander from their cells.
fn ground_warp(p: vec3<f32>, seed: f32, foot: f32) -> vec2<f32> {
    return (gfbm3v_lod(p * 0.6 + vec3<f32>(seed, 3.0, 11.0), 0.5, foot * 0.6).xy - 0.5) * 1.4;
}

// The crowns of a wood too far off for trees: round tops, one to a cell, each
// with its own size, height and green. `slope`: which way the top under the
// place leans, `high`: 0 in a gap to 1 on the highest top, `id`: the crown.
struct CrownAt { slope: vec2<f32>, high: f32, id: f32 };

fn crown_at(q: vec2<f32>, seed: u32) -> CrownAt {
    var best = CrownAt(vec2<f32>(0.0), 0.0, 0.5);
    let base = floor(q - 0.5);
    for (var k = 0; k < 4; k++) {
        let cell = base + vec2<f32>(f32(k & 1), f32(k >> 1u));
        let ix = i32(cell.x);
        let iy = i32(cell.y);
        let a = hash21(ix, iy, seed);
        let b = fract(a * 57.31);
        let c = fract(a * 911.7);
        let at = cell + 0.5 + (vec2<f32>(b, c) - 0.5) * 0.7;
        let r = 0.50 + 0.24 * fract(a * 7013.0);
        let d = (q - at) / r;
        let top = 0.62 + 0.38 * a;
        let high = top * (1.0 - dot(d, d));
        if high > best.high {
            best = CrownAt(d * (2.0 * top / r), high, a);
        }
    }
    return best;
}

// What the crowns of a far wood do to it: how they bend its normal, how much
// light gets to the place, and its green. `toward`: from the place to the eye.
// `across`: metres to a pixel, square to the sight.
struct CrownLook { bend: vec2<f32>, light: f32, tone: f32 };

fn far_crowns(xz: vec2<f32>, height: f32, toward: vec3<f32>, across: f32, seed: u32) -> CrownLook {
    var look = CrownLook(vec2<f32>(0.0), 1.0, 0.0);
    // High woods have wide crowns.
    let wide = clamp(height * 0.36, 3.0, 22.0);
    // Seen at a slant a crown is squeezed, and its own height keeps it wide.
    let seen = 1.0 - smoothstep(0.16, 0.42, across / (wide * (0.3 + 0.7 * toward.y)));
    // Stands of one kind, and hollows, show much farther than crowns.
    let broad = value_noise(xz / (wide * 5.0), seed ^ 0x51A7u) * (1.0 - smoothstep(0.1, 0.3, across / (wide * 1.5)));
    let wider = value_noise(xz / (wide * 23.0), seed ^ 0x0C2Bu);
    look.tone = broad * 0.20 + wider * 0.16;
    if seen <= 0.0 {
        return look;
    }
    // Down along the sight until a crown is met: near crowns hide the gaps
    // behind them, as they do in a wood.
    let depth = 0.85;
    let step = clamp(length(toward.xz) / max(toward.y, 0.05), 0.0, 2.2) * depth;
    let way = -toward.xz / max(length(toward.xz), 1e-4) * step;
    // Drawn about, or the crowns stand in rows.
    let drawn = vec2<f32>(value_noise(xz / (wide * 3.1), seed ^ 0x3D11u), value_noise(xz / (wide * 3.1), seed ^ 0x6E0Fu));
    let q = xz / wide + drawn * 0.55;
    var t = 0.0;
    var c = crown_at(q, seed);
    var over = 1.0 - c.high;
    for (var i = 1; i <= 6; i++) {
        let next = f32(i) / 6.0;
        let n = crown_at(q + way * next, seed);
        let gap = 1.0 - next * depth - n.high;
        if over <= 0.0 { break; }
        if gap <= 0.0 {
            // Between the last two steps.
            let back = gap / min(gap - over, -1e-4);
            t = next - back / 6.0;
            c = crown_at(q + way * t, seed);
            over = gap;
            break;
        }
        over = gap;
        c = n;
    }
    // Leaves in clumps.
    let fine = value_noise((xz + way * t * wide) * (4.5 / wide), seed ^ 0x77D1u)
        * (1.0 - smoothstep(0.1, 0.3, across * 4.5 / wide));
    look.bend = c.slope * 0.42 * seen;
    look.light = mix(1.0, (0.30 + 1.0 * smoothstep(0.0, 0.85, c.high)) * (1.0 + 0.3 * fine), seen);
    look.tone += (c.id - 0.5) * 0.5 * seen;
    return look;
}

// Where the loose stones of a painted layer end (grass.rs STONE_REACH).
const STONES_FROM: f32 = 9.0;
const STONES_TO: f32 = 20.0;

// The ground `base` with the loose stones of its layers (`wt`) from where they
// are no longer laid one by one: their colour on as much of it as they cover
// close by (eval_stone_from_cell: one to a cell of 0.3 m, half its size across).
fn far_stones(base: vec3<f32>, xz: vec2<f32>, wt: GpWeights, sight: f32, eye_d: f32, foot: f32, seed: u32) -> vec3<f32> {
    var covers = 0.0;
    var col = vec3<f32>(0.0);
    for (var k = 0; k < wt.n; k++) {
        let i = wt.id[k];
        let st = gp.stone_far[i];
        let c = wt.w[k] * st.w;
        covers += c;
        col += c * st.rgb;
    }
    if covers <= 0.0005 {
        return base;
    }
    let drift = 1.0 + 0.45 * value_noise(xz * 0.35, seed ^ 0x51D3u) * (1.0 - smoothstep(0.2, 0.6, foot * 0.35));
    let share = sward_hides(min(covers * drift, 0.6), sight);
    // Single stones and handfuls of them, while a pixel can tell them apart.
    let lump = value_noise(xz * 2.1, seed ^ 0x2B67u) * 0.5 + 0.5;
    let shows = 1.0 - smoothstep(0.25, 0.8, foot * 2.1);
    let k = mix(share, smoothstep(0.8 - share, 0.95 - share, lump), shows);
    // One side of a stone stands in the light and the other in its own shade.
    let lit = mix(1.0, 0.5 + 1.1 * (value_noise(xz * 3.7, seed ^ 0x7C15u) * 0.5 + 0.5), shows);
    return mix(base, col / covers * lit, k * smoothstep(STONES_FROM, STONES_TO, eye_d));
}

// The ground `base` with what grows on it: the sward (under the blades its
// dark floor, beyond them the grass as the blades show it, with its flowers),
// and the plants that are not drawn as far as this. `green` is what the land's
// own points say of it, `sight` see sward_hides, `noise` the ground's broad and
// fine noise, `bare` 0 where nothing can grow.
fn far_growth(ground: vec3<f32>, xz: vec2<f32>, green: f32, sight: f32, eye_d: f32, foot: f32, noise: vec2<f32>, bare: f32) -> vec3<f32> {
    var base = ground;
    var s: SwardAt;
    s.cover = green;
    s.green = green;
    s.soil = 1.0;
    let on_map = 1.0 - smoothstep(SWARD_MAP_FROM, SWARD_MAP_TO, eye_d);
    var plants = vec4<f32>(0.0);
    if on_map > 0.0 {
        let far = sward_at(sward_far_map, gp.sward_far, xz);
        s = sward_mix(s, far, far.w * on_map);
        if far.w > 0.0 && eye_d > PLANTS_FROM {
            plants = sward_plants(gp.sward_far, xz);
            plants.a *= far.w * on_map * smoothstep(PLANTS_FROM, PLANTS_TO, eye_d) * bare;
        }
        if eye_d < gp.sward_band.y * 1.6 {
            let near = sward_at(sward_near_map, gp.sward_near, xz);
            s = sward_mix(s, near, near.w);
        }
    }
    // Like the blades: none on steep faces.
    s.cover *= bare;
    let seed = bitcast<u32>(gp.sward_dry.w);
    // Tufts and the grain of the sward, where a pixel is small enough.
    let tufts = value_noise(xz * 0.7, seed ^ 0x7E57u) * (1.0 - smoothstep(0.2, 0.6, foot * 0.7))
        + 0.6 * value_noise(xz * 2.3, seed ^ 0x3A11u) * (1.0 - smoothstep(0.2, 0.6, foot * 2.3));
    // The grain of the bare ground, its stones, dips and twigs, is finer than a
    // pixel out there and its texture one flat colour: broken up it reads as
    // the same rough ground.
    let rough = smoothstep(18.0, 70.0, eye_d) * bare;
    if rough > 0.0 {
        let clods = value_noise(xz * 0.21, seed ^ 0x1C0Du) * (1.0 - smoothstep(0.2, 0.6, foot * 0.21));
        let flecks = smoothstep(0.25, 0.6, tufts) - 0.8 * smoothstep(0.2, 0.55, -tufts);
        base *= 1.0 + rough * (0.16 * clods + 0.2 * flecks);
    }
    if s.cover > 0.001 {
        // Under the blades the ground is the sward's dark floor; out where
        // they thin it takes the sward's colour as the blades show it.
        let band = smoothstep(gp.sward_band.x * 0.6, gp.sward_band.y * 0.95, eye_d);
        // Where the generator asks (soil), the dry ground between thin
        // grass is the painted ground itself, not the one dry colour.
        let dry_ground = mix(gp.sward_dry.rgb, base, s.soil);
        var sward = sward_green(xz, s.cover, smoothstep(0.0, 0.6, s.green), dry_ground, seed);
        if s.grain > 0.001 {
            sward = mix(sward, sward_straw(xz, 0.55, seed), s.grain);
        }
        let dryish = vec3<f32>(0.62, 0.56, 0.3) * dot(sward, vec3<f32>(0.33)) * 2.4;
        sward = mix(sward, dryish, (0.32 * sward_clump(xz, seed) + 0.03) * (1.0 - s.soil) + 0.12 * s.wild);
        sward *= 0.88 + 0.24 * (sward_patches(xz, seed) * 0.5 + 0.5);
        // The blades' own light (wrapped, lit through) over the ground's,
        // and the dark floor of the sward under them.
        let stands = value_noise(xz * 0.27, seed ^ 0x6D2Bu) * (1.0 - smoothstep(0.2, 0.6, foot * 0.27)) * band;
        sward *= mix(SWARD_FLOOR, SWARD_MATCH, band) * (0.85 + 0.2 * noise.x + 0.1 * noise.y)
            * (1.0 + 0.16 * tufts + 0.2 * stands) * mix(vec3<f32>(1.0), SWARD_SUN, band);
        // Its flowers: where they stand, and near enough that they show, one
        // by one.
        if gp.sward_band.w * s.wild * band > 0.001 {
            let near = 1.0 - smoothstep(0.2, 0.6, foot * 1.3);
            let cluster = mix(0.35, sward_cluster(xz, seed), near);
            let share = sward_flowers(gp.sward_band.w, s.green, s.cover, s.wild, sward_drift(xz, seed), cluster);
            sward = mix(sward, flower_species(sward_species(xz, seed)) * 0.8, min(share * 1.4, 0.6) * band);
        }
        let hidden = mix(clamp(s.cover * 1.4, 0.0, 1.0) * SWARD_FLOOR_AMOUNT * gp.sward_band.z,
            sward_hides(s.cover, sight) * mix(gp.sward_band.z, 1.0, 0.6), band);
        base = mix(base, sward, hidden);
    }
    if plants.a > 0.001 {
        // In beds and thickets, not a wash over all of it.
        let lump = value_noise(xz * 0.4, seed ^ 0x2F19u) * 0.5 + 0.5;
        let shows = 1.0 - smoothstep(0.2, 0.6, foot * 0.4);
        let share = sward_hides(plants.a, sight);
        let k = mix(share, smoothstep(0.85 - share, 1.15 - share, lump), 0.8 * shows);
        base = mix(base, plants.rgb * PLANTS_MATCH * (0.7 + 0.35 * noise.x + 0.25 * noise.y), k);
    }
    return base;
}

// A painted surface as the ground shows it: lighter and darker in patches,
// crops standing on it from afar, moss in its joints. `eye_d` as seen from
// above.
fn gp_finish(s: GpSample, wt: GpWeights, total: f32, broad: f32, fine: f32, eye_d: f32) -> vec3<f32> {
    // Broad brightness drift, so a set is lighter and darker in
    // patches over metres, as real ground is, and no stretch of it
    // looks like the next.
    var painted = s.albedo * (0.8 + 0.4 * broad) * mix(1.0, s.orh.x, 0.6);
    // Far off, a layer reads as the crop standing on it (grain on a
    // field), taking over where the grass blades end.
    var crop = vec4<f32>(0.0);
    for (var k = 0; k < wt.n; k++) {
        let c = gp.crop[wt.id[k]];
        if c.w > 0.0 {
            let w = wt.w[k] * smoothstep(c.w * 0.6, c.w, eye_d);
            crop += vec4<f32>(c.rgb * w, w);
        }
    }
    if crop.w > 0.001 {
        let tone = 0.85 + 0.3 * broad;
        painted = mix(painted, crop.rgb / crop.w * tone, min(crop.w / max(total, 1e-3), 1.0));
    }
    // Moss and dark earth fill the joints of sets that grow weeds
    // there, in patches, under the blades the grass roots in them.
    if gp.info.y > 0.5 {
        var jw = 0.0;
        for (var k = 0; k < wt.n; k++) {
            let i = wt.id[k];
            jw += wt.w[k] * gp.joints[i / 4][i % 4];
        }
        let low = 1.0 - smoothstep(0.08, 0.3, s.orh.z);
        let patchy = smoothstep(0.4, 0.75, broad + 0.35 * fine);
        let moss = vec3<f32>(0.075, 0.095, 0.03) * (0.75 + 0.5 * fine);
        painted = mix(painted, moss, min(jw / max(total, 1e-3), 1.0) * low * patchy * 0.75);
    }
    return painted;
}

// What the stored ground holds at a point.
struct GsSample {
    // How much of it to take here (0: none).
    k: f32,
    color: vec3<f32>,
    roughness: f32,
    // The painted normal's x and z over level ground.
    bump: vec2<f32>,
    broad: f32,
    fine: f32,
};

// One ring's store. `d`: the pixel's footprint over the ground.
fn gs_ring(ring: i32, xz: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, up: f32) -> GsSample {
    var o: GsSample;
    let inv = exp2(-f32(ring)) / GS_EXTENT;
    // The rings repeat over the world: a place always falls on the same texels.
    let uv = fract(xz * inv);
    // A tile fades towards one that is not there yet.
    o.k = smoothstep(0.75, 1.0, textureSampleLevel(gs_tiles, gp_sampler, uv, ring, 0.0).r);
    if o.k <= 0.0 {
        return o;
    }
    let aux = textureSampleLevel(gs_aux, gp_sampler, uv, ring, 0.0);
    // Rock beds show on slopes only, and by their height.
    let beds = aux.a * (1.0 - smoothstep(0.9, 0.995, up));
    o.k *= smoothstep(0.8, 1.0, aux.b) * (1.0 - smoothstep(0.004, 0.02, beds));
    if o.k <= 0.0 {
        return o;
    }
    let c = textureSampleGrad(gs_color, gp_sampler, uv, ring, dx * inv, dy * inv);
    o.color = c.rgb;
    o.roughness = c.a;
    o.broad = aux.r;
    o.fine = aux.g;
    if ring < GS_BUMPY {
        o.bump = textureSampleGrad(gs_bumps, gp_sampler, uv, ring, dx * inv, dy * inv).xy * 2.0 - 1.0;
    }
    return o;
}

fn gs_read(xz: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, up: f32) -> GsSample {
    var none: GsSample;
    if gs.at.w < 0.5 {
        return none;
    }
    let off = abs(xz - gs.at.xy);
    // 1 where the finest ring ends.
    let d = max(off.x, off.y) / (GS_EXTENT * GS_REACH);
    let ring = i32(max(ceil(log2(max(d, 1e-6))), 0.0));
    if ring >= GS_RINGS {
        return none;
    }
    var a = gs_ring(ring, xz, dx, dy, up);
    // Its last stretch goes over into the next ring.
    let out = smoothstep(0.86, 1.0, d * exp2(-f32(ring)));
    if out <= 0.0 {
        return a;
    }
    var b: GsSample;
    if ring + 1 < GS_RINGS {
        b = gs_ring(ring + 1, xz, dx, dy, up);
    }
    let k = mix(a.k, b.k, out);
    let t = b.k * out / max(k, 1e-4);
    a.color = mix(a.color, b.color, t);
    a.roughness = mix(a.roughness, b.roughness, t);
    a.bump = mix(a.bump, b.bump, t);
    a.broad = mix(a.broad, b.broad, t);
    a.fine = mix(a.fine, b.fine, t);
    a.k = k;
    return a;
}

// Painting the store: a quad per tile of a ring, side by side in an atlas,
// once per size level. Every level is painted as a pixel of that size sees
// the ground, not averaged from the finer one.
struct GsTileOut {
    @builtin(position) clip: vec4<f32>,
    // Across the tile, 0..1 (x, z).
    @location(0) t: vec2<f32>,
    // Its corner x and z, its side (m), the eye's distance it is painted for.
    @location(1) @interpolate(flat) tile: vec4<f32>,
    // The nearest and the farthest it is seen from (m).
    @location(2) @interpolate(flat) seen: vec2<f32>,
};

@vertex
fn vs_store(@builtin(vertex_index) i: u32, @location(0) tile: vec4<f32>, @location(1) slot: vec4<f32>) -> GsTileOut {
    let c = array<vec2<f32>, 6>(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0))[i];
    var o: GsTileOut;
    // slot: its place in the atlas, places in the atlas.
    o.clip = vec4<f32>((slot.x + c.x) / slot.y * 2.0 - 1.0, 1.0 - 2.0 * c.y, 0.0, 1.0);
    o.t = c;
    o.tile = tile;
    o.seen = slot.zw;
    return o;
}

struct GsPainted {
    p: vec3<f32>,
    step: f32,
    broad: f32,
    fine: f32,
    wt: GpWeights,
    total: f32,
};

fn gs_paint(in: GsTileOut, step: f32) -> GsPainted {
    var o: GsPainted;
    let xz = in.tile.xy + in.t * in.tile.z;
    let seed = gs.at.z;
    o.step = step;
    o.p = vec3<f32>(xz.x, GROUND_LEVEL_Y, xz.y);
    o.broad = ground_broad(o.p, seed, step);
    o.fine = ground_grain(o.p, seed, step).x;
    o.wt = gp_weights(xz + ground_warp(o.p, seed, step));
    for (var k = 0; k < o.wt.n; k++) {
        o.total += o.wt.w[k];
    }
    return o;
}

struct GsOut {
    @location(0) color: vec4<f32>,
    @location(1) bump: vec2<f32>,
};

@fragment
fn fs_store(in: GsTileOut) -> GsOut {
    let step = in.tile.z * abs(dpdx(in.t.x));
    let g = gs_paint(in, step);
    // A little finer than the texel: what is stored is filtered once more
    // when it is drawn.
    let fp = step * 0.75;
    let s = gp_surface(g.p, vec3<f32>(0.0, 1.0, 0.0), g.wt, in.tile.w, vec3<f32>(fp, 0.0, 0.0), vec3<f32>(0.0, 0.0, fp));
    var o: GsOut;
    o.color = vec4<f32>(clamp(gp_finish(s, g.wt, g.total, g.broad, g.fine, in.tile.w), vec3<f32>(0.0), vec3<f32>(1.0)), s.orh.y);
    o.bump = s.n.xz * 0.5 + 0.5;
    return o;
}

@fragment
fn fs_store_aux(in: GsTileOut) -> @location(0) vec4<f32> {
    let g = gs_paint(in, in.tile.z * abs(dpdx(in.t.x)));
    // Stored where the paint covers all of the ground, nothing in it glows,
    // and no crop takes it over somewhere between the ring's two edges.
    var usable = step(0.985, g.total);
    var beds = 0.0;
    for (var k = 0; k < g.wt.n; k++) {
        let i = g.wt.id[k];
        let w = g.wt.w[k];
        if w < 0.004 {
            continue;
        }
        let crop = gp.crop[i].w;
        if crop > 0.0 && in.seen.x < crop * 0.8 && in.seen.y > crop * 0.62 {
            usable = 0.0;
        }
        if gp.glow_info.x > 0.5 && gp.glow_of[i / 4][i % 4] > 0.5 {
            usable = 0.0;
        }
        if gp.strata[i].x > 0.0 {
            beds += w * gp.strata[i].z * gp.strata[i].y;
        }
    }
    return vec4<f32>(g.broad, g.fine, usable, beds);
}

// Voxel terrain: grass on flat ground, earth on moderate slopes, layered rock
// on steep faces, overhangs and cave walls. Everything is sampled in world
// space, so crater sides and tunnels never show stretched texture.
@fragment
fn fs_voxel(in: VsOut) -> @location(0) vec4<f32> {
    let world_p = in.seen_p + u.eye;
    if trial(1u) {
        return vec4<f32>(in.color.rgb, 1.0);
    }
    // Keep vegetation independent of both rock shading passes. One
    // upward-facing triangle in a cliff is too small to grow a meadow.
    var n_lie = normalize(in.world_n);
    // A round place (crate::round) is painted in the frame of its map: p.y is
    // the height over its shape, and an upright normal is (0, 1, 0) all the
    // way round. `frame` leads back. Noise asks the world's own point, which
    // has no seams.
    //
    // The same for land set down somewhere (crate::lands): `own` is the point
    // in its own metres, which paint and noise ask.
    let placed = dot(gp.set_down[0], gp.set_down[0]) > 0.0;
    var own = world_p;
    var round_at = u.round_at;
    var round_axis = u.round_axis;
    if placed {
        let at = vec4<f32>(world_p, 1.0);
        own = vec3<f32>(dot(gp.set_down[0], at), dot(gp.set_down[1], at), dot(gp.set_down[2], at));
        round_at = gp.round_at;
        round_axis = gp.round_axis;
    }
    let is_round = round_at.w != 0.0;
    let turned = is_round || placed;
    var p = own;
    var frame = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    if is_round {
        // The edge between two faces of the map wanders, so no line shows.
        let stray = (vec3<f32>(value3(own * 0.9), value3(own * 0.9 + 17.0), value3(own * 0.9 + 41.0)) - 0.5) * 4.0;
        let face = round_face(own + stray - round_at.xyz);
        p = round_map_on(own, face, round_at, round_axis);
        frame = round_frame(own, face, round_at, round_axis);
    }
    if placed {
        // (The rows of the way there are the columns of the way back.)
        frame = mat3x3<f32>(gp.set_down[0].xyz, gp.set_down[1].xyz, gp.set_down[2].xyz) * frame;
    }
    if turned {
        n_lie = n_lie * frame;
    }
    let eye_far = distance(u.eye, world_p);
    let eye_over = select(distance(world_p.xz, u.eye.xz), eye_far, turned);
    var n0 = n_lie;
    let seed = in.surface2.y;
    // Pixel size in metres: noise octaves finer than that are skipped.
    let foot = pixel_foot(in.seen_p);
    // Texture gradients for the painted ground, taken in uniform control
    // flow; smaller while upscaling (see the LOD bias in `u.weathering.w`).
    let lod_k = exp2(u.weathering.w);
    var dpx = dpdx(in.seen_p) * lod_k;
    var dpy = dpdy(in.seen_p) * lod_k;
    if trial(7u) {
        // One plain tap a map: the footprint's mean size both ways.
        let side = sqrt(length(cross(dpx, dpy)));
        dpx = vec3<f32>(side, 0.0, 0.0);
        dpy = vec3<f32>(0.0, 0.0, side);
    }

    if turned {
        dpx = dpx * frame;
        dpy = dpy * frame;
    }

    // The stream interpolates normals across the terrain. On exposed
    // stone keep the planes of the actual triangles, including soffits.
    // The sign of a screen-space cross depends on the view convention.
    let rock_layer = gp_exposed_layer(p.xz);
    if rock_layer >= 0 && in.uv.y > 0.0 {
        let face = cross(dpx, dpy);
        let len2 = dot(face, face);
        if len2 > 1e-24 {
            let outward = select(-face, face, dot(n0, face) > 0.0);
            n0 = normalize(mix(n0, outward * inverseSqrt(len2), 0.82 * min(1.0, in.uv.y)));
        }
    }
    // Rock is broken, not moulded: steep ground is shaded by the planes
    // of its own triangles, so a block shows a flat face and a corner an
    // edge. Rolling ground keeps the smooth normal.
    {
        let face = cross(dpx, dpy);
        let len2 = dot(face, face);
        let steep = 1.0 - smoothstep(0.6, 0.85, n0.y);
        if len2 > 1e-24 && steep > 0.0 {
            let outward = select(-face, face, dot(n0, face) > 0.0);
            n0 = normalize(mix(n0, outward * inverseSqrt(len2), 0.85 * steep));
        }
    }

    let dug = clamp(in.uv.y, 0.0, 1.0);
    // How far under the land's top this is (0 in the open).
    let has_caves = gp.info.x > 0.5 && (gp.under_land.z > 0.5 || gp.under_areas[0].w > 0.0);
    var ul = 0.0;
    if has_caves && !trial(5u) {
        ul = under_land(p, n0);
    }
    // Where the instance knows the ground's cover: how far across it, and
    // the height of the snow line.
    var cover_at = vec2<f32>(0.0);
    var snow_line = 1.0e9;
    if in.surface.w < 0.0 {
        cover_at = clamp(in.obj_p.xz * -in.surface.w, vec2<f32>(0.0), vec2<f32>(1.0));
        snow_line = mix(mix(in.surface2.x, in.surface2.z, cover_at.x), mix(in.surface2.w, in.surface5.z, cover_at.x), cover_at.y);
    }

    // The paint as it is stored round the camera: open ground, gentle enough
    // to be painted from above, below the reach of any snow.
    var store: GsSample;
    let lies = min(n0.y, n_lie.y);
    if !turned && lies > 0.75 && dug <= 0.0 && ul <= 0.0 && p.y < snow_line - 85.0 && !trial(22u) {
        store = gs_read(p.xz, dpx.xz, dpy.xz, n0.y);
        store.k *= smoothstep(0.75, 0.8, lies);
        if store.k > 0.995 {
            store.k = 1.0;
        }
    }
    // Whatever the store does not hold is worked out here.
    let live = store.k < 1.0;

    var broad = store.broad;
    // Colour grain and the bumped normal from one three-channel noise.
    var grain = vec3<f32>(store.fine, 0.5, 0.5);
    let level = select(ground_level(n_lie), 0.0, is_round);
    let p_level = vec3<f32>(p.x, GROUND_LEVEL_Y, p.z);
    if live {
        broad = 0.5;
        grain = vec3<f32>(0.5);
        if !trial(3u) {
            if level > 0.0 {
                broad = ground_broad(p_level, seed, foot);
                grain = ground_grain(p_level, seed, foot);
            }
            if level < 1.0 {
                broad = mix(ground_broad(own, seed, foot), broad, level);
                grain = mix(ground_grain(own, seed, foot), grain, level);
            }
        }
    }
    let fine = grain.x;
    let n_bump = normalize(n0 + (grain - 0.5) * 0.18);

    let up = n_lie.y + (broad - 0.5) * 0.3;
    let grass_w = smoothstep(0.72, 0.84, up);
    let earth_w = smoothstep(0.42, 0.62, up);
    let is_sand = i32(round(in.surface3.w)) == 2;

    // Ground cover from the terrain (VoxelTerrain::with_ground_cover): how
    // green the natural ground is and where the snow line lies. The instance
    // carries both at its four corners (surface.w < 0 says so, and holds
    // -1 / size); far tiles also store the green per vertex, in uv.y below 0.
    var green = 1.0;
    var snow_w = 0.0;
    if turned && gp.sward_band.z > 0.0 {
        green = sward_at(sward_near_map, gp.sward_near, p.xz).cover;
    }
    if in.surface.w < 0.0 {
        let t = cover_at;
        green = mix(mix(in.surface4.x, in.surface4.y, t.x), mix(in.surface4.z, in.surface4.w, t.x), t.y);
        if in.uv.y < 0.0 {
            green = 1.0 + in.uv.y;
        }
        // The edge between green and dry ground wanders with the noise.
        green = smoothstep(0.0, 1.0, clamp(green + (broad - 0.5) * 0.35 * (1.0 - abs(2.0 * green - 1.0)), 0.0, 1.0));
        // Snow lies on what is not too steep, lower in the hollows of the noise.
        snow_w = smoothstep(snow_line - 40.0, snow_line + 40.0, p.y + (broad - 0.5) * 90.0)
            * smoothstep(0.3, 0.62, up);
    }

    // Painted ground: texture sets where the generator's paint maps say,
    // their edges wandering a little so no map cell shows as a line.
    var wt: GpWeights;
    // How far under the land (`ul`), and how much of the surface wears the
    // cave rock (`cave`): under the land, and also rock laid open in the
    // open air (a ravine cut deep into the ground, rock raised over it)
    // where no exposed rock is set for this part of the world. Without it
    // that rock shows only its plain colour, like a texture never loaded.
    var cave = 0.0;
    var cave_tint = vec3<f32>(1.0);
    var cave_damp = 1.0;
    // (What is stored is painted all over.)
    var paint_total = store.k;
    // How much of the land's own paint here is rock in itself.
    var land_rock = 0.0;
    // And how much is rock that snow lies on however gentle the ground.
    var snow_rock = 0.0;
    let local_caves = gp.under_areas[0].w > 0.0;
    var under = vec4<f32>(gp.under_land.xyz, -1.0);
    if live && has_caves {
        cave = select(ul, max(ul, dug), rock_layer < 0);
        if local_caves && cave > 0.0 {
            under = gp_under_at(p);
            // A world may only have local caves, with no default.
            ul *= under.z;
            cave *= under.z;
        }
    }
    // Deep in a room with a lining of its own that lining is all there is: the
    // paint of the land above is not looked up (on a steep wall that is four
    // times over).
    let lined = under.w >= 0.0 && cave >= 1.0 && ul > 0.0;
    if live && gp.info.x > 0.5 && !trial(5u) {
        paint_total = 0.0;
        // Both offsets from one three-channel noise: half the fetches.
        var warp = vec2<f32>(0.0);
        if !trial(3u) && !lined {
            if level > 0.0 {
                warp = ground_warp(p_level, seed, foot);
            }
            if level < 1.0 {
                warp = mix(ground_warp(own, seed, foot), warp, level);
            }
        }
        if !lined {
            wt = gp_weights(p.xz + warp);
        }
        // (The wall of a cave stands under the land, not over a meadow.)
        if !is_round && ul < 1.0 {
            gp_on_a_wall(&wt, p.xz + warp, n_lie);
        }
        // Under the land the exposed rock stays by `land_rock` and no more,
        // so a cave under grass and fields is not made of the cliffs' rock.
        for (var k = 0; k < wt.n; k++) {
            let marks = u32(gp.mean_orm[wt.id[k]].z);
            if (marks & 1u) != 0u {
                land_rock += wt.w[k];
            }
            if (marks & 3u) != 0u {
                snow_rock += wt.w[k];
            }
        }
        land_rock = clamp(land_rock, 0.0, 1.0);
        // A road in the base map must not climb a pier or cross a ceiling.
        // Apply the exposed layer first so cave layers can still take over.
        if rock_layer >= 0 && dug > 0.0 && !lined {
            if dug >= 1.0 {
                wt.n = 0;
            } else {
                for (var k = 0; k < wt.n; k++) {
                    wt.w[k] *= 1.0 - dug;
                }
            }
            // Rock that faces up under the open sky carries what grows
            // on it (GroundLayers::with_rock_cap): the roof of a tunnel
            // where it crosses a meadow is turf, not a strip of bare
            // stone. Under the land the cap gives way like any paint.
            let cap = i32(gp.rock_cap[rock_layer / 4][rock_layer % 4]) - 1;
            let capped = select(0.0, grass_w, cap >= 0);
            gp_add(&wt, rock_layer, dug * (1.0 - capped));
            if capped > 0.0 {
                gp_add(&wt, cap, dug * capped);
            }
        }
        // Under the land (a cave, a dug passage) the rock's own layers
        // take over from the land's paint above: walls and floors.
        // Dug rock (carved by the game or by digging) takes these too,
        // under the open sky as well where no exposed rock is set here:
        // without them it shows only the bare rock colour.
        if has_caves {
            if cave > 0.0 {
                // The land's own rock stays what it is: a tunnel through
                // a chalk cliff is chalk inside. The rest gives way, and
                // so does the exposed rock where the land's paint is not
                // that rock: what was dug under a meadow is a cave. A box
                // with a lining of its own (under.w) is lined throughout,
                // whatever cliff stands over it.
                var kept = 0.0;
                for (var k = 0; k < wt.n; k++) {
                    var stays = 0.0;
                    if under.w < 0.0 && (u32(gp.mean_orm[wt.id[k]].z) & 3u) != 0u {
                        stays = select(1.0, mix(1.0, land_rock, dug), wt.id[k] == rock_layer);
                    }
                    kept += wt.w[k] * stays;
                    wt.w[k] *= 1.0 - cave * (1.0 - stays);
                }
                let take = cave * clamp(1.0 - kept, 0.0, 1.0);
                let floor_k = smoothstep(0.5, 0.8, up);
                gp_add(&wt, i32(under.x), take * (1.0 - floor_k));
                gp_add(&wt, i32(under.y), take * floor_k);
                if under.w >= 0.0 {
                    let tints = gp.under_tints[i32(under.w) / 2];
                    let walls = gp_halves(tints.xy);
                    let tint = mix(walls.rgb, gp_halves(tints.zw).rgb, floor_k);
                    cave_tint = mix(vec3<f32>(1.0), tint, take);
                    cave_damp = 1.0 - walls.w;
                }
            }
        }
        for (var k = 0; k < wt.n; k++) {
            paint_total += wt.w[k];
        }
        if lined {
            // (Not a rounding error less, which works out the bare rock too.)
            paint_total = 1.0;
        }
    }
    // Molten rock in the cracks of glowing layers (GroundLayers::with_glow):
    // the glow of the layer that covers most here, by how much of the
    // ground its glowing layers cover.
    var glow_gi = -1;
    var glow_k = 0.0;
    if gp.glow_info.x > 0.5 && gp.info.x > 0.5 {
        var best = 0.0;
        for (var k = 0; k < wt.n; k++) {
            let g = i32(gp.glow_of[wt.id[k] / 4][wt.id[k] % 4]) - 1;
            if g >= 0 && wt.w[k] > best {
                best = wt.w[k];
                glow_gi = g;
            }
        }
        if glow_gi >= 0 {
            for (var k = 0; k < wt.n; k++) {
                if i32(gp.glow_of[wt.id[k] / 4][wt.id[k] % 4]) - 1 == glow_gi {
                    glow_k += wt.w[k];
                }
            }
            glow_k = smoothstep(0.25, 0.75, min(glow_k, 1.0)) * (1.0 - snow_w);
        }
    }
    // How much of the natural ground the paint covers. Where it covers all
    // of it, the natural ground's own rock beds and flowers are not worked
    // out: mixing by 1 would throw them away.
    var paint_k = 0.0;
    if paint_total > 0.004 {
        let bare_rock = select(dug * (1.0 - cave), 0.0, rock_layer >= 0);
        paint_k = min(paint_total, 1.0) * (1.0 - bare_rock) * (1.0 - snow_w);
    }
    let natural_shows = paint_k < 1.0;

    var rock = vec3<f32>(0.0);
    if natural_shows && ((grass_w < 1.0 && earth_w < 1.0) || dug > 0.0) {
        let strata = gfbm3_lod(vec3<f32>(p.x * 0.04, p.y * 0.85, p.z * 0.04) + vec3<f32>(seed * 0.3), 0.55, foot * 0.85);
        let rock_col = select(in.color.rgb, vec3<f32>(0.40, 0.37, 0.33), is_sand);
        rock = rock_col * (0.62 + 0.5 * strata) * (0.86 + 0.28 * fine);
        // Painted rock (the fraction of surface5.w): the level beds banded red,
        // ochre and cream, each bed its own colour along the whole cliff.
        // Surfaces opened up by digging (and caves) show the plain rock: the
        // painted beds belong to the cliffs of the land.
        let painted = fract(in.surface5.w) / 0.99 * (1.0 - dug);
        if painted > 0.0 {
            let bed = p.y * 0.045 + (gfbm3_lod(p * 0.013 + vec3<f32>(seed, 2.0, 7.0), 0.5, foot * 0.013) - 0.5) * 0.9;
            let k = fract(bed);
            let band = floor(bed);
            // The seed comes interpolated, so its last bits differ from pixel
            // to pixel, and the big factor made another colour of each: red
            // blocks that jumped over far cliffs.
            let whole = round(seed * 64.0) / 64.0;
            let h1 = fract(sin(band * 12.9898 + whole) * 43758.5453);
            let h2 = fract(sin((band + 1.0) * 12.9898 + whole) * 43758.5453);
            let red = vec3<f32>(0.62, 0.2, 0.11);
            let ochre = vec3<f32>(0.72, 0.43, 0.16);
            let cream = vec3<f32>(0.8, 0.66, 0.46);
            let c1 = mix(mix(red, ochre, smoothstep(0.2, 0.5, h1)), cream, smoothstep(0.6, 0.9, h1));
            let c2 = mix(mix(red, ochre, smoothstep(0.2, 0.5, h2)), cream, smoothstep(0.6, 0.9, h2));
            let beds = mix(c1, c2, smoothstep(0.82, 1.0, k));
            rock = mix(rock, beds * (0.7 + 0.45 * strata) * (0.86 + 0.28 * fine), painted);
        }
    }

    var earth = vec3<f32>(0.33, 0.25, 0.17) * (0.8 + 0.35 * broad) * (0.9 + 0.2 * fine);
    var grass = mix(vec3<f32>(0.20, 0.33, 0.10), vec3<f32>(0.36, 0.42, 0.16), broad)
        * (0.85 + 0.3 * fine);
    // Sand material: sand (the terrain colour) where grass would grow,
    // weathered grey-brown rock on the steep faces.
    if is_sand {
        let sand = in.color.rgb * (0.9 + 0.2 * broad) * (0.9 + 0.2 * fine);
        grass = sand;
        earth = sand * 0.88;
    }
    if in.surface5.y > 0.5 {
        // Beach: sand on the low ground, its upper edge wandering with the
        // noise; steep faces keep their rock.
        let top = in.surface5.x + (broad - 0.5) * 2.4;
        let s = 1.0 - smoothstep(top - 0.5, top + 0.5, p.y);
        let sand = vec3<f32>(0.66, 0.55, 0.36) * (0.9 + 0.2 * broad) * (0.9 + 0.2 * fine);
        grass = mix(grass, sand, s);
        earth = mix(earth, sand * 0.88, s);
    }
    let green_f = green;
    if in.surface.w < 0.0 {
        let dry = in.surface3.xyz * (0.9 + 0.2 * broad) * (0.9 + 0.2 * fine);
        // (The flowers go in below, on the grass before it dries.)
        grass = mix(dry, grass, green);
        earth = mix(dry * 0.82, earth, green);
    }
    // Wildflowers (the whole part of surface5.w, in hundredths): fields of
    // one colour on the grass. From afar a wash of colour; close by, dots.
    let flowers = floor(in.surface5.w) * 0.01;
    if flowers > 0.0 && natural_shows {
        let ff = flower_field(p.xz);
        var amount = ff.w * flowers * green_f;
        if in.surface5.y > 0.5 {
            // Not on the beach.
            amount *= smoothstep(in.surface5.x, in.surface5.x + 1.5, p.y);
        }
        if amount > 0.0 {
            let near = 1.0 - smoothstep(0.01, 0.12, foot);
            let dots = smoothstep(0.5, 0.62, gfbm3_lod(p * 13.0 + vec3<f32>(seed, 1.0, 4.0), 0.5, foot * 13.0));
            // Never a coat of paint: grass shows between the drifts.
            let drifts = smoothstep(0.3, 0.7, gfbm3_lod(p * 0.45 + vec3<f32>(7.0, seed, 2.0), 0.5, foot * 0.45));
            // Far off the colour thins into the haze of the grass.
            let far = 1.0 - 0.5 * smoothstep(1.5, 8.0, foot);
            // Mottled, not a flat coat: thick here, thin there.
            let mottle = smoothstep(0.38, 0.68, broad);
            let cover = mix((0.04 + 0.22 * drifts + 0.22 * mottle) * far, (dots * 0.9 + 0.1) * (0.4 + 0.6 * drifts), near);
            grass = mix(grass, ff.rgb * (0.8 + 0.3 * fine), amount * cover);
        }
    }
    // Surfaces opened up by digging (or built) show bare earth and rock.
    let bare = mix(rock, earth * 0.85, smoothstep(0.35, 0.8, up));
    let snow = vec3<f32>(0.86, 0.89, 0.94) * (0.94 + 0.08 * fine);
    let natural = mix(mix(mix(rock, earth, earth_w), grass, grass_w), snow, snow_w);
    var base = mix(natural, bare, dug);
    var roughness = mix(in.surface.x, 0.95, max(grass_w, snow_w) * (1.0 - dug));
    var n = n_bump;

    // The painted ground over it, by the weights found above.
    if gp.info.x > 0.5 {
        let total = paint_total;
        if total > 0.004 {
            let k = paint_k;
            var painted = store.color;
            // Whiteout blend of the stored bumps onto the ground's normal.
            var pn = normalize(vec3<f32>(
                store.bump.x + n0.x,
                sqrt(max(1.0 - dot(store.bump, store.bump), 0.0)) * n0.y,
                store.bump.y + n0.z,
            ));
            var rough = store.roughness;
            if live {
                let s = gp_surface(p, n0, wt, eye_far, dpx, dpy);
                let worked = cave_tint * gp_finish(s, wt, total, broad, fine, eye_over);
                painted = mix(worked, painted, store.k);
                pn = normalize(mix(s.n, pn, store.k));
                rough = mix(s.orh.y, rough, store.k);
            }
            base = mix(base, painted, k);
            n = normalize(mix(n, pn, k));
            roughness = mix(roughness, rough, k);
        }
        // A damp cave (GroundLayers::with_damp_under_land): its own seep, since
        // rain never reaches it. Wet in broad patches, darker and glossy so the
        // lamps shine on it; on the floors water stands in the hollows.
        if ul > 0.0 && gp.under_land.w > 0.0 {
            let damp = gp.under_land.w * cave_damp * ul;
            let patches = value3(p * vec3<f32>(0.22, 0.5, 0.22) + vec3<f32>(seed, 2.7, 8.1)) * 0.7
                + value3(p * 0.9 + vec3<f32>(4.3, seed, 1.9)) * 0.3;
            let wet = damp * smoothstep(0.62 - 0.4 * damp, 0.85 - 0.3 * damp, patches);
            let porous = smoothstep(0.2, 0.6, roughness);
            base *= mix(1.0, 0.5, wet * porous);
            roughness = mix(roughness, min(roughness, 0.3), wet);
            n = normalize(mix(n, n0, wet * 0.35));
            let level = damp * smoothstep(0.88, 0.98, n0.y) * mix(0.55, 1.0, patches);
            let water = puddle_water(p.xz + vec2<f32>(seed * 3.1), 0.0, false, level);
            if water > 0.0 {
                n = normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), water));
                roughness = mix(roughness, 0.03, water);
                base *= mix(1.0, 0.75, water);
            }
        }
    }

    // What grows on the ground, where it is no longer drawn blade by blade and
    // bush by bush: the ground wears it, so it does not end in a line and the
    // land beyond is not bare.
    if gp.sward_band.z > 0.0 && dug < 1.0 && !trial(8u) {
        let sight = abs(dot(normalize(in.seen_p), frame * n_lie));
        if gp.info.x > 0.5 && eye_over > STONES_FROM {
            // (What is stored was painted without looking its layers up.)
            if !live {
                wt = gp_weights(p.xz);
            }
            base = mix(base, far_stones(base, p.xz, wt, sight, eye_over, foot, bitcast<u32>(gp.sward_dry.w)),
                sward_slope(n_lie) * (1.0 - dug) * (1.0 - snow_w));
        }
        base = far_growth(base, p.xz, green, sight, eye_over, foot, vec2<f32>(broad, fine),
            sward_slope(n_lie) * (1.0 - dug) * (1.0 - snow_w));
    }

    // The land lies under the snow it is painted with; the snow of
    // World::set_snow_cover gathers on its steep faces' ledges, and on its
    // rock however it lies: else a dark rim of bare rock parts the two snows.
    let snow_cover = snow_here(world_p.xz);
    if snow_cover > 0.0 && live && ul <= 0.0 {
        // Told by the smooth lie of the land and the rock's own relief: by
        // the planes of the triangles it lay in white triangles.
        var ledge = snow_lies(snow_cover, n_lie.y + (n.y - n0.y) * 0.45, world_p, foot);
        // (Where two paints meet the rock may win with a fifth of the weight.)
        ledge *= max(1.0 - smoothstep(0.86, 0.94, n_lie.y), smoothstep(0.0, 0.2, snow_rock));
        base = mix(base, snow_colour(world_p, foot), ledge);
        roughness = mix(roughness, 0.85, ledge);
        // Snow drifts over the edges of the rock under it.
        n = normalize(mix(n, n_lie, ledge * 0.6));
    }

    // Far vegetation lives in the same albedo space as the sward and
    // receives the same light, cloud shadows, weather and aerial perspective.
    if in.uv.x > 0.001 {
        // (Premultiplied by the cover, uv.x.)
        let leaf = mix(vec3<f32>(in.surface.z, in.obj_p.y, in.color.a), snow_colour(world_p, foot) * in.uv.x,
            snow_cover * smoothstep(0.35, 0.75, broad + snow_cover * 0.25) * 0.8);
        let facing = smoothstep(0.58, 0.86, n_lie.y) * (1.0 - snow_w) * (1.0 - dug);
        // Reuse the band-limited ground noise to break up crowns.
        let fleck = 1.0 + 0.76 * (broad - 0.5) + 0.34 * (fine - 0.5);
        var tint = vec3<f32>(fleck);
        let stands = (in.surface3.w - round(in.surface3.w)) * 150.0 / in.uv.x;
        if stands > 1.5 {
            // (Square to the sight: the shorter side of the pixel's print.)
            let across = min(length(dpx), length(dpy)) / lod_k;
            let crowns = far_crowns(p.xz, stands, normalize(-in.seen_p) * frame, across, 0xC20Au);
            // Some kinds are yellower, some bluer.
            tint = crowns.light * (1.0 + crowns.tone * vec3<f32>(1.5, 1.0, 0.3));
            n = normalize(n + vec3<f32>(crowns.bend.x, 0.0, crowns.bend.y) * (in.uv.x * facing));
        }
        base = base * (1.0 - in.uv.x * facing) + leaf * (tint * facing);
        roughness = mix(roughness, 0.94, in.uv.x * facing);
    }

    var glow = vec3<f32>(0.0);
    if glow_k > 0.0 {
        let g = gp_glow(glow_gi, own, foot);
        // The crust is scorched dark beside the hot cracks.
        base *= 1.0 - 0.7 * g.a * glow_k;
        glow = g.rgb * glow_k;
    }
    // Back into the world for the light.
    n = frame * n;
    n0 = frame * n0;
    let l = sun_from(world_p);
    let ndl = max(dot(n, l), 0.0);
    let sunned_side = wrapped(ndl);
    let vis = surface_sun(world_p, n0);
    let lit = shade_surface(base, n, world_p, roughness, in.surface.y, vis, sunned_side, in.clip.xy)
        + base * torch_light(world_p, n)
        + glow;
    return vec4<f32>(hdr_safe(haze(lit, world_p)), 1.0);
}
"#;

pub const SCENE_UNIFORM_SLOTS: usize = 64;

pub struct SceneUniformSlots {
    pub buffers: [wgpu::Buffer; SCENE_UNIFORM_SLOTS],
    pub bind_groups: [[wgpu::BindGroup; SCENE_UNIFORM_SLOTS]; 2],
    pub gi_phase: usize,
}

impl SceneUniformSlots {
    pub fn get(&self, slot: usize) -> (&wgpu::Buffer, &wgpu::BindGroup) {
        self.get_for_phase(slot, self.gi_phase)
    }

    pub fn get_for_phase(&self, slot: usize, phase: usize) -> (&wgpu::Buffer, &wgpu::BindGroup) {
        (
            self.buffers.get(slot).unwrap_or_else(|| {
                panic!("scene uniform slot {slot} exceeds capacity {SCENE_UNIFORM_SLOTS}")
            }),
            self.bind_groups[phase & 1].get(slot).unwrap_or_else(|| {
                panic!("scene uniform slot {slot} exceeds capacity {SCENE_UNIFORM_SLOTS}")
            }),
        )
    }
}

pub(super) const MESH_BUFFERS: [wgpu::VertexBufferLayout<'static>; 3] = [
    GpuVertex::LAYOUT,
    InstanceRaw::LAYOUT,
    GpuVertex::EXTRA_LAYOUT,
];

pub struct Pipelines {
    pub opaque: wgpu::RenderPipeline,
    /// Voxel terrain through the same lit shader (compact vertex layout).
    pub voxel_opaque: wgpu::RenderPipeline,
    /// After a depth prepass: same shading, depth test only.
    pub opaque_nowrite: wgpu::RenderPipeline,
    pub voxel_nowrite: wgpu::RenderPipeline,
    /// Voxel ground seen through a portal (stencil-masked, like `opaque_portal`).
    pub voxel_portal: wgpu::RenderPipeline,
    pub voxel_depth_prepass: wgpu::RenderPipeline,
    pub transparent: wgpu::RenderPipeline,
    pub opaque_portal: wgpu::RenderPipeline,
    pub transparent_portal: wgpu::RenderPipeline,
    /// Depth-only pass over fully opaque texels (foliage cutouts stay out:
    /// their soft alpha-to-coverage edges must not hide what is behind them).
    pub depth_prepass: wgpu::RenderPipeline,
    /// Depth-only pass for solid opaque meshes (no cutout, foliage, or LOD
    /// fade): no fragment shader and group-0-only layout so all materials in
    /// the same arena page collapse into one multi-draw.
    pub depth_prepass_solid: wgpu::RenderPipeline,
    /// Lamplight in the air over the sky (drawn just after the sky, so
    /// surfaces drawn later cover it; they add their own air light), and
    /// its portal-masked twin.
    pub air_sky: wgpu::RenderPipeline,
    pub air_sky_portal: wgpu::RenderPipeline,
    pub scene_uniforms: SceneUniformSlots,
    pub bind_layout: wgpu::BindGroupLayout,
    /// Mesh material group: albedo, sampler, normal, ORM, emissive, factors.
    pub albedo_layout: wgpu::BindGroupLayout,
    /// Clamped sampler for plain baked albedos.
    pub albedo_sampler: wgpu::Sampler,
    /// Repeating anisotropic sampler for imported material sets.
    pub material_sampler: wgpu::Sampler,
    pub neutral_maps: super::material::NeutralMaps,
    pub white_albedo: wgpu::BindGroup,
    /// Group 2 of the voxel pipelines: the painted ground.
    pub ground_paint_layout: wgpu::BindGroupLayout,
    /// What paints the stored ground, where the card has the compressed
    /// textures it is kept in.
    pub ground_store: Option<super::ground_store::StorePipelines>,
}

impl Pipelines {
    pub fn scene_bind_group(&self, slot: usize) -> &wgpu::BindGroup {
        self.scene_uniforms.get(slot).1
    }

    pub fn scene_bind_group_for_phase(&self, slot: usize, phase: usize) -> &wgpu::BindGroup {
        self.scene_uniforms.get_for_phase(slot, phase).1
    }

    pub fn set_gi_phase(&mut self, phase: usize) {
        self.scene_uniforms.gi_phase = phase & 1;
    }

    /// Rebuild the scene bind groups after a shadow resource (the AO
    /// target) changed.
    pub fn rebuild_scene_bind_groups(
        &mut self,
        device: &wgpu::Device,
        shadow: &super::shadow::ShadowGpu,
    ) {
        self.scene_uniforms.bind_groups = std::array::from_fn(|phase| {
            std::array::from_fn(|slot| {
                create_scene_bind_group(
                    device,
                    &self.bind_layout,
                    shadow,
                    &self.scene_uniforms.buffers[slot],
                    slot,
                    phase,
                )
            })
        });
    }
}

fn create_scene_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shadow: &super::shadow::ShadowGpu,
    buffer: &wgpu::Buffer,
    slot: usize,
    gi_phase: usize,
) -> wgpu::BindGroup {
    let entries = shadow.scene_bind_entries_for_phase(buffer.as_entire_binding(), gi_phase);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("uniform-bind-{slot}-gi{gi_phase}")),
        layout,
        entries: &entries,
    })
}

pub fn create_pipelines(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    shadow: &super::shadow::ShadowGpu,
) -> Pipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lit-shader"),
        source: wgpu::ShaderSource::Wgsl(lit_shader_source(None).into()),
    });

    let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("uniform-layout"),
        entries: &super::shadow::ShadowGpu::scene_layout_entries(),
    });

    let scene_uniforms = {
        let buffers = std::array::from_fn(|slot| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("uniforms-{slot}")),
                contents: bytemuck::bytes_of(&Uniforms::empty()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let bind_groups = std::array::from_fn(|phase| {
            std::array::from_fn(|slot| {
                create_scene_bind_group(device, &bind_layout, shadow, &buffers[slot], slot, phase)
            })
        });
        SceneUniformSlots {
            buffers,
            bind_groups,
            gi_phase: 0,
        }
    };

    let albedo_layout = super::material::material_layout(device);
    let albedo_sampler = kit::linear_sampler(
        device,
        "mesh-albedo-sampler",
        wgpu::AddressMode::ClampToEdge,
        1,
    );
    let material_sampler = super::material::material_sampler(device);
    let neutral_maps = super::material::NeutralMaps::new(device, queue);
    let white_albedo = super::material::GpuMaterial::new(
        device,
        queue,
        &albedo_layout,
        &albedo_sampler,
        &neutral_maps,
        None,
        None,
    )
    .bind;

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pipeline-layout"),
        bind_group_layouts: &[&bind_layout, &albedo_layout],
        push_constant_ranges: &[],
    });

    let ground_paint_layout = super::ground_paint::layout(device);
    let voxel_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel-pipeline-layout"),
        bind_group_layouts: &[&bind_layout, &albedo_layout, &ground_paint_layout],
        push_constant_ranges: &[],
    });
    let voxel_depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("voxel-depth-pipeline-layout"),
        bind_group_layouts: &[&bind_layout],
        push_constant_ranges: &[],
    });

    let make = |label: &str,
                blend: wgpu::BlendState,
                _depth_write: bool,
                cull: Option<wgpu::Face>,
                depth_stencil: wgpu::DepthStencilState,
                buffers: &[wgpu::VertexBufferLayout<'static>],
                fs_entry: &str| {
        // Opaque draws turn foliage alpha into coverage.
        // Voxel ground is always solid: no coverage from alpha.
        let alpha_to_coverage = blend == wgpu::BlendState::REPLACE && fs_entry != "fs_voxel";
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(if fs_entry == "fs_voxel" {
                &voxel_layout
            } else {
                &pipeline_layout
            }),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(if fs_entry == "fs_voxel" {
                    "vs_voxel"
                } else {
                    "vs_main"
                }),
                buffers,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(fs_entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                // See-through surfaces are not in the depth the AO came from.
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: if blend == wgpu::BlendState::REPLACE {
                        if super::stencil::scene_samples() == 1 && fs_entry == "fs_main" {
                            &[("SCENE_ALPHA_DITHER", 1.0)]
                        } else {
                            &[]
                        }
                    } else {
                        &[("SCENE_AO", 0.0)]
                    },
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: cull,
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil),
            multisample: super::stencil::scene_multisample(alpha_to_coverage),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };

    let depth_prepass_for = |label: &str, buffers: &[wgpu::VertexBufferLayout<'static>]| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_depth"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(super::stencil::scene_depth_stencil_unmasked_write(true)),
            multisample: super::stencil::scene_multisample(false),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };

    // The scene shader is large and each variant compiles it again, so
    // the variants compile on worker threads at once.
    let (
        opaque,
        transparent,
        opaque_portal,
        transparent_portal,
        voxel_opaque,
        opaque_nowrite,
        voxel_nowrite,
        voxel_portal,
        depth_prepass,
        depth_prepass_solid,
        voxel_depth_prepass,
        ground_store,
    ) = crate::parallel::gpu::scope(|s| {
        let ground_store = s.spawn(|| {
            super::texcomp::wanted(device.features())
                .then(|| super::ground_store::StorePipelines::new(device, &shader, &voxel_layout))
        });
        let opaque = s.spawn(|| {
            make(
                "opaque-pipeline",
                wgpu::BlendState::REPLACE,
                true,
                Some(wgpu::Face::Back),
                super::stencil::scene_depth_stencil_unmasked_write(true),
                &MESH_BUFFERS,
                "fs_main",
            )
        });
        let transparent = s.spawn(|| {
            make(
                "transparent-pipeline",
                wgpu::BlendState::ALPHA_BLENDING,
                false,
                None, // water/glass readable from both sides
                super::stencil::scene_depth_stencil_unmasked_write(false),
                &MESH_BUFFERS,
                "fs_main",
            )
        });
        let opaque_portal = s.spawn(|| {
            make(
                "opaque-portal-pipeline",
                wgpu::BlendState::REPLACE,
                true,
                Some(wgpu::Face::Back),
                super::stencil::scene_depth_stencil_masked_write(true),
                &MESH_BUFFERS,
                "fs_main",
            )
        });
        let transparent_portal = s.spawn(|| {
            make(
                "transparent-portal-pipeline",
                wgpu::BlendState::ALPHA_BLENDING,
                false,
                None,
                super::stencil::scene_depth_stencil_masked_write(false),
                &MESH_BUFFERS,
                "fs_main",
            )
        });

        let voxel_opaque = s.spawn(|| {
            make(
                "voxel-opaque-pipeline",
                wgpu::BlendState::REPLACE,
                true,
                Some(wgpu::Face::Back),
                super::stencil::scene_depth_stencil_unmasked_write(true),
                &super::voxel_terrain::VOXEL_BUFFERS,
                "fs_voxel",
            )
        });
        let opaque_nowrite = s.spawn(|| {
            make(
                "opaque-nowrite-pipeline",
                wgpu::BlendState::REPLACE,
                false,
                Some(wgpu::Face::Back),
                super::stencil::scene_depth_stencil_unmasked_write(false),
                &MESH_BUFFERS,
                "fs_main",
            )
        });
        let voxel_nowrite = s.spawn(|| {
            make(
                "voxel-nowrite-pipeline",
                wgpu::BlendState::REPLACE,
                false,
                Some(wgpu::Face::Back),
                super::stencil::scene_depth_stencil_unmasked_write(false),
                &super::voxel_terrain::VOXEL_BUFFERS,
                "fs_voxel",
            )
        });
        let voxel_portal = s.spawn(|| {
            make(
                "voxel-portal-pipeline",
                wgpu::BlendState::REPLACE,
                true,
                Some(wgpu::Face::Back),
                super::stencil::scene_depth_stencil_masked_write(true),
                &super::voxel_terrain::VOXEL_BUFFERS,
                "fs_voxel",
            )
        });
        let depth_prepass = s.spawn(|| depth_prepass_for("opaque-depth-prepass", &MESH_BUFFERS));
        let depth_prepass_solid = s.spawn(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("opaque-depth-prepass-solid"),
                layout: Some(&voxel_depth_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &MESH_BUFFERS,
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(super::stencil::scene_depth_stencil_unmasked_write(true)),
                multisample: super::stencil::scene_multisample(false),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        });
        let voxel_depth_prepass = s.spawn(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("voxel-depth-prepass"),
                layout: Some(&voxel_depth_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_voxel"),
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
                depth_stencil: Some(super::stencil::scene_depth_stencil_unmasked_write(true)),
                multisample: super::stencil::scene_multisample(false),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        });
        (
            super::join_worker(opaque),
            super::join_worker(transparent),
            super::join_worker(opaque_portal),
            super::join_worker(transparent_portal),
            super::join_worker(voxel_opaque),
            super::join_worker(opaque_nowrite),
            super::join_worker(voxel_nowrite),
            super::join_worker(voxel_portal),
            super::join_worker(depth_prepass),
            super::join_worker(depth_prepass_solid),
            super::join_worker(voxel_depth_prepass),
            super::join_worker(ground_store),
        )
    });

    let (air_sky, air_sky_portal) = air_sky_pipelines(device, format, &bind_layout);
    Pipelines {
        opaque,
        voxel_opaque,
        opaque_nowrite,
        voxel_nowrite,
        voxel_portal,
        voxel_depth_prepass,
        transparent,
        opaque_portal,
        transparent_portal,
        depth_prepass,
        depth_prepass_solid,
        air_sky,
        air_sky_portal,
        scene_uniforms,
        bind_layout,
        albedo_layout,
        albedo_sampler,
        material_sampler,
        neutral_maps,
        white_albedo,
        ground_paint_layout,
        ground_store,
    }
}

/// The air-light pass over the sky: a full-screen triangle at the far plane
/// whose rays run out to [`AIR_SKY_M`] (past any lamp's reach).
const AIR_SKY_WGSL: &str = r#"
const AIR_SKY_M: f32 = 100000.0;

struct AirOut {
    @builtin(position) clip: vec4<f32>,
    // Along the view ray; affine across the screen, so linear interpolation
    // is exact.
    @location(0) @interpolate(linear) dir: vec3<f32>,
};

fn inverse4(m: mat4x4<f32>) -> mat4x4<f32> {
    let a00 = m[0][0]; let a01 = m[0][1]; let a02 = m[0][2]; let a03 = m[0][3];
    let a10 = m[1][0]; let a11 = m[1][1]; let a12 = m[1][2]; let a13 = m[1][3];
    let a20 = m[2][0]; let a21 = m[2][1]; let a22 = m[2][2]; let a23 = m[2][3];
    let a30 = m[3][0]; let a31 = m[3][1]; let a32 = m[3][2]; let a33 = m[3][3];
    let b00 = a00 * a11 - a01 * a10;
    let b01 = a00 * a12 - a02 * a10;
    let b02 = a00 * a13 - a03 * a10;
    let b03 = a01 * a12 - a02 * a11;
    let b04 = a01 * a13 - a03 * a11;
    let b05 = a02 * a13 - a03 * a12;
    let b06 = a20 * a31 - a21 * a30;
    let b07 = a20 * a32 - a22 * a30;
    let b08 = a20 * a33 - a23 * a30;
    let b09 = a21 * a32 - a22 * a31;
    let b10 = a21 * a33 - a23 * a31;
    let b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    let k = 1.0 / det;
    return mat4x4<f32>(
        vec4<f32>(a11 * b11 - a12 * b10 + a13 * b09, a02 * b10 - a01 * b11 - a03 * b09,
                  a31 * b05 - a32 * b04 + a33 * b03, a22 * b04 - a21 * b05 - a23 * b03) * k,
        vec4<f32>(a12 * b08 - a10 * b11 - a13 * b07, a00 * b11 - a02 * b08 + a03 * b07,
                  a32 * b02 - a30 * b05 - a33 * b01, a20 * b05 - a22 * b02 + a23 * b01) * k,
        vec4<f32>(a10 * b10 - a11 * b08 + a13 * b06, a01 * b08 - a00 * b10 - a03 * b06,
                  a30 * b04 - a31 * b02 + a33 * b00, a21 * b02 - a20 * b04 - a23 * b00) * k,
        vec4<f32>(a11 * b07 - a10 * b09 - a12 * b06, a00 * b09 - a01 * b07 + a02 * b06,
                  a31 * b01 - a30 * b03 - a32 * b00, a20 * b03 - a21 * b01 + a22 * b00) * k,
    );
}

@vertex
fn vs_air(@builtin(vertex_index) i: u32) -> AirOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out: AirOut;
    // Reversed-Z: 0 is the far plane, behind every surface.
    out.clip = vec4<f32>(p[i], 0.0, 1.0);
    let inv = inverse4(u.view_proj);
    // Two points on this pixel's ray (reversed-Z: the smaller depth is the
    // farther one); both depths stay finite with an infinite far plane.
    let near = inv * vec4<f32>(p[i], 0.5, 1.0);
    let far = inv * vec4<f32>(p[i], 0.25, 1.0);
    out.dir = far.xyz / far.w - near.xyz / near.w;
    return out;
}

@fragment
fn fs_air(in: AirOut) -> @location(0) vec4<f32> {
    let glow = air_light(u.eye + normalize(in.dir) * AIR_SKY_M)
        + shaft_light(u.eye + normalize(in.dir) * SHAFT_MAX_M);
    return vec4<f32>(min(glow, vec3<f32>(HDR_MAX)), 0.0);
}
"#;

pub(crate) fn air_sky_source() -> String {
    format!("{}{AIR_SKY_WGSL}", scene_shader_prefix())
}

fn air_sky_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    bind_layout: &wgpu::BindGroupLayout,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("air-sky-shader"),
        source: wgpu::ShaderSource::Wgsl(air_sky_source().into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("air-sky-layout"),
        bind_group_layouts: &[bind_layout],
        push_constant_ranges: &[],
    });
    let make = |label: &str, depth_stencil: wgpu::DepthStencilState| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_air"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_air"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    // Added to the sky's colour; its alpha stays.
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("SCENE_AO", 0.0)],
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil),
            multisample: super::stencil::scene_multisample(false),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };
    (
        make("air-sky", super::stencil::sky_depth_stencil_unmasked()),
        make("air-sky-portal", super::stencil::sky_depth_stencil_masked()),
    )
}

/// The opaque scene pipelines reading materials through the material table
/// (texture arrays): what multi-draws use, so one call can cover meshes
/// with different textures.
pub struct BindlessPipelines {
    pub opaque: wgpu::RenderPipeline,
    pub opaque_nowrite: wgpu::RenderPipeline,
    pub depth_prepass: wgpu::RenderPipeline,
}

pub fn create_bindless_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    bind_layout: &wgpu::BindGroupLayout,
    table_layout: &wgpu::BindGroupLayout,
) -> BindlessPipelines {
    let source = super::material_table::bindless_scene_source(&lit_shader_source(None));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lit-shader-bindless"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pipeline-layout-bindless"),
        bind_group_layouts: &[bind_layout, table_layout],
        push_constant_ranges: &[],
    });
    let make = |label: &str, depth_write: bool, prepass: bool| {
        let targets = [Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let dither: &[(&str, f64)] = if super::stencil::scene_samples() == 1 {
            &[("SCENE_ALPHA_DITHER", 1.0)]
        } else {
            &[]
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &MESH_BUFFERS,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(if prepass { "fs_depth" } else { "fs_main" }),
                targets: if prepass { &[] } else { &targets },
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: if prepass { &[] } else { dither },
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(super::stencil::scene_depth_stencil_unmasked_write(
                depth_write,
            )),
            multisample: super::stencil::scene_multisample(!prepass),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };
    let (opaque, opaque_nowrite, depth_prepass) = crate::parallel::gpu::scope(|s| {
        let opaque = s.spawn(|| make("opaque-pipeline-bindless", true, false));
        let nowrite = s.spawn(|| make("opaque-nowrite-pipeline-bindless", false, false));
        let prepass = s.spawn(|| make("opaque-depth-prepass-bindless", true, true));
        (
            super::join_worker(opaque),
            super::join_worker(nowrite),
            super::join_worker(prepass),
        )
    });
    BindlessPipelines {
        opaque,
        opaque_nowrite,
        depth_prepass,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lighting_shader_with_hair_strands_is_valid_wgsl() {
        assert!(LIGHTING_WGSL.contains("strand_shift: f32"));
        assert!(LIGHTING_WGSL.contains("fn look_strands"));
        crate::render::assert_valid_wgsl(LIGHTING_WGSL);
    }
}
