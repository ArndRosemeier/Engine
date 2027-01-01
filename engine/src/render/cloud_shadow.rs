//! The volumetric clouds' shadow on the land (see [`crate::clouds`]).
//!
//! Each frame a fullscreen pass marches the sun's rays up through the cloud
//! shell, from a grid of points on the plane of the cloud bases, and writes
//! how much light gets through (Beer's law) into a [`MAP_SIZE`] squared map
//! [`MAP_EXTENT_M`] across. The map lies on the cloud bases where the sun's
//! rays through the ground round the camera meet them, snapped to its
//! texels so it holds still while the camera walks. The lit shaders look a
//! point up by following the sun's ray from it up to the bases
//! (`cloud_light` in `shadow.rs`), so the shadows fall where the sky draws
//! the clouds: the shapes are the same function, [`CLOUD_DENSITY_WGSL`].
//!
//! A game may lay one large shadow of its own over the land
//! ([`crate::land_shade`]). The clouds then keep to a map of their own, which
//! the wind carries, and every frame both are put together in the map that
//! is read ([`Shade`]): the large shadow stands still while they drift.

use crate::render::gpu_kit as kit;
use crate::view::View;
use glam::Vec3;
use wgpu::util::DeviceExt;

/// Texels along each side of the cloud shadow map.
pub const MAP_SIZE: u32 = 1024;
/// Metres the cloud shadow map spans on each side (16 m texels).
pub const MAP_EXTENT_M: f32 = 16_000.0;
/// The cloud shadow map's format, filtered when read: how much light gets
/// through in all, then through the clouds alone.
pub const MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// Steps along each sun ray through the shell.
const STEPS: u32 = 16;
/// How much wider shadows blur under thin cloud: the cascade filter grows
/// to 1 + this times the share of the sun the cloud takes.
const SOFTEN: f32 = 2.5;

/// The cloud shapes, shared by the sky and the cloud shadow pass: both
/// declare `cloud_tex` (the noise volume) and `cloud_smp`.
///
/// `p` is in world metres (y up from the ground), `hf` the height in the
/// shell (0 at the bases, 1 at the top), `size` one cloud's size, `drift`
/// how far the wind has carried them, `cover_in` the weather's cover and
/// `erode_amt` the edge detail (0..1).
pub const CLOUD_DENSITY_WGSL: &str = r#"
fn cloud_remap(v: f32, lo: f32, hi: f32) -> f32 {
    return clamp((v - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
}

fn cloud_shape(p: vec3<f32>, hf: f32, detail: bool, size: f32, drift: vec2<f32>,
        cover_in: f32, erode_amt: f32) -> f32 {
    let period = size * 8.0;
    let uvw = (p + vec3<f32>(drift.x, 0.0, drift.y)) / period;
    let base = textureSampleLevel(cloud_tex, cloud_smp, uvw * vec3<f32>(1.0, 2.0, 1.0), 0.0).r;
    // Weather: a slow, wide pattern of more and less cloud.
    let wide = textureSampleLevel(cloud_tex, cloud_smp, uvw * 0.21 + vec3<f32>(0.37, 0.11, 0.73), 0.0).g;
    let cover = clamp(cover_in + (wide - 0.5) * 0.7, 0.0, 1.0);
    // Cumulus: flat bases, rounded towers that narrow towards the top.
    let grad = smoothstep(0.0, 0.07, hf) * (1.0 - smoothstep(0.3, 1.0, hf));
    var d = cloud_remap(base * grad, 1.0 - cover, 1.0) * cover;
    if detail && d > 0.002 {
        let w = textureSampleLevel(cloud_tex, cloud_smp, uvw * 4.7, 0.0).gba;
        let fbm = w.x * 0.625 + w.y * 0.25 + w.z * 0.125;
        // Wisps at the bases, billows above.
        let erode = mix(1.0 - fbm, fbm, clamp(hf * 3.0, 0.0, 1.0));
        d = cloud_remap(d, erode * erode_amt * 0.5, 1.0);
    }
    return d;
}

// Extinction per metre of the densest cloud, for the weather's density.
fn cloud_sigma_max(density: f32) -> f32 {
    return 0.05 * (0.35 + density);
}
"#;

/// Light through the clouds at `p` from their shadow map: `map` holds the
/// map's corner (x, z) on the plane of the cloud bases, its span and the
/// bases' height, `l` points towards the light and `k` is the strength.
/// Used by the lit shaders (`cloud_light` in `shadow.rs`) and the sky.
macro_rules! cloud_map_wgsl {
    () => {
        r#"
fn cloud_map_light(tex: texture_2d<f32>, smp: sampler, p: vec3<f32>, map: vec4<f32>,
        l: vec3<f32>, k: f32, clouds_alone: bool) -> f32 {
    if k <= 0.0 || l.y <= 0.01 {
        return 1.0;
    }
    let rise = max(map.w - p.y, 0.0);
    let uv = (p.xz + l.xz / l.y * rise - map.xy) / map.z;
    let edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
    if edge >= 0.5 {
        return 1.0;
    }
    let both = textureSampleLevel(tex, smp, uv, 0.0).rg;
    let t = select(both.x, both.y, clouds_alone);
    // Fade out towards the map's rim, so its end never shows as a line.
    return mix(1.0, t, k * (1.0 - smoothstep(0.42, 0.5, edge)));
}

// The same for the air on the way to far things, which one looks through
// for tens of kilometres: past the map's rim the pattern goes on mirrored.
// Clear air there would shine through under a closed deck of clouds as a
// bright strip along the horizon.
fn cloud_map_air(tex: texture_2d<f32>, smp: sampler, p: vec3<f32>, map: vec4<f32>,
        l: vec3<f32>, k: f32) -> f32 {
    if k <= 0.0 || l.y <= 0.01 {
        return 1.0;
    }
    let rise = max(map.w - p.y, 0.0);
    let uv = (p.xz + l.xz / l.y * rise - map.xy) / map.z;
    let mirrored = 1.0 - abs(fract(uv * 0.5) * 2.0 - 1.0);
    let both = textureSampleLevel(tex, smp, mirrored, 0.0).rg;
    // Only clouds go on past the rim.
    let within = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    return mix(1.0, select(both.y, both.x, within), k);
}
"#
    };
}
pub(crate) use cloud_map_wgsl;
pub const CLOUD_MAP_WGSL: &str = cloud_map_wgsl!();

/// How far the wind has carried the clouds by `time`, wrapped so the
/// offset keeps its precision. The wrap is a whole number of periods of
/// every noise the clouds read (the shapes at 1, the wide weather pattern
/// at 0.21 and the detail at 4.7 of `size_m * 8`): wrapping at one shape
/// period made the weather pattern jump every few minutes.
pub fn cloud_drift(vw: &View, clouds: &crate::clouds::VolumetricClouds, time: f32) -> [f32; 2] {
    let speed = vw.physical_sky().map(|s| s.cloud_speed).unwrap_or(1.0);
    let period = clouds.size_m * 8.0 * DRIFT_WRAP_PERIODS;
    [
        (clouds.wind[0] * speed * time).rem_euclid(period),
        (clouds.wind[1] * speed * time).rem_euclid(period),
    ]
}

/// Where this frame's cloud shadow map lies and how strong it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudPlacement {
    /// The map's corner on the cloud base plane (world x, z).
    pub origin_xz: [f32; 2],
    pub extent: f32,
    /// Height of the cloud bases and the top of the shell.
    pub bottom: f32,
    pub top: f32,
    /// 0..1: the clouds' `shadows`, faded out as the light sinks.
    pub strength: f32,
    /// Towards the sun (or the moon, by night).
    pub light: Vec3,
}

/// Shape periods in one drift wrap: 0.21 and 4.7 times it are whole too.
const DRIFT_WRAP_PERIODS: f32 = 100.0;

/// How much of the cloud shadows is left by night (see `placement`).
const NIGHT_SHADOWS: f32 = 0.3;

/// `ENGINE_CLOUD_SHADOWS=0` turns cloud shadows off (before/after shots).
fn disabled_by_env() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| !crate::env::flag("ENGINE_CLOUD_SHADOWS", true))
}

/// The corner of a map on the plane `bottom` high, round where the light that
/// falls at the eye goes through it.
fn corner(light: Vec3, bottom: f32, eye: Vec3) -> [f32; 2] {
    let rise = (bottom - eye.y).max(0.0);
    let texel = MAP_EXTENT_M / MAP_SIZE as f32;
    let snap = |v: f32| (v / texel).round() * texel - MAP_EXTENT_M * 0.5;
    [
        snap(eye.x + light.x / light.y * rise),
        snap(eye.z + light.z / light.y * rise),
    ]
}

/// The cloud shadow map for a camera at `eye`, or None when nothing casts
/// one (no volumetric clouds, no cover, the light below the horizon).
pub fn placement(vw: &View, eye: Vec3) -> Option<CloudPlacement> {
    let clouds = vw.volumetric_clouds()?;
    let sky = vw.physical_sky()?;
    vw.sky()?;
    if sky.weather.cover <= 0.0 {
        return None;
    }
    let light = vw.light().direction.normalize_or_zero();
    // By night the light is the moons', which the sky already dims by the
    // cloud in front of each as seen from here (`MoonView::clear`); the
    // map would take it a second time, and from the moons' average
    // direction. It keeps a faint drift of moon shadow.
    let day = sky.lighting().day;
    let night_share = NIGHT_SHADOWS + (1.0 - NIGHT_SHADOWS) * day.clamp(0.0, 1.0);
    placed_for(&clouds, light, night_share, eye)
}

/// The same for the clouds of a whole planet ([`crate::globe`]), which draws
/// its own map.
pub fn globe_placement(vw: &View, eye: Vec3) -> Option<CloudPlacement> {
    let globe = vw.globe()?;
    placed_for(&globe.clouds.as_ref()?.like, globe.sun, 1.0, eye)
}

fn placed_for(
    clouds: &crate::clouds::VolumetricClouds,
    light: Vec3,
    share: f32,
    eye: Vec3,
) -> Option<CloudPlacement> {
    // A low light throws cloud shadows far and long; they fade out before
    // the map would have to reach past the horizon.
    let fade = smoothstep(0.03, 0.12, light.y);
    if clouds.shadows <= 0.0 || fade <= 0.0 || disabled_by_env() {
        return None;
    }
    let bottom = clouds.bottom_m;
    Some(CloudPlacement {
        origin_xz: corner(light, bottom, eye),
        extent: MAP_EXTENT_M,
        bottom,
        top: bottom + clouds.thickness_m,
        strength: clouds.shadows * fade * share,
        light,
    })
}

use crate::rng::smoothstep;

/// The lit shaders' numbers (`ShadowUniforms::cloud`, `cloud2`): the map's
/// corner, span and the bases' height; strength and how much shadows soften.
pub fn shadow_uniforms(p: Option<&CloudPlacement>) -> ([f32; 4], [f32; 4]) {
    match p {
        Some(p) => (
            [p.origin_xz[0], p.origin_xz[1], p.extent, p.bottom],
            [p.strength, SOFTEN, 0.0, 0.0],
        ),
        None => ([0.0, 0.0, 1.0, 0.0], [0.0; 4]),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PassUniforms {
    /// Bottom and top of the shell, one cloud's size, edge detail.
    shell: [f32; 4],
    /// Wind drift (x, z), cover, density.
    drift: [f32; 4],
    /// Map corner (x, z), span, texels per side.
    map: [f32; 4],
    /// Towards the light, then the steps.
    light: [f32; 4],
}

const PASS_WGSL: &str = r#"
struct PassUniforms {
    shell: vec4<f32>,
    drift: vec4<f32>,
    map: vec4<f32>,
    light: vec4<f32>,
};
@group(0) @binding(0) var<uniform> c: PassUniforms;
@group(0) @binding(1) var cloud_tex: texture_3d<f32>;
@group(0) @binding(2) var cloud_smp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}

// How much of the light gets through the shell above this texel's point
// on the plane of the cloud bases.
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let xz = c.map.xy + pos.xy / c.map.w * c.map.z;
    let l = normalize(c.light.xyz);
    let bottom = c.shell.x;
    let top = c.shell.y;
    let len = min((top - bottom) / max(l.y, 0.05), 12000.0);
    let steps = i32(c.light.w);
    let ds = len / f32(steps);
    var od = 0.0;
    for (var k = 0; k < steps; k++) {
        let q = vec3<f32>(xz.x, bottom, xz.y) + l * ((f32(k) + 0.5) * ds);
        let hf = (q.y - bottom) / (top - bottom);
        od += cloud_shape(q, hf, true, c.shell.z, c.drift.xy, c.drift.z, c.shell.w) * ds;
    }
    let through = exp(-od * cloud_sigma_max(c.drift.w));
    return vec4<f32>(through, through, 0.0, 1.0);
}
"#;

fn pass_shader() -> String {
    format!("{PASS_WGSL}\n{CLOUD_DENSITY_WGSL}")
}

/// The frames a new map is drawn over, a band of rows in each.
const BANDS: u32 = 8;
/// Metres the wanted map may lie beside the shown one (a camera that jumps
/// goes farther): the readers fade the map out over its last 1280 m.
const MAX_LAG_M: f32 = 640.0;
/// How far the light may have turned and the weather changed since the shown
/// map was drawn (radians, and shares of cover and density).
const MAX_TURN: f32 = 0.005;
const MAX_WEATHER: f32 = 0.02;

/// What a map is drawn from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Drawing {
    /// The map's corner in the clouds' own frame, which the wind carries:
    /// there the clouds stand still, so a map stays right while they drift.
    corner: [f32; 2],
    /// The shell (bottom, top), one cloud's size, edge detail.
    shell: [f32; 4],
    /// Cover and density.
    weather: [f32; 2],
    light: Vec3,
}

impl Drawing {
    fn of(vw: &View, p: &CloudPlacement, drift: [f32; 2]) -> Option<Self> {
        let (clouds, sky) = (vw.volumetric_clouds()?, vw.physical_sky()?);
        let texel = MAP_EXTENT_M / MAP_SIZE as f32;
        let snap = |v: f32| (v / texel).round() * texel;
        Some(Self {
            corner: [
                snap(p.origin_xz[0] + drift[0]),
                snap(p.origin_xz[1] + drift[1]),
            ],
            shell: [p.bottom, p.top, clouds.size_m, clouds.detail],
            weather: [sky.weather.cover, sky.weather.density],
            light: p.light,
        })
    }

    /// Whether this map still does where `want` is wanted.
    fn serves(&self, want: &Self) -> bool {
        let near = |a: f32, b: f32, most: f32| (a - b).abs() <= most;
        self.shell == want.shell
            && near(self.corner[0], want.corner[0], MAX_LAG_M)
            && near(self.corner[1], want.corner[1], MAX_LAG_M)
            && near(self.weather[0], want.weather[0], MAX_WEATHER)
            && near(self.weather[1], want.weather[1], MAX_WEATHER)
            && self.light.distance(want.light) <= MAX_TURN
    }
}

/// What this frame draws of the map.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// The shown map is as wanted.
    Rest,
    /// All of it at once: the first one, and after a jump.
    Whole,
    /// One band of the next map; after the last one it is the shown map.
    Band(u32),
}

/// Which map is shown and which one is on its way.
#[derive(Debug, Default)]
struct Schedule {
    shown: Option<Drawing>,
    /// The next map and the bands of it that are drawn.
    next: Option<(Drawing, u32)>,
}

impl Schedule {
    fn step(&mut self, want: Drawing) -> Step {
        let Some(shown) = self.shown.filter(|s| s.serves(&want)) else {
            *self = Self {
                shown: Some(want),
                next: None,
            };
            return Step::Whole;
        };
        if self.next.is_none() && shown == want {
            return Step::Rest;
        }
        let (next, band) = self.next.unwrap_or((want, 0));
        if band + 1 == BANDS {
            self.shown = Some(next);
            self.next = None;
        } else {
            self.next = Some((next, band + 1));
        }
        Step::Band(band)
    }
}

/// The pass that draws the cloud shadow map. The clouds only drift, so a map
/// is moved along with the wind and drawn anew a band a frame (see
/// [`Schedule`]): 16 steps for each of a million texels cost as much as a
/// shadow cascade.
pub struct CloudShadowPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    /// Made once the sky has made the cloud noise.
    bind: Option<wgpu::BindGroup>,
    schedule: Schedule,
    /// This frame's work and what it draws from.
    now: Option<(Step, Drawing)>,
    /// Where the shown map lies this frame.
    placed: Option<CloudPlacement>,
    /// The next map while its bands are drawn.
    next: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// The game's own large shadow, once it has set one.
    shade: Option<Shade>,
}

/// Draws the map of a planet's clouds, whole.
pub type GlobeMap<'a> = &'a mut dyn FnMut(&mut wgpu::CommandEncoder, &wgpu::TextureView);

impl CloudShadowPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud-shadow-layout"),
            entries: &[
                kit::uniform(0, wgpu::ShaderStages::FRAGMENT),
                kit::texture(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureViewDimension::D3,
                ),
                kit::sampler(
                    2,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::SamplerBindingType::Filtering,
                ),
            ],
        });
        let pipeline = fullscreen(device, "cloud-shadow", &pass_shader(), &layout);
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cloud-shadow-uniforms"),
            contents: bytemuck::bytes_of(&PassUniforms::zeroed_default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            pipeline,
            layout,
            uniform,
            bind: None,
            schedule: Schedule::default(),
            now: None,
            placed: None,
            next: None,
            shade: None,
        }
    }

    /// Settle what this frame draws and where its map lies, before anything
    /// that reads the map is written. `eye` is the main camera's.
    pub fn begin_frame(&mut self, device: &wgpu::Device, vw: &View, eye: Vec3) {
        self.begin_clouds(vw, eye);
        let Some(shade) = vw.land_shade() else {
            if self.shade.take().is_some() {
                // The clouds go back to the map that is read.
                self.schedule = Schedule::default();
                self.begin_clouds(vw, eye);
            }
            return;
        };
        if self.shade.is_none() {
            self.schedule = Schedule::default();
            self.begin_clouds(vw, eye);
        }
        let clouds = self.placed;
        let own = self.shade.get_or_insert_with(|| Shade::new(device));
        self.placed = own.begin(vw, shade, clouds.as_ref(), eye);
    }

    fn begin_clouds(&mut self, vw: &View, eye: Vec3) {
        (self.now, self.placed) = (None, globe_placement(vw, eye));
        if self.placed.is_some() {
            self.schedule = Schedule::default();
            return;
        }
        let Some((want, clouds)) = placement(vw, eye).zip(vw.volumetric_clouds()) else {
            self.schedule = Schedule::default();
            return;
        };
        let drift = cloud_drift(vw, &clouds, vw.time());
        let Some(drawing) = Drawing::of(vw, &want, drift) else {
            return;
        };
        let next = self.schedule.next.map_or(drawing, |(d, _)| d);
        let step = self.schedule.step(drawing);
        self.now = Some((step, if step == Step::Whole { drawing } else { next }));
        self.placed = self.schedule.shown.map(|shown| CloudPlacement {
            origin_xz: [shown.corner[0] - drift[0], shown.corner[1] - drift[1]],
            ..want
        });
    }

    /// Where the map lies this frame, None when nothing casts one.
    pub fn placed(&self) -> Option<&CloudPlacement> {
        self.placed.as_ref()
    }

    /// Draw this frame's share of the map (see [`Self::begin_frame`]), or
    /// all of it by `globe`. `noise` is the sky's cloud noise volume (None until it is made).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        noise: Option<(&wgpu::TextureView, &wgpu::Sampler)>,
        globe: Option<GlobeMap<'_>>,
        (map, target): (&wgpu::Texture, &wgpu::TextureView),
    ) {
        let own = self.shade.as_ref().map(|s| s.clouds.clone());
        let (map, onto) = own.as_ref().map_or((map, target), |(t, v)| (t, v));
        match globe {
            Some(draw) => draw(encoder, onto),
            None => self.encode_clouds(device, queue, encoder, noise, (map, onto)),
        }
        if let Some(shade) = self.shade.as_mut().filter(|_| self.placed.is_some()) {
            shade.encode(device, queue, encoder, target);
        }
    }

    fn encode_clouds(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        noise: Option<(&wgpu::TextureView, &wgpu::Sampler)>,
        (map, target): (&wgpu::Texture, &wgpu::TextureView),
    ) {
        let Some((step, drawing)) = self.now else {
            return;
        };
        let Some((noise, sampler)) = noise else {
            // Nothing can be drawn yet: begin again with the noise.
            self.schedule = Schedule::default();
            return;
        };
        if step == Step::Rest {
            return;
        }
        if self.bind.is_none() {
            self.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cloud-shadow-bind"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(noise),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            }));
        }
        let u = PassUniforms {
            shell: drawing.shell,
            drift: [0.0, 0.0, drawing.weather[0], drawing.weather[1]],
            map: [
                drawing.corner[0],
                drawing.corner[1],
                MAP_EXTENT_M,
                MAP_SIZE as f32,
            ],
            light: [
                drawing.light.x,
                drawing.light.y,
                drawing.light.z,
                STEPS as f32,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let Step::Band(band) = step else {
            self.draw_rows(encoder, target, 0..MAP_SIZE);
            return;
        };
        let (texture, view) = self.next.get_or_insert_with(|| create_map(device)).clone();
        let rows = MAP_SIZE / BANDS;
        self.draw_rows(encoder, &view, band * rows..(band + 1) * rows);
        if band + 1 == BANDS {
            encoder.copy_texture_to_texture(
                texture.as_image_copy(),
                map.as_image_copy(),
                texture.size(),
            );
        }
    }

    fn draw_rows(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        rows: std::ops::Range<u32>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cloud-shadow-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.bind.as_ref(), &[]);
        pass.set_scissor_rect(0, rows.start, MAP_SIZE, rows.end - rows.start);
        pass.draw(0..3, 0..1);
    }
}

/// How high over the land the plane of the map lies when there are no clouds.
const PLANE_M: f32 = 1500.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadeUniforms {
    /// Corner (x, z), span and texels per side of the map that is drawn.
    map: [f32; 4],
    /// Corner of the clouds' own map, how strong they are, the plane's height.
    clouds: [f32; 4],
    /// Towards the light, then how much of the large shadow is left.
    light: [f32; 4],
    /// The land it lies on: lowest and highest x and z.
    land: [f32; 4],
    /// The height of that land.
    floor: [f32; 4],
}

const SHADE_WGSL: &str = r#"
struct ShadeUniforms {
    map: vec4<f32>,
    clouds: vec4<f32>,
    light: vec4<f32>,
    land: vec4<f32>,
    floor: vec4<f32>,
};
@group(0) @binding(0) var<uniform> s: ShadeUniforms;
@group(0) @binding(1) var clouds_tex: texture_2d<f32>;
@group(0) @binding(2) var shade_tex: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let at = s.map.xy + pos.xy / s.map.w * s.map.z;
    let cloud = textureSampleLevel(clouds_tex, smp, (at - s.clouds.xy) / s.map.z, 0.0).r;
    let through = mix(1.0, cloud, s.clouds.z);
    // Down the sun's ray from here to the land.
    let foot = at - s.light.xz / s.light.y * (s.clouds.w - s.floor.x);
    let uv = (foot - s.land.xy) / (s.land.zw - s.land.xy);
    var lit = 1.0;
    if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) {
        lit = mix(1.0, textureSampleLevel(shade_tex, smp, uv, 0.0).r, s.light.w);
    }
    return vec4<f32>(through * lit, through, 0.0, 1.0);
}
"#;

/// Puts the game's large shadow and the clouds' together
/// ([`crate::land_shade`]).
struct Shade {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// The clouds' own map.
    clouds: (wgpu::Texture, wgpu::TextureView),
    /// The picture that is on the card, and what it is read with.
    held: Option<(crate::land_shade::LandShade, wgpu::BindGroup)>,
    /// This frame's.
    want: Option<crate::land_shade::LandShade>,
    now: ShadeUniforms,
}

impl Shade {
    fn new(device: &wgpu::Device) -> Self {
        let frag = wgpu::ShaderStages::FRAGMENT;
        let flat = wgpu::TextureViewDimension::D2;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("land-shade-layout"),
            entries: &[
                kit::uniform(0, frag),
                kit::texture(1, frag, flat),
                kit::texture(2, frag, flat),
                kit::sampler(3, frag, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let pipeline = fullscreen(device, "land-shade", SHADE_WGSL, &layout);
        Self {
            pipeline,
            layout,
            uniform: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("land-shade-uniforms"),
                contents: bytemuck::bytes_of(&ShadeUniforms::default()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            sampler: kit::bilinear_sampler(device, "land-shade-sampler"),
            clouds: create_map(device),
            held: None,
            want: None,
            now: ShadeUniforms::default(),
        }
    }

    /// Where both together lie this frame.
    fn begin(
        &mut self,
        vw: &View,
        shade: &crate::land_shade::LandShade,
        clouds: Option<&CloudPlacement>,
        eye: Vec3,
    ) -> Option<CloudPlacement> {
        let (placed, now) = shade_placement(vw, shade, clouds, eye)?;
        self.now = now;
        self.want = Some(shade.clone());
        Some(placed)
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
    ) {
        let Some(want) = self.want.take() else {
            return;
        };
        // The same picture is the same list: nobody compares a million numbers.
        let same = |held: &crate::land_shade::LandShade| {
            std::sync::Arc::ptr_eq(&held.light, &want.light) && held.size == want.size
        };
        if !self.held.as_ref().is_some_and(|(held, _)| same(held)) {
            let picture = device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("land-shade"),
                    size: wgpu::Extent3d {
                        width: want.size[0],
                        height: want.size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &want.light,
            );
            let picture = picture.create_view(&Default::default());
            let view = wgpu::BindingResource::TextureView;
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("land-shade-bind"),
                layout: &self.layout,
                entries: &[
                    entry(0, self.uniform.as_entire_binding()),
                    entry(1, view(&self.clouds.1)),
                    entry(2, view(&picture)),
                    entry(3, wgpu::BindingResource::Sampler(&self.sampler)),
                ],
            });
            self.held = Some((want, bind));
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.now));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("land-shade-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.held.as_ref().map(|h| &h.1), &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Where the map lies that holds a game's large shadow and the clouds', and
/// what it is drawn from. None when neither throws any.
fn shade_placement(
    vw: &View,
    shade: &crate::land_shade::LandShade,
    clouds: Option<&CloudPlacement>,
    eye: Vec3,
) -> Option<(CloudPlacement, ShadeUniforms)> {
    vw.sky()?;
    let light = vw.light().direction.normalize_or_zero();
    let left = shade.holds(light) * smoothstep(0.02, 0.05, light.y);
    if left <= 0.0 && clouds.is_none() {
        return None;
    }
    let bottom = clouds.map_or(shade.floor_y + PLANE_M, |c| c.bottom);
    let origin_xz = corner(light, bottom, eye);
    let placed = CloudPlacement {
        origin_xz,
        extent: MAP_EXTENT_M,
        bottom,
        top: clouds.map_or(bottom, |c| c.top),
        // How strong the clouds are is in the map already.
        strength: 1.0,
        light,
    };
    let from = clouds.map_or(origin_xz, |c| c.origin_xz);
    let now = ShadeUniforms {
        map: [origin_xz[0], origin_xz[1], MAP_EXTENT_M, MAP_SIZE as f32],
        clouds: [from[0], from[1], clouds.map_or(0.0, |c| c.strength), bottom],
        light: [light.x, light.y.max(0.02), light.z, left],
        land: [shade.min.x, shade.min.y, shade.max.x, shade.max.y],
        floor: [shade.floor_y, 0.0, 0.0, 0.0],
    };
    Some((placed, now))
}

impl PassUniforms {
    fn zeroed_default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

/// A pass over a whole map, with one uniform group.
fn fullscreen(
    device: &wgpu::Device,
    label: &str,
    code: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: MAP_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// The map the lit shaders read: [`MAP_SIZE`] squared, [`MAP_FORMAT`].
pub fn create_map(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cloud-shadow-map"),
        size: wgpu::Extent3d {
            width: MAP_SIZE,
            height: MAP_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: MAP_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_steps_span_two_map_texels() {
        // pipeline.rs `air_cloud_light` steps through the air no closer
        // than about two of this map's texels.
        let texel = MAP_EXTENT_M / MAP_SIZE as f32;
        let wgsl = crate::render::pipeline::AIR_PERSPECTIVE_WGSL;
        assert!(wgsl.contains("AIR_CLOUD_STEP_M: f32 = 32.0;"));
        assert_eq!((32.0 / texel).round(), 2.0);
    }

    #[test]
    fn the_cloud_shadow_pass_validates() {
        crate::render::assert_valid_wgsl(&pass_shader());
        crate::render::assert_valid_wgsl(SHADE_WGSL);
    }

    #[test]
    fn a_large_shadow_needs_no_clouds_and_ends_with_its_sun() {
        use crate::land_shade::LandShade;
        use glam::Vec2;
        let mut world = crate::world::World::new();
        world.set_physical_sky(Some(crate::sky::PhysicalSky::at_hour(13.0)));
        world.tick_sky();
        let light = world.view().light().direction.normalize();
        let shade = |to| {
            let (min, max) = (Vec2::splat(-900.0), Vec2::splat(900.0));
            LandShade::new(min, max, [2, 2], to, vec![0; 4]).unwrap()
        };
        let eye = Vec3::new(40.0, 2.0, -70.0);
        let (p, u) = shade_placement(&world.view(), &shade(light), None, eye).unwrap();
        assert_eq!((p.strength, u.light[3], u.clouds[2]), (1.0, 1.0, 0.0));
        // What the readers look up for the ground at the eye is that ground.
        let foot = Vec2::from(p.origin_xz) + p.extent * 0.5
            - Vec2::new(light.x, light.z) / light.y * p.bottom;
        assert!(foot.distance(Vec2::new(eye.x, eye.z)) < 40.0, "{foot}");
        let gone = shade(Vec3::new(-light.x, light.y, -light.z - 1.0));
        assert!(shade_placement(&world.view(), &gone, None, eye).is_none());
    }

    #[test]
    fn a_new_cloud_map_comes_in_bands_and_a_jump_draws_it_at_once() {
        let at = |x: f32, turn: f32| Drawing {
            corner: [x, 0.0],
            shell: [1500.0, 3100.0, 1200.0, 0.45],
            weather: [0.5, 0.5],
            light: Vec3::new(turn, 1.0, 0.0),
        };
        let mut s = Schedule::default();
        assert_eq!(s.step(at(0.0, 0.0)), Step::Whole);
        assert_eq!(s.step(at(0.0, 0.0)), Step::Rest);
        // Walking on: the map that was wanted first is finished first.
        for band in 0..BANDS {
            assert_eq!(s.shown, Some(at(0.0, 0.0)));
            assert_eq!(s.step(at(16.0 * (band + 1) as f32, 0.0)), Step::Band(band));
        }
        assert_eq!(s.shown, Some(at(16.0, 0.0)));
        // A jump and a sun moved by hand cannot wait.
        assert_eq!(s.step(at(5000.0, 0.0)), Step::Whole);
        assert_eq!(s.step(at(5000.0, 0.1)), Step::Whole);
        assert_eq!(s.shown, Some(at(5000.0, 0.1)));
    }

    #[test]
    fn cloud_shadows_follow_the_clouds_and_the_sun() {
        let mut world = crate::world::World::new();
        assert!(
            placement(&world.view(), Vec3::ZERO).is_none(),
            "no clouds, no shadow"
        );
        world.set_physical_sky(Some(crate::sky::PhysicalSky::at_hour(13.0)));
        world
            .set_volumetric_clouds(Some(crate::clouds::VolumetricClouds::cumulus()))
            .unwrap();
        world.tick_sky();
        let p = placement(&world.view(), Vec3::new(100.0, 10.0, -50.0))
            .expect("clouds by day cast shadows");
        assert!(p.strength > 0.9);
        // The map is centred where the sun's ray from the camera meets the bases.
        let rise = p.bottom - 10.0;
        let cx = p.origin_xz[0] + p.extent * 0.5;
        let want = 100.0 + p.light.x / p.light.y * rise;
        assert!(
            (cx - want).abs() <= MAP_EXTENT_M / MAP_SIZE as f32,
            "{cx} vs {want}"
        );
        // The drift wraps only where every noise the clouds read repeats.
        let c = world.volumetric_clouds().unwrap();
        let wrap = c.size_m * 8.0 * DRIFT_WRAP_PERIODS;
        for scale in [1.0, 0.21, 4.7] {
            let tiles = wrap / (c.size_m * 8.0) * scale;
            assert!((tiles - tiles.round()).abs() < 1e-3, "{scale}: {tiles}");
        }
        // By night the moons' light is dimmed by the clouds already: only a
        // faint drift of moon shadow is left.
        for hour in [21.0, 23.0, 1.0, 3.0] {
            world.set_physical_sky(Some(crate::sky::PhysicalSky::at_hour(hour)));
            world.tick_sky();
            if let Some(p) = placement(&world.view(), Vec3::ZERO) {
                assert!(p.strength <= NIGHT_SHADOWS + 1e-3, "{hour}: {}", p.strength);
            }
        }
        world
            .set_volumetric_clouds(Some(
                crate::clouds::VolumetricClouds::cumulus().shadows(0.0),
            ))
            .unwrap();
        assert!(
            placement(&world.view(), Vec3::ZERO).is_none(),
            "shadows 0 casts none"
        );
    }
}
