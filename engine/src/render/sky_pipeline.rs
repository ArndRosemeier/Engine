//! Fullscreen procedural sky, drawn behind every surface.
//!
//! A gradient from zenith through the horizon, a warm sun disc, and a little
//! drifting cloud, all from the view ray. Games pick the colours; this pass
//! only paints them. Drawn first in the colour pass so water and ground sit
//! in front without a depth fight.

use crate::camera::Camera;
use crate::render::gpu_kit as kit;
use crate::view::View;
use crate::world::{Light, Sky};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkyUniforms {
    pub right: [f32; 3],
    pub tan_half_fov: f32,
    pub up: [f32; 3],
    pub aspect: f32,
    pub forward: [f32; 3],
    pub time: f32,
    pub zenith: [f32; 3],
    pub curve: f32,
    pub horizon: [f32; 3],
    pub sun_cos: f32,
    pub ground: [f32; 3],
    pub sun_bloom: f32,
    pub sun_dir: [f32; 3],
    /// 1 draws the physical sky (crate::sky), 0 the colour gradient.
    pub physical: f32,
    pub sun_color: [f32; 3],
    pub overcast: f32,
    pub moon_dir: [f32; 3],
    pub moon_bright: f32,
    pub moon_sun: [f32; 3],
    pub stars: f32,
    pub fog_col: [f32; 3],
    pub sky_fog: f32,
    pub cloud_origin: [f32; 3],
    pub cloud_cover: f32,
    /// Cloud density, storm darkness, layer height (m), drift time.
    pub cloud: [f32; 4],
    /// Per moon, smallest first: (dir, radius), (sun side, brightness),
    /// (colour, surface seed).
    pub moons: [[f32; 4]; 3 * crate::sky::MAX_MOONS],
    /// Moon count, then unused.
    pub moon_info: [f32; 4],
    /// Per moon, in the order of `moons`: (disc size, 1 = the usual moon;
    /// light it gives when full, brightness times size squared; lit
    /// fraction of its disc, 0 new .. 1 full; unused). The night sky's glow
    /// and the moonlight on clouds read their light from here.
    pub moon_glow: [[f32; 4]; crate::sky::MAX_MOONS],
    /// Per moon, in the order of `moons`: (normal of its path's plane,
    /// debris ribbon width in radians).
    pub moon_path: [[f32; 4]; crate::sky::MAX_MOONS],
    /// Per moon: (debris density 0..1, cracks 0..1, core glow 0..1,
    /// rubble shed from the torn side 0..1).
    pub moon_broken: [[f32; 4]; crate::sky::MAX_MOONS],
    /// Per moon: (colour of its core's glow, unused).
    pub moon_core: [[f32; 4]; crate::sky::MAX_MOONS],
    /// Physically based atmosphere ([`crate::atmosphere`]): x 1 while the
    /// sky reads the sky-view table, y how bright the grey of an overcast
    /// sky is ([`crate::sky::SkyWeather::grey`]); w 1 while open space lies
    /// behind the sky ([`crate::space_sky`]), z how much air is left then.
    pub atmo: [f32; 4],
    /// The sun's light at the eye after the air (rgb), w unused.
    pub atmo_sun: [f32; 4],
    /// Rayleigh scattering per metre (rgb) and Mie extinction (w) at the
    /// ground, for the clouds' fade into the air.
    pub atmo_beta: [f32; 4],
    /// The sky's light from straight up (rgb), for the clouds' shade.
    pub atmo_zenith: [f32; 4],
    /// Volumetric clouds ([`crate::clouds`]): x 1 while on, y bottom and z
    /// top of the shell (m), w one cloud's size (m).
    pub vclouds: [f32; 4],
    /// x edge detail 0..1, y steps, zw how far the wind has moved them (m).
    pub vclouds2: [f32; 4],
    /// The clouds' shadow map (`cloud_shadow`): corner x and z on the
    /// plane of the cloud bases, span, the bases' height.
    pub cshadow: [f32; 4],
    /// Strength (0 none), then towards the light.
    pub cshadow2: [f32; 4],
    /// Active lightning flash: unit direction from camera (xyz) and current intensity (w, 0 = none).
    pub lightning: [f32; 4],
    /// Active lightning flash colour (rgb) and angular spread in radians (w).
    pub lightning_color: [f32; 4],
}

impl SkyUniforms {
    pub fn from_scene(sky: &Sky, camera: &Camera, light: &Light, aspect: f32, time: f32) -> Self {
        let forward = (camera.target() - camera.eye()).normalize_or_zero();
        let mut right = forward.cross(camera.up());
        if right.length_squared() < 1e-8 {
            right = glam::Vec3::X;
        }
        let right = right.normalize();
        let up = right.cross(forward).normalize();
        let tan_half_fov = (camera.fov_y_degrees().to_radians() * 0.5).tan();
        let sun_size = sky.sun_size_degrees.to_radians().max(0.001);
        let bloom = (sky.sun_size_degrees + sky.sun_bloom_degrees)
            .to_radians()
            .max(sun_size + 0.001);
        let sun_dir = light.direction.normalize_or_zero();
        Self {
            right: right.into(),
            tan_half_fov,
            up: up.into(),
            aspect: aspect.max(0.001),
            forward: forward.into(),
            time,
            zenith: sky.zenith.to_vec3().into(),
            curve: sky.curve.clamp(0.0, 1.0),
            horizon: sky.horizon.to_vec3().into(),
            sun_cos: sun_size.cos(),
            ground: sky.ground.to_vec3().into(),
            sun_bloom: bloom.cos(),
            sun_dir: sun_dir.into(),
            physical: 0.0,
            sun_color: sky.sun_color.to_vec3().into(),
            overcast: 0.0,
            moon_dir: [0.0, -1.0, 0.0],
            moon_bright: 0.0,
            moon_sun: [0.0, 1.0, 0.0],
            stars: 0.0,
            fog_col: [0.0; 3],
            sky_fog: 0.0,
            cloud_origin: [0.0; 3],
            cloud_cover: 0.0,
            cloud: [0.0; 4],
            moons: [[0.0; 4]; 3 * crate::sky::MAX_MOONS],
            moon_info: [0.0; 4],
            moon_glow: [[0.0; 4]; crate::sky::MAX_MOONS],
            moon_path: [[0.0; 4]; crate::sky::MAX_MOONS],
            moon_broken: [[0.0; 4]; crate::sky::MAX_MOONS],
            moon_core: [[0.0; 4]; crate::sky::MAX_MOONS],
            atmo: [0.0; 4],
            atmo_sun: [0.0; 4],
            atmo_beta: [0.0; 4],
            atmo_zenith: [0.0; 4],
            vclouds: [0.0; 4],
            vclouds2: [0.0; 4],
            cshadow: [0.0, 0.0, 1.0, 0.0],
            cshadow2: [0.0; 4],
            lightning: [0.0, 1.0, 0.0, 0.0],
            lightning_color: [0.0, 0.0, 0.0, 0.58],
        }
    }

    /// Pack the strongest active storm lightning flash relative to `camera`.
    pub fn with_lightning(mut self, vw: &View, camera: &Camera) -> Self {
        let (l, c) = vw.lightning_uniform(camera.eye());
        self.lightning = l;
        self.lightning_color = c;
        self
    }

    /// Volumetric clouds on top of the physical sky's parameters; `map` is
    /// where the clouds' shadow map lies.
    pub fn with_volumetric_clouds(
        mut self,
        vw: &View,
        time: f32,
        map: Option<&super::cloud_shadow::CloudPlacement>,
    ) -> Self {
        let Some(c) = vw.volumetric_clouds() else {
            return self;
        };
        self.vclouds = [1.0, c.bottom_m, c.bottom_m + c.thickness_m, c.size_m];
        let drift = super::cloud_shadow::cloud_drift(vw, &c, time);
        self.vclouds2 = [c.detail, c.steps as f32, drift[0], drift[1]];
        if let Some(p) = map {
            self.cshadow = [p.origin_xz[0], p.origin_xz[1], p.extent, p.bottom];
            self.cshadow2 = [p.strength, p.light.x, p.light.y, p.light.z];
        }
        self
    }

    pub fn without_clouds(mut self) -> Self {
        self.cloud_cover = 0.0;
        self.cloud[0] = 0.0;
        self
    }

    /// Open space behind the sky, with this share of its air left.
    pub fn with_space(mut self, air: f32) -> Self {
        self.atmo[2] = air;
        self.atmo[3] = 1.0;
        // The painted clouds lie at no height, so they go while the air is
        // still thick: later they would hang over an eye that is above them.
        self.cloud[0] *= crate::rng::smoothstep(0.55, 0.95, air);
        self
    }

    /// The atmosphere's sky on top of the physical sky's parameters.
    pub fn with_atmosphere(mut self, vw: &View) -> Self {
        let (Some(light), Some(air), Some(sky)) =
            (vw.atmosphere_light(), vw.atmosphere(), vw.physical_sky())
        else {
            return self;
        };
        let sun = light.sun * sky.weather.sun.clamp(0.0, 1.0);
        let zenith = light.irradiance_up;
        self.atmo[0] = 1.0;
        self.atmo_sun = [sun.x, sun.y, sun.z, 0.0];
        self.atmo_beta = [
            air.rayleigh.x,
            air.rayleigh.y,
            air.rayleigh.z,
            (air.mie_scattering + air.mie_absorption) * air.haze,
        ];
        self.atmo_zenith = [zenith.x, zenith.y, zenith.z, 0.0];
        self
    }

    /// The physical sky's parameters on top of the camera basis.
    pub fn with_physical(
        mut self,
        sky: &crate::sky::PhysicalSky,
        moons: &[crate::sky::MoonSpec],
        camera: &Camera,
        time: f32,
    ) -> Self {
        let mut views = sky.moon_views(moons);
        let light = sky.lighting_with(&views);
        let moon = views[0].moon;
        // Seeds follow the list, so each moon keeps its face when sorted.
        let mut seeded: Vec<(crate::sky::MoonView, f32)> = views
            .drain(..)
            .enumerate()
            .map(|(i, v)| (v, i as f32))
            .collect();
        // Small ones first: the bigger (nearer) ones are drawn over them.
        seeded.sort_by(|a, b| a.0.radius.total_cmp(&b.0.radius));
        for (i, (v, seed)) in seeded.iter().take(crate::sky::MAX_MOONS).enumerate() {
            let d = v.moon.dir;
            let ss = v.moon.sun_side;
            self.moons[i * 3] = [d.x, d.y, d.z, v.radius];
            self.moons[i * 3 + 1] = [
                ss.x,
                ss.y,
                ss.z,
                v.light / (v.radius / crate::sky::MOON_RADIUS).powi(2) * v.shine,
            ];
            self.moons[i * 3 + 2] = [v.color.x, v.color.y, v.color.z, *seed];
            self.moon_glow[i] = [v.radius / crate::sky::MOON_RADIUS, v.light, v.moon.lit, 0.0];
            let n = v.path_normal;
            self.moon_path[i] = [n.x, n.y, n.z, v.debris_width];
            self.moon_broken[i] = [v.debris, v.cracks, v.glow, v.shed];
            let g = v.glow_color;
            self.moon_core[i] = [g.x, g.y, g.z, 0.0];
        }
        self.moon_info = [
            seeded.len().min(crate::sky::MAX_MOONS) as f32,
            0.0,
            0.0,
            0.0,
        ];
        self.physical = 1.0;
        self.sun_dir = sky.sun().into();
        self.sun_cos = crate::sky::SUN_RADIUS.cos();
        self.overcast = light.overcast;
        self.atmo[1] = sky.weather.grey()[1];
        self.moon_dir = moon.dir.into();
        self.moon_bright = light.moon_bright;
        self.moon_sun = moon.sun_side.into();
        self.stars = light.stars;
        self.fog_col = light.fog_color.into();
        self.sky_fog = light.sky_fog;
        self.cloud_origin = camera.eye().into();
        self.cloud_cover = sky.weather.cover;
        self.cloud = [
            sky.weather.density,
            sky.weather.dark,
            sky.cloud_height_m,
            time * sky.cloud_speed,
        ];
        self
    }
}

pub struct SkyPipelines {
    pub pipeline: wgpu::RenderPipeline,
    pub pipeline_portal: wgpu::RenderPipeline,
    pub uniform_bufs: [wgpu::Buffer; super::pipeline::SCENE_UNIFORM_SLOTS],
    pub bind_groups: [wgpu::BindGroup; super::pipeline::SCENE_UNIFORM_SLOTS],
    /// The atmosphere's sky-view table and the version it holds.
    pub sky_view: wgpu::Texture,
    pub sky_view_version: Option<u64>,
    bind_layout: wgpu::BindGroupLayout,
    sky_view_view: wgpu::TextureView,
    sky_view_sampler: wgpu::Sampler,
    cloud_sampler: wgpu::Sampler,
    /// Whether the volumetric clouds' noise volume has been made.
    cloud_noise_ready: bool,
    /// The noise volume, once made (the clouds' shadow pass reads it too).
    cloud_noise: Option<wgpu::TextureView>,
}

fn cloud_noise_texture(device: &wgpu::Device, size: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cloud-noise"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

#[allow(clippy::too_many_arguments)]
fn sky_bind_groups(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_bufs: &[wgpu::Buffer; super::pipeline::SCENE_UNIFORM_SLOTS],
    sky_view: &wgpu::TextureView,
    cloud_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    cloud_shadow: &wgpu::TextureView,
    sky_view_sampler: &wgpu::Sampler,
) -> [wgpu::BindGroup; super::pipeline::SCENE_UNIFORM_SLOTS] {
    std::array::from_fn(|slot| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("sky-bind-{slot}")),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_bufs[slot].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(sky_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(cloud_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(cloud_shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(sky_view_sampler),
                },
            ],
        })
    })
}

/// Convert `f32` to IEEE-754 half-precision (`f16`) bits, clamping finite overflow
/// to the largest finite half-float (`65504.0`) and NaN to `0.0`.
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    if v.is_nan() {
        return 0;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7bff;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7bff;
    }
    if unbiased >= -14 {
        let mut h_exp = (unbiased + 15) as u32;
        let mut h_mant = (mant + 0x1000) >> 13;
        if h_mant >= 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7bff;
            }
        }
        return sign | ((h_exp << 10) | h_mant) as u16;
    }
    if unbiased >= -24 {
        let shift = (-14 - unbiased) as u32;
        let h_mant = ((mant | 0x80_0000) + (1 << (12 + shift))) >> (13 + shift);
        return sign | h_mant as u16;
    }
    sign
}

impl SkyPipelines {
    /// Make the volumetric clouds' noise volume, once, and bind the clouds'
    /// shadow map (`cloud_shadow`) beside it.
    pub fn ensure_cloud_noise(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cloud_shadow: &wgpu::TextureView,
    ) {
        if self.cloud_noise_ready {
            return;
        }
        let n = crate::clouds::NOISE_SIZE as u32;
        let texture = cloud_noise_texture(device, n);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &crate::clouds::cloud_noise(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(n * 4),
                rows_per_image: Some(n),
            },
            wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
        );
        let view = texture.create_view(&Default::default());
        self.bind_groups = sky_bind_groups(
            device,
            &self.bind_layout,
            &self.uniform_bufs,
            &self.sky_view_view,
            &view,
            &self.cloud_sampler,
            cloud_shadow,
            &self.sky_view_sampler,
        );
        self.cloud_noise = Some(view);
        self.cloud_noise_ready = true;
    }

    /// The cloud noise volume and its sampler, once made.
    pub fn cloud_noise(&self) -> Option<(&wgpu::TextureView, &wgpu::Sampler)> {
        self.cloud_noise.as_ref().map(|v| (v, &self.cloud_sampler))
    }

    /// Upload the atmosphere's sky-view table when it changed.
    pub fn upload_sky_view(
        &mut self,
        queue: &wgpu::Queue,
        light: &crate::atmosphere::AtmosphereLight,
    ) {
        if self.sky_view_version == Some(light.version) {
            return;
        }
        let w = crate::atmosphere::SKY_VIEW_W as u32;
        let h = crate::atmosphere::SKY_VIEW_H as u32;
        let packed: Vec<[u16; 4]> = light
            .sky_view
            .iter()
            .map(|c| {
                [
                    f32_to_f16(c[0]),
                    f32_to_f16(c[1]),
                    f32_to_f16(c[2]),
                    f32_to_f16(c[3]),
                ]
            })
            .collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.sky_view,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&packed),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.sky_view_version = Some(light.version);
    }

    pub fn bind_group(&self, slot: usize) -> &wgpu::BindGroup {
        self.bind_groups.get(slot).unwrap_or_else(|| {
            panic!(
                "sky uniform slot {slot} exceeds capacity {}",
                super::pipeline::SCENE_UNIFORM_SLOTS
            )
        })
    }
}

const SHADER: &str = r#"
struct SkyUniforms {
    right: vec3<f32>,
    tan_half_fov: f32,
    up: vec3<f32>,
    aspect: f32,
    forward: vec3<f32>,
    time: f32,
    zenith: vec3<f32>,
    curve: f32,
    horizon: vec3<f32>,
    sun_cos: f32,
    ground: vec3<f32>,
    sun_bloom: f32,
    sun_dir: vec3<f32>,
    physical: f32,
    sun_color: vec3<f32>,
    overcast: f32,
    moon_dir: vec3<f32>,
    moon_bright: f32,
    moon_sun: vec3<f32>,
    stars: f32,
    fog_col: vec3<f32>,
    sky_fog: f32,
    cloud_origin: vec3<f32>,
    cloud_cover: f32,
    cloud: vec4<f32>,
    moons: array<vec4<f32>, 12>,
    moon_info: vec4<f32>,
    moon_glow: array<vec4<f32>, 4>,
    moon_path: array<vec4<f32>, 4>,
    moon_broken: array<vec4<f32>, 4>,
    moon_core: array<vec4<f32>, 4>,
    atmo: vec4<f32>,
    atmo_sun: vec4<f32>,
    atmo_beta: vec4<f32>,
    atmo_zenith: vec4<f32>,
    vclouds: vec4<f32>,
    vclouds2: vec4<f32>,
    cshadow: vec4<f32>,
    cshadow2: vec4<f32>,
    lightning: vec4<f32>,
    lightning_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> s: SkyUniforms;
@group(0) @binding(1) var sky_view: texture_2d<f32>;
@group(0) @binding(2) var cloud_tex: texture_3d<f32>;
@group(0) @binding(3) var cloud_smp: sampler;
@group(0) @binding(4) var cloud_shadow_tex: texture_2d<f32>;
@group(0) @binding(5) var sky_view_smp: sampler;

// Gaussian angular lobe toward the active storm lightning flash (0 when quiet).
fn lightning_lobe(direction: vec3<f32>) -> f32 {
    let intensity = s.lightning.w;
    if intensity <= 0.0 {
        return 0.0;
    }
    let ldir = normalize(s.lightning.xyz);
    let spread = max(s.lightning_color.w, 0.05);
    let angle = acos(clamp(dot(direction, ldir), -1.0, 1.0));
    return exp(-(angle * angle) / (2.0 * spread * spread)) * intensity;
}

// The air below the clouds lies dark where a cloud shades it: the share of
// the sky's light, from the eye up to the cloud bases, that still gets
// sunlight (1 without cloud shadows). Looking towards the sun the lit gaps
// between shaded columns of air are rays fanning from the cloud's edges.
fn sky_cloud_shade(view: vec3<f32>, jitter: f32) -> f32 {
    // From a mountain one sees sky under the horizon, past the end of the
    // land. It is shaded like the sky at the horizon, or a strip shows there.
    let direction = vec3<f32>(view.x, max(view.y, -0.05), view.z);
    let k = s.cshadow2.x;
    let eye = s.cloud_origin;
    let base = s.cshadow.w;
    if k <= 0.0 || eye.y >= base {
        return 1.0;
    }
    let len = min((base - eye.y) / max(direction.y, 0.02), SKY_RAY_REACH_M);
    var lit = 0.0;
    for (var i = 0; i < SKY_RAY_STEPS; i++) {
        let t = len * (f32(i) + jitter) / f32(SKY_RAY_STEPS);
        lit += cloud_map_air(cloud_shadow_tex, cloud_smp, eye + direction * t, s.cshadow,
            s.cshadow2.yzw, k);
    }
    lit /= f32(SKY_RAY_STEPS);
    // How much of the sky's light that stretch of air sends: little for a
    // short, clear look up, most of it for a long, hazy look along the land.
    var beta = 2.0e-5;
    if s.atmo.x > 0.5 {
        beta = dot(s.atmo_beta.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) + s.atmo_beta.w;
    }
    let share = 1.0 - exp(-beta * len * SKY_RAY_AIR);
    // Towards the sun most of the sky's light is the sun's, scattered
    // forward once: there the shade bites hardest.
    let toward = pow(max(dot(direction, s.cshadow2.yzw), 0.0), 6.0);
    return 1.0 - share * (1.0 - lit) * mix(0.6, 0.95, toward);
}

const SKY_RAY_REACH_M: f32 = 20000.0;
const SKY_RAY_STEPS: i32 = 12;
// The sky's in-scatter weighs more than the ground-level air alone gives.
const SKY_RAY_AIR: f32 = 6.0;

const CLOUD_EARTH_R: f32 = 6360000.0;

// Distance along `d` from the eye (at `alt` metres) to the sphere `r` metres
// above the ground, going outwards; -1 when there is none.
fn cloud_shell(alt: f32, d: vec3<f32>, r: f32) -> f32 {
    let oy = CLOUD_EARTH_R + alt;
    let b = oy * d.y;
    let c = oy * oy - (CLOUD_EARTH_R + r) * (CLOUD_EARTH_R + r);
    let disc = b * b - c;
    if disc < 0.0 {
        return -1.0;
    }
    return -b + sqrt(disc);
}

// Cloud density at `p` (world x and z, y up from the ground); `hf` is the
// height in the shell, 0 at the bases, 1 at the top. The shapes themselves
// are crate::render::cloud_shadow::CLOUD_DENSITY_WGSL, shared with the
// clouds' shadow on the land.
fn cloud_density(p: vec3<f32>, hf: f32, detail: bool) -> f32 {
    return cloud_shape(p, hf, detail, s.vclouds.w, s.vclouds2.zw, s.cloud_cover, s.vclouds2.x);
}

fn cloud_hg(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (12.566370614 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

// Volumetric clouds over `behind` (the sky seen through them): a march
// through the shell, each step lit by the sun through the cloud above it
// and by the sky. `sun_rgb` and `sky_rgb` are the sun's and the sky's light
// in the sky's units; `air` how much of the cloud the air lets through.
fn volumetric_clouds(behind: vec3<f32>, direction: vec3<f32>, sun: vec3<f32>,
        sun_rgb: vec3<f32>, sky_rgb: vec3<f32>, air: vec3<f32>, seed: f32) -> vec4<f32> {
    let alt = max(s.cloud_origin.y, 0.0);
    let bottom = s.vclouds.y;
    let top = s.vclouds.z;
    if direction.y < -0.02 || alt >= bottom {
        return vec4<f32>(behind, 1.0);
    }
    let t0 = cloud_shell(alt, direction, bottom);
    let t1 = min(cloud_shell(alt, direction, top), t0 + 30000.0);
    if t0 < 0.0 || t1 <= t0 || t0 > 90000.0 {
        return vec4<f32>(behind, 1.0);
    }
    let steps = i32(s.vclouds2.y);
    let ds = (t1 - t0) / f32(steps);
    let inv_thick = 1.0 / (top - bottom);
    let sigma_max = cloud_sigma_max(s.cloud.x);
    let cos_t = dot(direction, sun);
    // Forward glow round the sun and a little light thrown back.
    let phase = mix(cloud_hg(cos_t, 0.75), cloud_hg(cos_t, -0.25), 0.3);
    let phase2 = mix(cloud_hg(cos_t, 0.375), cloud_hg(cos_t, -0.125), 0.3);
    let phase3 = mix(cloud_hg(cos_t, 0.19), cloud_hg(cos_t, -0.06), 0.3);
    let light_step = (top - bottom) * 0.12;
    let l_lobe = lightning_lobe(direction);
    var trans = 1.0;
    var lit = vec3<f32>(0.0);
    var l_lit = vec3<f32>(0.0);
    var t = t0 + ds * fract(seed);
    for (var i = 0; i < steps; i++) {
        let p = direction * t;
        let h = length(vec3<f32>(p.x, p.y + CLOUD_EARTH_R + alt, p.z)) - CLOUD_EARTH_R;
        let hf = (h - bottom) * inv_thick;
        let pw = vec3<f32>(p.x + s.cloud_origin.x, h, p.z + s.cloud_origin.z);
        let d = cloud_density(pw, hf, true);
        if d > 0.002 {
            let sigma = d * sigma_max;
            // Cloud between this point and the sun.
            var od = 0.0;
            for (var k = 0; k < 5; k++) {
                let along = light_step * (f32(k) + 0.5) * (1.0 + f32(k) * 0.6);
                let q = pw + sun * along;
                let qf = (q.y - bottom) * inv_thick;
                if qf > 1.0 {
                    break;
                }
                od += cloud_density(q, qf, k < 2) * sigma_max * light_step * (1.0 + f32(k) * 0.6);
            }
            // Multiple scattering in three octaves (Wrenninge), and the
            // powder darkening of thin, sun-facing edges.
            let powder = 1.0 - exp(-sigma * 600.0);
            let e4 = exp(-od * 0.25);
            let e2 = e4 * e4;
            let e1 = e2 * e2;
            let sun_part = (phase * e1 + 0.5 * phase2 * e2 + 0.25 * phase3 * e4)
                * mix(0.6, 1.0, powder) * 12.566370614;
            let amb = sky_rgb * mix(0.45, 1.15, clamp(hf, 0.0, 1.0));
            let src = sun_rgb * sun_part + amb;
            let step_t = exp(-sigma * ds);
            lit += trans * src * (1.0 - step_t);
            if l_lobe > 0.0 {
                // Internal sheet-lightning glow: illuminates cloud undersides and thin billowing edges.
                let edge_glow = 0.28 + 0.72 * exp(-sigma * 220.0);
                let belly = 0.35 + 0.65 * (1.0 - clamp(hf, 0.0, 1.0));
                let l_tint = s.lightning_color.rgb * vec3<f32>(0.78, 0.88, 1.12);
                l_lit += trans * l_tint * (l_lobe * edge_glow * belly) * (1.0 - step_t);
            }
            trans *= step_t;
            if trans < 0.01 {
                break;
            }
        }
        t += ds;
    }
    let cover = 1.0 - trans;
    if cover <= 0.0 {
        return vec4<f32>(behind, 1.0);
    }
    lit *= 1.0 - s.cloud.y * 0.72;
    lit += l_lit * (0.28 + 0.34 * s.cloud.x);
    let clouded = behind * trans + lit;
    // Far clouds sink into the air (the horizon haze). The haze is light
    // the air adds in front of them, not a hole: the sun behind a cloud
    // stays hidden however far the cloud is, so it goes by the cloud's own
    // transmittance (alpha).
    let fade = air * smoothstep(-0.02, 0.04, direction.y);
    return vec4<f32>(mix(behind, clouded, fade), trans);
}

// How much the volumetric clouds let through along `direction`, in steps a
// quarter as long as theirs and without their light. The march's own answer
// starts at a random point, so it differs from pixel to pixel by some
// hundredths: unseen on the cloud, but the sun is thirty times as bright, and
// its disc behind a grey cloud was a heap of dots.
fn clouds_let_through(direction: vec3<f32>, seed: f32) -> f32 {
    let alt = max(s.cloud_origin.y, 0.0);
    let t0 = cloud_shell(alt, direction, s.vclouds.y);
    let t1 = min(cloud_shell(alt, direction, s.vclouds.z), t0 + 30000.0);
    if direction.y < -0.02 || alt >= s.vclouds.y || t0 < 0.0 || t1 <= t0 || t0 > 90000.0 {
        return 1.0;
    }
    let steps = 4 * i32(s.vclouds2.y);
    let ds = (t1 - t0) / f32(steps);
    let inv_thick = 1.0 / (s.vclouds.z - s.vclouds.y);
    var depth = 0.0;
    for (var i = 0; i < steps; i++) {
        let p = direction * (t0 + ds * (f32(i) + fract(seed)));
        let h = length(vec3<f32>(p.x, p.y + CLOUD_EARTH_R + alt, p.z)) - CLOUD_EARTH_R;
        let pw = vec3<f32>(p.x + s.cloud_origin.x, h, p.z + s.cloud_origin.z);
        let d = cloud_density(pw, (h - s.vclouds.y) * inv_thick, true);
        depth += select(0.0, d * ds, d > 0.002);
    }
    return exp(-depth * cloud_sigma_max(s.cloud.x));
}

// The atmosphere's sky-view table (crate::atmosphere): columns from the
// sun's azimuth to the opposite one, rows from the nadir up, squared about
// the horizon. Radiance times pi.
fn atmo_sky(direction: vec3<f32>) -> vec3<f32> {
    let pi = 3.141592653589793;
    let dims = vec2<f32>(textureDimensions(sky_view));
    var sun_flat = vec2<f32>(s.sun_dir.x, s.sun_dir.z);
    if length(sun_flat) < 1e-5 {
        sun_flat = vec2<f32>(1.0, 0.0);
    }
    sun_flat = normalize(sun_flat);
    let f = vec2<f32>(direction.x, direction.z);
    let along = dot(f, sun_flat);
    let across = abs(f.x * sun_flat.y - f.y * sun_flat.x);
    let az = atan2(across, along + 1e-7);
    let el = asin(clamp(direction.y, -1.0, 1.0));
    let c = clamp(el / (pi * 0.5), -1.0, 1.0);
    let v = 0.5 + 0.5 * sign(c) * sqrt(abs(c));
    let uv = (vec2<f32>(clamp(az / pi, 0.0, 1.0), clamp(v, 0.0, 1.0)) * (dims - vec2<f32>(1.0)) + vec2<f32>(0.5)) / dims;
    return textureSampleLevel(sky_view, sky_view_smp, uv, 0.0).rgb;
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    // Reversed-Z: 0 is the far plane, so the sky sits behind every surface.
    out.clip = vec4<f32>(p[i], 0.0, 1.0);
    out.ndc = p[i];
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yzz) * p3.zyx) * 2.0 - 1.0;
}

fn grad(i: vec3<f32>, f: vec3<f32>, c: vec3<f32>) -> f32 {
    var g = hash33(i + c);
    let len = length(g);
    // WGSL `select` may evaluate both values. Dividing by zero here poisoned
    // directional sky-noise pixels with NaNs, which some GPUs present as black tiles.
    let normalized = g / max(len, 1e-5);
    g = select(vec3<f32>(1.0, 0.0, 0.0), normalized, len > 1e-5);
    return dot(g, f - c);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(
        mix(
            mix(grad(i, f, vec3<f32>(0.0, 0.0, 0.0)), grad(i, f, vec3<f32>(1.0, 0.0, 0.0)), u.x),
            mix(grad(i, f, vec3<f32>(0.0, 1.0, 0.0)), grad(i, f, vec3<f32>(1.0, 1.0, 0.0)), u.x),
            u.y
        ),
        mix(
            mix(grad(i, f, vec3<f32>(0.0, 0.0, 1.0)), grad(i, f, vec3<f32>(1.0, 0.0, 1.0)), u.x),
            mix(grad(i, f, vec3<f32>(0.0, 1.0, 1.0)), grad(i, f, vec3<f32>(1.0, 1.0, 1.0)), u.x),
            u.y
        ),
        u.z
    );
}

fn fbm3(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var n = 0; n < 5; n++) {
        v += a * noise3(q);
        q = q.yzx * 2.02 + vec3<f32>(0.13, 0.07, 0.19);
        a *= 0.5;
    }
    return v * 0.5 + 0.5;
}

const PHYSICAL_SKY_SCALE: f32 = 1.0;
// ---- Physical sky (port of AssetGenerator's @futuremagic/sky SkyMesh) ----

fn pgrad(i: vec2<f32>) -> vec2<f32> {
    var p = fract(i.xyx * vec3<f32>(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yzx + 33.33);
    return fract((p.xx + p.yz) * p.zy) * 2.0 - 1.0;
}

fn pnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = dot(pgrad(i), f);
    let b = dot(pgrad(i + vec2<f32>(1.0, 0.0)), f - vec2<f32>(1.0, 0.0));
    let c = dot(pgrad(i + vec2<f32>(0.0, 1.0)), f - vec2<f32>(0.0, 1.0));
    let d = dot(pgrad(i + vec2<f32>(1.0, 1.0)), f - vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 1.6;
}

fn pfbm(position: vec2<f32>, drift: f32) -> f32 {
    var p = position;
    var result = 0.0;
    var amplitude = 1.0;
    for (var i = 0; i < 4; i++) {
        result += amplitude * pnoise(p);
        amplitude *= 0.5;
        p = p * 2.0 + drift;
    }
    return result;
}

// The glow while the sun is just below the horizon, where Preetham is black.
fn twilight(direction: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let sy = sun.y;
    let glow = smoothstep(-0.18, -0.01, sy) * ((1.0 - smoothstep(-0.01, 0.06, sy)) * 0.85 + 0.15)
        * (1.0 - smoothstep(0.03, 0.1, sy));
    let h = max(direction.y, 0.0);
    let flat_d = vec2<f32>(direction.x, direction.z);
    let flat_s = vec2<f32>(sun.x, sun.z);
    let toward = clamp(dot(flat_d / max(length(flat_d), 1e-4), flat_s / max(length(flat_s), 1e-4)) * 0.5 + 0.5, 0.0, 1.0);
    let low = pow(max(1.0 - h, 0.0), 6.0);
    let band = vec3<f32>(0.9, 0.38, 0.12) * low * (pow(toward, 3.0) * 0.85 + 0.15) * smoothstep(-0.18, -0.02, sy);
    let blue = mix(vec3<f32>(0.05, 0.08, 0.16), vec3<f32>(0.012, 0.03, 0.085), pow(h, 0.6)) * (smoothstep(-0.2, -0.04, sy) + 0.3);
    let belt = vec3<f32>(0.12, 0.06, 0.09) * pow(max(1.0 - h, 0.0), 3.0) * pow(1.0 - toward, 2.0);
    return (band + blue + belt) * glow * 0.5 * smoothstep(-0.12, 0.0, direction.y);
}

// The night once twilight has gone: deep blue, lighter at the horizon and under the moons.
fn night_sky(direction: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let dark = 1.0 - smoothstep(-0.2, -0.06, sun.y);
    let h = max(direction.y, 0.0);
    let base = mix(NIGHT_HORIZON, vec3<f32>(0.006, 0.011, 0.03), pow(h, 0.5));
    var moon_up = 0.0;
    var halo = vec3<f32>(0.0);
    for (var i = 0; i < i32(s.moon_info.x); i++) {
        let m = s.moons[i * 3];
        let size = s.moon_glow[i].x;
        // Light it gives: brightness times disc area.
        let light = s.moon_glow[i].y;
        let up = smoothstep(-0.05, 0.25, m.y) * min(light, 1.5);
        moon_up += up;
        // A bigger moon has a somewhat wider halo.
        let spread = 12.0 / sqrt(max(size, 0.2));
        halo += vec3<f32>(0.05, 0.06, 0.08) * s.moons[i * 3 + 2].rgb
            * pow(max(dot(direction, m.xyz), 0.0), spread) * up;
    }
    moon_up = min(moon_up, 1.4);
    return (base * (moon_up * 1.2 + 0.6) + halo) * dark * smoothstep(-0.15, 0.0, direction.y);
}

// Moonlight on the cloud layer: each moon lights the clouds by its light
// and phase, and rims the thin edges near its disc in silver (the sun's
// silver lining, by night).
fn moonlit_cloud(direction: vec3<f32>, shade: f32, edge: f32) -> vec3<f32> {
    var c = vec3<f32>(0.0);
    for (var i = 0; i < i32(s.moon_info.x); i++) {
        let m = s.moons[i * 3];
        let g = s.moon_glow[i];
        // Capped like the night sky's glow: a huge moon does not make day.
        let light = min(g.y * g.z, 1.5) * smoothstep(-0.05, 0.2, m.y);
        let cos_m = dot(direction, m.xyz);
        let silver = clamp(0.51 / pow(max(1.49 - cos_m * 1.4, 1e-3), 1.5), 0.0, 3.0);
        let tint = s.moons[i * 3 + 2].rgb * vec3<f32>(0.82, 0.88, 1.0);
        c += tint * light * (0.02 * shade + 0.08 * silver * (shade * 0.3 + edge));
    }
    return c;
}

// How wide a pixel is in the sky, radians (fs_main sets it).
var<private> sky_pixel: f32;
// How much of what lies behind the sky the clouds let through.
var<private> sky_open: f32 = 1.0;
// How much of this pixel a moon covers (draw_moons sets it).
var<private> moon_here: f32 = 0.0;

// How much of a pattern with `cells` cells to a moon's radius still shows
// when a pixel is `foot` of that radius: detail finer than the pixels would
// make the disc a heap of dots.
fn moon_detail(cells: f32, foot: f32) -> f32 {
    return 1.0 - smoothstep(0.08, 0.3, cells * foot);
}

// How much of a moon and its debris an overcast sky lets through. A closed
// layer of cloud hides them long before the last blue is gone: by a share of
// (1 - overcast) a grey disc hung before rain clouds.
fn through_overcast() -> f32 {
    return 1.0 - smoothstep(0.1, 0.65, s.overcast);
}

// Every moon over `color`: spheres lit from the sun's side (their phases),
// maria and craters (different on each), reddened low down; nearer (bigger)
// ones cover those behind.
fn draw_moons(color_in: vec3<f32>, direction: vec3<f32>, stars: vec3<f32>) -> vec3<f32> {
    var layer = vec3<f32>(0.0);
    var cover = 0.0;
    var halo = vec3<f32>(0.0);
    for (var i = 0; i < i32(s.moon_info.x); i++) {
        let m = s.moons[i * 3];
        let moon_r = m.w;
        let dir = m.xyz;
        let cos_m = dot(direction, dir);
        let cracks = s.moon_broken[i].y;
        // The core's light by night, a faint ghost of it by day.
        let glow = s.moon_broken[i].z * mix(0.12, 1.0, smoothstep(0.3, 1.5, s.moon_bright));
        let core_col = s.moon_core[i].rgb;
        let bright = s.moons[i * 3 + 1].w;
        if glow > 0.0 {
            // The burning core's halo: bright close round the disc, a wide
            // faint glow beyond it.
            let out = max(acos(clamp(cos_m, -1.0, 1.0)) / moon_r - 0.9, 0.0);
            halo += core_col * glow * bright * (0.45 * exp(-out * 2.6) + 0.09 * exp(-out * 0.45));
        }
        if cos_m <= cos(moon_r * (1.05 + 0.4 * cracks)) {
            continue;
        }
        let sun_side = s.moons[i * 3 + 1].xyz;
        let tint = s.moons[i * 3 + 2].rgb;
        let seed = s.moons[i * 3 + 2].w * 13.7;
        let m_right = normalize(cross(dir, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
        let m_up = cross(m_right, dir);
        let mp = vec2<f32>(dot(direction, m_right), dot(direction, m_up)) / moon_r;
        let mr2 = dot(mp, mp);
        let foot = sky_pixel / moon_r;
        var m_disc = 1.0 - smoothstep(0.92, 1.0, mr2);
        // A broken moon: plates split by fissures, rim plates broken away.
        var bevel = 0.0;
        var fissure = 0.0;
        var rock = 1.0;
        // Where plates broke away inside the core, the moon's inside lies bare.
        var inner = 0.0;
        // How strongly the core's light comes through the fissures here.
        var burn = 0.0;
        // How near the torn side this point is (0 far .. 1 at the wound).
        var damage_seen = 0.0;
        if cracks > 0.0 {
            // Fixed in lunar coordinates. Distort both fracture scales with
            // the same strata so the outlines and their highlights agree.
            let grain = vec2<f32>(pnoise(mp * 8.0 + seed), pnoise(mp * 14.0 - seed));
            let broken = mp + grain * (0.028 * cracks);
            let v = plates(broken * 4.5 + vec2<f32>(seed, seed * 0.7));
            // Tear out a wedge along the orbit. Keep a few isolated plates
            // beyond the wound, using the same cells as the fracture network.
            let orbit = cross(s.moon_path[i].xyz, dir);
            let axis = vec2<f32>(dot(orbit, m_right), dot(orbit, m_up));
            let centre = plate_centre(v, seed);
            let forward = dot(centre, axis);
            let bite = smoothstep(0.28, 0.92, forward);
            let fate = hash21(v.yz + vec2<f32>(seed, 3.0));
            // A burning core has torn a deeper wound open.
            let exposed = length(centre) > 1.0 - cracks * (0.21 + (0.36 + 0.3 * glow) * bite);
            if exposed {
                let piece = 1.0 - smoothstep(1.0, 1.07 + 0.32 * cracks * bite, mr2);
                let detached = smoothstep(0.0, 0.042 * cracks, v.x);
                m_disc = piece * detached * select(1.0, 0.0, fate < cracks * (0.30 + 0.68 * bite));
                if glow > 0.0 {
                    inner = (1.0 - m_disc) * (1.0 - smoothstep(0.80, 0.87, mr2));
                }
            }
            // A few deep fissures across the face, finer cracks off them.
            let big = plates(broken * 1.6 + vec2<f32>(seed * 0.3 + 5.0, seed));
            // A split thinner than a pixel is a pixel wide and that much paler.
            let split = 0.015 + 0.03 * cracks;
            let split_w = max(split, 1.6 * foot);
            let deep = (1.0 - smoothstep(0.0, split_w, big.x)) * (split / split_w);
            let hair_w = max(0.012, 4.5 * foot);
            let fine = (1.0 - smoothstep(0.0, hair_w, v.x)) * 0.35 * (0.012 / hair_w)
                * (1.0 - smoothstep(0.0, 0.25, big.x)) * moon_detail(4.5, foot);
            // The deepest splits radiate back from the torn limb and
            // narrow across the intact hemisphere.
            let damage = smoothstep(-0.74, 0.44, dot(mp, axis) + 0.18 * grain.x);
            fissure = max(deep, fine) * cracks * mix(0.22, 1.0, damage);
            burn = fissure * (0.2 + 1.4 * damage * damage);
            damage_seen = damage;
            let slope = dot(mp - centre, vec2<f32>(dot(sun_side, m_right), dot(sun_side, m_up)));
            let lip = smoothstep(-0.075, 0.075, slope);
            bevel = (1.0 - smoothstep(0.0, 0.10, big.x)) * (1.0 - deep) * cracks
                * (0.25 + 0.9 * lip) * damage;
            // Tilted facets, shadowed scree, and small bright impact rims.
            let pit = length(broken - centre) * 4.5;
            let bowl = 1.0 - smoothstep(0.06, 0.29, pit);
            let rim = 1.0 - smoothstep(0.0, 0.085, abs(pit - 0.26));
            let scar = (rim * (0.06 + 0.34 * lip) - bowl * 0.33) * smoothstep(0.62, 0.95, fate);
            let relief = vec2<f32>(0.29 * moon_detail(6.0, foot), 0.16 * moon_detail(11.0, foot));
            rock += cracks * (scar * moon_detail(7.0, foot) + dot(grain, relief) + 0.15 * (fate - 0.5) * moon_detail(4.5, foot));
        }
        let m_n = mp.x * m_right + mp.y * m_up - sqrt(max(0.0, 1.0 - mr2)) * dir;
        let m_lit = smoothstep(-0.04, 0.12, dot(m_n, sun_side));
        let maria = smoothstep(0.05, 0.45, pnoise(mp * 1.7 + vec2<f32>(3.1 + seed, 7.4)) * 0.7 + pnoise(mp * 3.9 + vec2<f32>(1.3, 2.9 + seed)) * 0.3);
        let craters = smoothstep(0.35, 0.7, pnoise(mp * 6.0 + vec2<f32>(5.7 + seed, 0.4))) * 0.14;
        // A broken moon's face is pocked with sharp craters, big and small,
        // shadowed on the sun's side and rimmed on the other.
        let sun2 = vec2<f32>(dot(sun_side, m_right), dot(sun_side, m_up));
        let pock = (crater_field(mp * 5.0 + vec2<f32>(seed, 1.0), sun2) * moon_detail(5.0, foot)
            + 0.6 * crater_field(mp * 13.0 + vec2<f32>(2.0, seed), sun2) * moon_detail(13.0, foot)) * cracks;
        let albedo = (1.0 - maria * (0.38 + 0.19 * cracks)) * (1.0 - craters) * max(0.2, rock) * max(0.3, 1.0 + pock);
        // Keep the solar terminator but roll off the light across the sphere.
        let shading = mix(1.0, 0.36 + 0.81 * sqrt(clamp(dot(m_n, sun_side), 0.0, 1.0)), cracks);
        let m_col = vec3<f32>(0.92, 0.9, 0.85) * tint * albedo * (m_lit * shading + 0.006) * bright
            * mix(vec3<f32>(1.0, 0.62, 0.38), vec3<f32>(1.0), smoothstep(0.0, 0.22, direction.y));
        // Silver lips catch the sun above cold, deep cuts. Earthshine
        // keeps a little relief on the unlit face.
        let relief = vec3<f32>(0.50, 0.63, 0.82) * bright
            * (0.042 * cracks * albedo + 0.65 * bevel * m_lit);
        // The burning core shows through the fissures, lit side or dark.
        // Its light also seeps through the whole unlit face, so the disc and
        // its plates still read at new moon (the cracks brightest there).
        let unlit = 1.0 - m_lit;
        let seep = core_col * bright * glow * (1.1 + 0.6 * damage_seen) * albedo * unlit;
        let surface = (m_col + relief) * (1.0 - fissure) + seep
            + core_col * bright * glow * burn * (7.0 + 7.0 * unlit);
        var bare = vec3<f32>(0.0);
        if inner > 0.0 {
            // The inside: a smaller sphere of dark rock, lit by the sun, run
            // through with glowing veins that burn brighter towards its heart.
            let ri2 = 0.87;
            let in_n = normalize((mp.x * m_right + mp.y * m_up) / sqrt(ri2)
                - sqrt(max(0.0, 1.0 - mr2 / ri2)) * dir);
            let in_lit = smoothstep(-0.05, 0.4, dot(in_n, sun_side));
            let depth_in = smoothstep(0.0, 0.5, 1.0 - sqrt(min(mr2 / ri2, 1.0)));
            // Broken veins, not a net: warped plate borders, cut by noise.
            let warp = mp * 3.3 + vec2<f32>(pnoise(mp * 6.0 + seed), pnoise(mp * 6.0 - seed)) * 0.3;
            let vein = (1.0 - smoothstep(0.0, 0.04, plates(warp + vec2<f32>(seed * 1.3, 2.0)).x))
                * smoothstep(-0.1, 0.35, pnoise(mp * 4.0 + vec2<f32>(seed, 8.0)));
            // Rough rock in the light, not a smooth glowing ball.
            let rough = 0.55 + 0.45 * smoothstep(-0.4, 0.5, pnoise(mp * 17.0 + vec2<f32>(seed, 3.0)))
                * (0.7 + 0.3 * pnoise(mp * 41.0 - vec2<f32>(seed, 1.0)));
            let heat = glow * rough * (0.3 + vein * (0.8 + 0.8 * depth_in) + 2.2 * depth_in * depth_in);
            bare = vec3<f32>(0.30, 0.30, 0.34) * tint * bright * 0.2 * in_lit + core_col * bright * heat * 3.2;
        }
        let piece_cover = m_disc + inner;
        let piece_col = select(surface, (surface * m_disc + bare * inner) / max(piece_cover, 1e-4), inner > 0.0);
        layer = mix(layer, piece_col, piece_cover);
        cover = max(cover, piece_cover);
    }
    moon_here = cover;
    let shown = s.moon_bright * through_overcast() * smoothstep(-0.01, 0.02, direction.y);
    // The dark side of a moon hides the stars and sky glow behind it a little.
    return color_in * (1.0 - cover * 0.5 * shown) + (layer + halo * (1.0 - cover)) * shown
        + stars * (1.0 - cover);
}

// Voronoi plates for a broken moon: x the distance to the nearest plate
// border, yz the nearest plate's cell.
fn plates(p: vec2<f32>) -> vec3<f32> {
    let i = floor(p);
    let f = p - i;
    var best = 9.0;
    var second = 9.0;
    var cell = vec2<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let o = vec2<f32>(f32(x), f32(y));
            let c = o + vec2<f32>(hash21(i + o), hash21(i + o + 17.3)) * 0.8 + 0.1;
            let d = length(c - f);
            if d < best {
                second = best;
                best = d;
                cell = i + o;
            } else if d < second {
                second = d;
            }
        }
    }
    return vec3<f32>((second - best) * 0.5, cell);
}

// Craters over a moon's face, one chance per cell of `p`: a bowl shadowed
// on the side that faces the sun (its wall hides the floor) and a lit rim
// on the far side. Returns a change of brightness, about -0.4..0.3.
fn crater_field(p: vec2<f32>, sun2: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let sd = sun2 / max(length(sun2), 1e-4);
    var shade = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let o = vec2<f32>(f32(x), f32(y));
            let h = hash21(i + o + 41.7);
            if h < 0.45 {
                continue;
            }
            let c = o + vec2<f32>(hash21(i + o + 3.1), hash21(i + o + 9.4)) * 0.6 + 0.2;
            let rad = 0.18 + 0.32 * hash21(i + o + 23.9) * hash21(i + o + 5.5);
            let q = (f - c) / rad;
            let d = length(q);
            if d > 1.3 {
                continue;
            }
            let toward = dot(q / max(d, 1e-4), sd);
            let bowl = 1.0 - smoothstep(0.55, 0.95, d);
            let rim = smoothstep(0.75, 0.95, d) * (1.0 - smoothstep(0.95, 1.25, d));
            shade += bowl * (-0.08 - 0.32 * max(toward, 0.0)) + rim * 0.28 * max(-toward, 0.0);
        }
    }
    return shade;
}

// Centre of a plate from `plates`, back in disc coordinates.
fn plate_centre(v: vec3<f32>, seed: f32) -> vec2<f32> {
    let c = v.yz + vec2<f32>(hash21(v.yz), hash21(v.yz + 17.3)) * 0.8 + 0.1;
    return (c - vec2<f32>(seed, seed * 0.7)) / 4.5;
}

// One shard per cell of `g` (cells along and across the ribbon), present
// with probability `chance`: an angular fragment lit from the sun.
// `spin` turns each shard over time (radians per second at most): a
// tumbling stone whose facets catch the light in turn. Returns (light,
// coverage): coverage lets a stone hide what lies behind it.
fn debris_shard(g: vec2<f32>, salt: f32, chance: f32, size: f32, spin: f32, direction: vec3<f32>, nrm: vec3<f32>, sun: vec3<f32>) -> vec2<f32> {
    let cell = floor(g);
    let h = hash21(cell + vec2<f32>(salt, 7.0));
    if h >= chance {
        return vec2<f32>(0.0);
    }
    let pos = vec2<f32>(hash21(cell + 1.7 + salt), hash21(cell + 4.3 + salt)) * 0.36 + 0.32;
    let r = (0.06 + 0.24 * hash21(cell + 9.9 + salt) * hash21(cell + 3.3)) * size;
    let q = (fract(g) - pos) / r;
    // The outline turns as the stone tumbles; the light still comes from the sun.
    let turn = spin * s.time * (hash21(cell + salt + 8.1) - 0.5);
    let qt = vec2<f32>(q.x * cos(turn) - q.y * sin(turn), q.x * sin(turn) + q.y * cos(turn));
    let tilt = hash21(cell + salt + 5.2) - 0.5;
    let u = qt.x + tilt * qt.y;
    let v = qt.y - tilt * qt.x;
    let rr = max(abs(u) + 0.36 * abs(v), abs(v * 1.42 + u * 0.32) + 0.22 * abs(u));
    if rr >= 1.0 {
        return vec2<f32>(0.0);
    }
    let e_along = normalize(cross(nrm, direction) + vec3<f32>(1e-6));
    let e_across = cross(direction, e_along);
    let n3 = q.x * e_along + q.y * e_across - sqrt(max(0.0, 1.0 - rr * rr)) * direction;
    let lit = smoothstep(-0.15, 0.35, dot(normalize(n3), sun));
    let facet = select(0.48, 1.0, v > u * tilt);
    let edge = 1.0 - smoothstep(0.75, 1.0, rr);
    return vec2<f32>(edge * (lit * facet + 0.045) * (0.5 + hash21(cell + 2.2 + salt)), edge);
}

// The debris of a broken moon: a ribbon of dust and tumbling shards along
// its path, horizon to horizon, densest round the moon, lit by the sun (a
// bright and a dark side) and still faintly there by day: by day only a
// soft ghost of the dust, no shards and no streaks (specks in a day sky
// read as stars, a streaked lane as the Milky Way).
fn draw_debris(color_in: vec3<f32>, direction: vec3<f32>) -> vec3<f32> {
    // Full at night, a ghost of itself by day.
    let night = smoothstep(0.3, 1.5, s.moon_bright);
    var add = vec3<f32>(0.0);
    var block = 0.0;
    for (var i = 0; i < i32(s.moon_info.x); i++) {
        let density = s.moon_broken[i].x;
        if density <= 0.0 {
            continue;
        }
        let nrm = s.moon_path[i].xyz;
        let width = s.moon_path[i].w;
        let across = asin(clamp(dot(direction, nrm), -1.0, 1.0));
        if abs(across) > width * 2.5 {
            continue;
        }
        let m = s.moons[i * 3];
        let seed = s.moons[i * 3 + 2].w * 13.7;
        let tint = s.moons[i * 3 + 2].rgb;
        let flat_d = normalize(direction - nrm * dot(direction, nrm) + vec3<f32>(1e-6));
        // Radians along the path from the moon, -pi..pi.
        let along = atan2(dot(cross(m.xyz, flat_d), nrm), dot(m.xyz, flat_d));
        let near = exp(-abs(along) / 0.4);
        // The ribbon wavers, and narrows away from the moon.
        let w = width * (0.45 + 0.55 * near) * (0.85 + 0.3 * pnoise(vec2<f32>(along * 2.3, seed)));
        let off = across - w * 0.3 * pnoise(vec2<f32>(along * 1.7 + 4.0, seed + 5.0));
        let x = off / w;
        // A luminous lane of dust down the middle in a wider veil: a band,
        // not a line (a thin bright thread reads as a beam).
        let core = exp(-x * x / 0.06);
        let veil = exp(-x * x / 0.5);
        let thin = density * (0.25 + 0.75 * near);
        // Dust: fine streaks drawn out along the orbit, in clumps.
        let streak = max(0.0, 0.65 + pnoise(vec2<f32>(along * 22.0, x * 14.0 + seed)));
        let clumps = max(0.0, 0.54 + 0.9 * pnoise(vec2<f32>(along * 7.0, x * 1.5 + seed * 2.0)));
        let drift = x + 0.35 - 0.16 * pnoise(vec2<f32>(along * 4.0, seed));
        let wake = exp(-drift * drift / 0.021) * clumps;
        let dust = (core * (0.38 + 0.75 * near) * mix(1.0, streak, night)
            + wake * streak * night + veil * 0.36 * clumps) * thin;
        let sun = s.moons[i * 3 + 1].xyz;
        var shard = 0.0;
        if night > 0.001 {
            // Shards: countless specks, broken stones all along the band and
            // boulders crowding round the moon.
            let grit = m.w * 0.12;
            let fine = m.w * 0.32;
            let coarse = m.w * 0.9;
            let boulder = m.w * 2.2;
            shard = debris_shard(vec2<f32>(along, off) / grit, seed * 1.7 + 3.0,
                (core * 0.6 + veil * 0.3) * thin, 0.7, 0.0, direction, nrm, sun).x * 1.3;
            shard = max(shard, debris_shard(vec2<f32>(along, off) / fine, seed * 3.1,
                veil * thin * 0.45, 0.8, 0.0, direction, nrm, sun).x);
            shard = max(shard, debris_shard(vec2<f32>(along, off) / coarse, seed * 5.3 + 11.0,
                veil * thin * (0.3 + 0.6 * near), 1.0, 0.0, direction, nrm, sun).x);
            shard = max(shard, debris_shard(vec2<f32>(along, off) / boulder, seed * 7.9 + 23.0,
                veil * thin * near * 0.8, 1.0, 0.0, direction, nrm, sun).x);
        }
        // Dust scatters most opposite the sun, like the moon's own phase.
        let phase = 0.35 + 0.65 * (1.0 - dot(direction, sun)) * 0.5;
        let bright = s.moons[i * 3 + 1].w;
        let shed = s.moon_broken[i].w;
        var rubble = vec2<f32>(0.0);
        var embers = 0.0;
        if shed > 0.0 && night > 0.001 {
            // Rubble pouring from the torn side (along > 0 faces the wound):
            // from the limb out over some ten radii, widening as it goes,
            // drifting slowly away from the moon.
            let r = m.w;
            let out = along / r;
            let reach = smoothstep(0.75, 1.35, out) * exp(-max(out - 1.35, 0.0) / 6.0);
            let sw = r * (0.5 + 0.13 * max(out, 0.0));
            let xs = (off - r * 0.25 * pnoise(vec2<f32>(along * 3.0, seed + 9.0))) / sw;
            let lane = exp(-xs * xs / 0.45) * reach * shed;
            let flow = along - s.time * r * 0.02;
            let small = mix(1.0, 0.55, clamp(out / 10.0, 0.0, 1.0));
            let big = debris_shard(vec2<f32>(flow, off) / (r * 0.6), seed * 2.3 + 41.0,
                lane * exp(-max(out - 1.35, 0.0) / 3.0), small * 2.6, 0.25, direction, nrm, sun);
            let mid = debris_shard(vec2<f32>(flow, off) / (r * 0.24), seed * 4.1 + 53.0,
                lane * 0.85, small * 1.8, 0.4, direction, nrm, sun);
            let grain = debris_shard(vec2<f32>(flow, off) / (r * 0.09), seed * 6.7 + 67.0,
                lane * 0.9, 1.3, 0.0, direction, nrm, sun);
            rubble = vec2<f32>(max(max(big.x, mid.x), grain.x * 0.8), max(big.y, mid.y * 0.85));
            // A burning core lights the dust where it leaves the wound.
            embers = s.moon_broken[i].z * lane * exp(-max(out - 1.0, 0.0) / 1.8)
                * (0.6 + 0.4 * streak);
        }
        let lit = vec3<f32>(0.82, 0.87, 0.97) * tint * bright;
        // Stones in the stream hide the dust, the ribbon and the stars behind them.
        add = add * (1.0 - rubble.y)
            + lit * ((dust * 0.8 * phase + shard * night * night) * (1.0 - rubble.y) + rubble.x * night * night)
            + s.moon_core[i].rgb * bright * embers * 0.35 * (1.0 - rubble.y);
        block = max(block, rubble.y * night);
    }
    // Behind thick overcast, gone.
    let shown = mix(0.2, 1.0, night) * through_overcast() * smoothstep(-0.01, 0.03, direction.y);
    return color_in * (1.0 - block * 0.9 * shown) + add * shown;
}


// Stars: one per cell of a cube-mapped grid, twinkling a little.
fn star_field(direction: vec3<f32>) -> vec3<f32> {
    let a = abs(direction);
    var uv: vec2<f32>;
    var face: f32;
    if a.x >= a.y && a.x >= a.z {
        uv = direction.yz / a.x;
        face = sign(direction.x);
    } else if a.y >= a.z {
        uv = direction.xz / a.y;
        face = 2.0 + sign(direction.y);
    } else {
        uv = direction.xy / a.z;
        face = 4.0 + sign(direction.z);
    }
    let cells = 220.0;
    let g = uv * cells;
    let cell = floor(g);
    let r = hash21(cell + vec2<f32>(face * 17.0, face * 31.0));
    if r < 0.93 {
        return vec3<f32>(0.0);
    }
    let pos = vec2<f32>(hash21(cell + 3.7), hash21(cell + 9.1)) * 0.7 + 0.15;
    let d = length(fract(g) - pos);
    let b = (r - 0.93) / 0.07;
    let tw = 0.75 + 0.25 * sin(s.time * (1.5 + 3.0 * b) + r * 60.0);
    let core = smoothstep(0.09, 0.0, d) * (0.3 + 1.7 * b * b) * tw;
    return vec3<f32>(1.0, 0.95 + 0.05 * b, 0.88 + 0.2 * b) * core;
}

fn physical_sky(direction: vec3<f32>) -> vec3<f32> {
    let pi = 3.141592653589793;
    let sun = normalize(s.sun_dir);
    let cos_theta = dot(direction, sun);
    let disc = smoothstep(s.sun_cos - 0.00002, s.sun_cos + 0.00002, cos_theta);
    let cz = max(cos_theta, 0.0);

    var color: vec3<f32>;
    // The sun's disc and glare, kept apart so clouds in front can hide them.
    var sun_glow: vec3<f32>;
    var glare: vec3<f32>;
    // Cloud light: the sun's and the sky's, and how the air between fades
    // the clouds (Preetham's numbers, or the atmosphere's).
    var cloud_sun: vec3<f32>;
    var cloud_sky: vec3<f32>;
    var cloud_air: vec3<f32>;
    var cloud_floor: vec3<f32>;
    if s.atmo.x > 0.5 {
        let sun_rgb = s.atmo_sun.rgb;
        let sun_max = max(max(sun_rgb.r, sun_rgb.g), max(sun_rgb.b, 1e-5));
        let sun_disc = sun_rgb / sun_max * disc * (1.0 - s.overcast)
            * mix(9.0, 30.0, smoothstep(0.0, 0.35, sun.y)) * smoothstep(0.0, 0.05, sun_max);
        color = atmo_sky(direction);
        sun_glow = sun_disc;
        glare = min(sun_rgb * 40.0, vec3<f32>(80.0));
        cloud_sun = sun_rgb * 0.9;
        cloud_sky = s.atmo_zenith.rgb;
        cloud_air = exp(-(s.atmo_beta.rgb * 8000.0 + vec3<f32>(s.atmo_beta.w * 1200.0))
            / max(direction.y, 0.035));
        cloud_floor = vec3<f32>(0.0);
    } else {
        // Preetham: per-frame constants, cheap enough per pixel.
        let total_rayleigh = vec3<f32>(5.804542996261093e-6, 1.3562911419845635e-5, 3.0265902468824876e-5);
        let mie_const = vec3<f32>(1.8399918514433978e14, 2.7798023919660528e14, 4.0790479543861094e14);
        let turbidity = 4.0;
        let rayleigh = 1.4;
        let mie_coefficient = 0.004;
        let mie_g = 0.8;
        let zenith_cos = clamp(sun.y, -1.0, 1.0);
        let sun_e = 1000.0 * max(0.0, 1.0 - exp(-((1.6110731556870734 - acos(zenith_cos)) / 1.5)));
        let beta_r = total_rayleigh * rayleigh;
        let beta_m = 0.434 * (0.2 * turbidity * 10e-18) * mie_const * mie_coefficient;

        let zenith_angle = acos(max(0.0, direction.y));
        let inv = 1.0 / (cos(zenith_angle) + 0.15 * pow(max(93.885 - zenith_angle * 180.0 / pi, 1e-3), -1.253));
        let fex = exp(-(beta_r * 8.4e3 * inv + beta_m * 1.25e3 * inv));
        let cc = cos_theta * 0.5 + 0.5;
        let r_phase = 0.05968310365946075 * (1.0 + cc * cc);
        let g2 = mie_g * mie_g;
        let m_phase = 0.07957747154594767 * (1.0 - g2) / pow(max(1.0 - 2.0 * mie_g * cos_theta + g2, 1e-6), 1.5);
        let scatter = (beta_r * r_phase + beta_m * m_phase) / (beta_r + beta_m);
        var lin = pow(sun_e * scatter * (1.0 - fex), vec3<f32>(1.5));
        lin *= mix(vec3<f32>(1.0), pow(sun_e * scatter * fex, vec3<f32>(0.5)), clamp(pow(1.0 - sun.y, 5.0), 0.0, 1.0));
        let l0 = vec3<f32>(0.1) * fex;

        // Sun disc, bright but keeping its colour.
        let disc_color = fex / max(max(fex.r, fex.g), max(fex.b, 1e-4)) * disc * (1.0 - s.overcast)
            * mix(9.0, 30.0, smoothstep(0.0, 0.35, sun.y)) * smoothstep(0.0, 0.05, sun_e / 1000.0);

        // Glare round a low sun, compressed above a soft knee.
        var sky_c = (lin + l0) * 0.04;
        let sky_l = max(max(sky_c.r, sky_c.g), sky_c.b);
        if sky_l > 1.0 {
            sky_c = sky_c * (1.0 + log(sky_l)) / sky_l;
        }
        color = sky_c + vec3<f32>(0.0, 0.0003, 0.00075);
        sun_glow = disc_color;
        glare = min(sun_e * fex, vec3<f32>(80.0));
        cloud_sun = sun_e * fex * 0.22 * 0.04;
        cloud_sky = lin * 0.04 + vec3<f32>(0.0, 0.0003, 0.00075);
        cloud_air = fex;
        cloud_floor = l0;
    }
    sun_glow += glare * (0.05 * pow(cz, 6000.0) + 0.003 * pow(cz, 400.0))
        * (1.0 - s.overcast) * smoothstep(-0.05, 0.02, direction.y);

    var twi = vec3<f32>(0.0);
    if sun.y > -0.18 && sun.y < 0.1 {
        twi = twilight(direction, sun);
        color += twi * (1.0 - s.overcast * 0.6);
    }
    var night = vec3<f32>(0.0);
    if sun.y < -0.06 {
        night = night_sky(direction, sun);
        color += night * (1.0 - s.overcast * 0.5);
    }

    // Only the surviving plates obscure stars. Mutate coverage only via draw_moons.
    var stars = vec3<f32>(0.0);
    // A game's own stars stand in for these (crate::space_sky).
    if s.stars > 0.0 && s.atmo.w < 0.5 {
        stars = star_field(direction) * s.stars * 0.6 * smoothstep(0.0, 0.08, direction.y);
    }
    let bare_sky = color;
    if s.moon_bright > 0.0 {
        color = draw_debris(color, direction);
        color = draw_moons(color, direction, stars);
    } else {
        color += stars;
    }

    // Clouds: a layer `cloud.z` metres up, drifting.
    let cloud_scale = 0.0002;
    let cloud_speed = 0.00002;
    let cloud_elevation = 0.5;
    var cloud_billow = 0.55;
    if s.vclouds.x > 0.5 && s.cloud_cover > 0.0 {
        let day_factor = smoothstep(-0.08, 0.3, sun.y);
        let seed = hash21(direction.xz * 731.0 + vec2<f32>(direction.y * 197.0, s.time * 7.13));
        let shade = sky_cloud_shade(direction, fract(seed * 7.31));
        // The sun's light reaches the clouds as it reaches the ground here.
        let v = volumetric_clouds(bare_sky * shade, direction, sun, cloud_sun * 0.9, cloud_sky * 1.2 * max(day_factor, 0.03),
            cloud_air, seed);
        // Moons and stars stand sharp, and a cloud blurs what is behind it
        // long before it takes its light: a grey deck hides them. The air
        // before a far cloud must not bring them back, so they go by the
        // cloud alone, as the sun does.
        // The sun and a moon are so bright that what the march's random start
        // changes in `v.a` stands on their discs as grain.
        var through = v.a;
        let fine = max(ceil(moon_here), max(disc, smoothstep(0.998, 0.999, cz)));
        if v.a < 1.0 && fine > 0.0 {
            through = mix(v.a, clouds_let_through(direction, seed), fine);
        }
        let clear = through * through;
        sky_open = clear * clear;
        color = v.rgb + (color - bare_sky) * shade * clear * clear + sun_glow * through;
        cloud_billow = 0.35 + 0.65 * (1.0 - v.a);
    } else {
        color += sun_glow;
    }
    if !(s.vclouds.x > 0.5 && s.cloud_cover > 0.0) && direction.y > 0.0 && s.cloud_cover > 0.0 {
        let origin = select(vec3<f32>(0.0), s.cloud_origin, s.cloud.z > 0.0);
        let elevation = mix(1.0, 0.1, cloud_elevation);
        let flat_uv = direction.xz / max(direction.y, 0.02) + origin.xz / max(s.cloud.z, 1.0);
        let cloud_uv = flat_uv / elevation * cloud_scale + s.cloud.w * cloud_speed;
        let evolve = s.cloud.w * cloud_speed * 300.0;
        let cloud_noise = clamp(pfbm(cloud_uv * 1000.0, evolve) * 0.7 + 0.5, 0.0, 1.0);
        let region = pnoise(cloud_uv * 300.0) * 0.37 + 0.5;
        let cov = clamp(s.cloud_cover + (region - 0.5) * 0.6, 0.0, 1.0);
        let threshold = 1.0 - cov;
        let horizon_fade = smoothstep(0.0, 0.03 + 0.06 * cloud_elevation, direction.y);
        let mask = smoothstep(threshold, threshold + 0.3, cloud_noise) * horizon_fade;
        let day_factor = smoothstep(-0.08, 0.3, sun.y);
        let sun_color = cloud_sun;
        let sky_ambient = cloud_sky;
        let depth = max(0.0, cloud_noise - threshold);
        let beer = exp(-depth * 4.0);
        let powder = 1.0 - beer * beer;
        let shade = mix(0.45, 1.0, clamp(beer * powder * 2.6, 0.0, 1.0));
        let silver = clamp(0.51 / pow(max(1.49 - cos_theta * 1.4, 1e-3), 1.5), 0.0, 3.0);
        let edge = mask * (1.0 - mask) * 4.0;
        var cloud_color = sky_ambient + sun_color * shade;
        cloud_color += sun_color * silver * edge * 0.6;
        cloud_color *= max(day_factor, 0.03);
        if sun.y > -0.18 && sun.y < 0.1 {
            cloud_color += twi * 0.6 + twilight(normalize(vec3<f32>(direction.x, 0.0, direction.z) + vec3<f32>(1e-5, 0.0, 0.0)), sun) * 0.5;
        }
        cloud_color += night * 0.8;
        cloud_color += moonlit_cloud(direction, shade, edge) * (1.0 - day_factor);
        cloud_color *= 1.0 - s.cloud.y * 0.72;
        let l_flat = lightning_lobe(direction);
        let billow = clamp(0.18 + 0.95 * edge + 0.65 * (1.0 - cloud_noise) + 0.35 * shade, 0.15, 1.35);
        cloud_billow = mix(0.4, billow, horizon_fade);
        if l_flat > 0.0 {
            let l_tint = s.lightning_color.rgb * vec3<f32>(0.78, 0.88, 1.12);
            let density_boost = 0.35 + 0.65 * clamp(s.cloud.x, 0.0, 1.0);
            cloud_color += l_tint * (l_flat * billow * density_boost * 0.28);
        }
        let alpha = (1.0 - exp(-depth * s.cloud.x * 12.0)) * horizon_fade;
        color -= cloud_floor * 0.04 * alpha;
        sky_open = (1.0 - alpha) * (1.0 - alpha);
        let aerial = mix(color, cloud_color, cloud_air);
        color = mix(color, aerial, alpha);
    }

    // Overcast greys the sky; fog veils the horizon (everything in thick fog).
    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    color = mix(color, vec3<f32>(lum) * s.atmo.y, s.overcast);
    let hz = 1.0 - smoothstep(-0.02, 0.4, direction.y);
    color = mix(color, s.fog_col, clamp(s.sky_fog * mix(hz, 1.0, s.sky_fog * s.sky_fog), 0.0, 1.0));
    // Atmospheric sky-scatter and cloud-structured storm backlight that keeps
    // cool blue-white billow contrast through overcast and horizon haze so dark
    // towers and ridges stand out cleanly in silhouette from afar.
    let l_atmo = lightning_lobe(direction);
    if l_atmo > 0.0 {
        let above = smoothstep(-0.04, 0.08, direction.y);
        let l_unit = l_atmo / max(s.lightning.w, 1e-4);
        let core = l_unit * l_unit * l_unit * s.lightning.w;
        let l_tint = s.lightning_color.rgb * vec3<f32>(0.76, 0.88, 1.14);
        let cloud_scatter = (0.05 + 0.16 * clamp(s.cloud_cover * s.cloud.x, 0.0, 1.0) * cloud_billow
            + 0.04 * s.sky_fog);
        color += l_tint * (l_atmo * cloud_scatter + core * 0.18) * above;
    }
    // Below the horizon: the horizon colour, darkening, never black (no ground drawn there).
    let below = smoothstep(0.0, -0.3, direction.y);
    color = mix(color, s.fog_col * 0.6, below);
    return max(color, vec3<f32>(0.0)) * PHYSICAL_SKY_SCALE;
}

// The sky's colour for the picture. With open space behind it, alpha is how
// much of that shows through: thin air dims, and an eye that looks into a
// bright sky sees no stars.
fn before_space(color: vec3<f32>, up: f32) -> vec4<f32> {
    if s.atmo.w < 0.5 {
        return vec4<f32>(color, 1.0);
    }
    // Below the horizon the planet's own face takes over from the sky's haze
    // sooner than space does overhead.
    let down = smoothstep(0.0, 0.25, -up);
    let air = color * s.atmo.z * mix(1.0, s.atmo.z * s.atmo.z, down);
    let bright = dot(air, vec3<f32>(0.2126, 0.7152, 0.0722));
    let open = mix(1.0, sky_open, s.atmo.z) * (1.0 - s.overcast * s.atmo.z);
    return vec4<f32>(air, open * (1.0 - smoothstep(0.003, 0.05, bright)));
}

@fragment
fn fs_main(v: VsOut) -> @location(0) vec4<f32> {
    if s.atmo.w > 0.5 && s.atmo.z <= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let view = vec3<f32>(
        v.ndc.x * s.tan_half_fov * s.aspect,
        v.ndc.y * s.tan_half_fov,
        1.0,
    );
    let dir = normalize(s.right * view.x + s.up * view.y + s.forward * view.z);
    sky_pixel = max(length(dpdx(dir)), length(dpdy(dir)));
    if s.physical > 0.5 {
        let dither = (hash21(v.ndc * vec2<f32>(137.0, 251.0)) - 0.5) * 0.004;
        return before_space(physical_sky(dir) + dither, dir.y);
    }
    let elev = dir.y;
    let toward = max(dot(dir, s.sun_dir), 0.0);

    let flat = vec3<f32>(dir.x, 0.0, dir.z);
    let sun_flat = vec3<f32>(s.sun_dir.x, 0.0, s.sun_dir.z);
    // A normalized-vector dot can round just below -1 at the anti-sun
    // azimuth. Fractional pow of a negative value is NaN.
    let az = clamp(0.5 + 0.5 * dot(
        normalize(flat + vec3<f32>(1e-5, 0.0, 0.0)),
        normalize(sun_flat + vec3<f32>(1e-5, 0.0, 0.0)),
    ), 0.0, 1.0);
    let band = pow(clamp(1.0 - abs(elev), 0.0, 1.0), 2.2);
    let cool_h = mix(s.horizon, s.zenith, 0.22);
    let warm_h = mix(s.horizon, s.sun_color, 0.62);
    let hz = mix(cool_h, warm_h, pow(az, 1.35) * band);

    let zenith_t = pow(clamp(elev, 0.0, 1.0), 0.28 + s.curve * 2.4);
    var color = mix(hz, s.zenith, zenith_t);
    let ground_t = pow(clamp(-elev, 0.0, 1.0), 0.55);
    color = mix(color, s.ground, ground_t);

    let disc = smoothstep(s.sun_bloom, s.sun_cos, toward);
    let glow = pow(toward, 8.0) * 0.55;
    let horizon_glow = pow(toward, 4.0) * pow(1.0 - abs(elev), 2.2) * 0.42;
    color += s.sun_color * (disc * 1.8 + glow + horizon_glow);

    let drift = vec3<f32>(s.time * 0.003, 0.0, s.time * 0.001);
    let chunky = fbm3(dir * 2.2 + drift);
    let wispy = fbm3(dir * 6.4 + vec3<f32>(3.1, 8.2, 1.7) - drift * 0.35);
    let density = smoothstep(0.38, 0.74, chunky) * (0.45 + 0.55 * wispy);
    let cloud_mask = smoothstep(0.04, 0.18, elev) * (1.0 - smoothstep(0.62, 0.98, elev));
    let shade = mix(
        vec3<f32>(0.52, 0.56, 0.64),
        mix(vec3<f32>(0.97, 0.98, 0.99), s.sun_color, toward * 0.55),
        0.28 + 0.72 * toward,
    );
    color = mix(color, shade, density * cloud_mask * 0.48);

    let dither = (hash21(v.ndc * vec2<f32>(137.0, 251.0)) - 0.5) * 0.004;
    color += dither;
    return before_space(color, elev);
}
"#;

/// The sky shader with the cloud shapes it shares with the clouds' shadow.
fn sky_shader() -> String {
    let [r, g, b] = crate::sky::NIGHT_HORIZON.to_array();
    format!(
        "const NIGHT_HORIZON = vec3<f32>({r:?}, {g:?}, {b:?});\n{SHADER}\n{}\n{}",
        super::cloud_shadow::CLOUD_DENSITY_WGSL,
        super::cloud_shadow::CLOUD_MAP_WGSL
    )
}

pub fn create_sky_pipelines(device: &wgpu::Device, format: wgpu::TextureFormat) -> SkyPipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sky-shader"),
        source: wgpu::ShaderSource::Wgsl(sky_shader().into()),
    });

    let empty = SkyUniforms {
        right: [1.0, 0.0, 0.0],
        tan_half_fov: 0.5,
        up: [0.0, 1.0, 0.0],
        aspect: 1.0,
        forward: [0.0, 0.0, 1.0],
        time: 0.0,
        zenith: [0.2, 0.4, 0.8],
        curve: 0.2,
        horizon: [0.7, 0.75, 0.8],
        sun_cos: 0.999,
        ground: [0.4, 0.42, 0.44],
        sun_bloom: 0.97,
        sun_dir: [0.4, 0.8, 0.3],
        physical: 0.0,
        sun_color: [1.0, 0.95, 0.85],
        overcast: 0.0,
        moon_dir: [0.0, -1.0, 0.0],
        moon_bright: 0.0,
        moon_sun: [0.0, 1.0, 0.0],
        stars: 0.0,
        fog_col: [0.0; 3],
        sky_fog: 0.0,
        cloud_origin: [0.0; 3],
        cloud_cover: 0.0,
        cloud: [0.0; 4],
        moons: [[0.0; 4]; 3 * crate::sky::MAX_MOONS],
        moon_info: [0.0; 4],
        moon_glow: [[0.0; 4]; crate::sky::MAX_MOONS],
        moon_path: [[0.0; 4]; crate::sky::MAX_MOONS],
        moon_broken: [[0.0; 4]; crate::sky::MAX_MOONS],
        moon_core: [[0.0; 4]; crate::sky::MAX_MOONS],
        atmo: [0.0; 4],
        atmo_sun: [0.0; 4],
        atmo_beta: [0.0; 4],
        atmo_zenith: [0.0; 4],
        vclouds: [0.0; 4],
        vclouds2: [0.0; 4],
        cshadow: [0.0, 0.0, 1.0, 0.0],
        cshadow2: [0.0; 4],
        lightning: [0.0, 1.0, 0.0, 0.0],
        lightning_color: [0.0, 0.0, 0.0, 0.58],
    };

    let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sky-bind-layout"),
        entries: &[
            kit::uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
            kit::texture(
                1,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::TextureViewDimension::D2,
            ),
            kit::texture(
                2,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::TextureViewDimension::D3,
            ),
            kit::sampler(
                3,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::SamplerBindingType::Filtering,
            ),
            kit::texture(
                4,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::TextureViewDimension::D2,
            ),
            kit::sampler(
                5,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::SamplerBindingType::Filtering,
            ),
        ],
    });
    // The atmosphere's sky-view table (crate::atmosphere), stored as filterable
    // Rgba16Float for single-tap hardware bilinear lookups.
    let sky_view = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sky-view-lut"),
        size: wgpu::Extent3d {
            width: crate::atmosphere::SKY_VIEW_W as u32,
            height: crate::atmosphere::SKY_VIEW_H as u32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let sky_view_view = sky_view.create_view(&wgpu::TextureViewDescriptor::default());
    let sky_view_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("sky-view-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });
    // The cloud noise is made the first time a world asks for volumetric
    // clouds (a fraction of a second); until then one texel stands in.
    let cloud_view = cloud_noise_texture(device, 1).create_view(&Default::default());
    let cloud_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("cloud-noise-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    let uniform_bufs = std::array::from_fn(|slot| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("sky-uniforms-{slot}")),
            contents: bytemuck::bytes_of(&empty),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    });
    // No cloud shadows until the clouds are asked for: one texel stands in.
    let shadow_stand_in = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("cloud-shadow-stand-in"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: super::cloud_shadow::MAP_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let bind_groups = sky_bind_groups(
        device,
        &bind_layout,
        &uniform_bufs,
        &sky_view_view,
        &cloud_view,
        &cloud_sampler,
        &shadow_stand_in,
        &sky_view_sampler,
    );

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sky-pipeline-layout"),
        bind_group_layouts: &[&bind_layout],
        push_constant_ranges: &[],
    });

    let make = |label: &str, depth_stencil: wgpu::DepthStencilState| {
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
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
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
            depth_stencil: Some(depth_stencil),
            multisample: super::stencil::scene_multisample(false),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };

    let pipeline = make("sky-pipeline", super::stencil::sky_depth_stencil_unmasked());
    let pipeline_portal = make(
        "sky-pipeline-portal",
        super::stencil::sky_depth_stencil_masked(),
    );

    SkyPipelines {
        pipeline,
        pipeline_portal,
        uniform_bufs,
        bind_groups,
        sky_view,
        sky_view_version: None,
        bind_layout,
        sky_view_view,
        sky_view_sampler,
        cloud_sampler,
        cloud_noise_ready: false,
        cloud_noise: None,
    }
}

#[cfg(test)]
mod tests {
    use super::{f32_to_f16, sky_shader, SHADER};

    #[test]
    fn f32_to_f16_encodes_expected_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(1e9), 0x7bff);
        assert_eq!(f32_to_f16(f32::NAN), 0x0000);
    }

    #[test]
    fn only_surviving_moon_plates_mask_starlight() {
        let (_, pass) = SHADER.split_once("fn draw_moons(").unwrap();
        let (moons, rest) = pass.split_once("fn plates(").unwrap();
        // The plates that survive and, for a burning core, the bare inside
        // where plates broke away: both solid rock.
        assert!(moons.contains("let piece_cover = m_disc + inner;"));
        assert!(moons.contains("cover = max(cover, piece_cover)"));
        assert!(moons.contains("stars * (1.0 - cover)"));
        assert!(!SHADER.contains("behind_moon"));
        assert_eq!(rest.matches("star_field(direction)").count(), 1);
        assert!(rest.contains("draw_moons(color, direction, stars)"));
    }

    #[test]
    fn gradient_normalization_never_divides_by_zero() {
        assert!(SHADER.contains("g / max(len, 1e-5)"));
        assert!(!SHADER.contains("g / len"));
    }

    #[test]
    fn anti_sun_azimuth_is_clamped_before_fractional_power() {
        assert!(SHADER.contains("let az = clamp(0.5 + 0.5 * dot("));
        assert!(SHADER.contains("), 0.0, 1.0);"));
        assert!(SHADER.contains("pow(az, 1.35)"));
    }

    // Over budget: 8 to 13 ms; a shader that does not build stops every game that draws with it.
    #[test]
    fn the_sky_shader_validates() {
        crate::render::assert_valid_wgsl(&sky_shader());
    }

    #[test]
    #[ignore = "full"]
    fn a_broken_moon_sends_its_path_and_debris_to_the_sky() {
        let spec = crate::sky::MoonSpec::new(3.0, 29.5, 0.5)
            .cracked(0.6)
            .debris(0.8, 8.0);
        assert!(spec.validate().is_ok());
        assert!(spec.debris(1.5, 8.0).validate().is_err());
        assert!(spec.debris(0.5, 0.0).validate().is_err());
        assert!(spec.cracked(-0.1).validate().is_err());
        let u = uniforms_for(spec);
        let [debris, cracks, _, _] = u.moon_broken[0];
        assert!((debris - 0.8).abs() < 1e-6 && (cracks - 0.6).abs() < 1e-6);
        // The ribbon's great circle runs through the moon.
        let [nx, ny, nz, width] = u.moon_path[0];
        let n = glam::Vec3::new(nx, ny, nz);
        let m = glam::Vec3::new(u.moons[0][0], u.moons[0][1], u.moons[0][2]);
        assert!((n.length() - 1.0).abs() < 1e-4 && n.dot(m).abs() < 1e-4);
        assert!((width - 8f32.to_radians()).abs() < 1e-6);
        // A whole moon sends none.
        let whole = uniforms_for(crate::sky::MoonSpec::new(1.0, 29.5, 0.5));
        assert_eq!(whole.moon_broken[0], [0.0; 4]);
        // Shine draws the disc and the debris brighter, not the light.
        assert!(spec.shine(25.0).validate().is_err());
        let shining = uniforms_for(spec.shine(3.0));
        assert!((shining.moons[1][3] - u.moons[1][3] * 3.0).abs() < 1e-4);
        assert_eq!(shining.moon_glow[0][1], u.moon_glow[0][1]);
        // A burning core and a rubble stream reach the shader, the core's
        // colour with them; out of range is refused.
        let burning = uniforms_for(
            spec.glowing(0.9, crate::color::rgb(150, 190, 255))
                .shedding(0.7),
        );
        let [_, _, glow, shed] = burning.moon_broken[0];
        assert!((glow - 0.9).abs() < 1e-6 && (shed - 0.7).abs() < 1e-6);
        assert!(burning.moon_core[0][2] > burning.moon_core[0][0]);
        assert!(spec.shedding(1.5).validate().is_err());
        assert!(spec
            .glowing(-0.1, crate::color::rgb(255, 255, 255))
            .validate()
            .is_err());
        // The light on the land does not change.
        assert_eq!(burning.moon_glow[0], u.moon_glow[0]);
    }

    fn uniforms_for(moon: crate::sky::MoonSpec) -> super::SkyUniforms {
        let zero = <super::SkyUniforms as bytemuck::Zeroable>::zeroed();
        let sky = crate::sky::PhysicalSky::at_hour(0.0);
        zero.with_physical(&sky, &[moon], &crate::camera::Camera::default(), 0.0)
    }

    #[test]
    #[ignore = "full"]
    fn moon_glow_carries_size_light_and_phase() {
        let full = uniforms_for(crate::sky::MoonSpec::new(3.0, 29.5, 0.5).brightness(2.0));
        let [size, light, lit, _] = full.moon_glow[0];
        assert!((size - 3.0).abs() < 1e-4, "size {size}");
        assert!((light - 18.0).abs() < 1e-3, "light {light}");
        assert!(lit > 0.9, "a full moon is lit, got {lit}");
        let new = uniforms_for(crate::sky::MoonSpec::new(3.0, 29.5, 0.0).brightness(2.0));
        assert!(
            new.moon_glow[0][2] < 0.1,
            "a new moon is dark, got {}",
            new.moon_glow[0][2]
        );
    }

    #[test]
    #[ignore = "full"]
    fn the_shader_takes_moon_light_from_the_uniforms() {
        // Moon size and light come from `moon_glow`, made from crate::sky in
        // one place; the shader must not re-derive them from its own radius.
        assert!(!SHADER.contains("0.024"));
        assert!(SHADER.contains("let light = s.moon_glow[i].y;"));
        assert!(SHADER.contains("moonlit_cloud(direction, shade, edge)"));
    }

    #[test]
    fn sky_uniforms_packs_lightning_direction_and_intensity() {
        let mut world = crate::world::World::new();
        let cam = crate::camera::Camera::default();
        let zero = <super::SkyUniforms as bytemuck::Zeroable>::zeroed();
        let idle = zero.with_lightning(&world.view(), &cam);
        assert_eq!(idle.lightning[3], 0.0, "idle intensity must be 0");

        world
            .trigger_lightning(
                crate::sky::Lightning::at((120.0, 320.0, 240.0))
                    .intensity(1.8)
                    .spread_rad(0.42),
            )
            .unwrap();
        world.tick_lightning(0.022); // near first peak (0.06 * 0.36)
        let active = zero.with_lightning(&world.view(), &cam);
        let dir = glam::Vec3::new(
            active.lightning[0],
            active.lightning[1],
            active.lightning[2],
        );
        assert!(
            (dir.length() - 1.0).abs() < 1e-4,
            "packed direction must be unit length, got {}",
            dir.length()
        );
        assert!(
            active.lightning[3] > 1.0,
            "active lightning intensity should be > 1.0, got {}",
            active.lightning[3]
        );
        assert!((active.lightning_color[3] - 0.42).abs() < 1e-5);
    }
}
