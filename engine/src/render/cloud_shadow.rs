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

use crate::world::World;
use glam::Vec3;
use wgpu::util::DeviceExt;

/// Texels along each side of the cloud shadow map.
pub const MAP_SIZE: u32 = 1024;
/// Metres the cloud shadow map spans on each side (16 m texels).
pub const MAP_EXTENT_M: f32 = 16_000.0;
/// The cloud shadow map's format: transmittance, filtered when read.
pub const MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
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
        l: vec3<f32>, k: f32) -> f32 {
    if k <= 0.0 || l.y <= 0.01 {
        return 1.0;
    }
    let rise = max(map.w - p.y, 0.0);
    let uv = (p.xz + l.xz / l.y * rise - map.xy) / map.z;
    let edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
    if edge >= 0.5 {
        return 1.0;
    }
    let t = textureSampleLevel(tex, smp, uv, 0.0).r;
    // Fade out towards the map's rim, so its end never shows as a line.
    return mix(1.0, t, k * (1.0 - smoothstep(0.42, 0.5, edge)));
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
pub fn cloud_drift(world: &World, clouds: &crate::clouds::VolumetricClouds, time: f32) -> [f32; 2] {
    let speed = world.physical_sky().map(|s| s.cloud_speed).unwrap_or(1.0);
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
    std::env::var("ENGINE_CLOUD_SHADOWS").is_ok_and(|v| v.trim() == "0")
}

/// The cloud shadow map for a camera at `eye`, or None when nothing casts
/// one (no volumetric clouds, no cover, the light below the horizon).
pub fn placement(world: &World, eye: Vec3) -> Option<CloudPlacement> {
    let clouds = world.volumetric_clouds()?;
    let sky = world.physical_sky()?;
    world.sky()?;
    if clouds.shadows <= 0.0 || sky.weather.cover <= 0.0 || disabled_by_env() {
        return None;
    }
    let light = world.light().direction.normalize_or_zero();
    // A low light throws cloud shadows far and long; they fade out before
    // the map would have to reach past the horizon.
    let fade = smoothstep(0.03, 0.12, light.y);
    if fade <= 0.0 {
        return None;
    }
    let bottom = clouds.bottom_m;
    let rise = (bottom - eye.y).max(0.0);
    let centre = [
        eye.x + light.x / light.y * rise,
        eye.z + light.z / light.y * rise,
    ];
    let texel = MAP_EXTENT_M / MAP_SIZE as f32;
    let snap = |v: f32| (v / texel).round() * texel;
    // By night the light is the moons', which the sky already dims by the
    // cloud in front of each as seen from here (`MoonView::clear`); the
    // map would take it a second time, and from the moons' average
    // direction. It keeps a faint drift of moon shadow.
    let day = sky.lighting().day;
    let night_share = NIGHT_SHADOWS + (1.0 - NIGHT_SHADOWS) * day.clamp(0.0, 1.0);
    Some(CloudPlacement {
        origin_xz: [
            snap(centre[0]) - MAP_EXTENT_M * 0.5,
            snap(centre[1]) - MAP_EXTENT_M * 0.5,
        ],
        extent: MAP_EXTENT_M,
        bottom,
        top: bottom + clouds.thickness_m,
        strength: clouds.shadows * fade * night_share,
        light,
    })
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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
    return vec4<f32>(exp(-od * cloud_sigma_max(c.drift.w)), 0.0, 0.0, 1.0);
}
"#;

fn pass_shader() -> String {
    format!("{PASS_WGSL}\n{CLOUD_DENSITY_WGSL}")
}

/// The pass that draws the cloud shadow map.
pub struct CloudShadowPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    /// Made once the sky has made the cloud noise.
    bind: Option<wgpu::BindGroup>,
}

impl CloudShadowPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud-shadow-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cloud-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(pass_shader().into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloud-shadow-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cloud-shadow-pipeline"),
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
        });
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
        }
    }

    /// Draw this frame's map into `target` when the clouds cast one.
    /// `noise` is the sky's cloud noise volume (None until it is made).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        eye: Vec3,
        noise: Option<(&wgpu::TextureView, &wgpu::Sampler)>,
        target: &wgpu::TextureView,
    ) {
        let (Some(p), Some(clouds), Some(sky)) = (
            placement(world, eye),
            world.volumetric_clouds(),
            world.physical_sky(),
        ) else {
            return;
        };
        let Some((noise, sampler)) = noise else {
            return;
        };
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
        let drift = cloud_drift(world, &clouds, world.time());
        let u = PassUniforms {
            shell: [p.bottom, p.top, clouds.size_m, clouds.detail],
            drift: [drift[0], drift[1], sky.weather.cover, sky.weather.density],
            map: [p.origin_xz[0], p.origin_xz[1], p.extent, MAP_SIZE as f32],
            light: [p.light.x, p.light.y, p.light.z, STEPS as f32],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cloud-shadow-pass"),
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
        pass.set_bind_group(0, self.bind.as_ref(), &[]);
        pass.draw(0..3, 0..1);
    }
}

impl PassUniforms {
    fn zeroed_default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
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
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn the_cloud_shadow_pass_validates() {
        crate::render::assert_valid_wgsl(&pass_shader());
    }

    #[test]
    fn cloud_shadows_follow_the_clouds_and_the_sun() {
        let mut world = World::new();
        assert!(
            placement(&world, Vec3::ZERO).is_none(),
            "no clouds, no shadow"
        );
        world.set_physical_sky(Some(crate::sky::PhysicalSky::at_hour(13.0)));
        world
            .set_volumetric_clouds(Some(crate::clouds::VolumetricClouds::cumulus()))
            .unwrap();
        world.tick_sky();
        let p =
            placement(&world, Vec3::new(100.0, 10.0, -50.0)).expect("clouds by day cast shadows");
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
            if let Some(p) = placement(&world, Vec3::ZERO) {
                assert!(p.strength <= NIGHT_SHADOWS + 1e-3, "{hour}: {}", p.strength);
            }
        }
        world
            .set_volumetric_clouds(Some(
                crate::clouds::VolumetricClouds::cumulus().shadows(0.0),
            ))
            .unwrap();
        assert!(
            placement(&world, Vec3::ZERO).is_none(),
            "shadows 0 casts none"
        );
    }
}
