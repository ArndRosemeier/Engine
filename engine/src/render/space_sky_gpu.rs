//! Draws [`crate::space_sky`] behind the scene: the stars as small quads,
//! then one full-screen pass for the glow, the suns and the planets
//! (`space_sky.wgsl`). Both add to what the sky pass left, by the share it
//! lets through (its alpha).

use super::gas_sky::{GasRows, GasSky};
use super::gpu_kit as kit;
use super::nebula_gpu::{NebulaeGpu, Row};
use super::planet_pictures::PicturesGpu;
use super::rings_gpu::{RingRows, RingsGpu};
use super::sky_pipeline::f32_to_f16;
use crate::camera::Camera;
use crate::nebula::MAX_NEBULAE;
use crate::space_sky::{Planet, SkyGlow, SkyStar, SpaceSky, MAX_PLANETS, MAX_SUNS};
use crate::view::View;
use glam::{DVec3, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER: &str = concat!(
    "const PICTURE_PAST: f32 = 4.0;\n",
    include_str!("space_noise.wgsl"),
    include_str!("space_sky.wgsl"),
    include_str!("gas_dive.wgsl")
);

const SLOTS: usize = super::pipeline::SCENE_UNIFORM_SLOTS;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PlanetRow {
    to: [f32; 4],
    ax: [f32; 4],
    ay: [f32; 4],
    az: [f32; 4],
    low: [f32; 4],
    mid: [f32; 4],
    high: [f32; 4],
    sea: [f32; 4],
    air: [f32; 4],
    more: [f32; 4],
    city: [f32; 4],
    ring: [f32; 4],
    ring_col: [f32; 4],
    storm: [f32; 4],
}

impl PlanetRow {
    /// `layer`: where its rings' table is; `picture`: [`PicturesGpu::first`].
    fn new(p: &Planet, eye: DVec3, layer: f32, picture: f32) -> Self {
        let f = &p.face;
        let to = ((p.at - eye) / p.radius_m).as_vec3();
        let spin = glam::Quat::from_rotation_y(p.spin_deg.to_radians());
        let turn = (p.turn * spin).normalize();
        let [ax, ay, az] = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| turn * a);
        let c = f.colors.map(|c| c.to_vec3());
        // The noise takes a small whole number.
        let seed = (crate::rng::lowbias32(f.seed) % 4096) as f32;
        let gas = if f.gas { 1.0 } else { 0.0 };
        let (air, height) = p.air.map_or((glam::Vec4::ZERO, 0.0), |a| {
            (a.color.extend(a.density), a.height)
        });
        let (ring, ring_col) = p.rings.map_or(([0.0; 4], Vec3::ZERO), |r| {
            ([r.inner, r.outer, r.density, layer], r.color.to_vec3())
        });
        Self {
            to: to.extend(0.0).into(),
            ax: ax.extend(seed).into(),
            ay: ay.extend(gas).into(),
            az: az.extend(f.sea).into(),
            low: c[0].extend(f.ice).into(),
            mid: c[1].extend(f.relief).into(),
            high: c[2].extend(f.craters).into(),
            sea: f.sea_color.to_vec3().extend(f.clouds).into(),
            air: air.into(),
            more: [
                height,
                p.drift_deg.to_radians(),
                f.cities,
                p.radius_m as f32,
            ],
            city: f.city_color.to_vec3().extend(picture).into(),
            ring,
            ring_col: ring_col.extend(0.0).into(),
            storm: f.storm_color.to_vec3().extend(f.storms).into(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SunRow {
    to: [f32; 4],
    col: [f32; 4],
    face: [f32; 4],
    boil: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GasUniforms([[f32; 4]; 5]);

/// The planets as the shader takes them: far ones first, as nearer ones are
/// drawn over them.
fn in_order(sky: &SpaceSky, eye: DVec3) -> Vec<&Planet> {
    let mut order: Vec<&Planet> = sky.planets.iter().collect();
    order.sort_by(|a, b| {
        b.at.distance_squared(eye)
            .total_cmp(&a.at.distance_squared(eye))
    });
    order
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    lens: [f32; 4],
    moved: [f32; 4],
    rush: [f32; 4],
    count: [f32; 4],
    turn: [f32; 4],
    gas: GasUniforms,
    clouds: [f32; 4],
    rings: RingRows,
    bend: [f32; 4],
    drag: [f32; 4],
    suns: [SunRow; MAX_SUNS],
    planets: [PlanetRow; MAX_PLANETS],
    nebulae: [[Row; MAX_NEBULAE]; 2],
}

impl Uniforms {
    #[allow(clippy::too_many_arguments)]
    fn new(
        sky: &SpaceSky,
        camera: &Camera,
        eye: DVec3,
        aspect: f32,
        high: u32,
        gas: &GasRows,
        nebulae: &super::nebula_gpu::Rows,
        (rings, pictures): (&RingsGpu, &PicturesGpu),
        seconds: f32,
    ) -> Self {
        let forward = (camera.target() - camera.eye()).normalize_or(Vec3::Z);
        let right = forward.cross(camera.up());
        let right = right.normalize_or(forward.any_orthonormal_vector());
        let up = right.cross(forward).normalize();
        let tan = (camera.fov_y_degrees().to_radians() * 0.5).tan();
        let speed = sky.rush.length();
        let row = |v: Vec3, w: f32| v.extend(w).to_array();
        let mut u = Self {
            right: row(right, 0.0),
            up: row(up, 0.0),
            forward: row(forward, 0.0),
            lens: [
                tan,
                aspect.max(0.001),
                2.0 * tan / high.max(1) as f32,
                sky.star_light,
            ],
            moved: row(sky.moved, sky.planets.len() as f32),
            rush: row(sky.rush.normalize_or(Vec3::Z), speed),
            count: [
                sky.suns.len() as f32,
                if sky.glow.is_some() { 1.0 } else { 0.0 },
                seconds,
                sky.stars.len().max(1) as f32,
            ],
            turn: sky.turn.to_array(),
            gas: GasUniforms([gas.gas, gas.life, gas.dive, gas.up, gas.eye]),
            clouds: nebulae.count,
            rings: RingRows::new(&in_order(sky, eye), eye),
            nebulae: nebulae.rows,
            bend: sky.lens.map_or([0.0; 4], |l| {
                row(l.toward.normalize_or(Vec3::Z), l.ring_deg.to_radians())
            }),
            drag: [sky.lens.map_or(0.0, |l| l.drag), 0.0, 0.0, 0.0],
            ..bytemuck::Zeroable::zeroed()
        };
        for (to, s) in u.suns.iter_mut().zip(&sky.suns) {
            *to = SunRow {
                to: row(
                    s.toward.normalize_or(Vec3::Y),
                    s.radius_deg.to_radians().sin(),
                ),
                col: row(s.color * s.light, s.glow),
                face: row(s.face.color, sky.seen(s, eye)),
                boil: [s.face.cells, s.face.boil, s.face.spots, s.face.flames],
            };
        }
        for (to, p) in u.planets.iter_mut().zip(in_order(sky, eye)) {
            *to = PlanetRow::new(p, eye, rings.layer(p), pictures.first(p));
        }
        u
    }
}

pub(super) struct SpaceSkyGpu {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniforms: Vec<wgpu::Buffer>,
    /// One for each view that was drawn, and the version it was made for.
    binds: Vec<Option<(u64, wgpu::BindGroup)>>,
    version: u64,
    glow: wgpu::TextureView,
    stars: wgpu::Buffer,
    star_count: u32,
    /// How often each star is drawn: what bends light shows it twice.
    images: Vec<u32>,
    /// What the glow and the star buffer were made from.
    glow_of: Option<Arc<SkyGlow>>,
    stars_of: Arc<Vec<SkyStar>>,
    /// The full-screen pass and the stars, plain and inside a portal.
    whole: [wgpu::RenderPipeline; 2],
    points: [wgpu::RenderPipeline; 2],
    /// The giant of gas near the eye.
    gas: GasSky,
    nebulae: NebulaeGpu,
    rings: RingsGpu,
    pictures: PicturesGpu,
}

fn glow_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    glow: Option<&SkyGlow>,
) -> wgpu::TextureView {
    let size = glow.map_or(1, SkyGlow::size);
    let black = [[0.0; 3]; 6];
    let texels = glow.map_or(&black[..], SkyGlow::texels);
    let half: Vec<[u16; 4]> = texels
        .iter()
        .map(|&[r, g, b]| [f32_to_f16(r), f32_to_f16(g), f32_to_f16(b), 0x3c00])
        .collect();
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("space-glow"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&half),
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    })
}

fn star_buffer(device: &wgpu::Device, stars: &[SkyStar]) -> wgpu::Buffer {
    let mut rows: Vec<[f32; 8]> = stars.iter().map(SkyStar::packed).collect();
    if rows.is_empty() {
        rows.push([0.0; 8]);
    }
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("space-stars"),
        contents: bytemuck::cast_slice(&rows),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

impl SpaceSkyGpu {
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let seen = wgpu::ShaderStages::FRAGMENT;
        let round = wgpu::TextureViewDimension::Cube;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("space-sky-layout"),
            entries: &[
                kit::uniform(0, both),
                kit::texture(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureViewDimension::Cube,
                ),
                kit::sampler(2, both, wgpu::SamplerBindingType::Filtering),
                kit::storage(3, wgpu::ShaderStages::VERTEX, true),
                kit::texture(4, seen, round),
                kit::texture(5, seen, round),
                kit::texture(6, seen, round),
                kit::texture(7, seen, round),
                kit::texture(8, seen, round),
                kit::texture(11, seen, wgpu::TextureViewDimension::D2),
                kit::texture(12, both, wgpu::TextureViewDimension::D2Array),
                kit::texture(13, both, wgpu::TextureViewDimension::D2Array),
                kit::texture(14, both, wgpu::TextureViewDimension::D2Array),
                kit::texture(15, both, wgpu::TextureViewDimension::D2Array),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("space-sky-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let (whole, points) = pipelines(device, format, &layout, &shader);
        let uniforms = (0..SLOTS)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("space-sky-uniforms"),
                    size: std::mem::size_of::<Uniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Self {
            layout,
            sampler: kit::linear_sampler(
                device,
                "space-glow-sampler",
                wgpu::AddressMode::ClampToEdge,
                1,
            ),
            uniforms,
            binds: vec![None; SLOTS],
            version: 0,
            glow: glow_texture(device, queue, None),
            stars: star_buffer(device, &[]),
            star_count: 0,
            images: vec![1; SLOTS],
            glow_of: None,
            stars_of: Arc::default(),
            whole,
            points,
            gas: GasSky::new(device, &shader, SLOTS),
            nebulae: NebulaeGpu::new(device),
            rings: RingsGpu::new(device, queue),
            pictures: PicturesGpu::new(device, queue),
        }
    }

    /// Bind what `slot` shows, unless it is bound already.
    fn bind(&mut self, device: &wgpu::Device, slot: usize) {
        // (Both only ever count up.)
        let parts =
            self.gas.version + self.nebulae.version + self.rings.version + self.pictures.version;
        let now = self.version + parts;
        if self.binds[slot].as_ref().is_some_and(|b| b.0 == now) {
            return;
        }
        let view = wgpu::BindingResource::TextureView;
        let [wind, from_a, look_a, from_b, look_b, dive] = self.gas.views(slot);
        let [cloud_now, cloud_next] = self.nebulae.views();
        let entry = |binding, v| wgpu::BindGroupEntry {
            binding,
            resource: view(v),
        };
        let bound = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("space-sky-bind"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms[slot].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.glow),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.stars.as_entire_binding(),
                },
                entry(4, wind),
                entry(5, from_a),
                entry(6, look_a),
                entry(7, from_b),
                entry(8, look_b),
                entry(11, dive),
                entry(12, cloud_now),
                entry(13, cloud_next),
                entry(14, &self.rings.view),
                entry(15, &self.pictures.view),
            ],
        });
        self.binds[slot] = Some((now, bound));
    }

    /// Take what this frame shows from the camera of `slot`, in a picture
    /// `high` pixels high.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: usize,
        sky: &SpaceSky,
        vw: &View,
        camera: &Camera,
        aspect: f32,
        high: u32,
    ) {
        let same_glow = match (&self.glow_of, &sky.glow) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        let same_stars = Arc::ptr_eq(&self.stars_of, &sky.stars);
        if !same_glow {
            self.glow = glow_texture(device, queue, sky.glow.as_deref());
            self.glow_of.clone_from(&sky.glow);
        }
        if !same_stars {
            self.stars = star_buffer(device, &sky.stars);
            self.star_count = sky.stars.len() as u32;
            self.stars_of = sky.stars.clone();
        }
        self.images[slot] = match sky.lens {
            Some(l) if l.ring_deg > 0.0 => 2,
            _ => 1,
        };
        let eye = crate::space_sky::world_eye(camera.eye(), vw.render_origin());
        let planets = in_order(sky, eye);
        let seconds = f64::from(vw.time());
        self.rings.update(device, queue, &planets);
        self.pictures.update(device, queue, &planets);
        let gas = self
            .gas
            .update(device, queue, &planets, eye, seconds, slot == 0);
        self.gas.size(device, slot, &gas, aspect, high);
        self.version += u64::from(!same_glow || !same_stars);
        let pixel = 2.0 * (camera.fov_y_degrees().to_radians() * 0.5).tan() / high.max(1) as f32;
        let nebulae = self.nebulae.update(device, queue, sky, pixel, slot == 0);
        self.bind(device, slot);
        let u = Uniforms::new(
            sky,
            camera,
            eye,
            aspect,
            high,
            &gas,
            &nebulae,
            (&self.rings, &self.pictures),
            vw.time(),
        );
        queue.write_buffer(&self.uniforms[slot], 0, bytemuck::bytes_of(&u));
        self.gas.march(device, queue, slot, &self.uniforms[slot]);
    }

    pub(super) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        slot: usize,
        portal: bool,
        with_stars: bool,
    ) {
        let Some((_, bind)) = &self.binds[slot] else {
            return;
        };
        pass.set_bind_group(0, bind, &[]);
        if with_stars && self.star_count > 0 {
            pass.set_pipeline(&self.points[usize::from(portal)]);
            pass.draw(0..6, 0..self.star_count * self.images[slot]);
        }
        pass.set_pipeline(&self.whole[usize::from(portal)]);
        pass.draw(0..3, 0..1);
    }
}

type Pair = [wgpu::RenderPipeline; 2];

fn pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
) -> (Pair, Pair) {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("space-sky-pipeline-layout"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    let make = |vs: &str, fs: &str, keep_alpha: bool, portal: bool| {
        // Behind the sky's own light, by the share its alpha lets through.
        // The stars leave that share as it is for the pass after them.
        let alpha = if keep_alpha {
            (wgpu::BlendFactor::Zero, wgpu::BlendFactor::One)
        } else {
            (wgpu::BlendFactor::One, wgpu::BlendFactor::Zero)
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(vs),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vs),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fs),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::DstAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: alpha.0,
                            dst_factor: alpha.1,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(if portal {
                super::stencil::sky_depth_stencil_masked()
            } else {
                super::stencil::sky_depth_stencil_unmasked()
            }),
            multisample: super::stencil::scene_multisample(false),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };
    let both = |vs: &str, fs: &str, keep: bool| [false, true].map(|p| make(vs, fs, keep, p));
    crate::parallel::gpu::scope(|s| {
        let whole = s.spawn(|| both("vs_main", "fs_main", false));
        let points = both("vs_star", "fs_star", true);
        (super::join_worker(whole), points)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_space_sky_shader_validates() {
        assert_eq!(crate::planet_picture::PAST, 4, "PICTURE_PAST in SHADER");
        crate::render::assert_valid_wgsl(SHADER);
    }

    #[test]
    fn a_far_planet_keeps_its_place_to_a_metre_in_a_million() {
        // f32 in metres would lose it at this distance.
        let p = Planet::new(
            (3.0e11, 0.0, 6.0e6),
            1.0e6,
            crate::space_sky::PlanetFace::barren(1),
        );
        let row = PlanetRow::new(&p, DVec3::new(3.0e11, 0.0, 0.0), 0.0, 0.0);
        assert_eq!(row.to, [0.0, 0.0, 6.0, 0.0]);
    }
}
