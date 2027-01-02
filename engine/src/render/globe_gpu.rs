//! Draws a planet of full size ([`crate::globe`]): each patch's mesh is
//! pulled out of one buffer and its maps out of an atlas, so all of them are
//! drawn with one bind group. Then the air round the planet, over the stars.

use super::cloud_shadow::CloudPlacement;
use super::globe_clouds::CloudPasses;
use super::gpu_kit as kit;
use super::sky_pipeline::f32_to_f16;
use super::SkyLight;
use crate::atmosphere::{GlobeAir, GLOBE_SKY_H, GLOBE_SKY_TOP_M, GLOBE_SKY_W};
use crate::camera::Camera;
use crate::globe::cube::{BORDER, FACES, MAP, TEXELS};
use crate::globe::patch::{indices, Vertex, MIPS, VERTICES};
use crate::globe::sky_map::{CloudMap, SIDE};
use crate::globe::tree::{reach, GlobeFrame, Upload, SLOTS};
use crate::world::Light;
use glam::{DVec3, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Tiles along a side of an atlas layer.
const TILES: usize = 4;
const LAYERS: usize = SLOTS.div_ceil(TILES * TILES);
const COPIES: usize = super::pipeline::SCENE_UNIFORM_SLOTS;

/// The waves of a planet's sea, for the globe and for the water near the eye.
pub(super) const OPEN_SEA_WGSL: &str = include_str!("open_sea.wgsl");

/// `multisampled`: the scene's depth, as the clouds read it.
pub(super) fn shader(multisampled: bool) -> String {
    let depth = match multisampled {
        true => "texture_depth_multisampled_2d",
        false => "texture_depth_2d",
    };
    format!(
        "const VERTICES: u32 = {VERTICES}u;\nconst TILES: u32 = {TILES}u;\nconst MAP: f32 = {MAP}.0;\n\
         const TEXELS: f32 = {TEXELS}.0;\nconst BORDER: f32 = {BORDER}.0;\n\
         const SKY_TOP: f32 = {GLOBE_SKY_TOP_M:?};\n{OPEN_SEA_WGSL}{}",
        include_str!("globe.wgsl").replace("DEPTH_TYPE", depth)
    )
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    middle: [f32; 4],
    up: [f32; 4],
    axes: [[f32; 4]; 3],
    sun: [f32; 4],
    water: [f32; 4],
    land: [f32; 4],
    rayleigh: [f32; 4],
    mie: [f32; 4],
    ozone: [f32; 4],
    cloud_eye: [f32; 4],
    cloud: [f32; 4],
    ahead: [f32; 4],
    depth: [f32; 4],
    shade: [f32; 4],
    night_toward: [f32; 4],
    night_key: [f32; 4],
    night_sky: [f32; 4],
    night_glow: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PatchRow {
    middle: [f32; 4],
    along: [f32; 4],
    fold: [f32; 4],
    slot: [u32; 4],
    lattice: [u32; 4],
}

impl Uniforms {
    #[allow(clippy::too_many_arguments)]
    fn new(
        f: &GlobeFrame,
        camera: &Camera,
        (aspect, jitter): (f32, glam::Vec2),
        time: f32,
        turn: u32,
        shade: Option<&CloudPlacement>,
        (light, sky): (&Light, &SkyLight),
    ) -> Self {
        let row = |v: Vec3, w: f32| v.extend(w).to_array();
        // Shifted within the pixel as the rest of the scene: its edges smooth like
        // theirs, and nothing at its height comes and goes from frame to frame.
        let vp = super::taa::jittered(camera.view_projection(aspect), jitter);
        // For rays only: a short lens keeps its numbers even.
        // And an eye at the middle: high up a ray's own metre would drown in
        // the place it starts from.
        let rays = Camera::look_at(Vec3::ZERO, camera.target() - camera.eye())
            .with_up(camera.up())
            .with_lens(camera.fov_y_degrees(), 1.0, 100.0)
            .view_projection(aspect);
        let axes = [DVec3::X, DVec3::Y, DVec3::Z].map(|a| row((f.place.turn * a).as_vec3(), 0.0));
        let mut u = Self {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: rays.inverse().to_cols_array_2d(),
            eye: row(camera.eye(), time),
            middle: row(f.place.middle.as_vec3(), f.radius as f32),
            up: row(f.up, f.altitude as f32),
            axes,
            sun: row(f.sun, 1.6),
            water: row(f.water, if f.sea { 1.0 } else { 0.0 }),
            land: [
                f.ground_reach,
                4.0 + f.ground_reach * 0.0025,
                f.own_sky,
                0.0,
            ],
            ..bytemuck::Zeroable::zeroed()
        };
        let lens = camera.projection_matrix(aspect);
        let ahead = (camera.target() - camera.eye()).normalize_or(Vec3::NEG_Z);
        u.ahead = row(ahead, (turn % 16) as f32);
        u.depth = [lens.w_axis.z, lens.z_axis.z, 0.0, 0.0];
        if let Some(c) = &f.clouds {
            let like = &c.like;
            u.cloud_eye = row(c.eye, 1.0 / (like.size_m * 8.0));
            u.cloud = [
                like.bottom_m,
                like.bottom_m + like.thickness_m,
                0.045,
                like.steps as f32,
            ];
            u.depth[2] = like.detail;
            if let Some(p) = shade {
                // From the eye, as everything here.
                let eye = camera.eye();
                let texel = p.extent / super::cloud_shadow::MAP_SIZE as f32;
                let [x, z] = p.origin_xz;
                u.shade = [x - eye.x, p.bottom - eye.y, z - eye.z, texel];
            }
        }
        // Without air: sun and shade as on everything else there.
        u.rayleigh = row(light.color * (1.0 - light.ambient), 0.0);
        u.night_sky = row(Vec3::from(sky.up) * light.ambient, 0.0);
        if let Some(air) = &f.air {
            let a = &air.air;
            let mie = a.mie_scattering * a.haze;
            u.sun[3] = a.sun_illuminance;
            u.land[3] = 1.0;
            u.night_toward = row(f.night.toward, 0.0);
            u.night_key = row(f.night.key, 0.0);
            u.night_sky = row(f.night.sky, f.night.air);
            u.night_glow = row(f.night.glow, 0.0);
            u.rayleigh = row(a.rayleigh, a.rayleigh_height_m);
            u.mie = [
                mie,
                mie + a.mie_absorption * a.haze,
                a.mie_height_m,
                a.mie_g,
            ];
            u.ozone = row(a.ozone, a.top_radius_m - a.ground_radius_m);
        }
        u
    }
}

pub(super) struct GlobeGpu {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniforms: Vec<wgpu::Buffer>,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    rows: wgpu::Buffer,
    cover: wgpu::Texture,
    /// Its own light by night: one black texel until a planet has any.
    lights: wgpu::Texture,
    lit: bool,
    shape: wgpu::Texture,
    tables: [wgpu::TextureView; 3],
    air_of: Option<Arc<GlobeAir>>,
    /// Where the clouds are, and their shapes.
    cloud_maps: [wgpu::TextureView; 2],
    cloud_sampler: wgpu::Sampler,
    clouds_of: Option<Arc<CloudMap>>,
    clouds: Option<CloudPasses>,
    format: wgpu::TextureFormat,
    turn: u32,
    binds: Vec<wgpu::BindGroup>,
    ground: [wgpu::RenderPipeline; 2],
    sky: [wgpu::RenderPipeline; 2],
    draws: u32,
}

fn atlas(device: &wgpu::Device, label: &str, format: wgpu::TextureFormat) -> wgpu::Texture {
    tiles(device, label, format, [MAP * TILES, LAYERS, MIPS])
}

const LIGHTS: wgpu::TextureFormat = wgpu::TextureFormat::Rg11b10Ufloat;

fn tiles(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    [wide, layers, mips]: [usize; 3],
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: wide as u32,
            height: wide as u32,
            depth_or_array_layers: layers as u32,
        },
        mip_level_count: mips as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn table(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    [width, height]: [usize; 2],
    texels: &[Vec3],
) -> wgpu::TextureView {
    let half: Vec<[u16; 4]> = texels
        .iter()
        .map(|t| t.extend(1.0).to_array().map(f32_to_f16))
        .collect();
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("globe-air"),
                size: wgpu::Extent3d {
                    width: width as u32,
                    height: height as u32,
                    depth_or_array_layers: 1,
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
        )
        .create_view(&Default::default())
}

impl GlobeGpu {
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let seen = wgpu::ShaderStages::FRAGMENT;
        let flat = wgpu::TextureViewDimension::D2;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globe-layout"),
            entries: &[
                kit::uniform(0, both),
                kit::storage(1, wgpu::ShaderStages::VERTEX, true),
                kit::storage(2, both, true),
                kit::texture(3, seen, wgpu::TextureViewDimension::D2Array),
                kit::texture(4, seen, wgpu::TextureViewDimension::D2Array),
                kit::texture(5, seen, flat),
                kit::texture(6, seen, flat),
                kit::texture(7, seen, flat),
                kit::sampler(8, seen, wgpu::SamplerBindingType::Filtering),
                kit::texture(9, seen, wgpu::TextureViewDimension::Cube),
                kit::texture(10, seen, wgpu::TextureViewDimension::D3),
                kit::sampler(11, seen, wgpu::SamplerBindingType::Filtering),
                kit::texture(12, seen, wgpu::TextureViewDimension::D2Array),
            ],
        });
        let buffer = |label: &str, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (ground, sky) = pipelines(device, format, &layout);
        let black = || table(device, queue, [1, 1], &[Vec3::ZERO]);
        let mut made = Self {
            uniforms: (0..COPIES)
                .map(|_| {
                    buffer(
                        "globe-uniforms",
                        std::mem::size_of::<Uniforms>(),
                        wgpu::BufferUsages::UNIFORM,
                    )
                })
                .collect(),
            vertices: buffer(
                "globe-vertices",
                SLOTS * VERTICES * std::mem::size_of::<Vertex>(),
                wgpu::BufferUsages::STORAGE,
            ),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("globe-indices"),
                contents: bytemuck::cast_slice(indices()),
                usage: wgpu::BufferUsages::INDEX,
            }),
            rows: buffer(
                "globe-patches",
                SLOTS * std::mem::size_of::<PatchRow>(),
                wgpu::BufferUsages::STORAGE,
            ),
            cover: atlas(device, "globe-cover", wgpu::TextureFormat::Rgba8UnormSrgb),
            lights: tiles(device, "globe-no-lights", LIGHTS, [1, 1, 1]),
            lit: false,
            shape: atlas(device, "globe-shape", wgpu::TextureFormat::Rgba16Float),
            tables: [black(), black(), black()],
            sampler: kit::linear_sampler(
                device,
                "globe-sampler",
                wgpu::AddressMode::ClampToEdge,
                4,
            ),
            layout,
            air_of: None,
            cloud_maps: cloud_maps(device, queue, None),
            cloud_sampler: kit::linear_sampler(
                device,
                "globe-cloud-sampler",
                wgpu::AddressMode::Repeat,
                1,
            ),
            clouds_of: None,
            clouds: None,
            format,
            turn: 0,
            binds: Vec::new(),
            ground,
            sky,
            draws: 0,
        };
        made.bind(device);
        made
    }

    fn bind(&mut self, device: &wgpu::Device) {
        let cover = self.cover.create_view(&Default::default());
        let shape = self.shape.create_view(&Default::default());
        let lights = self.lights.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let one = |uniforms: &wgpu::Buffer| {
            let view = wgpu::BindingResource::TextureView;
            let list = [
                uniforms.as_entire_binding(),
                self.vertices.as_entire_binding(),
                self.rows.as_entire_binding(),
                view(&cover),
                view(&shape),
                view(&self.tables[0]),
                view(&self.tables[1]),
                view(&self.tables[2]),
                wgpu::BindingResource::Sampler(&self.sampler),
                view(&self.cloud_maps[0]),
                view(&self.cloud_maps[1]),
                wgpu::BindingResource::Sampler(&self.cloud_sampler),
                view(&lights),
            ];
            let entries: Vec<_> = (0..)
                .zip(list)
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("globe-bind"),
                layout: &self.layout,
                entries: &entries,
            })
        };
        self.binds = self.uniforms.iter().map(one).collect();
    }

    /// Patches that have just been made.
    pub(super) fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, new: &[Upload]) {
        if !self.lit && new.iter().any(|u| u.patch.lights.is_some()) {
            self.lights = atlas(device, "globe-lights", LIGHTS);
            self.lit = true;
            self.bind(device);
        }
        for u in new {
            let slot = u.slot as usize;
            queue.write_buffer(
                &self.vertices,
                (slot * VERTICES * std::mem::size_of::<Vertex>()) as u64,
                bytemuck::cast_slice(&u.patch.vertices),
            );
            for mip in 0..MIPS {
                let wide = (MAP >> mip) as u32;
                let put = |texture: &wgpu::Texture, bytes: &[u8], texel: u32| {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: mip as u32,
                            origin: wgpu::Origin3d {
                                x: (slot % TILES) as u32 * wide,
                                y: (slot / TILES % TILES) as u32 * wide,
                                z: (slot / (TILES * TILES)) as u32,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytes,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(wide * texel),
                            rows_per_image: Some(wide),
                        },
                        wgpu::Extent3d {
                            width: wide,
                            height: wide,
                            depth_or_array_layers: 1,
                        },
                    );
                };
                put(&self.cover, bytemuck::cast_slice(&u.patch.cover[mip]), 4);
                put(&self.shape, bytemuck::cast_slice(&u.patch.shape[mip]), 8);
                if self.lit {
                    match &u.patch.lights {
                        Some(l) => put(&self.lights, bytemuck::cast_slice(&l[mip]), 4),
                        // Another planet's light may be in the tile.
                        None => put(&self.lights, &vec![0; (wide * wide * 4) as usize], 4),
                    }
                }
            }
        }
    }

    /// The patches of this frame, once.
    pub(super) fn write_patches(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        f: &GlobeFrame,
    ) {
        let map = f.clouds.as_ref().map(|c| &c.map);
        if map.map(Arc::as_ptr) != self.clouds_of.as_ref().map(Arc::as_ptr) {
            self.cloud_maps = cloud_maps(device, queue, map.map(|m| &**m));
            self.clouds_of = map.cloned();
            self.bind(device);
        }
        self.turn = self.turn.wrapping_add(1);
        let same = match (&self.air_of, &f.air) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        if !same {
            if let Some(a) = &f.air {
                self.tables = [
                    table(device, queue, GlobeAir::TRANS, &a.trans),
                    table(device, queue, [GlobeAir::MS; 2], &a.ms),
                    table(device, queue, [GLOBE_SKY_W, GLOBE_SKY_H], &a.sky),
                ];
            }
            self.air_of.clone_from(&f.air);
            self.bind(device);
        }
        let rows: Vec<PatchRow> = f
            .draws
            .iter()
            .take(SLOTS)
            .map(|d| {
                let size = d.key.size(f.radius);
                let ends = reach(size, f.detail);
                let middle = (f.place.middle + f.place.turn * d.middle).as_vec3();
                let along = (f.place.turn * FACES[d.key.face as usize][1]).as_vec3();
                // The coarsest have no parent to fold into.
                let fold = match d.key.level {
                    0 => [f32::MAX, f32::MAX],
                    _ => [(ends * 0.80) as f32, (ends * 0.985) as f32],
                };
                PatchRow {
                    middle: middle
                        .extend(if d.key.level == 0 { 0.0 } else { d.folded })
                        .to_array(),
                    along: along.extend(size as f32).to_array(),
                    fold: [fold[0], fold[1], 0.0, 0.0],
                    slot: [
                        d.slot,
                        d.parent,
                        u32::from(d.key.level),
                        (d.key.x & 1) + 2 * (d.key.y & 1),
                    ],
                    lattice: [d.key.x, d.key.y, u32::from(d.key.face), 0],
                }
            })
            .collect();
        self.draws = rows.len() as u32;
        if !rows.is_empty() {
            queue.write_buffer(&self.rows, 0, bytemuck::cast_slice(&rows));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write(
        &self,
        queue: &wgpu::Queue,
        slot: usize,
        f: &GlobeFrame,
        camera: &Camera,
        aspect: (f32, glam::Vec2),
        time: f32,
        shade: Option<&CloudPlacement>,
        light: (&Light, &SkyLight),
    ) {
        let u = Uniforms::new(f, camera, aspect, time, self.turn, shade, light);
        queue.write_buffer(&self.uniforms[slot], 0, bytemuck::bytes_of(&u));
    }

    pub(super) fn draw_ground(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize, portal: bool) {
        if self.draws == 0 {
            return;
        }
        pass.set_pipeline(&self.ground[usize::from(portal)]);
        pass.set_bind_group(0, &self.binds[slot], &[]);
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..indices().len() as u32, 0, 0..self.draws);
    }

    /// The air, over what the sky passes left of space.
    pub(super) fn draw_sky(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize, portal: bool) {
        pass.set_pipeline(&self.sky[usize::from(portal)]);
        pass.set_bind_group(0, &self.binds[slot], &[]);
        pass.draw(0..3, 0..1);
    }
}

impl GlobeGpu {
    /// The clouds over the finished scene, seen with the camera of `slot`.
    pub(super) fn draw_clouds(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scene: &wgpu::TextureView,
        depth: &wgpu::Texture,
        slot: usize,
    ) {
        if self.clouds_of.is_none() {
            return;
        }
        let many = depth.sample_count() > 1;
        self.passes(device, many);
        if let Some(passes) = &mut self.clouds {
            passes.encode(device, encoder, &self.binds[slot], scene, depth);
        }
    }

    fn passes(&mut self, device: &wgpu::Device, multisampled: bool) {
        let (format, layout) = (self.format, &self.layout);
        self.clouds
            .get_or_insert_with(|| CloudPasses::new(device, format, layout, multisampled));
    }

    /// Their shadows round the eye of `slot`, for all that is lit.
    pub(super) fn draw_cloud_shadow(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        map: &wgpu::TextureView,
        slot: usize,
        multisampled: bool,
    ) {
        if self.clouds_of.is_some() {
            self.passes(device, multisampled);
            if let Some(passes) = &self.clouds {
                passes.encode_shadow(encoder, &self.binds[slot], map);
            }
        }
    }
}

/// A cube of where clouds are and a volume of their shapes; single texels of
/// nothing without a map.
fn cloud_maps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    map: Option<&CloudMap>,
) -> [wgpu::TextureView; 2] {
    let make = |label, size: [u32; 3], dimension, format, bytes: &[u8]| {
        device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: size[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytes,
        )
    };
    let (side, cover) = map.map_or((1, vec![0; 6]), |m| (SIDE as u32, m.faces.concat()));
    let n = crate::clouds::NOISE_SIZE as u32;
    let (n, noise) = map.map_or((1, &[0u8; 4][..]), |m| (n, &m.noise));
    let cube = make(
        "globe-cloud-cover",
        [side, side, 6],
        wgpu::TextureDimension::D2,
        wgpu::TextureFormat::R8Unorm,
        &cover,
    );
    let volume = make(
        "globe-cloud-noise",
        [n; 3],
        wgpu::TextureDimension::D3,
        wgpu::TextureFormat::Rgba8Unorm,
        noise,
    );
    [
        cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        }),
        volume.create_view(&Default::default()),
    ]
}

type Pair = [wgpu::RenderPipeline; 2];

fn pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    layout: &wgpu::BindGroupLayout,
) -> (Pair, Pair) {
    use super::stencil as st;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("globe-shader"),
        source: wgpu::ShaderSource::Wgsl(shader(false).into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("globe-pipeline-layout"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    let make = |sky: bool, portal: bool| {
        let (vs, fs) = match sky {
            true => ("vs_sky", "fs_sky"),
            false => ("vs_ground", "fs_ground"),
        };
        let add = |src_factor, dst_factor| wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        let blend = wgpu::BlendState {
            color: add(wgpu::BlendFactor::One, wgpu::BlendFactor::SrcAlpha),
            alpha: add(wgpu::BlendFactor::Zero, wgpu::BlendFactor::One),
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(vs),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(vs),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fs),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: sky.then_some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: (!sky).then_some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(match (sky, portal) {
                (true, true) => st::sky_depth_stencil_masked(),
                (true, false) => st::sky_depth_stencil_unmasked(),
                (false, true) => st::scene_depth_stencil_masked(),
                (false, false) => st::scene_depth_stencil_unmasked(),
            }),
            multisample: st::scene_multisample(false),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };
    crate::parallel::gpu::scope(|s| {
        let ground = s.spawn(|| [make(false, false), make(false, true)]);
        let sky = [make(true, false), make(true, true)];
        (super::join_worker(ground), sky)
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_globe_shader_validates() {
        crate::render::assert_valid_wgsl(&super::shader(false));
        crate::render::assert_valid_wgsl(&super::shader(true));
    }
}
