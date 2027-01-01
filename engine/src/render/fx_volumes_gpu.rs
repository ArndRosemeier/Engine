//! Volumetric effects ([`crate::FxVolume`]) on the GPU.
//!
//! Each volume is drawn as the back faces of a box around it; the fragment
//! marches the view ray through the volume's shape (stopping at the scene
//! depth) and integrates the medium front to back. Detail comes from a
//! tiling 128³ noise texture baked once by a compute pass the first time a
//! volume is drawn:
//! - r: Perlin-Worley billows (4 per tile),
//! - g: Worley cells (6 per tile, inverted, soft),
//! - b: fine Perlin grain (16 per tile),
//! - a: ridged Perlin filaments (6 per tile).
//!
//! Shimmer volumes run first: the scene is copied and every pixel inside a
//! shimmer reads the copy a little off to the side.
//!
//! Local fogs ([`crate::LocalFog`]) go through the same pass, before the
//! effect volumes: a turned box drawn the same way, marched with the sun's
//! shadow cascades, the sky and probe light and the lamps.

use super::fog_half::{self, FogHalf, FOG_HALF_WGSL};
use crate::comets::{Comet, MAX_COMETS};
use crate::fx_liquids::{FxLiquid, MAX_FX_LIQUIDS, MAX_LIQUID_BLOBS};
use crate::fx_volumes::{FxLook, FxVolume, MAX_FX_VOLUMES};
use crate::local_fog::{FogShape, LocalFog, MAX_LOCAL_FOGS};
use crate::plumes::{Plume, MAX_PLUMES};
use crate::render::gpu_kit as kit;
use glam::{Mat4, Vec3};
use std::mem::size_of;

const NOISE_SIZE: u32 = 128;
const PLUME_WGSL: &str = include_str!("plume.wgsl");
const COMET_WGSL: &str = include_str!("comet.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct VolumeRaw {
    pub(super) center_radius: [f32; 4],
    pub(super) axis_half: [f32; 4],
    color_density: [f32; 4],
    flow_heat: [f32; 4],
    params: [f32; 4],
    meta: [u32; 4],
    /// Fog and liquid glow (rgb), volume and liquid flow scale in metres (w).
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewRaw {
    inv_vp: [[f32; 4]; 4],
    eye: [f32; 3],
    time: f32,
    size: [f32; 2],
    frame: f32,
    _pad: f32,
}

/// The volume, shimmer, fog and liquid shaders with what they include.
fn render_source(depth_type: &str) -> String {
    format!(
        "{}{}{}{}{}{}{}{RENDER_WGSL}{FOG_HALF_WGSL}{LIQUID_WGSL}{PLUME_WGSL}{COMET_WGSL}",
        super::pipeline::LIGHTING_WGSL,
        super::pipeline::SCENE_UNIFORMS_WGSL,
        super::pipeline::AIR_PERSPECTIVE_WGSL,
        super::shadow::SHADOW_UNIFORMS_WGSL,
        super::shadow::SCENE_SHADOW_WGSL,
        super::shadow::SHADOW_EVAL_WGSL,
        super::lights::LAMP_EVAL_WGSL,
    )
    .replace("DEPTH_TYPE", depth_type)
}

fn depth_only(depth: &wgpu::Texture) -> wgpu::TextureView {
    depth.create_view(&wgpu::TextureViewDescriptor {
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    })
}

fn look_code(l: FxLook) -> u32 {
    match l {
        FxLook::Fire => 0,
        FxLook::Smoke => 1,
        FxLook::Mist => 2,
        FxLook::Glow => 3,
        FxLook::Frost => 4,
        FxLook::Shimmer => 5,
    }
}

fn to_raw(v: &FxVolume) -> VolumeRaw {
    let c = v.color;
    VolumeRaw {
        center_radius: [v.center.x, v.center.y, v.center.z, v.radius],
        axis_half: [v.axis.x, v.axis.y, v.axis.z, v.half_length],
        color_density: [c.r, c.g, c.b, v.density],
        flow_heat: [v.flow.x, v.flow.y, v.flow.z, v.heat],
        params: [v.detail, v.turbulence, v.erosion, v.opacity],
        meta: [look_code(v.look), v.seed, v.taper.to_bits(), 0],
        extra: [0., 0., 0., v.flow_scale_m],
    }
}

/// A plume's row (see plume.wgsl).
fn plume_raw(p: &Plume) -> VolumeRaw {
    let way = p.direction.normalize_or(Vec3::Z);
    let (c, s) = (p.core, p.sheath);
    VolumeRaw {
        center_radius: [p.position.x, p.position.y, p.position.z, p.radius],
        axis_half: [way.x, way.y, way.z, p.reach()],
        color_density: [c.r, c.g, c.b, p.brightness],
        flow_heat: [s.r, s.g, s.b, p.sheath_strength],
        params: [p.core_width, p.diamonds, p.diamond_spacing, p.flicker],
        meta: [p.seed, p.throttle.to_bits(), 0, 0],
        extra: [p.spread_deg.to_radians().tan(), p.speed, 0.0, 0.0],
    }
}

/// A comet's row (see comet.wgsl): from the eye, in radii of its cloud.
fn comet_raw(c: &Comet, eye: Vec3) -> VolumeRaw {
    let unit = c.coma_m;
    let [away, lag, _] = c.frame();
    let at = ((c.position - eye.as_dvec3()) / f64::from(unit)).as_vec3();
    let (d, g, w) = (c.dust, c.gas, c.glow);
    VolumeRaw {
        center_radius: [at.x, at.y, at.z, c.body_m / unit],
        axis_half: [away.x, away.y, away.z, c.dust_m / unit],
        color_density: [d.r, d.g, d.b, c.brightness],
        flow_heat: [g.r, g.g, g.b, c.gas_m / unit],
        params: [lag.x, lag.y, lag.z, c.jets],
        meta: [c.seed, (1.0 / unit).to_bits(), c.spin.to_bits(), 0],
        extra: [w.r, w.g, w.b, 0.0],
    }
}

/// A local fog in the volume row layout:
/// centre and yaw (radians), half size and edge, colour and density, wind
/// and falloff, (patch size, patchiness, forward, opacity), (kind 10, seed,
/// shape, its banks), glow and the banks' size (0: none). For the wind it
/// has the way the patches have come at `time`.
pub(super) fn fog_raw(f: &LocalFog, time: f32) -> VolumeRaw {
    let way = f.wind * time + f.drift;
    // Clear and lane in 6 bits each, height and foot in 10, in half metres.
    let share = |v: f32| (v.clamp(0.0, 1.0) * 63.0).round() as u32;
    let half_m = |v: f32| (v * 2.0).clamp(0.0, 1023.0).round() as u32;
    let banks = f.banks.map_or(0, |b| {
        share(b.clear) | share(b.lane) << 6 | half_m(b.high_m) << 12 | half_m(b.foot_m) << 22
    });
    let c = f.color;
    let g = f.glow;
    VolumeRaw {
        center_radius: [f.center.x, f.center.y, f.center.z, f.yaw_deg.to_radians()],
        axis_half: [f.half_size.x, f.half_size.y, f.half_size.z, f.edge_m],
        color_density: [c.r, c.g, c.b, f.density],
        flow_heat: [way.x, way.y, way.z, f.falloff_m],
        params: [f.patch_m, f.patchiness, f.forward, f.opacity],
        meta: [
            FOG_CODE,
            f.seed,
            match f.shape {
                FogShape::Box => 0,
                FogShape::Ellipsoid => 1,
            },
            banks,
        ],
        extra: [g.r, g.g, g.b, f.banks.map_or(0.0, |b| b.size_m)],
    }
}

/// The row kind of a local fog.
const FOG_CODE: u32 = 10;

/// Far to near from `eye`, so overlapping volumes blend in order.
/// A liquid body as rows: its header (the box round it and its look; the
/// first blob's row is filled in when the rows are laid out) and its blobs.
fn liquid_raw(l: &FxLiquid) -> Option<(VolumeRaw, Vec<VolumeRaw>)> {
    let (lo, hi) = l.bounds()?;
    let centre = (lo + hi) * 0.5;
    let half = (hi - lo) * 0.5;
    let c = l.color;
    let a = l.absorption;
    let head = VolumeRaw {
        center_radius: [centre.x, centre.y, centre.z, l.blend],
        axis_half: [half.x, half.y, half.z, l.ripple],
        color_density: [c.r, c.g, c.b, l.refraction],
        flow_heat: [l.flow.x, l.flow.y, l.flow.z, l.foam],
        params: [a.x, a.y, a.z, l.opacity],
        meta: [
            0,
            l.blobs.len().min(MAX_LIQUID_BLOBS) as u32,
            l.seed,
            l.detail.to_bits(),
        ],
        extra: [l.glow.x, l.glow.y, l.glow.z, l.flow_scale_m],
    };
    let blobs = l
        .blobs
        .iter()
        .take(MAX_LIQUID_BLOBS)
        .map(|b| VolumeRaw {
            center_radius: [b.a.x, b.a.y, b.a.z, b.ra],
            axis_half: [b.b.x, b.b.y, b.b.z, b.rb],
            color_density: [0.0; 4],
            flow_heat: [0.0; 4],
            params: [0.0; 4],
            meta: [0; 4],
            extra: [0.0; 4],
        })
        .collect();
    Some((head, blobs))
}

fn sorted(volumes: &[VolumeRaw], eye: Vec3) -> Vec<VolumeRaw> {
    let mut out = volumes.to_vec();
    let dist = |v: &VolumeRaw| {
        Vec3::new(v.center_radius[0], v.center_radius[1], v.center_radius[2]).distance_squared(eye)
    };
    out.sort_by(|a, b| dist(b).total_cmp(&dist(a)));
    out
}

pub struct FxVolumeGpu {
    volumes: wgpu::Buffer,
    view: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    volume_pipeline: wgpu::RenderPipeline,
    shimmer_pipeline: wgpu::RenderPipeline,
    /// Local fog is marched at half size and laid over the picture.
    fog_half: FogHalf,
    liquid_pipeline: wgpu::RenderPipeline,
    plume_pipeline: wgpu::RenderPipeline,
    comet_pipeline: wgpu::RenderPipeline,
    noise: Option<(wgpu::Texture, wgpu::TextureView)>,
    bake: Option<wgpu::ComputePipeline>,
    bake_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    linear_clamp: wgpu::Sampler,
    copy: Option<(wgpu::Texture, wgpu::TextureView, (u32, u32))>,
    bind: Option<wgpu::BindGroup>,
    bind_key: (u32, u32),
    depth_view: wgpu::TextureView,
    /// This frame's volumes (drawn) and shimmers (bending).
    draw: Vec<VolumeRaw>,
    shimmer: Vec<VolumeRaw>,
    /// This frame's local fogs.
    fog: Vec<VolumeRaw>,
    /// This frame's liquid bodies: a header row each and its blob rows.
    liquids: Vec<(VolumeRaw, Vec<VolumeRaw>)>,
    /// This frame's plumes.
    plumes: Vec<VolumeRaw>,
    /// This frame's comets.
    comets: Vec<Comet>,
    last_mouths: crate::fast_map::HashMap<u64, Vec3>,
    time: f32,
    frame: u32,
    /// Where each volume was at the last sync, to tell moving ones apart.
    last_centres: crate::fast_map::HashMap<u64, Vec3>,
    /// Body looks: a shell over a skinned mesh (see `crate::body_fx`).
    body_pipelines: BodyPipelines,
    /// The depth of the ghosts alone, made when the first one shows.
    ghost_depth: Option<(wgpu::TextureView, (u32, u32))>,
    body_layout: wgpu::BindGroupLayout,
    body_params: wgpu::Buffer,
    body_bind: Option<wgpu::BindGroup>,
    /// Draw only inside this rectangle of the target (x, y, w, h pixels):
    /// a screen view's.
    pub(crate) scissor: Option<[u32; 4]>,
    /// The land curves: a fog's box is not where a straight line puts it.
    pub(crate) curved: bool,
}

/// The buffers one view's set writes each frame.
struct Rows {
    volumes: wgpu::Buffer,
    view: wgpu::Buffer,
    body: wgpu::Buffer,
}

impl Rows {
    fn new(device: &wgpu::Device) -> Self {
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let rows = 2 * MAX_FX_VOLUMES
            + MAX_LOCAL_FOGS
            + MAX_PLUMES
            + MAX_COMETS
            + MAX_FX_LIQUIDS * (1 + MAX_LIQUID_BLOBS);
        let (storage, uniform) = (wgpu::BufferUsages::STORAGE, wgpu::BufferUsages::UNIFORM);
        let bodies = crate::body_fx::MAX_BODY_FX * BODY_STRIDE;
        Self {
            volumes: buffer("fx-volumes", rows * size_of::<VolumeRaw>(), storage),
            view: buffer("fx-volume-view", size_of::<ViewRaw>(), uniform),
            body: buffer("body-fx-params", bodies, uniform),
        }
    }
}

impl FxVolumeGpu {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        scene: &wgpu::BindGroupLayout,
        albedo: &wgpu::BindGroupLayout,
        depth: &wgpu::Texture,
    ) -> Self {
        let multisampled = depth.sample_count() > 1;
        let Rows {
            volumes,
            view,
            body,
        } = Rows::new(device);
        let vs_fs = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let texture =
            |binding, sample_type, view_dimension, multisampled| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: fs,
                ty: wgpu::BindingType::Texture {
                    sample_type,
                    view_dimension,
                    multisampled,
                },
                count: None,
            };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fx-volume-layout"),
            entries: &[
                kit::storage(0, vs_fs, true),
                kit::uniform(1, vs_fs),
                texture(
                    2,
                    wgpu::TextureSampleType::Depth,
                    wgpu::TextureViewDimension::D2,
                    multisampled,
                ),
                wgpu::BindGroupLayoutEntry {
                    visibility: vs_fs,
                    ..texture(
                        3,
                        wgpu::TextureSampleType::Float { filterable: true },
                        wgpu::TextureViewDimension::D3,
                        false,
                    )
                },
                kit::sampler(4, vs_fs, wgpu::SamplerBindingType::Filtering),
                texture(
                    5,
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D2,
                    false,
                ),
                kit::sampler(6, fs, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fx-noise-bake-layout"),
            entries: &[kit::storage_texture(
                0,
                wgpu::ShaderStages::COMPUTE,
                wgpu::StorageTextureAccess::WriteOnly,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureViewDimension::D3,
            )],
        });
        let depth_type = if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        };
        let src = render_source(depth_type);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fx-volumes"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fx-volume-pipeline-layout"),
            bind_group_layouts: &[scene, &layout],
            push_constant_ranges: &[],
        });
        let targets = |blend: Option<wgpu::BlendState>| {
            [
                Some(wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask: wgpu::ColorWrites::COLOR,
                }),
                // The TAA reactive mask: the largest coverage wins.
                Some(wgpu::ColorTargetState {
                    format: super::taa::REACTIVE_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Max,
                        },
                        alpha: wgpu::BlendComponent::REPLACE,
                    }),
                    write_mask: wgpu::ColorWrites::RED,
                }),
            ]
        };
        let pipeline = |label: &str, vs: &str, fs: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    targets: &targets(blend),
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // The box's far side: still there with the eye inside.
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Front),
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let volume_pipeline = pipeline(
            "fx-volumes",
            "vs_box",
            "fs_volume",
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let shimmer_pipeline = pipeline("fx-shimmer", "vs_shimmer", "fs_shimmer", None);
        let liquid_pipeline = pipeline(
            "fx-liquids",
            "vs_liquid",
            "fs_liquid",
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        // Light alone: added to what is behind.
        let plume_pipeline = pipeline(
            "plumes",
            "vs_plume",
            "fs_plume",
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let comet_pipeline = pipeline(
            "comets",
            "vs_comet",
            "fs_comet",
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let over = targets(Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING));
        let fog_half = FogHalf::new(device, &module, scene, &layout, &over);
        let (body_pipelines, body_layout) =
            body_pipelines(device, format, scene, &layout, albedo, depth_type);
        let sampler = kit::linear_sampler(device, "fx-noise-sampler", wgpu::AddressMode::Repeat, 1);
        let linear_clamp = kit::bilinear_sampler(device, "fx-scene-sampler");
        Self {
            volumes,
            view,
            layout,
            volume_pipeline,
            shimmer_pipeline,
            fog_half,
            liquid_pipeline,
            plume_pipeline,
            comet_pipeline,
            noise: None,
            bake: None,
            bake_layout,
            sampler,
            linear_clamp,
            copy: None,
            bind: None,
            bind_key: (0, 0),
            depth_view: depth_only(depth),
            draw: Vec::new(),
            shimmer: Vec::new(),
            fog: Vec::new(),
            liquids: Vec::new(),
            plumes: Vec::new(),
            comets: Vec::new(),
            last_mouths: Default::default(),
            time: 0.0,
            frame: 0,
            last_centres: Default::default(),
            body_pipelines,
            ghost_depth: None,
            body_layout,
            body_params: body,
            body_bind: None,
            scissor: None,
            curved: false,
        }
    }

    /// Another set for another view: rows of its own, everything built once
    /// (pipelines, noise) shared. A set made anew in play costs a frame 50 ms.
    pub fn beside(&self, device: &wgpu::Device) -> Self {
        let Rows {
            volumes,
            view,
            body,
        } = Rows::new(device);
        Self {
            volumes,
            view,
            body_params: body,
            layout: self.layout.clone(),
            volume_pipeline: self.volume_pipeline.clone(),
            shimmer_pipeline: self.shimmer_pipeline.clone(),
            fog_half: self.fog_half.beside(),
            liquid_pipeline: self.liquid_pipeline.clone(),
            plume_pipeline: self.plume_pipeline.clone(),
            comet_pipeline: self.comet_pipeline.clone(),
            noise: self.noise.clone(),
            bake: self.bake.clone(),
            bake_layout: self.bake_layout.clone(),
            sampler: self.sampler.clone(),
            linear_clamp: self.linear_clamp.clone(),
            copy: None,
            bind: None,
            bind_key: (0, 0),
            depth_view: self.depth_view.clone(),
            draw: Vec::new(),
            shimmer: Vec::new(),
            fog: Vec::new(),
            liquids: Vec::new(),
            plumes: Vec::new(),
            comets: Vec::new(),
            last_mouths: Default::default(),
            time: self.time,
            frame: 0,
            last_centres: Default::default(),
            body_pipelines: self.body_pipelines.clone(),
            ghost_depth: None,
            body_layout: self.body_layout.clone(),
            body_bind: None,
            scissor: None,
            curved: false,
        }
    }

    /// The depth buffer was recreated (window resize).
    pub fn set_depth(&mut self, depth: &wgpu::Texture) {
        self.depth_view = depth_only(depth);
        self.bind = None;
    }

    /// Take this frame's volumes from the world.
    pub fn sync(&mut self, volumes: impl Iterator<Item = (u64, FxVolume)>, time: f32) {
        self.draw.clear();
        self.shimmer.clear();
        let mut centres = crate::fast_map::HashMap::default();
        for (id, v) in volumes {
            let mut raw = to_raw(&v);
            // Movement since the last frame, in radii: a fast volume is
            // marked reactive for TAA, a still one keeps its history (which
            // also smooths the ray-march noise).
            let moved = self
                .last_centres
                .get(&id)
                .map_or(0.0, |c| c.distance(v.center) / v.radius.max(0.01));
            raw.meta[3] = moved.to_bits();
            centres.insert(id, v.center);
            if v.look == FxLook::Shimmer {
                self.shimmer.push(raw);
            } else {
                self.draw.push(raw);
            }
        }
        self.last_centres = centres;
        self.time = time;
    }

    /// Take this frame's local fogs from the world.
    pub fn sync_fog<'a>(&mut self, fogs: impl Iterator<Item = &'a LocalFog>) {
        self.fog.clear();
        let time = self.time;
        self.fog.extend(fogs.map(|f| fog_raw(f, time)));
    }

    /// Take this frame's liquid bodies from the world.
    pub fn sync_liquids<'a>(&mut self, liquids: impl Iterator<Item = &'a FxLiquid>) {
        self.liquids.clear();
        self.liquids.extend(liquids.filter_map(liquid_raw));
    }

    /// Take this frame's plumes from the world.
    pub fn sync_plumes(&mut self, plumes: impl Iterator<Item = (u64, Plume)>) {
        self.plumes.clear();
        let mut mouths = crate::fast_map::HashMap::default();
        for (id, p) in plumes {
            let mut raw = plume_raw(&p);
            // How far it moved in its own widths, for TAA (see `sync`).
            let moved = (self.last_mouths.get(&id))
                .map_or(0.0, |c| c.distance(p.position) / p.radius.max(0.01));
            raw.meta[3] = moved.to_bits();
            mouths.insert(id, p.position);
            self.plumes.push(raw);
        }
        self.last_mouths = mouths;
    }

    /// Take this frame's comets from the world.
    pub fn sync_comets<'a>(&mut self, comets: impl Iterator<Item = &'a Comet>) {
        self.comets.clear();
        self.comets.extend(comets);
    }

    pub fn active(&self) -> bool {
        !self.draw.is_empty()
            || !self.shimmer.is_empty()
            || !self.fog.is_empty()
            || !self.liquids.is_empty()
            || !self.plumes.is_empty()
            || !self.comets.is_empty()
    }

    fn ensure_noise(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        if self.noise.is_some() {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fx-noise-3d"),
            size: wgpu::Extent3d {
                width: NOISE_SIZE,
                height: NOISE_SIZE,
                depth_or_array_layers: NOISE_SIZE,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fx-noise-bake"),
            source: wgpu::ShaderSource::Wgsl(BAKE_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fx-noise-bake-pipeline-layout"),
            bind_group_layouts: &[&self.bake_layout],
            push_constant_ranges: &[],
        });
        let bake = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fx-noise-bake"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_bake"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fx-noise-bake-bind"),
            layout: &self.bake_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fx-noise-bake"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&bake);
            pass.set_bind_group(0, &bind, &[]);
            let groups = NOISE_SIZE / 4;
            pass.dispatch_workgroups(groups, groups, groups);
        }
        self.bake = Some(bake);
        self.noise = Some((texture, view));
        self.bind = None;
    }

    fn ensure_copy(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        format: wgpu::TextureFormat,
    ) {
        if self.copy.as_ref().is_some_and(|c| c.2 == size) {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fx-shimmer-scene-copy"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        self.copy = Some((texture, view, size));
        self.bind = None;
    }

    /// Bend the scene behind shimmers, then draw the volumes over it.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        scene_texture: &wgpu::Texture,
        reactive: &wgpu::TextureView,
        scene: &wgpu::BindGroup,
        view_proj: Mat4,
        eye: Vec3,
    ) -> bool {
        if !self.active() {
            return false;
        }
        self.frame = self.frame.wrapping_add(1);
        let size = self.prepare(device, queue, encoder, scene_texture, view_proj, eye, false);
        // Fogs first, then volumes (each sorted), shimmers after them in
        // the same buffer.
        let mut rows = sorted(&self.fog, eye);
        let fog_end = rows.len() as u32;
        rows.extend(sorted(&self.draw, eye));
        let shimmer_start = rows.len() as u32;
        rows.extend(sorted(&self.shimmer, eye));
        // Liquid headers (far to near), then every body's blobs.
        let liquid_start = rows.len() as u32;
        let mut order: Vec<usize> = (0..self.liquids.len()).collect();
        let far = |i: &usize| {
            let c = self.liquids[*i].0.center_radius;
            Vec3::new(c[0], c[1], c[2]).distance_squared(eye)
        };
        order.sort_by(|a, b| far(b).total_cmp(&far(a)));
        let mut next_blob = liquid_start + order.len() as u32;
        let mut blobs = Vec::new();
        for &i in &order {
            let (head, body) = &self.liquids[i];
            let mut head = *head;
            head.meta[0] = next_blob;
            next_blob += body.len() as u32;
            rows.push(head);
            blobs.extend_from_slice(body);
        }
        let liquid_end = rows.len() as u32;
        rows.extend(blobs);
        let plume_start = rows.len() as u32;
        rows.extend_from_slice(&self.plumes);
        let comet_start = rows.len() as u32;
        rows.extend(self.comets.iter().map(|c| comet_raw(c, eye)));
        let rows_end = rows.len() as u32;
        queue.write_buffer(&self.volumes, 0, bytemuck::cast_slice(&rows));
        let bind = self.bind.as_ref().expect("bind made");
        if !self.shimmer.is_empty() || liquid_end > liquid_start {
            let copy = &self.copy.as_ref().expect("copy made").0;
            encoder.copy_texture_to_texture(
                scene_texture.as_image_copy(),
                copy.as_image_copy(),
                wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        let fog_rect = if self.curved || self.scissor.is_some() {
            (fog_end > 0).then(|| self.scissor.unwrap_or([0, 0, size.0, size.1]))
        } else {
            fog_half::covered(&self.fog, view_proj, size)
        };
        if let Some(rect) = fog_rect {
            (self.fog_half).march(device, encoder, [scene, bind], size, rect, fog_end);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fx-volumes"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: reactive,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        if let Some([x, y, w, h]) = self.scissor {
            pass.set_scissor_rect(x, y, w, h);
        }
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, bind, &[]);
        if !self.shimmer.is_empty() {
            pass.set_pipeline(&self.shimmer_pipeline);
            pass.draw(0..36, shimmer_start..liquid_start);
        }
        // Fog behind the effects: a fireball in the mist stays bright.
        if let Some([x, y, w, h]) = fog_rect {
            pass.set_scissor_rect(x, y, w, h);
            self.fog_half.lay_over(&mut pass);
            let [x, y, w, h] = self.scissor.unwrap_or([0, 0, size.0, size.1]);
            pass.set_scissor_rect(x, y, w, h);
        }
        if !self.comets.is_empty() {
            pass.set_pipeline(&self.comet_pipeline);
            pass.draw(0..36, comet_start..rows_end);
        }
        // Liquids under the volumes: spray and steam drift over the water.
        if liquid_end > liquid_start {
            pass.set_pipeline(&self.liquid_pipeline);
            pass.draw(0..36, liquid_start..liquid_end);
        }
        if shimmer_start > fog_end {
            pass.set_pipeline(&self.volume_pipeline);
            pass.draw(0..36, fog_end..shimmer_start);
        }
        if !self.plumes.is_empty() {
            pass.set_pipeline(&self.plume_pipeline);
            pass.draw(0..36, plume_start..comet_start);
        }
        true
    }

    /// Draw body looks (frost, char, veins, holy light) as shells over
    /// their skinned meshes, before the volumes so smoke and fire in front
    /// of a body cover it.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_bodies(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        scene_texture: &wgpu::Texture,
        scene: &wgpu::BindGroup,
        reactive: &wgpu::TextureView,
        view_proj: Mat4,
        eye: Vec3,
        bodies: &[(&super::skinned::GpuSkinnedEntity, BodyRaw)],
    ) -> bool {
        if bodies.is_empty() {
            return false;
        }
        // A veil bends the scene drawn so far: copy it first.
        let veiled = bodies.iter().any(|(_, b)| b.look_seed[0] == VEIL_LOOK);
        let size = self.prepare(
            device,
            queue,
            encoder,
            scene_texture,
            view_proj,
            eye,
            veiled,
        );
        if veiled {
            let copy = &self.copy.as_ref().expect("copy made").0;
            encoder.copy_texture_to_texture(
                scene_texture.as_image_copy(),
                copy.as_image_copy(),
                wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        let count = bodies.len().min(crate::body_fx::MAX_BODY_FX);
        let mut bytes = vec![0u8; count * BODY_STRIDE];
        for (i, (_, raw)) in bodies.iter().take(count).enumerate() {
            bytes[i * BODY_STRIDE..i * BODY_STRIDE + size_of::<BodyRaw>()]
                .copy_from_slice(bytemuck::bytes_of(raw));
        }
        queue.write_buffer(&self.body_params, 0, &bytes);
        if self.body_bind.is_none() {
            self.body_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("body-fx-bind"),
                layout: &self.body_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.body_params,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<BodyRaw>() as u64),
                    }),
                }],
            }));
        }
        // A ghost is see-through, but not into itself: its own depth is laid
        // down first, so only its near side shows. Other looks on a ghost
        // keep to that side too.
        let on_ghost: Vec<bool> = (bodies.iter().take(count))
            .map(|(gpu, _)| {
                (bodies.iter()).any(|(g, b)| b.look_seed[0] == GHOST_LOOK && std::ptr::eq(*g, *gpu))
            })
            .collect();
        let ghosts = on_ghost.contains(&true);
        if ghosts {
            self.ensure_ghost_depth(device, size);
        }
        let bind = self.bind.as_ref().expect("bind made");
        let body_bind = self.body_bind.as_ref().expect("body bind made");
        let scissor = self.scissor;
        let draw = |pass: &mut wgpu::RenderPass, which: &dyn Fn(usize) -> bool| {
            if let Some([x, y, w, h]) = scissor {
                pass.set_scissor_rect(x, y, w, h);
            }
            pass.set_bind_group(0, scene, &[]);
            pass.set_bind_group(1, bind, &[]);
            for (i, (gpu, _)) in bodies.iter().take(count).enumerate() {
                if !which(i) {
                    continue;
                }
                pass.set_bind_group(2, body_bind, &[(i * BODY_STRIDE) as u32]);
                pass.set_vertex_buffer(2, gpu.instance_buf.slice(..));
                for mesh in &gpu.meshes {
                    pass.set_bind_group(3, &mesh.albedo_bind, &[]);
                    pass.set_vertex_buffer(0, gpu.deformed_cur_slice(mesh));
                    pass.set_vertex_buffer(1, mesh.vertex_buf.slice(..));
                    pass.set_index_buffer(mesh.index_buf.slice(..), mesh.index_format);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        };
        let keep = wgpu::Operations {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
        };
        let targets = [scene_view, reactive].map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: keep,
            })
        });
        if ghosts {
            let depth = &self.ghost_depth.as_ref().expect("ghost depth made").0;
            let attach = |load, store| {
                Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations { load, store }),
                    stencil_ops: None,
                })
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ghost-depth"),
                depth_stencil_attachment: attach(wgpu::LoadOp::Clear(0.0), wgpu::StoreOp::Store),
                ..Default::default()
            });
            pass.set_pipeline(&self.body_pipelines.ghost_depth);
            draw(&mut pass, &|i| bodies[i].1.look_seed[0] == GHOST_LOOK);
            drop(pass);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ghosts"),
                color_attachments: &targets,
                depth_stencil_attachment: attach(wgpu::LoadOp::Load, wgpu::StoreOp::Discard),
                ..Default::default()
            });
            pass.set_pipeline(&self.body_pipelines.ghost);
            draw(&mut pass, &|i| on_ghost[i]);
        }
        if on_ghost.contains(&false) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("body-fx"),
                color_attachments: &targets,
                ..Default::default()
            });
            pass.set_pipeline(&self.body_pipelines.shell);
            draw(&mut pass, &|i| !on_ghost[i]);
        }
        veiled
    }

    fn ensure_ghost_depth(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.ghost_depth.as_ref().is_some_and(|d| d.1 == size) {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ghost-depth"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: GHOST_DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.ghost_depth = Some((texture.create_view(&Default::default()), size));
    }

    /// Noise, scene copy (full size when `veiled` or a shimmer or liquid
    /// reads it), bind group and view constants for this frame.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_texture: &wgpu::Texture,
        view_proj: Mat4,
        eye: Vec3,
        veiled: bool,
    ) -> (u32, u32) {
        self.ensure_noise(device, encoder);
        let size = (scene_texture.width(), scene_texture.height());
        // The copy is only read by shimmers, liquids and body veils, but the
        // bind group always needs one: a 1×1 stand-in until one appears.
        let copy_size = if self.shimmer.is_empty() && self.liquids.is_empty() && !veiled {
            self.copy.as_ref().map_or((1, 1), |c| c.2)
        } else {
            size
        };
        self.ensure_copy(device, copy_size, scene_texture.format());
        if self.bind.is_none() || self.bind_key != copy_size {
            let noise = &self.noise.as_ref().expect("noise baked").1;
            let copy = &self.copy.as_ref().expect("copy made").1;
            self.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fx-volume-bind"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.volumes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.view.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(noise),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(copy),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&self.linear_clamp),
                    },
                ],
            }));
            self.bind_key = copy_size;
        }
        queue.write_buffer(
            &self.view,
            0,
            bytemuck::bytes_of(&ViewRaw {
                inv_vp: view_proj.inverse().to_cols_array_2d(),
                eye: eye.into(),
                time: self.time,
                size: [size.0 as f32, size.1 as f32],
                frame: (self.frame % 1024) as f32,
                _pad: 0.0,
            }),
        );
        size
    }
}

/// The shader's number for [`crate::BodyLook::Veil`].
const VEIL_LOOK: u32 = 5;
/// The shader's number for [`crate::BodyLook::Ghost`].
const GHOST_LOOK: u32 = 6;
const GHOST_DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// One body look as the shell shader reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BodyRaw {
    /// x: look (0 frost, 1 char, 2 veins, 3 holy, 4 glow, 5 veil, 6 ghost), y: seed.
    pub look_seed: [u32; 4],
    /// rgb: linear colour, a: amount.
    pub color_amount: [f32; 4],
    /// x: glow, y: how far the shell stands off the skin (metres),
    /// z: a ghost's density, w: the height it frays below (metres).
    pub params: [f32; 4],
}

impl BodyRaw {
    pub(crate) fn of(fx: &crate::body_fx::BodyFx) -> Self {
        use crate::body_fx::BodyLook;
        let (look, lift) = match fx.look {
            BodyLook::Frost => (0, 0.006),
            BodyLook::Char => (1, 0.003),
            BodyLook::Veins => (2, 0.002),
            BodyLook::Holy => (3, 0.008),
            BodyLook::Glow => (4, 0.012),
            BodyLook::Veil => (VEIL_LOOK, 0.004),
            BodyLook::Ghost => (GHOST_LOOK, 0.0),
        };
        let c = fx.color;
        Self {
            look_seed: [look, fx.seed, 0, 0],
            color_amount: [c.r, c.g, c.b, fx.amount],
            params: [fx.glow, lift, fx.density, fx.fray],
        }
    }
}

/// Bytes between body looks in the parameter buffer (the uniform offset
/// alignment).
const BODY_STRIDE: usize = 256;

#[derive(Clone)]
struct BodyPipelines {
    /// Shells over a body that the scene's depth already holds.
    shell: wgpu::RenderPipeline,
    /// The nearest side of a ghost, by its own depth.
    ghost: wgpu::RenderPipeline,
    ghost_depth: wgpu::RenderPipeline,
}

fn body_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    scene: &wgpu::BindGroupLayout,
    fx: &wgpu::BindGroupLayout,
    albedo: &wgpu::BindGroupLayout,
    depth_type: &str,
) -> (BodyPipelines, wgpu::BindGroupLayout) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("body-fx-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(size_of::<BodyRaw>() as u64),
            },
            count: None,
        }],
    });
    let src = format!("{}{BODY_WGSL}", super::pipeline::scene_shader_prefix())
        .replace("DEPTH_TYPE", depth_type);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("body-fx"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("body-fx-pipeline-layout"),
        bind_group_layouts: &[scene, fx, &layout, albedo],
        push_constant_ranges: &[],
    });
    let color_targets = [
        Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::COLOR,
        }),
        // The TAA reactive mask: a veiled body has no motion
        // vectors of its own, so its glass must not smear.
        Some(wgpu::ColorTargetState {
            format: super::taa::REACTIVE_FORMAT,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Max,
                },
                alpha: wgpu::BlendComponent::REPLACE,
            }),
            write_mask: wgpu::ColorWrites::RED,
        }),
    ];
    let pipeline = |label, entry, depth_stencil: Option<wgpu::DepthStencilState>| {
        // Laying down depth is all a depth pass does.
        let depth_only = depth_stencil
            .as_ref()
            .is_some_and(|d| d.depth_write_enabled);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_body"),
                buffers: &[
                    super::skinned::DeformedVertex::LAYOUT,
                    super::skinned::StaticSkinnedVertex::BODY_FX_LAYOUT,
                    super::skinned::SkinnedInstanceRaw::CUR_LAYOUT,
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry),
                targets: if depth_only { &[] } else { &color_targets },
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                // The far side of the shell is hidden by the body's own depth.
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };
    let ghost_depth = |write| {
        Some(wgpu::DepthStencilState {
            format: GHOST_DEPTH,
            depth_write_enabled: write,
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: Default::default(),
            bias: Default::default(),
        })
    };
    let pipelines = BodyPipelines {
        shell: pipeline("body-fx", "fs_body", None),
        ghost: pipeline("ghosts", "fs_body", ghost_depth(false)),
        ghost_depth: pipeline("ghost-depth", "fs_ghost_depth", ghost_depth(true)),
    };
    (pipelines, layout)
}

const BODY_WGSL: &str = r#"
struct FxView { inv_vp: mat4x4<f32>, eye: vec3<f32>, time: f32, size: vec2<f32>, frame: f32, pad: f32 };
@group(1) @binding(1) var<uniform> fxv: FxView;
@group(1) @binding(2) var depth_tex: DEPTH_TYPE;
@group(1) @binding(3) var noise_tex: texture_3d<f32>;
@group(1) @binding(4) var noise_samp: sampler;
// The scene as drawn so far (a veil bends it).
@group(1) @binding(5) var scene_copy: texture_2d<f32>;
@group(1) @binding(6) var scene_samp: sampler;
struct Body { look_seed: vec4<u32>, color_amount: vec4<f32>, params: vec4<f32> };
@group(2) @binding(0) var<uniform> body: Body;
// The mesh's own albedo: its alpha cuts hair cards and lashes to shape.
@group(3) @binding(0) var body_albedo: texture_2d<f32>;
@group(3) @binding(1) var body_albedo_samp: sampler;

struct BodyIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) bind_pos: vec3<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
};
struct BodyOut {
    @invariant @builtin(position) clip: vec4<f32>,
    @location(0) world_p: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    // Where on the body (bind pose, metres): the pattern sticks to the skin.
    @location(2) obj: vec3<f32>,
    @location(3) uv: vec2<f32>,
    // Height above the feet in the bind pose (metres).
    @location(4) up: f32,
};
struct BodyFsOut { @location(0) color: vec4<f32>, @location(1) reactive: vec4<f32> };
fn body_out(c: vec4<f32>, reactive: f32) -> BodyFsOut {
    var o: BodyFsOut;
    o.color = c;
    o.reactive = vec4<f32>(reactive, 0.0, 0.0, 0.0);
    return o;
}

fn body_noise(q: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(noise_tex, noise_samp, q, 0.0);
}
fn body_seed() -> vec3<f32> {
    let s = f32(body.look_seed.y % 997u);
    return vec3<f32>(fract(s * 0.1371), fract(s * 0.4313), fract(s * 0.7193)) * 4.0;
}

@vertex
fn vs_body(v: BodyIn) -> BodyOut {
    let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let world = model * vec4<f32>(v.position, 1.0);
    let n = safe_normal((model * vec4<f32>(v.normal, 0.0)).xyz);
    let scale = length(model[0].xyz);
    let obj = v.bind_pos * scale + body_seed();
    // The shell stands off the skin; rime grows thicker in clumps.
    var lift = body.params.y;
    if (body.look_seed.x == 0u) {
        let a = body.color_amount.a;
        lift += body_noise(obj * 1.3).r * 0.012 * a;
    }
    var out: BodyOut;
    out.up = v.bind_pos.y * scale;
    var p = world.xyz + n * lift;
    if (body.look_seed.x == 6u && body.params.w > 0.0) {
        // A ghost's hem drifts in air of its own.
        let k = clamp(1.0 - out.up / body.params.w, 0.0, 1.0);
        let air = body_noise(obj * 0.35 + vec3<f32>(0.0, -u.time * 0.09, u.time * 0.05)).rgb - 0.5;
        p += vec3<f32>(air.r, air.b * 0.4, air.g) * 0.5 * k * k;
    }
    out.clip = on_screen(vec4<f32>(p, 1.0));
    out.world_p = p;
    out.world_n = n;
    out.obj = obj;
    out.uv = v.uv;
    return out;
}

// Hidden behind something nearer than the body (its own far side too).
fn body_hidden(frag: vec4<f32>, world_p: vec3<f32>) -> bool {
    let d = textureLoad(depth_tex, vec2<i32>(frag.xy), 0);
    if (d <= 0.0) { return false; }
    let ndc = vec2<f32>(frag.x / fxv.size.x * 2.0 - 1.0, 1.0 - frag.y / fxv.size.y * 2.0);
    let h = fxv.inv_vp * vec4<f32>(ndc, d, 1.0);
    let scene = distance(land_unbend(h.xyz / h.w, u.eye, u.land_curve), u.eye);
    return distance(world_p, u.eye) > scene + 0.02;
}

fn body_fire(t: f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.6, 0.04, 0.0);
    let c1 = vec3<f32>(1.0, 0.3, 0.03);
    let c2 = vec3<f32>(1.0, 0.75, 0.35);
    if (t < 0.5) { return mix(c0, c1, t * 2.0); }
    return mix(c1, c2, (t - 0.5) * 2.0);
}

// The currents in a ghost, and how whole it is here: 1, down to 0 where its
// hem has frayed away.
struct GhostAir { drift: vec4<f32>, wisp: vec4<f32>, whole: f32 };
fn ghost_air(in: BodyOut) -> GhostAir {
    let o = in.obj;
    var g: GhostAir;
    g.drift = body_noise(o * 0.8 + vec3<f32>(0.0, -u.time * 0.10, 0.0));
    let q = o * 1.6 + (g.drift.rgb - 0.5) * 0.7 + vec3<f32>(0.0, -u.time * 0.20, 0.0);
    // Stretched along the fall of the cloth: strands, not crumbs.
    g.wisp = body_noise(q * vec3<f32>(1.0, 0.22, 1.0));
    g.whole = 1.0;
    if (body.params.w > 0.0) {
        let k = in.up / body.params.w;
        let ragged = (g.wisp.r - 0.5) * 1.5 * (1.0 - smoothstep(0.7, 1.4, k));
        g.whole = smoothstep(0.1, 1.0, k + ragged) * smoothstep(0.0, 0.8, k);
    }
    return g;
}

@fragment
fn fs_ghost_depth(in: BodyOut) {
    let cover = textureSample(body_albedo, body_albedo_samp, in.uv).a;
    if (cover < 0.5 || body_hidden(in.clip, in.world_p)) { discard; }
    if (ghost_air(in).whole <= 0.03) { discard; }
}

@fragment
fn fs_body(in: BodyOut, @builtin(front_facing) front: bool) -> BodyFsOut {
    // Cards (hair, lashes): only where the texture is (sampled before any
    // discard, in uniform control flow).
    let skin = textureSample(body_albedo, body_albedo_samp, in.uv);
    let cover = skin.a;
    if (body_hidden(in.clip, in.world_p)) { discard; }
    if (cover < 0.5) { discard; }
    var n = safe_normal(in.world_n);
    if (!front) { n = -n; }
    let v = normalize(u.eye - in.world_p);
    let l = normalize(u.light_dir);
    let look = body.look_seed.x;
    let amount = body.color_amount.a;
    let tint = body.color_amount.rgb;
    let glow = body.params.x;
    let t = u.time;
    let o = in.obj;
    let ndv = abs(dot(n, v));
    let fres = pow(1.0 - ndv, 3.0);
    let vis = sun_visibility(in.world_p, n, u.eye);
    // Where the look has reached: big patches, then everywhere.
    let reach = body_noise(o * 0.45).r * 0.65 + body_noise(o * 1.6).r * 0.35;
    if (look == 0u) {
        // Frost: rime crust, thickest on the tops, crystal facets that
        // catch the light, a cold glow at grazing angles. Thin glaze between
        // the clumps lets the body show through.
        let field = reach + n.y * 0.3 + 0.05;
        let edge = 1.0 - amount * 1.05;
        let cover = smoothstep(edge, edge + 0.12, field);
        if (cover < 0.01) { discard; }
        let thick = smoothstep(edge + 0.05, edge + 0.45, field);
        let cells = body_noise(o * 6.0);
        let fine = body_noise(o * 15.0);
        let facet = safe_normal(n + (vec3<f32>(cells.r, cells.b, fine.r) - 0.5) * 1.2);
        // Crystal plates: bright where a cell's edge is, glassy inside.
        let crystal = smoothstep(0.55, 0.95, cells.a) * 0.6 + smoothstep(0.3, 0.9, fine.g) * 0.4;
        let albedo = mix(vec3<f32>(0.42, 0.56, 0.72), vec3<f32>(0.92, 0.96, 1.0), crystal);
        let ndl = max(dot(facet, l), 0.0);
        let lit = shade_surface(albedo, facet, in.world_p, mix(0.12, 0.45, crystal), 0.0, vis, ndl, in.clip.xy);
        // Glints: a few tiny facets mirror the sun.
        let r = reflect(-v, facet);
        let glint = step(0.8, fine.b) * pow(max(dot(r, l), 0.0), 60.0) * vis;
        let rim = tint * glow * fres * (0.5 + thick);
        let alpha = cover * mix(0.35, 0.95, max(thick * 0.8, crystal));
        let emit = (u.light_color * glint * 8.0 + rim) * cover;
        return body_out(vec4<f32>(haze(lit, in.world_p) * alpha + emit, alpha), 0.0);
    }
    if (look == 1u) {
        // Char: black crust, thin glowing cracks that flicker, hottest
        // where the burn is freshest (its edge).
        let field = reach + 0.08;
        let edge = 1.0 - amount * 1.2;
        let cover = smoothstep(edge, edge + 0.07, field);
        if (cover < 0.01) { discard; }
        let cr = body_noise(o * 3.2);
        let fine = body_noise(o * 9.0);
        let crack = smoothstep(0.93, 0.995, cr.a) + smoothstep(0.96, 0.997, fine.a) * 0.6;
        let fresh = 1.0 - smoothstep(edge + 0.05, edge + 0.4, field) * 0.6;
        let albedo = vec3<f32>(0.028, 0.022, 0.02) * (0.5 + fine.r * 1.0);
        let ndl = max(dot(n, l), 0.0);
        let lit = shade_surface(albedo, n, in.world_p, 0.92, 0.0, vis, ndl, in.clip.xy);
        let flick = 0.7 + 0.3 * sin(t * 5.0 + cr.r * 20.0) * sin(t * 2.3 + fine.g * 9.0);
        let heat = clamp(crack * flick * fresh, 0.0, 1.0);
        let emit = body_fire(heat) * tint * glow * heat * cover;
        let alpha = cover * 0.94;
        return body_out(vec4<f32>(haze(lit, in.world_p) * alpha + emit, alpha), 0.0);
    }
    if (look == 2u) {
        // Veins: dark lines creeping from patches, a pulse running through.
        let edge = 1.0 - amount * 1.15;
        let cover = smoothstep(edge, edge + 0.18, reach + 0.05);
        if (cover < 0.01) { discard; }
        let warp = (body_noise(o * 0.8).rgb - 0.5) * 1.2;
        let main = body_noise(o * 1.8 + warp).a;
        let thin = body_noise(o * 4.5 + warp * 2.0).a;
        let line = max(smoothstep(0.78, 0.94, main), smoothstep(0.86, 0.97, thin) * 0.7) * cover;
        let bruise = cover * 0.28;
        let alpha = max(line * 0.92, bruise);
        if (alpha < 0.01) { discard; }
        let albedo = vec3<f32>(0.035, 0.012, 0.045);
        let ndl = max(dot(n, l), 0.0);
        let lit = shade_surface(albedo, n, in.world_p, 0.6, 0.0, vis, ndl, in.clip.xy);
        let pulse = pow(0.5 + 0.5 * sin(t * 3.5 - reach * 14.0), 4.0);
        let emit = tint * glow * line * (0.08 + pulse * 0.8);
        return body_out(vec4<f32>(haze(lit, in.world_p) * alpha + emit, alpha), 0.0);
    }
    if (look == 3u) {
        // Holy: a golden rim and drifting filigree of light, no cover.
        let fil = body_noise(o * 1.9 + vec3<f32>(0.0, -t * 0.12, 0.0)).a;
        let lace = smoothstep(0.94, 0.995, fil);
        let swell = smoothstep(0.3, 0.7, body_noise(o * vec3<f32>(1.1, 0.6, 1.1) + vec3<f32>(0.0, -t * 0.1, 0.0)).r);
        let emit = tint * glow * amount * (pow(1.0 - ndv, 2.8) * (0.25 + 1.3 * swell) + lace * 0.55);
        return body_out(vec4<f32>(emit, 0.0), 0.0);
    }
    if (look == 5u) {
        // Veil: the body is gone (or going); a glass shell in its shape
        // bends the scene behind it. Only the near side: the far side would
        // bend it twice.
        if (!front) { discard; }
        let ndc = vec2<f32>(in.clip.x / fxv.size.x * 2.0 - 1.0, 1.0 - in.clip.y / fxv.size.y * 2.0);
        // The normal on screen: where a point a little out along it lands.
        let q = u.view_proj * vec4<f32>(in.world_p + n * 0.05, 1.0);
        var push = q.xy / max(q.w, 1e-4) - ndc;
        // A slow ripple running up the body.
        let rip = body_noise(o * 1.4 + vec3<f32>(0.0, -t * 0.35, 0.0)).rg - 0.5;
        push = push * (1.5 + 4.0 * fres) + rip * 0.012;
        let off = vec2<f32>(push.x, -push.y) * 0.5 * amount;
        let uv = clamp(in.clip.xy / fxv.size + off, vec2<f32>(0.001), vec2<f32>(0.999));
        let bent = textureSampleLevel(scene_copy, scene_samp, uv, 0.0).rgb;
        // Glass catches the sun; its edges and a few motes glint in `color`.
        let r = reflect(-v, n);
        let sheen = pow(max(dot(r, l), 0.0), 80.0) * vis * 0.25;
        let mote = smoothstep(0.985, 1.0, body_noise(o * 7.0 + vec3<f32>(0.0, t * 0.2, 0.0)).a);
        // Only the very edge shows: the body is mostly what is behind it.
        let rim = pow(1.0 - ndv, 5.0);
        let edge = tint * glow * (rim * 1.2 + mote * 1.5);
        let a = clamp(amount * 1.5, 0.0, 1.0);
        let c = mix(bent, bent * tint, rim * 0.3) + (u.light_color * sheen + edge) * a;
        return body_out(vec4<f32>(c * a, a), 0.7 * a);
    }
    if (look == 6u) {
        // Ghost.
        let air = ghost_air(in);
        if (air.whole <= 0.03) { discard; }
        let shown = amount * air.whole;
        // The cloth's own light and dark, in the ghost's colour.
        let lum = dot(skin.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let albedo = tint * (0.25 + 1.5 * sqrt(lum));
        let ndl = max(dot(n, l), 0.0);
        let lit = shade_surface(albedo, n, in.world_p, 0.9, 0.0, vis, ndl, in.clip.xy);
        let edge = pow(1.0 - ndv, 2.0);
        // Thicker where the air swirls densest and where it is seen aslant.
        let thick = 0.7 + 0.6 * air.drift.r + edge;
        let a = (1.0 - pow(1.0 - min(body.params.z, 0.995), thick)) * shown;
        // Slow currents of light, brightest along its outline.
        let stream = smoothstep(0.45, 0.8, air.drift.g) * (0.4 + air.wisp.r);
        let emit = tint * glow * shown * (edge * 1.6 + stream * 0.45 + 0.12 + 0.5 * lum);
        return body_out(vec4<f32>(haze(lit, in.world_p) * a + emit, a), 0.6 * shown);
    }
    // Glow: light licking up the body, strongest at its edges, broken by
    // the same slow currents that run over it (an even rim reads as a line
    // drawn round a cut-out).
    let lick = body_noise(o * vec3<f32>(1.0, 0.55, 1.0) + vec3<f32>(0.0, -t * 0.16, 0.0));
    let small = body_noise(o * vec3<f32>(2.7, 1.5, 2.7) + vec3<f32>(t * 0.04, -t * 0.4, 0.0));
    let tongue = smoothstep(0.36, 0.72, lick.r * 0.6 + small.r * 0.4);
    let current = smoothstep(0.8, 0.99, small.a) * (0.2 + 0.8 * tongue);
    let edge = pow(1.0 - ndv, 2.2);
    let emit = tint * glow * amount * (edge * (0.1 + 1.7 * tongue) + current * 0.4);
    return body_out(vec4<f32>(emit, 0.0), 0.0);
}
"#;

const BAKE_WGSL: &str = r#"
@group(0) @binding(0) var out_tex: texture_storage_3d<rgba8unorm, write>;
const SIZE: f32 = 128.0;

fn hash3(p: vec3<u32>) -> vec3<f32> {
    var v = p * vec3<u32>(1664525u, 1013904223u, 2654435761u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return vec3<f32>(v & vec3<u32>(0xffffu)) / 65535.0;
}
fn wrap(c: vec3<i32>, period: i32) -> vec3<u32> {
    return vec3<u32>(((c % period) + period) % period);
}
// Gradient noise that tiles every `period` cells, about -1..1.
fn perlin(p: vec3<f32>, period: i32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var n = array<f32, 8>();
    for (var k = 0; k < 8; k++) {
        let o = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        let g = normalize(hash3(wrap(i + o, period)) * 2.0 - 1.0 + vec3<f32>(1e-4));
        n[k] = dot(g, f - vec3<f32>(o));
    }
    let x0 = mix(mix(n[0], n[1], w.x), mix(n[2], n[3], w.x), w.y);
    let x1 = mix(mix(n[4], n[5], w.x), mix(n[6], n[7], w.x), w.y);
    return mix(x0, x1, w.z) * 1.6;
}
// Distance to the nearest feature point, tiling every `period` cells, 0..~1.
fn worley(p: vec3<f32>, period: i32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    var d = 9.0;
    for (var k = 0; k < 27; k++) {
        let o = vec3<i32>(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        let r = vec3<f32>(o) + hash3(wrap(i + o, period) + vec3<u32>(7u, 13u, 29u)) - f;
        d = min(d, dot(r, r));
    }
    return sqrt(d);
}
fn perlin_fbm(p: vec3<f32>, base: i32, octaves: i32) -> f32 {
    var sum = 0.0; var amp = 0.5; var norm = 0.0; var period = base;
    for (var o = 0; o < octaves; o++) {
        sum += perlin(p * f32(period), period) * amp;
        norm += amp; amp *= 0.5; period *= 2;
    }
    return sum / norm;
}
fn worley_fbm(p: vec3<f32>, base: i32) -> f32 {
    return worley(p * f32(base), base) * 0.625
        + worley(p * f32(base * 2), base * 2) * 0.25
        + worley(p * f32(base * 4), base * 4) * 0.125;
}
@compute @workgroup_size(4, 4, 4)
fn cs_bake(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = (vec3<f32>(id) + 0.5) / SIZE;
    let pf = perlin_fbm(p, 4, 4) * 0.5 + 0.5;
    let wf = 1.0 - worley_fbm(p, 4);
    // Perlin-Worley: billows with cauliflower edges.
    let billow = clamp(((pf - (1.0 - wf)) / max(wf, 1e-3) * 0.6 + 0.4 * wf) * 1.6, 0.0, 1.0);
    let cells = clamp(1.0 - worley_fbm(p, 6), 0.0, 1.0);
    let fine = perlin_fbm(p, 16, 3) * 0.5 + 0.5;
    let ridge = 1.0 - abs(perlin_fbm(p, 6, 3));
    textureStore(out_tex, id, vec4<f32>(billow, cells, fine, ridge * ridge * ridge));
}
"#;

const RENDER_WGSL: &str = r#"
struct Vol {
  center_radius: vec4<f32>,
  axis_half: vec4<f32>,
  color_density: vec4<f32>,
  flow_heat: vec4<f32>,
  params: vec4<f32>,
  kind: vec4<u32>,
  extra: vec4<f32>,
};
struct FxView { inv_vp: mat4x4<f32>, eye: vec3<f32>, time: f32, size: vec2<f32>, frame: f32, pad: f32 };
@group(1) @binding(0) var<storage, read> vols: array<Vol>;
@group(1) @binding(1) var<uniform> view: FxView;
@group(1) @binding(2) var depth_tex: DEPTH_TYPE;
@group(1) @binding(3) var noise_tex: texture_3d<f32>;
@group(1) @binding(4) var noise_samp: sampler;
@group(1) @binding(5) var scene_copy: texture_2d<f32>;
@group(1) @binding(6) var scene_samp: sampler;

const BOX_V = array<vec3<f32>, 8>(
  vec3(-1.0, -1.0, -1.0), vec3(1.0, -1.0, -1.0), vec3(1.0, 1.0, -1.0), vec3(-1.0, 1.0, -1.0),
  vec3(-1.0, -1.0, 1.0), vec3(1.0, -1.0, 1.0), vec3(1.0, 1.0, 1.0), vec3(-1.0, 1.0, 1.0));
// Counter-clockwise seen from outside.
const BOX_I = array<u32, 36>(
  0u, 2u, 1u, 0u, 3u, 2u,  4u, 5u, 6u, 4u, 6u, 7u,
  0u, 1u, 5u, 0u, 5u, 4u,  3u, 6u, 2u, 3u, 7u, 6u,
  0u, 4u, 7u, 0u, 7u, 3u,  1u, 2u, 6u, 1u, 6u, 5u);

struct BoxOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) @interpolate(flat) id: u32,
};
// The widest radius along the capsule (it spreads when taper > 1).
fn outer_radius(v: Vol) -> f32 {
  return v.center_radius.w * max(1.0, bitcast<f32>(v.kind.z));
}
fn extent(v: Vol) -> vec3<f32> {
  return abs(v.axis_half.xyz) * v.axis_half.w + vec3<f32>(outer_radius(v));
}
fn box_vertex(vi: u32, ii: u32, grow: f32) -> BoxOut {
  let v = vols[ii];
  let p = v.center_radius.xyz + BOX_V[BOX_I[vi]] * extent(v) * grow;
  var o: BoxOut;
  o.clip = on_screen(vec4<f32>(p, 1.0));
  o.world = p;
  o.id = ii;
  return o;
}
@vertex fn vs_box(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BoxOut {
  return box_vertex(vi, ii, 1.02);
}
@vertex fn vs_shimmer(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BoxOut {
  return box_vertex(vi, ii, 1.02);
}

// Distance along the ray to the scene behind this pixel (huge for sky).
fn scene_distance(frag: vec4<f32>, dir: vec3<f32>) -> f32 {
  return depth_distance(frag.xy, textureLoad(depth_tex, vec2<i32>(frag.xy), 0), dir);
}
fn depth_distance(at: vec2<f32>, d: f32, dir: vec3<f32>) -> f32 {
  if (d <= 0.0) { return 1e9; }
  let ndc = vec2<f32>(at.x / view.size.x * 2.0 - 1.0, 1.0 - at.y / view.size.y * 2.0);
  let h = view.inv_vp * vec4<f32>(ndc, d, 1.0);
  return dot(h.xyz / h.w - view.eye, dir);
}

// The volume's own frame: z along its axis.
struct Frame { x: vec3<f32>, y: vec3<f32>, z: vec3<f32> };
fn frame_of(v: Vol) -> Frame {
  let z = normalize(v.axis_half.xyz + vec3<f32>(0.0, 1e-6, 0.0));
  var up = vec3<f32>(0.0, 1.0, 0.0);
  if (abs(z.y) > 0.95) { up = vec3<f32>(1.0, 0.0, 0.0); }
  let x = normalize(cross(up, z));
  return Frame(x, cross(z, x), z);
}
// Entry and exit of the ray through the box tightly around the shape.
fn ray_box(v: Vol, f: Frame, ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
  let r = outer_radius(v);
  let half = vec3<f32>(r, r, r + v.axis_half.w);
  let o = ro - v.center_radius.xyz;
  let lo = vec3<f32>(dot(o, f.x), dot(o, f.y), dot(o, f.z));
  let ld = vec3<f32>(dot(rd, f.x), dot(rd, f.y), dot(rd, f.z));
  let inv = 1.0 / select(ld, vec3<f32>(1e-6), abs(ld) < vec3<f32>(1e-6));
  let t0 = (-half - lo) * inv;
  let t1 = (half - lo) * inv;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}
// x: 1 at the shape's core, 0 at its surface, below 0 outside.
// y: how far toward the tail (the back end of the axis), 0 to 1.
fn shape(v: Vol, p: vec3<f32>) -> vec2<f32> {
  let a = v.axis_half.xyz;
  let h = v.axis_half.w;
  let o = p - v.center_radius.xyz;
  let along = clamp(dot(o, a), -h, h);
  var tail = 0.0;
  if (h > 0.0) { tail = 0.5 - 0.5 * along / h; }
  let r = v.center_radius.w * mix(1.0, bitcast<f32>(v.kind.z), tail);
  return vec2<f32>(1.0 - length(o - a * along) / max(r, 1e-4), tail);
}
fn noise(q: vec3<f32>) -> vec4<f32> {
  return textureSampleLevel(noise_tex, noise_samp, q, 0.0);
}
fn seed_offset(seed: u32) -> vec3<f32> {
  let s = f32(seed % 997u);
  return vec3<f32>(fract(s * 0.1371), fract(s * 0.4313), fract(s * 0.7193)) * 4.0;
}
fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

struct Medium { density: f32, heat: f32, ridge: f32, tail: f32 };
// A pair of moving 3D fields. Each resets only at zero weight, so
// changing speed, direction or width cannot integrate hours of travel.
// One tile contains four main billows. Stretch those along the flow.
struct Stream { a: vec3<f32>, b: vec3<f32>, weight: f32 };
fn stream(local: vec3<f32>, flow: vec3<f32>, metres: f32, seed: u32) -> Stream {
  let inv = 0.25 / max(metres, 0.001);
  let speed = length(flow);
  let dir = flow / max(0.001, speed);
  let stretch = 0.72 * smoothstep(0.0, 0.45, speed);
  let q = (local - dir * (dot(local, dir) * stretch)) * inv + seed_offset(seed);
  let tick = view.time * 0.65 + fract(f32(seed % 103u) * 0.173);
  let phase = fract(tick);
  let delta = flow * ((1.0 - stretch) * inv / 0.65);
  // Choose new patches while invisible, even on a stationary effect.
  let stride = vec3<f32>(0.23607, 0.41421, 0.73205);
  let a = fract(floor(tick) * stride);
  let b = fract(floor(tick + 0.5) * stride.zxy + vec3<f32>(0.31, 0.71, 0.29));
  return Stream(q + a - phase * delta, q + b - fract(tick + 0.5) * delta,
                smoothstep(0.0, 1.0, abs(2.0 * phase - 1.0)));
}
fn current(st: Stream, scale: f32, warp: vec3<f32>) -> vec4<f32> {
  // Cross-fading independent samples halves variance at mid-blend.
  // Restore their contrast so foam and flame do not pulse in unison.
  let n = mix(noise(st.a * scale + warp), noise(st.b * scale + warp), st.weight);
  let mean = vec4<f32>(0.4, 0.5, 0.5, 0.55);
  return mean + (n - mean) * inverseSqrt(1.0 - 2.0 * st.weight * (1.0 - st.weight));
}

// One field controls both extinction and light. Dense billows absorb
// light, their torn folds carry bright sheets of flame or thin vapour.
fn flowing_medium(v: Vol, p: vec3<f32>, sh: vec2<f32>, shadow: bool) -> Medium {
  let st = stream(p - v.center_radius.xyz, v.flow_heat.xyz, v.extra.w, v.kind.y);
  let swell = current(st, 0.53, vec3<f32>(0.0));
  let fold = (swell.gbr - vec3<f32>(0.5, 0.5, 0.4)) * (0.37 * v.params.y);
  let eddy = current(st, 1.0, fold);
  // Shadow taps integrate across a large fraction of the volume. Reuse
  // the coarse eddies there and reserve the fine pair for camera rays.
  var fine = eddy;
  if (!shadow) { fine = current(st, max(v.params.x, 1.0), fold.zxy * 1.4); }
  let ridge = mix(eddy.a, fine.a, 0.34);
  let mass = 0.29 * swell.g + 0.37 * eddy.r + 0.34 * eddy.g +
             0.28 * (fine.g - 0.5) + 0.17 * (ridge - 0.5);
  let edge = mix(0.27, 0.76, pow(1.0 - sh.x, 1.45));
  let band = mix(0.19, 0.052, v.params.z);
  let coverage = smoothstep(edge - band, edge + band, mass) * smoothstep(0.0, 0.28, sh.x);
  // A flame radiates most strongly on the folded mixing surface between
  // fuel and air. Keep a cooler, translucent interior behind the sheet.
  let front = 1.0 - smoothstep(0.002, 0.085, abs(mass - edge - 0.04));
  let hot = smoothstep(0.4, 0.87, ridge);
  let cool = sh.y * max(1.0 - bitcast<f32>(v.kind.z), 0.0) * 0.34;
  // Large pockets of cold gas isolate the bright folds. Small-scale
  // detail alone averages out over a ray and leaves a solid orange bar.
  let fuel = smoothstep(0.34, 0.67, swell.g * 0.64 + eddy.g * 0.36);
  let temperature = clamp(0.065 + 0.21 * sh.x + 0.21 * fuel +
      (0.32 + 0.40 * hot) * front + 0.41 * hot * fuel - cool, 0.0, 1.0);
  let depth = coverage * (0.07 + 0.76 * fuel + 0.8 * hot * hot);
  return Medium(depth, temperature, ridge, sh.y);
}

// The medium at `p`: how much of it there is, how hot (fire) and how much
// filament (mist, glow). `detail` is billows across the volume's width, so
// a bigger volume keeps its look.
fn medium(v: Vol, p: vec3<f32>, look: u32, shadow: bool) -> Medium {
  var m: Medium;
  let sh = shape(v, p);
  let s = sh.x;
  m.tail = sh.y;
  if (s <= 0.0) { return m; }
  if (v.extra.w > 0.0) { return flowing_medium(v, p, sh, shadow); }
  // Billows sized to the capsule's middle width, so a spreading trail
  // keeps the look along its length.
  let r = v.center_radius.w * (1.0 + bitcast<f32>(v.kind.z)) * 0.5;
  let scale = v.params.x / (8.0 * r);
  let turb = v.params.y;
  let erosion = v.params.z;
  let t = view.time;
  var local = (p - v.center_radius.xyz) * scale;
  if (look == 0u) { local.y *= 0.7; } // flames are taller than wide
  let flow = v.flow_heat.xyz * scale;
  let off = seed_offset(v.kind.y);
  // Two layers drifting apart and cross-faded back and forth: the medium
  // boils in place instead of sliding past like a texture.
  let phase = fract(t * 0.3);
  let w = smoothstep(0.0, 1.0, abs(phase * 2.0 - 1.0));
  let q0 = local - flow * t + off;
  // A slow, smooth warp (billows and cells only, never the fine grain).
  let wa = noise(q0 * 0.3 + vec3<f32>(0.0, t * 0.03, 0.0));
  let wb = noise(q0 * 0.3 + vec3<f32>(0.53, 0.29 + t * 0.03, 0.71));
  let warp = vec3<f32>(wa.r, wa.g, wb.r) - vec3<f32>(0.45, 0.47, 0.45);
  let qa = q0 + warp * turb * 0.9 + vec3<f32>(0.0, 0.0, phase * 0.5);
  let qb = q0 + warp.zxy * turb * 0.9 + vec3<f32>(0.31, 0.17, phase * 0.5 - 0.5);
  let n = mix(noise(qa), noise(qb + vec3<f32>(0.37, 0.71, 0.13)), w);
  let fine = noise(q0 * 2.4 + warp * turb * 1.5);
  var billow = n.r * 0.6 + n.g * 0.4;
  // Fine grain bites into the billows' edges (lightly: strong grain reads
  // as hair, not as curls).
  billow -= (fine.r - 0.5) * 0.22 + (fine.b - 0.45) * 0.08;
  // The cover rises toward the core: dense middle, broken edge.
  let edge = pow(1.0 - s, 1.0 + erosion);
  let thr = mix(0.12, 0.78, edge);
  let width = mix(0.35, 0.07, erosion);
  m.density = smoothstep(thr, thr + width, billow) * smoothstep(0.0, 0.08, s);
  // A thinning tail has cooled: hot at the head, embers at the end.
  let cool = sh.y * max(1.0 - bitcast<f32>(v.kind.z), 0.0) * 0.75;
  m.heat = clamp(s * 1.25 - 0.18 - cool + (billow - 0.5) * 1.1 + (fine.g - 0.5) * 0.5, 0.0, 1.0);
  m.ridge = mix(n.a, fine.a, 0.35);
  return m;
}

// Burning gas by temperature 0..1: dark red crust, orange, yellow, white.
fn fire_color(t: f32) -> vec3<f32> {
  let c0 = vec3<f32>(0.25, 0.015, 0.0);
  let c1 = vec3<f32>(1.0, 0.22, 0.02);
  let c2 = vec3<f32>(1.0, 0.55, 0.12);
  let c3 = vec3<f32>(1.0, 0.86, 0.55);
  let c4 = vec3<f32>(1.0, 0.97, 0.9);
  if (t < 0.3) { return mix(c0, c1, t / 0.3); }
  if (t < 0.55) { return mix(c1, c2, (t - 0.3) / 0.25); }
  if (t < 0.8) { return mix(c2, c3, (t - 0.55) / 0.25); }
  return mix(c3, c4, (t - 0.8) / 0.2);
}
fn phase_hg(cos_t: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5));
}

struct FxOut { @location(0) color: vec4<f32>, @location(1) reactive: vec4<f32> };

@fragment fn fs_volume(in: BoxOut) -> FxOut {
  let v = vols[in.id];
  let look = v.kind.x;
  let rd = normalize(in.world - view.eye);
  let f = frame_of(v);
  let hit = ray_box(v, f, view.eye, rd);
  let t0 = max(hit.x, 0.0);
  let t1 = min(hit.y, scene_distance(in.clip, rd));
  if (t1 <= t0) { discard; }
  let r = v.center_radius.w;
  var steps = 40;
  if (look == 0u) { steps = 56; }
  let dt = (t1 - t0) / f32(steps);
  let jitter = ign(in.clip.xy + vec2<f32>(view.frame * 5.588238, view.frame * 3.1));
  // Optical depth: a density-1 medium blocks about 98% across its radius.
  let sigma_scale = v.color_density.a * 7.0 / r;
  let tint = v.color_density.rgb;
  let heat = v.flow_heat.w;
  let sun_dir = normalize(u.light_dir);
  let sun = (1.0 - u.ambient) * u.light_color;
  let sky = u.ambient * (u.sky_up * 0.6 + u.sky_down * 0.4);
  let cos_t = dot(rd, sun_dir);
  // Lamps at both ends of a capsule, blended along it: a long trail is
  // lit by the fire at its head, not evenly.
  let ends = v.axis_half.xyz * v.axis_half.w;
  let soft = r * r + 0.04;
  let lamps_head = lamp_scatter(v.center_radius.xyz + ends, soft);
  let lamps_tail = lamp_scatter(v.center_radius.xyz - ends, soft);
  var trans = 1.0;
  var light = vec3<f32>(0.0);
  for (var i = 0; i < steps; i++) {
    let t = t0 + (f32(i) + jitter) * dt;
    let p = view.eye + rd * t;
    let m = medium(v, p, look, false);
    if (m.density <= 0.001) { continue; }
    let lamps = mix(lamps_head, lamps_tail, m.tail);
    var sigma_t = m.density * sigma_scale;
    var emit = vec3<f32>(0.0);
    var scatter = vec3<f32>(0.0);
    if (look == 0u) {
      // Fire: the outer billows of hot gas are what you see, each glowing
      // by its temperature (hot crevices, cooler crust); where the gas has
      // cooled it turns to soot that blocks light.
      let temp = m.heat;
      let soot = 1.0 - smoothstep(0.1, 0.42, temp);
      sigma_t *= mix(0.55, 1.2, soot);
      scatter = fire_color(temp) * tint * (temp * temp * heat)
        + vec3<f32>(0.03, 0.025, 0.02) * (sky + lamps * 0.5) * soot;
    } else if (look == 3u) {
      // Glow: light only, a soft body with bright filaments.
      let fil = smoothstep(0.62, 0.95, m.ridge);
      emit = tint * heat * m.density * (0.12 + 1.8 * fil) * (0.7 / r);
      sigma_t = 0.0;
    } else {
      // Smoke, mist and frost: lit by sun (one shadow step toward it),
      // sky and nearby lamps.
      let s1 = medium(v, p + sun_dir * r * 0.12, look, true).density;
      let s2 = medium(v, p + sun_dir * r * 0.35, look, true).density;
      let s3 = medium(v, p + sun_dir * r * 0.8, look, true).density;
      let sun_vis = exp(-(s1 * 0.12 + s2 * 0.23 + s3 * 0.45) * sigma_scale * r * 1.2);
      var albedo = tint;
      var g = 0.25;
      if (look == 2u) { albedo = vec3<f32>(0.05, 0.045, 0.06); g = 0.1; }
      if (look == 4u) { g = 0.45; }
      let powder = 1.0 - exp(-m.density * 2.0);
      // Lamps (a fireball at the head of a trail, fire inside an impact
      // cloud) light the side facing them; the medium shadows the rest.
      let lamp_at = v.center_radius.xyz + ends * (1.0 - 2.0 * m.tail);
      let to_lamp = lamp_at - p;
      let lamp_d = length(to_lamp);
      var lamp_vis = 1.0;
      if (lamp_d > r * 0.1) {
        let ld = to_lamp / lamp_d;
        let reach = min(lamp_d, r * 1.5);
        let l1 = medium(v, p + ld * reach * 0.25, look, true).density;
        let l2 = medium(v, p + ld * reach * 0.7, look, true).density;
        lamp_vis = exp(-(l1 * 0.3 + l2 * 0.5) * sigma_scale * reach * 1.5);
      }
      scatter = albedo * (sun * phase_hg(cos_t, g) * 4.0 * sun_vis * powder + sky + lamps * lamp_vis * powder);
      // Light caught on the thinning filaments of a dense roll.
      if (v.extra.w > 0.0 && look != 2u) {
        let sheen = smoothstep(0.48, 0.90, m.ridge) * (1.0 - 0.55 * powder);
        scatter *= 0.58 + 3.2 * sheen;
      }
      if (look == 2u) {
        let fil = smoothstep(0.8, 0.97, m.ridge);
        emit = tint * heat * fil * m.density * (0.8 / r);
        sigma_t *= 1.4;
      }
    }
    let step_trans = exp(-sigma_t * dt);
    // Energy-conserving scattering over the step, plus emission.
    if (sigma_t > 1e-5) {
      light += trans * scatter * (1.0 - step_trans);
    }
    light += trans * emit * dt;
    trans *= step_trans;
    if (trans < 0.01) { break; }
  }
  let opacity = v.params.w;
  let alpha = (1.0 - trans) * opacity;
  let centre = v.center_radius.xyz;
  let hz = haze_share(centre);
  let hazed = mix(light, u.haze_color * (1.0 - trans), hz * 0.8);
  let rgb = mix(hazed, banks_colour() * (1.0 - trans), banks_hide(centre)) * opacity;
  // Emissive volumes cover little but still move: mark their glow too.
  // Only moving volumes: a still one keeps the TAA history, which also
  // smooths the ray-march noise.
  let glow = clamp(dot(light, vec3<f32>(0.3, 0.5, 0.2)) * 0.5, 0.0, 1.0);
  let moving = smoothstep(0.02, 0.2, bitcast<f32>(v.kind.w));
  return FxOut(vec4<f32>(rgb, alpha), vec4<f32>(max(alpha, glow) * opacity * moving, 0.0, 0.0, 0.0));
}

@fragment fn fs_shimmer(in: BoxOut) -> FxOut {
  let v = vols[in.id];
  let rd = normalize(in.world - view.eye);
  let f = frame_of(v);
  let hit = ray_box(v, f, view.eye, rd);
  let t0 = max(hit.x, 0.0);
  let behind = scene_distance(in.clip, rd);
  let t1 = min(hit.y, behind);
  if (t1 <= t0) { discard; }
  // How much shimmering air the ray crosses.
  var cover = 0.0;
  for (var i = 0; i < 8; i++) {
    let p = view.eye + rd * mix(t0, t1, (f32(i) + 0.5) / 8.0);
    cover += max(shape(v, p).x, 0.0);
  }
  cover = clamp(cover / 8.0 * 2.5, 0.0, 1.0);
  if (cover <= 0.002) { discard; }
  let mid = view.eye + rd * (t0 + t1) * 0.5;
  var n: vec2<f32>;
  if (v.extra.w > 0.0) {
    let st = stream(mid - v.center_radius.xyz, v.flow_heat.xyz, v.extra.w, v.kind.y);
    n = current(st, 1.0, vec3<f32>(0.0)).gb - current(st, 1.9, vec3<f32>(0.5, 0.2, 0.7)).br;
  } else {
    let scale = v.params.x / (8.0 * v.center_radius.w);
    let q = (mid - v.center_radius.xyz) * scale - v.flow_heat.xyz * scale * view.time
      + seed_offset(v.kind.y);
    n = noise(q).gb - noise(q * 1.9 + vec3<f32>(0.5, 0.2, 0.7)).br;
  }
  let dist = max(distance(view.eye, v.center_radius.xyz), 0.5);
  let bend = n * v.flow_heat.w * cover * 0.06 * v.center_radius.w / dist;
  let uv = in.clip.xy / view.size;
  let rgb = textureSampleLevel(scene_copy, scene_samp, clamp(uv + bend, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
  return FxOut(vec4<f32>(rgb, 1.0), vec4<f32>(cover, 0.0, 0.0, 0.0));
}

// ---- Local fog (crate::LocalFog) ----
// Marched at half size: see render/fog_half.rs.
@group(2) @binding(0) var half_depth: texture_2d<f32>;

// A row: centre + yaw, half size + edge, colour + density, wind + falloff,
// (patch size, patchiness, forward, opacity), (kind, seed, shape, 0), glow.

// World offset `o` into the fog's own (unturned) frame, and back.
fn fog_to_local(v: Vol, o: vec3<f32>) -> vec3<f32> {
  let s = sin(v.center_radius.w);
  let c = cos(v.center_radius.w);
  return vec3<f32>(o.x * c - o.z * s, o.y, o.x * s + o.z * c);
}
fn fog_to_world(v: Vol, q: vec3<f32>) -> vec3<f32> {
  let s = sin(v.center_radius.w);
  let c = cos(v.center_radius.w);
  return vec3<f32>(q.x * c + q.z * s, q.y, -q.x * s + q.z * c);
}
@vertex fn vs_fog(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BoxOut {
  let v = vols[ii];
  let p = v.center_radius.xyz + fog_to_world(v, BOX_V[BOX_I[vi]] * v.axis_half.xyz * 1.02);
  var o: BoxOut;
  o.clip = on_screen(vec4<f32>(p, 1.0));
  o.world = p;
  o.id = ii;
  return o;
}
// Entry and exit of a ray (local frame) through the box or ellipsoid.
fn fog_hit(v: Vol, lo: vec3<f32>, ld: vec3<f32>) -> vec2<f32> {
  let half = v.axis_half.xyz;
  if (v.kind.z == 1u) {
    // A unit sphere in the box's scaled frame; t is the same along both.
    let o = lo / half;
    let d = ld / half;
    let a = dot(d, d);
    let b = dot(o, d);
    let c = dot(o, o) - 1.0;
    let disc = b * b - a * c;
    if (disc <= 0.0) { return vec2<f32>(1.0, 0.0); }
    let r = sqrt(disc);
    return vec2<f32>((-b - r) / a, (-b + r) / a);
  }
  let inv = 1.0 / select(ld, vec3<f32>(1e-6), abs(ld) < vec3<f32>(1e-6));
  let t0 = (-half - lo) * inv;
  let t1 = (half - lo) * inv;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}
// Fog density (light lost per metre) at local `q`, world `p`. The bottom
// face is hard (the fog lies on the ground or floor under it); the sides
// and the top fade in over the edge. This is the fog without its patches.
fn fog_even(v: Vol, q: vec3<f32>) -> f32 {
  let half = v.axis_half.xyz;
  let edge = max(v.axis_half.w, 1e-3);
  var fade = 1.0;
  if (v.kind.z == 1u) {
    let r = length(q / half);
    if (r >= 1.0) { return 0.0; }
    fade = smoothstep(0.0, edge, (1.0 - r) * min(half.x, min(half.y, half.z)));
  } else {
    let d = half - abs(q);
    if (min(d.x, min(d.y, d.z)) <= 0.0) { return 0.0; }
    fade = smoothstep(0.0, edge, min(d.x, d.z)) * smoothstep(0.0, min(edge, half.y), half.y - q.y);
  }
  var dens = v.color_density.a * fade;
  let fall = v.flow_heat.w;
  if (fall > 0.0) {
    dens *= exp(-(q.y + half.y) / fall);
  } else if (fall < 0.0) {
    dens *= exp((half.y - q.y) / fall);
  }
  return dens;
}
// Its banks' clear, lane, height and foot (see fog_raw).
fn banks_of(v: Vol) -> vec4<f32> {
  let k = v.kind.w;
  return vec4<f32>(f32(k & 63u) / 63.0, f32((k >> 6u) & 63u) / 63.0, f32((k >> 12u) & 1023u) * 0.5, f32(k >> 22u) * 0.5);
}
fn fog_density(v: Vol, q: vec3<f32>, p: vec3<f32>, bank_noise: f32) -> f32 {
  var dens = fog_even(v, q);
  let patchy = v.params.y;
  if (v.extra.w > 0.0 && patchy <= 0.0) {
    return dens * fog_banks(banks_of(v), bank_noise, q.y + v.axis_half.y, 0.0);
  }
  if (patchy > 0.0 && dens > 1e-5) {
    // Patches wider than tall, drifting with the wind; the noise tile
    // holds four billows, so a tile is four patches across.
    var b = (p - v.flow_heat.xyz) / (4.0 * v.params.x);
    b.y *= 1.8;
    b += seed_offset(v.kind.y);
    let n0 = noise(b);
    let n1 = noise(b * 2.7 + vec3<f32>(0.31, 0.57, 0.13) + vec3<f32>(0.0, view.time * 0.004, 0.0));
    let n = n0.r * 0.7 + n1.g * 0.3;
    let cover = smoothstep(0.18, 0.7, n) * 1.6;
    dens *= mix(1.0, cover, patchy);
    if (v.extra.w > 0.0) {
      dens *= fog_banks(banks_of(v), bank_noise, q.y + v.axis_half.y, (n - 0.45) * 2.0 * patchy);
    }
  }
  return dens;
}
// The sun through the shadow cascades at a point `d` metres along the view
// ray (one filtered tap: the march's jitter and TAA smooth the rest), and
// the hills' shadow.
fn fog_sun_visibility(p: vec3<f32>, d: f32) -> f32 {
  var vis = 1.0;
  if ((shadow.flags & 1u) != 0u) {
    let ends = shadow.cascade_end;
    let last = select(2, 3, ends.w > ends.z);
    if (d < ends[last]) {
      var layer = last;
      if (d < ends.x) { layer = 0; } else if (d < ends.y) { layer = 1; } else if (d < ends.z) { layer = 2; }
      shadow_seen = true;
      let clip = on_cascade(layer, p);
      shadow_seen = false;
      let ndc = clip.xyz / max(clip.w, 1e-6);
      let uv = vec2<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
      if (all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) && ndc.z >= 0.0 && ndc.z <= 1.0) {
        vis = textureSampleCompareLevel(shadow_map, shadow_samp, uv, layer, ndc.z);
      }
    }
  }
  if ((shadow.flags & 8u) != 0u) {
    // The hills' shadow: full shade in the medium (height_visibility keeps
    // some sun for surfaces, which have the sky's bounce on top).
    vis = min(vis, (height_visibility(p) - 0.42) / 0.58);
  }
  // Mist and dust go dark under passing clouds.
  return vis * cloud_light(p);
}
// Lamplight reaching a point in the fog, toward the eye along `rd`:
// each lamp through its phase and its shadow (one tap).
fn fog_lamps(p: vec3<f32>, rd: vec3<f32>, g: f32) -> vec3<f32> {
  if (shadow.lamp_origin0.w < 0.5) { return vec3<f32>(0.0); }
  let cell = lamp_cell(p);
  if (cell == 0xffffffffu) { return vec3<f32>(0.0); }
  let head = lamp_cells[cell];
  let count = min(head & 255u, 8u);
  let offset = head >> 8u;
  var sum = vec3<f32>(0.0);
  for (var i = 0u; i < count; i++) {
    let lamp = lamps[lamp_cells[offset + i]];
    let falloff = lamp_falloff(lamp, p, 0.05);
    var a = falloff.w;
    if (a <= 1e-4) { continue; }
    if (lamp.color.w >= 0.0) {
      a *= lamp_visibility_tap(i32(lamp.color.w), lamp.extra.y > 0.5, lamp.pos_range.xyz, p);
    }
    sum += lamp.color.rgb * a * fog_phase(dot(rd, falloff.xyz), g);
  }
  return sum * PI;
}
// Forward-scattering lobe with a little back light, so fog lit from behind
// the viewer does not go dead.
fn fog_phase(cos_t: f32, g: f32) -> f32 {
  return phase_hg(cos_t, g) * 0.8 + phase_hg(cos_t, -0.3) * 0.2;
}
// Light from all round at `p`: the probes' (up and down) where they reach,
// otherwise the sky's.
fn fog_ambient(p: vec3<f32>, sky: vec3<f32>) -> vec3<f32> {
  if (u.gi_strength <= 0.0) { return sky; }
  let up = gi_irradiance(p, vec3<f32>(0.0, 1.0, 0.0));
  if (up.a <= 0.0) { return sky; }
  let down = gi_irradiance(p, vec3<f32>(0.0, -1.0, 0.0));
  return mix(sky, up.rgb * 0.6 + down.rgb * 0.4, up.a * clamp(u.gi_strength, 0.0, 1.0));
}

@fragment fn fs_fog(in: BoxOut) -> @location(0) vec4<f32> {
  let v = vols[in.id];
  let rd = normalize(in.world - view.eye);
  let lo = fog_to_local(v, view.eye - v.center_radius.xyz);
  let ld = fog_to_local(v, rd);
  let hit = fog_hit(v, lo, ld);
  let t0 = max(hit.x, 0.0);
  let d = textureLoad(half_depth, vec2<i32>(in.clip.xy), 0).r;
  let t1 = min(hit.y, depth_distance(in.clip.xy * 2.0, d, rd));
  if (t1 <= t0) { discard; }
  let len = t1 - t0;
  // About a step a metre up close, at most 32 (long rays take longer
  // steps; the jitter and TAA hide them).
  let steps = clamp(i32(ceil(len)), 6, 32);
  // Through wide banks the steps grow with the distance: short ones where a
  // wisp is near.
  let wide = v.extra.w > 0.0;
  var bank_noise = 0.0;
  let jitter = ign(in.clip.xy + vec2<f32>(view.frame * 5.588238, view.frame * 3.1));
  let albedo = v.color_density.rgb;
  let g = v.params.z;
  let sun_dir = normalize(u.light_dir);
  let qs = fog_to_local(v, sun_dir);
  let thin = v.color_density.a < 0.02;
  let sun = (1.0 - u.ambient) * u.light_color * fog_phase(dot(rd, sun_dir), g) * PI;
  let sky = u.ambient * (u.sky_up * 0.6 + u.sky_down * 0.4);
  let white = banks_white();
  let glow = v.extra.rgb;
  // Sky and bounce from the light probes where there are any (rooms,
  // ruins), otherwise the open sky: taken at two points along the ray and
  // blended (the probes are metres apart; per step it would cost more than
  // the rest of the march).
  // Wide banks stand in the open, higher than the probes: the sky's alone.
  var amb_near = banks_sky();
  var amb_far = amb_near;
  if (!wide) {
    amb_near = fog_ambient(view.eye + rd * mix(t0, t1, 0.15), sky);
    amb_far = fog_ambient(view.eye + rd * mix(t0, t1, 0.85), sky);
  }
  var trans = 1.0;
  var light = vec3<f32>(0.0);
  var depth_sum = 0.0;
  var weight = 0.0;
  for (var i = 0; i < steps; i++) {
    var begin = f32(i) / f32(steps);
    var end = f32(i + 1) / f32(steps);
    if (wide) {
      begin = begin * mix(0.25, 1.0, begin);
      end = end * mix(0.25, 1.0, end);
    }
    let dt = (end - begin) * len;
    let t = t0 + begin * len + jitter * dt;
    let p = view.eye + rd * t;
    let q = lo + ld * t;
    if (wide) { bank_noise = fog_bank_noise(p.xz, v.flow_heat.xz, v.extra.w, v.kind.y); }
    let sigma = fog_density(v, q, p, bank_noise);
    if (sigma <= 1e-5) { continue; }
    // The fog's own shade toward the sun: two looks up the sun's ray.
    // A thin haze hardly shades itself: there its patches don't count.
    var s1: f32;
    var s2: f32;
    if (thin) {
      s1 = fog_even(v, q + qs * 1.5);
      s2 = fog_even(v, q + qs * 5.0);
    } else {
      s1 = fog_density(v, q + qs * 1.5, p + sun_dir * 1.5, bank_noise);
      s2 = fog_density(v, q + qs * 5.0, p + sun_dir * 5.0, bank_noise);
    }
    let self_shade = exp(-(s1 * 2.0 + s2 * 4.5));
    let sunlit = fog_sun_visibility(p, t);
    let vis = sunlit * self_shade;
    let amb = mix(amb_near, amb_far, f32(i) / f32(steps));
    var lit = sun * vis;
    if (wide) {
      lit += white * sunlit * sqrt(self_shade);
    }
    let scatter = albedo * (lit + amb + fog_lamps(p, rd, g)) + glow;
    let step_trans = exp(-sigma * dt);
    let took = trans * (1.0 - step_trans);
    light += scatter * took;
    depth_sum += t * took;
    weight += took;
    trans *= step_trans;
    if (trans < 0.01) { break; }
  }
  let opacity = v.params.w;
  let alpha = (1.0 - trans) * opacity;
  if (alpha <= 1e-4) { discard; }
  // Haze and air in front of the fog, at the depth where most of it is.
  let mid = view.eye + rd * (depth_sum / max(weight, 1e-5));
  let col = through_haze(light / max(1.0 - trans, 1e-4), mid);
  return vec4<f32>(hdr_safe(col) * alpha, alpha);
}
"#;

const LIQUID_WGSL: &str = r#"
// ---- Liquid shapes (crate::FxLiquid) ----
// A header row: box centre + blend, box half size + ripple, linear colour
// + refraction, flow + foam, absorption + opacity, (first blob, blobs,
// seed, detail bits), glow. A blob row: a + ra, b + rb.

@vertex fn vs_liquid(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BoxOut {
  let v = vols[ii];
  let p = v.center_radius.xyz + BOX_V[BOX_I[vi]] * v.axis_half.xyz * 1.02;
  var o: BoxOut;
  o.clip = on_screen(vec4<f32>(p, 1.0));
  o.world = p;
  o.id = ii;
  return o;
}

fn liquid_smin(a: f32, b: f32, k: f32) -> f32 {
  if (k <= 0.0) { return min(a, b); }
  let h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}
// Distance to a capsule from a (radius ra) to b (radius rb).
fn liquid_blob(p: vec3<f32>, b: Vol) -> f32 {
  let pa = p - b.center_radius.xyz;
  let ba = b.axis_half.xyz - b.center_radius.xyz;
  let len2 = dot(ba, ba);
  var h = 0.0;
  if (len2 > 1e-8) { h = clamp(dot(pa, ba) / len2, 0.0, 1.0); }
  return length(pa - ba * h) - mix(b.center_radius.w, b.axis_half.w, h);
}
// The body without its ripples.
fn liquid_core(v: Vol, p: vec3<f32>) -> f32 {
  var d = 1e9;
  let first = v.kind.x;
  for (var i = 0u; i < v.kind.y; i++) {
    d = liquid_smin(d, liquid_blob(p, vols[first + i]), v.center_radius.w);
  }
  return d;
}
// Flowing ripples on the skin: two noise layers streaming with the flow
// and cross-faded, so the water runs over the body instead of sliding.
fn liquid_ripple(v: Vol, p: vec3<f32>) -> f32 {
  let size = max(max(v.axis_half.x, v.axis_half.z), 0.2);
  if (v.extra.w > 0.0) {
    let anchor = vols[v.kind.x].center_radius.xyz;
    let st = stream(p - anchor, v.flow_heat.xyz, v.extra.w, v.kind.z);
    let swell = current(st, 0.72, vec3<f32>(0.0));
    let chop = current(st, max(1.0, bitcast<f32>(v.kind.w) * 0.25), (swell.gbr - vec3<f32>(0.5)) * 0.22);
    return (swell.r - 0.4) * 0.92 + (swell.g - 0.5) * 0.56 + (chop.g - 0.5) * 0.29;
  }
  let scale = bitcast<f32>(v.kind.w) / (4.0 * size);
  let off = seed_offset(v.kind.z);
  let flow = v.flow_heat.xyz * scale;
  // Ripples are drawn out along the flow: water running over the body
  // shows as streaks, not as round bumps.
  let speed = length(flow);
  var q = p * scale + off;
  if (speed > 1e-4) {
    let f = flow / speed;
    q -= f * dot(q, f) * 0.6;
  }
  // Two layers, each streaming for four seconds then starting over,
  // cross-faded so neither restart shows, plus a slow drift of the whole
  // field so no stretch of the skin ever repeats.
  let drift = vec3<f32>(sin(view.time * 0.071), cos(view.time * 0.053), sin(view.time * 0.037)) * 0.6;
  let p0 = fract(view.time * 0.25);
  let p1 = fract(view.time * 0.25 + 0.5);
  let a = noise(q + drift - flow * p0 * 4.0);
  let b = noise(q * 1.07 + drift + vec3<f32>(0.41, 0.23, 0.67) - flow * p1 * 4.0);
  let n = mix(a, b, abs(p0 * 2.0 - 1.0));
  let fine = noise(q * 2.6 - flow * view.time * 2.2 + drift.zxy);
  return (n.r * 0.7 + n.g * 0.3 - 0.5) * 2.0 + (fine.r - 0.5) * 0.35;
}
fn liquid_sdf(v: Vol, p: vec3<f32>) -> f32 {
  let d = liquid_core(v, p);
  // Ripples only near the skin: far inside or outside, the plain body.
  if (abs(d) > v.axis_half.w * 4.0 + 0.05) { return d; }
  return d - v.axis_half.w * liquid_ripple(v, p);
}
fn liquid_normal(v: Vol, p: vec3<f32>, e: f32) -> vec3<f32> {
  let k = vec2<f32>(1.0, -1.0);
  return normalize(
    k.xyy * liquid_sdf(v, p + k.xyy * e) + k.yyx * liquid_sdf(v, p + k.yyx * e)
    + k.yxy * liquid_sdf(v, p + k.yxy * e) + k.xxx * liquid_sdf(v, p + k.xxx * e));
}
fn liquid_box(v: Vol, ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
  let o = ro - v.center_radius.xyz;
  let inv = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
  let t0 = (-v.axis_half.xyz - o) * inv;
  let t1 = (v.axis_half.xyz - o) * inv;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}
fn liquid_light() -> SceneLight {
  var light: SceneLight;
  light.dir = normalize(u.light_dir);
  light.color = u.light_color;
  light.ambient = u.ambient;
  light.sky_up = u.sky_up;
  light.sky_horizon = u.sky_horizon;
  light.sky_down = u.sky_down;
  light.sky_side = u.sky_side.rgb;
  light.env_strength = u.env_strength;
  light.ao = 1.0;
  light.gi = vec4<f32>(0.0);
  return light;
}
fn liquid_screen(p: vec3<f32>) -> vec2<f32> {
  let c = u.view_proj * vec4<f32>(p, 1.0);
  let ndc = c.xy / max(c.w, 1e-4);
  return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

@fragment fn fs_liquid(in: BoxOut) -> FxOut {
  let v = vols[in.id];
  let rd = normalize(in.world - view.eye);
  let hit = liquid_box(v, view.eye, rd);
  let behind = scene_distance(in.clip, rd);
  let t0 = max(hit.x, 0.0);
  let t1 = min(hit.y, behind);
  if (t1 <= t0) { discard; }
  // March to the skin. Ripples make the distance a little too hopeful,
  // so steps are short; a ray that grazes the skin without crossing it
  // still counts (no pinholes at the silhouette).
  var t = t0;
  var found = false;
  var best_d = 1e9;
  var best_t = t0;
  for (var i = 0; i < 96; i++) {
    let p = view.eye + rd * t;
    let d = liquid_sdf(v, p);
    if (d < best_d) { best_d = d; best_t = t; }
    if (d < 0.0008 + t * 0.0006) { found = true; break; }
    t += max(d * 0.6, 0.002);
    if (t > t1) { break; }
  }
  if (!found) {
    if (best_d > 0.004 + best_t * 0.0015) { discard; }
    t = best_t;
  }
  let p = view.eye + rd * t;
  let pix = max(t * 0.0015, 0.004);
  var n = liquid_normal(v, p, pix);
  if (!(dot(n, n) > 0.5)) { n = -rd; }
  // Sub-pixel ripples live in the normal only. Fade them over a pixel
  // footprint so the distant surface does not glitter. Use the first
  // blob as a moving origin, independent of the changing bounding box.
  var froth = 0.0;
  var vein = 0.0;
  var rough = 0.0;
  if (v.extra.w > 0.0) {
    let anchor = vols[v.kind.x].center_radius.xyz;
    let st = stream(p - anchor, v.flow_heat.xyz, v.extra.w, v.kind.z);
    let wave = current(st, 1.0, vec3<f32>(0.0));
    let warp = (wave.gbr - vec3<f32>(0.5, 0.5, 0.4)) * 0.29;
    let chop = current(st, 2.8, warp);
    let fine = current(st, 6.7, warp.yzx * 1.6);
    let resolved = smoothstep(2.0, 12.0, v.extra.w / pix);
    let slope = vec3<f32>(wave.gb - vec2<f32>(0.5), wave.r - 0.4) +
                (chop.gbr - vec3<f32>(0.5, 0.5, 0.4)) * resolved * 0.56;
    rough = min(1.0, 8.0 * v.axis_half.w / max(0.001, v.extra.w));
    n = normalize(n + (slope - n * dot(slope, n)) * rough);
    vein = smoothstep(0.47, 0.94, mix(wave.a, chop.a, 0.35)) * (0.3 + 0.7 * resolved);
    froth = (wave.g * 0.29 + chop.g * 0.38 + mix(0.55, fine.a, resolved) * 0.18 + vein * 0.15);
  }
  let vdir = -rd;
  let nv = max(dot(n, vdir), 0.0);
  let light = liquid_light();
  let sun_dir = light.dir;
  // Through the body: bend the ray in, march to where it leaves.
  let ior = 1.0 / mix(1.0, 1.333, clamp(v.color_density.w, 0.0, 1.0));
  var r_in = refract(rd, n, ior);
  if (dot(r_in, r_in) < 1e-4) { r_in = rd; }
  var s = 0.02;
  for (var i = 0; i < 24; i++) {
    let d = -liquid_core(v, p + r_in * s);
    if (d < 0.004) { break; }
    s += max(d * 0.9, 0.01);
  }
  let thick = max(s, 0.02);
  // The scene behind, seen bent through the water (only what lies behind
  // the skin: nearer things keep the straight view).
  let exit_p = p + r_in * thick;
  let bent_p = exit_p + r_in * min(behind - t, 2.0) * 0.5;
  var uv = liquid_screen(bent_p);
  let straight_uv = in.clip.xy / view.size;
  uv = mix(straight_uv, uv, clamp(v.color_density.w, 0.0, 1.5));
  uv = clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));
  let d_bent = scene_distance(vec4<f32>(uv * view.size, 0.0, 1.0), rd);
  if (d_bent < t) { uv = straight_uv; }
  let behind_rgb = textureSampleLevel(scene_copy, scene_samp, uv, 0.0).rgb;
  // Beer-Lambert absorption over the path inside, and the light scattered
  // back toward the eye on the way (the water's own colour).
  let absorb = v.params.xyz;
  let trans = exp(-absorb * thick);
  let sun_vis = sun_visibility_tap(p, n, u.eye);
  let sun = light.color * (1.0 - light.ambient) * sun_vis;
  let sky = sky_irradiance(vec3<f32>(0.0, 1.0, 0.0), light) * light.ambient;
  let lamps = lamp_scatter(p, 0.1);
  let inner = v.color_density.rgb * (sun * 0.6 + sky * 1.4 + lamps * 0.6);
  let mean_a = max(dot(absorb, vec3<f32>(0.333)), 0.05);
  var body = behind_rgb * trans + inner * (1.0 - trans) * 0.8 / (1.0 + mean_a * 0.2);
  // Light from inside (magic water, a glowing slime): stronger where thick.
  body += v.extra.rgb * (1.0 - exp(-thick * 2.0));
  // The skin mirrors the sky and the sun.
  let refl_dir = reflect(rd, n);
  let refl = sky_radiance(refl_dir, 0.08, light) * light.ambient * 1.6;
  let fresnel = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
  let h = safe_half(sun_dir, vdir);
  let nh = max(dot(n, h), 0.0);
  let a2 = 0.004;
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let ggx = a2 / (3.14159 * dd * dd);
  let nl = max(dot(n, sun_dir), 0.0);
  let spec = sun * ggx * fresnel * nl * 0.9;
  var col = mix(body, refl, fresnel) + spec;
  // White water: lace that streams with the flow, thickest where the body
  // is thin and fast (edges, spray, the churning base).
  let size = max(max(v.axis_half.x, v.axis_half.z), 0.2);
  let thin = 1.0 - smoothstep(0.08, 0.5, thick);
  let base = 1.0 - smoothstep(0.0, 0.45, p.y - (v.center_radius.y - v.axis_half.y));
  // Rims: where the skin turns away, the water is thin and breaking.
  let rim = pow(1.0 - nv, 3.0);
  var whitewater = 0.0;
  if (v.extra.w == 0.0) {
    // Foam streaks drawn out along the flow, a few to the metre.
    var fq = p * bitcast<f32>(v.kind.w) * 0.3 / size + seed_offset(v.kind.z);
    let fl = length(v.flow_heat.xyz);
    if (fl > 1e-4) {
      let f = v.flow_heat.xyz / fl;
      fq -= f * dot(fq, f) * 0.7;
    }
    fq -= v.flow_heat.xyz * view.time * 0.3 / size;
    let lace = noise(fq).r * 0.6 + noise(fq * 2.3 + vec3<f32>(0.3, 0.1, 0.5)).r * 0.4;
    let churn = clamp(v.flow_heat.w * (0.1 + thin * 0.5 + base * 1.0 + rim * 0.7), 0.0, 1.0);
    let edge = mix(0.5, 0.18, churn);
    whitewater = smoothstep(edge, edge + 0.1, lace) * min(churn * 1.4, 1.0);
  } else {
    // Stretch thin highlights down the streams. Foam clumps in broken
    // crests and sheet edges, with occasional bubbles in the deep water.
    let glint = vein * rough * (0.08 + 0.65 * fresnel + 0.22 * thin);
    col += glint * (refl + sky * 0.8 + sun * nl * 0.28);
    let aeration = clamp((0.23 + thin * 0.64 + base * 0.75 + rim * 0.9) * v.flow_heat.w, 0.0, 1.0);
    let cutoff = 0.746 - 0.31 * aeration;
    whitewater = smoothstep(cutoff - 0.06, cutoff + 0.09, froth) * sqrt(aeration);
  }
  let foam_light = sun * (nl * 0.7 + 0.3) + sky_irradiance(n, light) * light.ambient + lamps;
  col = mix(col, foam_light * 1.15, clamp(whitewater, 0.0, 0.95));
  let alpha = v.params.w;
  let hz = haze_share(p);
  col = mix(mix(col, u.haze_color, hz * 0.8), banks_colour(), banks_hide(p));
  return FxOut(vec4<f32>(hdr_safe(col) * alpha, alpha), vec4<f32>(alpha, 0.0, 0.0, 0.0));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_flow_scales_cannot_reach_the_gpu() {
        let v = FxVolume::fire(Vec3::Y, 0.1);
        let l = FxLiquid::water().blob(crate::LiquidBlob::ball(Vec3::ZERO, 0.2));
        for bad in [f32::NAN, f32::INFINITY, -0.02] {
            assert!(v.flow_scale_m(bad).validate().is_err());
            assert!(l.clone().flow_scale_m(bad).validate().is_err());
        }
        assert_eq!(to_raw(&v).extra[3], 0.0);
        assert_eq!(liquid_raw(&l).unwrap().0.extra[3], 0.0);
        assert_eq!(to_raw(&v.flow_scale_m(0.13)).extra[3], 0.13);
        assert_eq!(liquid_raw(&l.flow_scale_m(0.14)).unwrap().0.extra[3], 0.14);
    }

    #[test]
    #[ignore = "full"]
    fn volumes_sort_far_to_near() {
        let a = to_raw(&FxVolume::fire((0.0, 0.0, 1.0), 1.0));
        let b = to_raw(&FxVolume::fire((0.0, 0.0, 9.0), 1.0));
        let s = sorted(&[a, b], Vec3::ZERO);
        assert_eq!(s[0].center_radius[2], 9.0);
    }

    // Over budget: 20 to 50 ms; a shader that does not build stops every game that draws with it.
    #[test]
    fn the_volume_shaders_validate() {
        for depth in ["texture_depth_2d", "texture_depth_multisampled_2d"] {
            crate::render::assert_valid_wgsl(&render_source(depth));
        }
        crate::render::assert_valid_wgsl(BAKE_WGSL);
        for depth in ["texture_depth_2d", "texture_depth_multisampled_2d"] {
            let body_src = format!(
                "{}{BODY_WGSL}",
                super::super::pipeline::scene_shader_prefix()
            )
            .replace("DEPTH_TYPE", depth);
            crate::render::assert_valid_wgsl(&body_src);
        }
    }
}
