//! Draws [`crate::water::Water`]: the simulated surface, the water body seen
//! through it, and the view from under water.
//!
//! Runs after the world pass, on the resolved HDR scene:
//! 1. The scene colour is copied (refraction reads it) and the scene depth is
//!    resolved into a single-sample depth buffer plus a readable copy.
//! 2. Every wet cell (and each dry cell beside one) is an instanced quad. Its
//!    corners take the mean surface of the cells that meet there and are
//!    joined by water, so a body of water is one continuous sheet and dry
//!    quads carry it into the bank: the shoreline is exactly where the water
//!    plane cuts the ground. Shading is physical: Beer-Lambert absorption and
//!    single scattering along the real path length through the water,
//!    Fresnel between screen-space reflections (sky as fallback) and the
//!    refracted scene, GGX sun glint, flow-advected ripples, foam from
//!    breaking fronts, fast flow and shores, and caustics on lit beds.
//! 3. With the eye under water, a full-screen pass fogs everything by the
//!    distance travelled through water, per pixel, so a camera half in and
//!    half out shows both sides of the waterline.

mod surf;
mod visibility;
use super::globe_gpu::OPEN_SEA_WGSL;
use super::postprocess::HDR_FORMAT;
use crate::fast_map::HashMap;
use crate::voxel_terrain::{FarTileKey, FarTiles};
use crate::water::{StillWater, StillWaterId, Water, SURF_WGSL};
use glam::{Mat4, Vec3};
use std::sync::Arc;

const WATER_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const DEPTH_COPY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inv_view_proj: [[f32; 4]; 4],
    /// min x, min z, cell size, cells along x.
    region: [f32; 4],
    /// absorption rgb, roughness.
    absorption: [f32; 4],
    /// scatter rgb, ripples.
    scatter: [f32; 4],
    /// ripple length, refraction, foam, caustics.
    look: [f32; 4],
    /// width, height, 1/width, 1/height.
    screen: [f32; 4],
    /// surface height above the eye, eye under water (0/1), time, wind.
    eye_water: [f32; 4],
    /// Open sea: level, sea time, mean depth, 1 if there is a sea.
    sea: [f32; 4],
    /// Region max x, max z, simulation time, reflection strength.
    region_max: [f32; 4],
    /// Swell trains: height (ramped), period, direction degrees, 0.
    swell: [[f32; 4]; SWELLS],
    /// Wind-sea direction, strength and vertical reach about the still level.
    ocean: [f32; 4],
    /// Surf: height in open water (ramped), period, size of the shore
    /// field's cells, 1 if there is surf.
    surf: [f32; 4],
    /// The shore field's corner (x, z), how far the picture reaches ahead of
    /// the eye (m, 0 without end; the draw fills it in), [`WaterSync::ends_m`].
    surf_grid: [f32; 4],
    /// Water above the sea's level: absorption rgb, 0; scatter rgb and, for
    /// all water, how strongly sunbeams show in it.
    inland_absorption: [f32; 4],
    inland_scatter: [f32; 4],
    /// [`WaterSync::planet_sea`], 1 if there is one.
    planet_sea: [f32; 4],
}

/// The same long waves drive the near grid and the outer rings. Bind their
/// shorter companions to the strongest train, independent of the moving grid.
fn ocean_band(sea: Option<&crate::water::Sea>, time: f32) -> [f32; 4] {
    let Some(sea) = sea else {
        return [0.; 4];
    };
    let trains = sea.swell.iter().take(SWELLS);
    let peak = trains
        .clone()
        .max_by(|a, b| a.height.abs().total_cmp(&b.height.abs()));
    let Some(peak) = peak else {
        return [0.; 4];
    };
    let (x, z) = peak.direction_deg.to_radians().sin_cos();
    let height = trains.map(|s| s.height.abs()).sum::<f32>();
    let strength = (height * sea.ramp(time) * 2.).clamp(0., 1.);
    let reach = 0.5 * height + 0.25;
    [
        x,
        z,
        strength,
        reach.max(1.6 * sea.surf.map_or(0., |s| s.height)),
    ]
}

/// How far a picture reaches ahead of the eye (m), from the inverse of its
/// view and projection; 0 when it has no end.
fn view_reach(from_ndc: Mat4) -> f32 {
    // Reversed depth: 1 is the near plane, 0 the far one.
    let ahead = from_ndc
        .project_point3(Vec3::Z)
        .distance(from_ndc.project_point3(Vec3::ZERO));
    if ahead.is_finite() {
        ahead
    } else {
        0.0
    }
}

/// Swell trains the far sea draws.
const SWELLS: usize = 4;
/// The far sea: rings around the region, segments per ring side.
const SEA_RINGS: u32 = 100;

/// What the sync phase gives the water: the frame's view of it, and the
/// other waters of the world that the pass draws too.
pub struct WaterSync<'a> {
    /// The frame's view without jitter: what is in sight.
    pub frustum: super::frustum::Frustum,
    /// The same of a second view this frame (a camera feed).
    pub second: Option<super::frustum::Frustum>,
    pub eye: Vec3,
    pub time: f32,
    pub wind: f32,
    /// The far tiles shown now: their lakes and rivers are drawn too.
    pub far: Option<&'a FarTiles>,
    /// Still water the game placed (pools in caves, cisterns).
    pub still: &'a [(StillWaterId, Arc<StillWater>)],
    /// How far from the eye a planet's own ground and sea take over
    /// ([`crate::globe`]): negative at once, 0 never.
    pub ends_m: f32,
    /// The colour of that planet's deep water, if there is one.
    pub planet_sea: Option<Vec3>,
}

/// What a frame of water drawing needs from the renderer.
pub struct WaterFrame<'a> {
    pub(super) late: Option<&'a super::late_draws::LateDraws>,
    /// Drawing the frame's second view, which comes first: what it sees.
    pub second: Option<super::frustum::Frustum>,
    pub scene_view: &'a wgpu::TextureView,
    pub scene_texture: &'a wgpu::Texture,
    pub scene_bind: &'a wgpu::BindGroup,
    pub view_proj: Mat4,
}

/// What the sync phase read of the water for one frame: all that the
/// passes need to know of it, so drawing never reads the water itself.
#[derive(Clone)]
struct Plan {
    /// The pass's parameters, but for the two that the draw fills in: the
    /// jittered view and the size of the scene's picture.
    params: Params,
    frustum: super::frustum::Frustum,
    on_gpu: bool,
    perimeter: usize,
    water_draws: u32,
    sand: u32,
    candidates: usize,
    waves: [f32; 4],
    region_visible: bool,
    sea_visible: bool,
    any_far_visible: bool,
    any_still_visible: bool,
    need_under: bool,
    /// How many patches of surf to draw, by kind.
    surf: surf::Counts,
    /// False: no water is in sight, the frame draws none.
    draws: bool,
}

impl Plan {
    /// A frame with water in the world and none of it in sight.
    fn nothing(frustum: super::frustum::Frustum) -> Self {
        Self {
            params: bytemuck::Zeroable::zeroed(),
            frustum,
            on_gpu: false,
            perimeter: 0,
            water_draws: 0,
            sand: 0,
            candidates: 0,
            waves: [0.; 4],
            region_visible: false,
            sea_visible: false,
            any_far_visible: false,
            any_still_visible: false,
            need_under: false,
            surf: surf::Counts::default(),
            draws: false,
        }
    }
}

struct Targets {
    scene: wgpu::TextureView,
    size: [u32; 2],
    refract: wgpu::Texture,
    refract_view: wgpu::TextureView,
    depth_copy_view: wgpu::TextureView,
    water_depth_view: wgpu::TextureView,
    resolve_bind: wgpu::BindGroup,
    under_bind: wgpu::BindGroup,
}

struct Buffers {
    state: wgpu::Buffer,
    corners: wgpu::Buffer,
    columns: wgpu::Buffer,
    draw: wgpu::Buffer,
    marks: wgpu::Buffer,
    /// GPU simulation only: wet ground cells, and the two indirect draws.
    ground: wgpu::Buffer,
    indirect: wgpu::Buffer,
    /// Per cell along the region's edge, the cell whose surface the far
    /// sea starts from (see `Water::render_edge_cells`).
    /// Behind them, what the surf needs (see `surf::Patches`).
    edge: wgpu::Buffer,
    edge_capacity: usize,
    cell_capacity: usize,
    draw_capacity: usize,
}

/// One far tile's lake and river sheets on the GPU.
struct FarSheet {
    /// The tile's mesh these were made from (its address).
    mesh: usize,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
    bounds_min: Vec3,
    bounds_max: Vec3,
}

impl FarSheet {
    fn upload<const N: usize>(
        device: &wgpu::Device,
        mesh: usize,
        vertices: &[[f32; N]],
        indices: &[u32],
    ) -> Self
    where
        [f32; N]: bytemuck::Pod,
    {
        use wgpu::util::DeviceExt;
        let buffer = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let mut bounds_min = Vec3::splat(f32::INFINITY);
        let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
        for v in vertices {
            let p = Vec3::new(v[0], v[1], v[2]);
            bounds_min = bounds_min.min(p);
            bounds_max = bounds_max.max(p);
        }
        if bounds_min.x <= bounds_max.x {
            bounds_min -= Vec3::splat(1.0);
            bounds_max += Vec3::splat(2.0);
        } else {
            bounds_min = Vec3::ZERO;
            bounds_max = Vec3::ZERO;
        }
        FarSheet {
            mesh,
            vertices: buffer(
                "water-far-vertices",
                bytemuck::cast_slice(vertices),
                wgpu::BufferUsages::VERTEX,
            ),
            indices: buffer(
                "water-far-indices",
                bytemuck::cast_slice(indices),
                wgpu::BufferUsages::INDEX,
            ),
            count: indices.len() as u32,
            bounds_min,
            bounds_max,
        }
    }

    fn visible(&self, frustum: &super::frustum::Frustum) -> bool {
        self.count > 0 && frustum.intersects_aabb(self.bounds_min, self.bounds_max)
    }
}

/// What one view of the water has for itself.
struct Seen {
    params: wgpu::Buffer,
    targets: Option<Targets>,
    surface_bind: Option<wgpu::BindGroup>,
    /// GPU simulation only: the surface bind group reading the ground list.
    ground_bind: Option<wgpu::BindGroup>,
    /// What the bind groups were made for: buffers rev, GPU sim buffers rev.
    bind_key: (u64, u64),
}

impl Seen {
    fn new(params: wgpu::Buffer) -> Self {
        Self {
            params,
            targets: None,
            surface_bind: None,
            ground_bind: None,
            bind_key: (u64::MAX, u64::MAX),
        }
    }
}

pub struct WaterGpu {
    surface_pipeline: wgpu::RenderPipeline,
    sea_pipeline: wgpu::RenderPipeline,
    far_pipeline: wgpu::RenderPipeline,
    /// Lakes and rivers of the far tiles shown now.
    far: HashMap<FarTileKey, FarSheet>,
    /// Like `far_pipeline`, but drawn inside the simulated region too.
    still_pipeline: wgpu::RenderPipeline,
    /// Still water the game placed, by id (`mesh` is its `Arc`'s address).
    still: HashMap<StillWaterId, FarSheet>,
    /// The water the buffers and revisions were synced from (its address):
    /// a different one (a still-only frame, a new simulation) starts afresh.
    synced_water: usize,
    /// This frame's water as the sync phase read it; the draw takes it.
    plan: Option<Plan>,
    ground_pipeline: wgpu::RenderPipeline,
    surf: surf::SurfGpu,
    surf_pipeline: wgpu::RenderPipeline,
    swash_pipeline: wgpu::RenderPipeline,
    spray_pipeline: wgpu::RenderPipeline,
    native: Option<visibility::Native>,
    resolve_pipeline: wgpu::RenderPipeline,
    under_pipeline: wgpu::RenderPipeline,
    surface_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    under_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// The main view's, and a second view's (a camera feed).
    seen: [Seen; 2],
    buffers: Option<Buffers>,
    /// The shore field the bind groups were made for.
    bind_field: u64,
    /// Bumped when `buffers` are replaced.
    buffers_rev: u64,
    /// Sea edge revision whose edge cells are on the GPU.
    synced_boundary: u64,
    /// Topology revision whose corner table is on the GPU.
    synced_topology: u64,
    /// Conservative vertical bounds `[min_y, max_y]` of the simulated region.
    region_y_bounds: [f32; 2],
    state: Vec<[f32; 4]>,
    tables: Option<Arc<crate::water::tables::Topology>>,
    draw: Vec<u32>,
    depth_multisampled: bool,
    /// The simulation, when the water runs on the GPU.
    sim: Option<crate::water::gpu_sim::GpuWaterSim>,
    /// The simulation's compute pipelines, built on a worker thread at
    /// startup so the first frame with GPU water does not compile them.
    sim_warm: super::pipeline_cache::Prewarm<crate::water::gpu_sim::GpuWaterSim>,
}

impl WaterGpu {
    /// After `World::reset`: the old water's buffers and simulation go, and
    /// the next water is uploaded whole (its revisions start again).
    pub fn forget(&mut self) {
        self.buffers = None;
        self.forget_binds();
        self.sim = None;
        self.still.clear();
        self.synced_water = 0;
        self.plan = None;
        self.synced_boundary = u64::MAX;
        self.synced_topology = u64::MAX;
        self.tables = None;
        self.state.clear();
        self.draw.clear();
    }

    /// True once the startup worker building the simulation finished.
    pub fn prewarm_ready(&self) -> bool {
        self.sim_warm.is_ready()
    }

    pub fn new(
        device: &wgpu::Device,
        scene_layout: &wgpu::BindGroupLayout,
        depth_multisampled: bool,
    ) -> Self {
        let prefix = super::pipeline::scene_shader_prefix();
        let numbers = crate::water::render_data::wgsl_numbers();
        let surface_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water-surface-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{prefix}{numbers}{COMMON_WGSL}{OPEN_SEA_WGSL}{SURF_WGSL}{SURFACE_WGSL}")
                    .into(),
            ),
        });
        let under_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water-under-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{prefix}{numbers}{COMMON_WGSL}{UNDER_WGSL}").into(),
            ),
        });
        let depth_type = if depth_multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        };
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water-depth-resolve-shader"),
            source: wgpu::ShaderSource::Wgsl(RESOLVE_WGSL.replace("DEPTH_TYPE", depth_type).into()),
        });

        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding: u32, sample_type: wgpu::TextureSampleType, ms: bool| {
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: ms,
                },
                count: None,
            }
        };
        let sampler_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let unfilterable = wgpu::TextureSampleType::Float { filterable: false };

        let surface_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water-surface-layout"),
            entries: &[
                uniform(0),
                storage(1),
                storage(2),
                storage(3),
                storage(4),
                texture(5, float, false),
                texture(6, unfilterable, false),
                sampler_entry(7),
                storage(8),
                storage(9),
                wgpu::BindGroupLayoutEntry {
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ..texture(10, unfilterable, false)
                },
            ],
        });
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water-resolve-layout"),
            entries: &[
                texture(0, wgpu::TextureSampleType::Depth, depth_multisampled),
                texture(1, float, false),
            ],
        });
        let under_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water-under-layout"),
            entries: &[
                uniform(0),
                texture(1, float, false),
                texture(2, wgpu::TextureSampleType::Depth, false),
                sampler_entry(3),
            ],
        });

        let color_target = |format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let far_vertex = [wgpu::VertexBufferLayout {
            array_stride: 16,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4],
        }];
        let still_vertex = [wgpu::VertexBufferLayout {
            array_stride: 20,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Snorm8x4],
        }];
        let surface_like = |label: &str, vs: &str, fs: &str, depth_write: bool| {
            // Splashes lie over what is behind them; water has taken it in.
            let blend =
                (fs == "fs_spray").then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water-surface-pipeline-layout"),
                bind_group_layouts: &[scene_layout, &surface_layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &surface_shader,
                    entry_point: Some(vs),
                    buffers: match vs {
                        "vs_far" => &far_vertex,
                        "vs_still" => &still_vertex,
                        _ => &[],
                    },
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &surface_shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: WATER_DEPTH_FORMAT,
                    depth_write_enabled: depth_write,
                    depth_compare: super::DEPTH_COMPARE,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let surface_pipeline = surface_like("water-surface", "vs_surface", "fs_surface", true);
        let sea_pipeline = surface_like("water-sea", "vs_sea", "fs_surface", true);
        let far_pipeline = surface_like("water-far", "vs_far", "fs_far", true);
        let still_pipeline = surface_like("water-still", "vs_still", "fs_surface", true);
        // Wet ground only darkens what is there; it must not hide water.
        let ground_pipeline = surface_like("water-wet-ground", "vs_surface", "fs_surface", false);
        let surf_pipeline = surface_like("water-surf", "vs_surf", "fs_surface", true);
        // The film on the sand lies over the ground like wet ground does.
        let swash_pipeline = surface_like("water-swash", "vs_swash", "fs_swash", false);
        let spray_pipeline = surface_like("water-spray", "vs_spray", "fs_spray", false);
        let fullscreen = |label: &str,
                          shader: &wgpu::ShaderModule,
                          layouts: &[&wgpu::BindGroupLayout],
                          targets: &[Option<wgpu::ColorTargetState>],
                          depth: Option<wgpu::DepthStencilState>| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_full"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_full"),
                    targets,
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: depth,
                multisample: Default::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let resolve_pipeline = fullscreen(
            "water-depth-resolve",
            &resolve_shader,
            &[&resolve_layout],
            &[color_target(DEPTH_COPY_FORMAT), color_target(HDR_FORMAT)],
            Some(wgpu::DepthStencilState {
                format: WATER_DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
        );
        let under_pipeline = fullscreen(
            "water-under",
            &under_shader,
            &[scene_layout, &under_layout],
            &[color_target(HDR_FORMAT)],
            None,
        );

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let seen = [(); 2].map(|()| {
            Seen::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("water-params"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        });
        Self {
            sim: None,
            sim_warm: {
                let device = device.clone();
                super::pipeline_cache::Prewarm::spawn("water-sim", move || {
                    crate::water::gpu_sim::GpuWaterSim::new(&device)
                })
            },
            bind_field: 0,
            synced_boundary: u64::MAX,
            buffers_rev: 0,
            surface_pipeline,
            sea_pipeline,
            far_pipeline,
            far: HashMap::default(),
            still_pipeline,
            still: HashMap::default(),
            synced_water: 0,
            plan: None,
            ground_pipeline,
            surf: surf::SurfGpu::new(device),
            surf_pipeline,
            swash_pipeline,
            spray_pipeline,
            native: None,
            resolve_pipeline,
            under_pipeline,
            surface_layout,
            resolve_layout,
            under_layout,
            sampler,
            seen,
            buffers: None,
            synced_topology: 0,
            region_y_bounds: [-1e4, 1e4],
            state: Vec::new(),
            tables: None,
            draw: Vec::new(),
            depth_multisampled,
        }
    }

    /// Drop screen-sized targets after a resize (rebuilt on the next frame).
    pub fn resize(&mut self) {
        self.seen[0].targets = None;
        self.forget_binds();
    }

    /// The bind groups over the buffers and targets are made anew.
    fn forget_binds(&mut self) {
        for seen in &mut self.seen {
            seen.surface_bind = None;
            seen.ground_bind = None;
        }
    }

    fn ensure_targets(
        &mut self,
        view: usize,
        device: &wgpu::Device,
        size: [u32; 2],
        main_depth: &wgpu::Texture,
        scene: &wgpu::TextureView,
    ) {
        if self.seen[view]
            .targets
            .as_ref()
            .is_some_and(|t| t.size == size && t.scene == *scene)
        {
            return;
        }
        self.seen[view].surface_bind = None;
        let make = |label: &str, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let refract = make(
            "water-refract",
            HDR_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let depth_copy = make(
            "water-depth-copy",
            DEPTH_COPY_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let water_depth = make(
            "water-depth",
            WATER_DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let refract_view = refract.create_view(&Default::default());
        let depth_copy_view = depth_copy.create_view(&Default::default());
        let water_depth_view = water_depth.create_view(&Default::default());
        let main_depth_view = main_depth.create_view(&wgpu::TextureViewDescriptor {
            label: Some("water-main-depth"),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let resolve_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water-resolve-bind"),
            layout: &self.resolve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&main_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(scene),
                },
            ],
        });
        let under_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water-under-bind"),
            layout: &self.under_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.seen[view].params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&refract_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&water_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.seen[view].targets = Some(Targets {
            scene: scene.clone(),
            size,
            refract,
            refract_view,
            depth_copy_view,
            water_depth_view,
            resolve_bind,
            under_bind,
        });
    }

    fn ensure_buffers(
        &mut self,
        device: &wgpu::Device,
        cells: usize,
        draws: usize,
        perimeter: usize,
    ) {
        let edge_capacity = perimeter + self.surf.words();
        let fits = self.buffers.as_ref().is_some_and(|b| {
            b.cell_capacity >= cells && b.draw_capacity >= draws && b.edge_capacity >= edge_capacity
        });
        if fits {
            return;
        }
        let cell_capacity = cells.max(1).next_power_of_two();
        let draw_capacity = draws.max(1).next_power_of_two();
        let make_with = |label: &str, size: usize, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };
        let make = |label: &str, size: usize| make_with(label, size, wgpu::BufferUsages::empty());
        if let Some(native) = &mut self.native {
            native.reset_binding();
        }
        self.buffers = Some(Buffers {
            state: make("water-state", cell_capacity * 16),
            corners: make("water-corners", cell_capacity * 64),
            columns: make("water-columns", cell_capacity * 4),
            draw: make("water-draw", draw_capacity * 4),
            marks: make("water-marks", cell_capacity * 16),
            ground: make("water-ground", cell_capacity * 4),
            indirect: make_with(
                "water-indirect",
                32,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
            ),
            edge: make("water-edge", edge_capacity.max(1) * 4),
            edge_capacity,
            cell_capacity,
            draw_capacity,
        });
        self.forget_binds();
        self.buffers_rev += 1;
        // New buffers start empty: upload the topology again.
        self.synced_topology = 0;
    }

    fn upload_topology(&mut self, queue: &wgpu::Queue, water: &Water) {
        let buffers = self.buffers.as_ref().expect("buffers");
        let tables = self.tables.as_ref().expect("tables");
        queue.write_buffer(&buffers.edge, 0, bytemuck::cast_slice(&tables.edge_cells));
        self.surf.upload_columns(queue, &buffers.edge, water);
        self.synced_boundary = water.boundary_rev;
        if !tables.corners.is_empty() {
            queue.write_buffer(&buffers.corners, 0, bytemuck::cast_slice(&tables.corners));
            queue.write_buffer(
                &buffers.columns,
                0,
                bytemuck::cast_slice(water.render_cell_columns()),
            );
        }
        self.synced_topology = water.topology_rev;
    }

    /// Keep the still water the game placed on the GPU: a sheet is uploaded
    /// once and kept while its `Arc` is the same.
    fn sync_still(&mut self, device: &wgpu::Device, still: &[(StillWaterId, Arc<StillWater>)]) {
        self.still.retain(|id, sheet| {
            still
                .iter()
                .any(|(i, w)| i == id && Arc::as_ptr(w) as usize == sheet.mesh)
        });
        for (id, water) in still {
            if self.still.contains_key(id) {
                continue;
            }
            let (vertices, indices) = water.sheet();
            let sheet = FarSheet::upload(device, Arc::as_ptr(water) as usize, &vertices, &indices);
            self.still.insert(*id, sheet);
        }
    }

    /// Keep the far tiles' water sheets on the GPU in step with the tiles
    /// the terrain shows.
    fn sync_far(&mut self, device: &wgpu::Device, far: Option<&FarTiles>) {
        let Some(far) = far else {
            self.far.clear();
            return;
        };
        self.far.retain(|key, sheet| {
            far.tiles
                .get(key)
                .is_some_and(|m| std::sync::Arc::as_ptr(m) as usize == sheet.mesh)
        });
        for (key, mesh) in &far.tiles {
            let Some(water) = mesh.water.as_ref() else {
                continue;
            };
            if self.far.contains_key(key) {
                continue;
            }
            let sheet = FarSheet::upload(
                device,
                std::sync::Arc::as_ptr(mesh) as usize,
                &water.vertices,
                &water.indices,
            );
            self.far.insert(*key, sheet);
        }
    }

    /// The sync phase's half of the water: reads the water of the world,
    /// brings buffers and the simulation on the GPU up to date (its step is
    /// encoded into `encoder`, which runs ahead of the frame's passes) and
    /// keeps what [`encode`](Self::encode) needs to draw it.
    pub fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        water: &Water,
        frame: WaterSync<'_>,
    ) {
        self.plan = None;
        // In the main view or in the second one: both draw by one plan, and
        // each leaves out the sheets it does not see.
        let views = [Some(frame.frustum), frame.second];
        let box_seen = |lo: Vec3, hi: Vec3| {
            let sees = |f: &super::frustum::Frustum| f.intersects_aabb(lo, hi);
            views.iter().flatten().any(sees)
        };
        self.sync_far(device, frame.far);
        self.sync_still(device, frame.still);
        let water_at = water as *const Water as usize;
        if water_at != self.synced_water {
            // Another water than the buffers hold: its revisions say nothing
            // about them.
            self.buffers = None;
            self.forget_binds();
            self.synced_boundary = u64::MAX;
            self.synced_topology = u64::MAX;
            self.tables = None;
            self.synced_water = water_at;
        }
        if water.on_gpu() {
            if self.sim.is_none() {
                self.sim = Some(
                    self.sim_warm
                        .take()
                        .unwrap_or_else(|| crate::water::gpu_sim::GpuWaterSim::new(device)),
                );
            }
            self.sim
                .as_mut()
                .expect("sim")
                .encode_frame(device, queue, encoder, water);
        }

        // Simulation state for this frame.
        let topology = water.topology_rev;
        if topology != self.synced_topology || self.tables.is_none() {
            self.tables = Some(water.topology_tables());
            self.region_y_bounds = compute_region_y_bounds(water);
        }
        let on_gpu = self.sim.is_some() && water.on_gpu();
        let region = water.region();
        let perimeter = 2 * (region.cells_x + region.cells_z) as usize;

        self.surf
            .sync(device, queue, water, frame.eye, &frame.frustum);
        if self.bind_field != self.surf.rev() {
            self.bind_field = self.surf.rev();
            self.forget_binds();
        }

        // Is the eye in water, and how high is the surface above it?
        let sample = water.sample(frame.eye);
        let outside = {
            let (lo, hi) = (region.min_xz, region.max_xz());
            frame.eye.x < lo.x || frame.eye.z < lo.y || frame.eye.x > hi.x || frame.eye.z > hi.y
        };
        let open_sea = water.sea().filter(|_| outside).map(|sea| {
            let xz = glam::Vec2::new(frame.eye.x, frame.eye.z);
            let depth = swell_depth(water);
            sea.level + sea.incoming(xz, water.sea_time(), depth)
        });
        // Still water round the eye (a pool in a cave the camera dips into).
        let still_eye = frame.still.iter().find_map(|(_, w)| {
            let depth = w.depth_at(frame.eye.x, frame.eye.z).filter(|d| *d > 0.0)?;
            let y = w.surface_at(frame.eye.x, frame.eye.z)?;
            (frame.eye.y > y - depth - 0.5 && frame.eye.y < y + 3.0).then_some(y)
        });
        let (eye_surface, eye_under) = match (sample, open_sea.or(still_eye)) {
            (_, Some(y)) => (y, if frame.eye.y < y { 1.0 } else { 0.0 }),
            (Some(s), _) if s.submerged() => (s.surface_y, 1.0),
            (Some(s), _) => (s.surface_y, 0.0),
            (None, None) => (frame.eye.y - 1e4, 0.0),
        };
        let in_water = sample.is_some() || open_sea.is_some() || still_eye.is_some();
        let need_under = eye_surface > frame.eye.y - 2.0 && in_water;

        // Frustum-cull the simulated region, open sea, and far water sheets
        // before running the 4K scene copy and depth resolve.
        let region_in_frustum = water.cell_count() > 0 && {
            let lo = region.min_xz;
            let hi = region.max_xz();
            box_seen(
                Vec3::new(lo.x, self.region_y_bounds[0], lo.y),
                Vec3::new(hi.x, self.region_y_bounds[1], hi.y),
            )
        };
        let sea_visible = water.sea().is_some_and(|sea| {
            let reach = 3.0 * (1.07_f32.powi(SEA_RINGS as i32) - 1.0) / 0.07;
            let margin = wave_reach(sea) + 4.0;
            let lo = region.min_xz;
            let hi = region.max_xz();
            box_seen(
                Vec3::new(lo.x - reach, sea.level - margin, lo.y - reach),
                Vec3::new(hi.x + reach, sea.level + margin, hi.y + reach),
            )
        });
        let any_far_visible = self
            .far
            .values()
            .any(|sheet| sheet.count > 0 && box_seen(sheet.bounds_min, sheet.bounds_max));
        let any_still_visible = self
            .still
            .values()
            .any(|s| s.count > 0 && box_seen(s.bounds_min, s.bounds_max));
        if !region_in_frustum
            && !sea_visible
            && !any_far_visible
            && !any_still_visible
            && !need_under
        {
            self.plan = Some(Plan::nothing(frame.frustum));
            return;
        }

        let water_draws = if !region_in_frustum {
            // Still ensure buffers exist if sea or far sheets bind them.
            let cells = water.cell_count().max(1);
            self.ensure_buffers(device, cells, 1, perimeter);
            if topology != self.synced_topology || self.synced_boundary != water.boundary_rev {
                self.upload_topology(queue, water);
            }
            0
        } else if on_gpu {
            // Straight from the GPU state: no copies through the CPU.
            let cells = water.cell_count().max(1);
            self.ensure_buffers(device, cells, cells, perimeter);
            if topology != self.synced_topology || self.synced_boundary != water.boundary_rev {
                self.upload_topology(queue, water);
            }
            let buffers = self.buffers.as_ref().expect("buffers");
            queue.write_buffer(
                &buffers.indirect,
                0,
                bytemuck::cast_slice(&[6u32, 0, 0, 0, 6, 0, 0, 0]),
            );
            let sim = self.sim.as_mut().expect("sim");
            sim.encode_draw(
                device,
                encoder,
                crate::water::gpu_sim::DrawTargets {
                    state: &buffers.state,
                    corners: &buffers.corners,
                    water_list: &buffers.draw,
                    ground_list: &buffers.ground,
                    indirect: &buffers.indirect,
                    rev: self.buffers_rev,
                },
            );
            0
        } else {
            water.render_state(&mut self.state);
            let mut draw = std::mem::take(&mut self.draw);
            let corners = &self.tables.as_ref().expect("tables").corners;
            let water_draws = water.render_draw_list(&self.state, corners, &mut draw) as u32;
            self.draw = draw;
            self.ensure_buffers(device, self.state.len(), self.draw.len(), perimeter);
            if topology != self.synced_topology || self.synced_boundary != water.boundary_rev {
                self.upload_topology(queue, water);
            }
            let buffers = self.buffers.as_ref().expect("buffers");
            if !self.state.is_empty() {
                queue.write_buffer(&buffers.state, 0, bytemuck::cast_slice(&self.state));
                queue.write_buffer(&buffers.marks, 0, bytemuck::cast_slice(&water.marks));
            }
            if !self.draw.is_empty() {
                queue.write_buffer(&buffers.draw, 0, bytemuck::cast_slice(&self.draw));
            }
            water_draws
        };

        let region_visible = region_in_frustum && (on_gpu || !self.draw.is_empty());
        let any_surface = region_visible || sea_visible || any_far_visible || any_still_visible;
        if !any_surface && !need_under {
            self.plan = Some(Plan::nothing(frame.frustum));
            return;
        }

        let surf = if region_visible {
            let buffers = self.buffers.as_ref().expect("buffers");
            self.surf.upload_patches(queue, &buffers.edge, perimeter)
        } else {
            surf::Counts::default()
        };
        let look = water.look();
        let inland = water.inland().unwrap_or(look.body());
        let params = Params {
            inland_absorption: {
                let [r, g, b] = inland.absorption;
                [r, g, b, 0.0]
            },
            planet_sea: frame
                .planet_sea
                .map_or([0.0; 4], |c| c.extend(1.0).to_array()),
            inland_scatter: {
                let [r, g, b] = inland.scatter;
                [r, g, b, look.beams.max(0.0)]
            },
            // The draw's own: it knows the frame's jitter and picture size.
            inv_view_proj: [[0.0; 4]; 4],
            region: [
                region.min_xz.x,
                region.min_xz.y,
                region.cell_size,
                region.cells_x as f32,
            ],
            absorption: [
                look.absorption[0],
                look.absorption[1],
                look.absorption[2],
                look.roughness,
            ],
            scatter: [
                look.scatter[0],
                look.scatter[1],
                look.scatter[2],
                look.ripples,
            ],
            look: [
                look.ripple_length_m,
                look.refraction,
                look.foam,
                look.caustics,
            ],
            screen: [0.0; 4],
            eye_water: [eye_surface, eye_under, frame.time, frame.wind],
            sea: match water.sea() {
                Some(sea) => [sea.level, water.sea_time(), swell_depth(water), 1.0],
                None => [0.0; 4],
            },
            region_max: [
                region.max_xz().x,
                region.max_xz().y,
                water.time() as f32,
                look.reflections.clamp(0.0, 1.0),
            ],
            ocean: ocean_band(water.sea(), water.sea_time()),
            surf: match water.sea().and_then(|sea| Some((sea, sea.surf?))) {
                Some((sea, surf)) => [
                    surf.height * sea.ramp(water.sea_time()),
                    surf.period,
                    self.surf.step(),
                    1.0,
                ],
                None => [0.0; 4],
            },
            surf_grid: [region.min_xz.x, region.min_xz.y, 0.0, frame.ends_m],
            swell: {
                let mut out = [[0.0; 4]; SWELLS];
                if let Some(sea) = water.sea() {
                    let ramp = sea.ramp(water.sea_time());
                    for (o, s) in out.iter_mut().zip(&sea.swell) {
                        *o = [s.height * ramp, s.period, s.direction_deg, 0.0];
                    }
                }
                out
            },
        };
        self.plan = Some(Plan {
            params,
            frustum: frame.frustum,
            on_gpu,
            perimeter,
            water_draws,
            sand: if !on_gpu && region_visible {
                self.draw.len() as u32 - water_draws
            } else {
                0
            },
            candidates: if !region_visible {
                0
            } else if on_gpu {
                2 * water.cell_count()
            } else {
                self.draw.len()
            },
            waves: water.sea().map_or([0.; 4], |sea| {
                let pad = wave_reach(sea) + 4.;
                let (lo, hi) = (sea.level - pad, sea.level + pad);
                [
                    lo,
                    hi,
                    lo.min(self.region_y_bounds[0]),
                    hi.max(self.region_y_bounds[1]),
                ]
            }),
            region_visible,
            sea_visible,
            any_far_visible,
            any_still_visible,
            need_under,
            surf,
            draws: true,
        });
    }

    /// No water this frame: [`encode`](Self::encode) draws none.
    pub fn sync_none(&mut self) {
        self.plan = None;
    }

    /// Register the sheets that can use the main view’s depth pyramid.
    pub(super) fn queue_sheets(&self, draws: &mut super::late_draws::LateDraws) {
        let Some(p) = &self.plan else { return };
        if !p.draws {
            return;
        }
        // Match the exact order of the two colour loops. No tile sync
        // occurs between queuing the bounds and consuming their rows.
        let mut queue = |sheet: &FarSheet| {
            if sheet.visible(&p.frustum) {
                draws.add(sheet.bounds_min, sheet.bounds_max, 0..sheet.count, true);
            }
        };
        if p.any_far_visible {
            self.far.values().for_each(&mut queue);
        }
        if p.any_still_visible {
            self.still.values().for_each(queue);
        }
        if !p.need_under && !p.surf.any() && (p.region_visible || p.sea_visible) {
            draws.native_water();
        }
    }

    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        main_depth: &wgpu::Texture,
        frame: WaterFrame<'_>,
    ) {
        // A second view comes first and leaves the plan to the main one. It
        // has no underwater haze: its camera is not where the eye is.
        let second = frame.second.map(|frustum| {
            self.plan.clone().map(|plan| Plan {
                frustum,
                need_under: false,
                ..plan
            })
        });
        let view = usize::from(second.is_some());
        let Some(plan) = second.unwrap_or_else(|| self.plan.take()) else {
            return;
        };
        debug_assert_eq!(main_depth.sample_count() > 1, self.depth_multisampled);
        let ext = frame.scene_texture.size();
        let size = [ext.width.max(1), ext.height.max(1)];
        self.ensure_targets(view, device, size, main_depth, frame.scene_view);
        if !plan.draws {
            return;
        }
        let Plan {
            on_gpu,
            perimeter,
            water_draws,
            region_visible,
            sea_visible,
            any_far_visible,
            any_still_visible,
            need_under,
            surf,
            ..
        } = plan;
        let any_surface = region_visible || sea_visible || any_far_visible || any_still_visible;
        let from_ndc = frame.view_proj.inverse();
        let params = Params {
            inv_view_proj: from_ndc.to_cols_array_2d(),
            surf_grid: [
                plan.params.surf_grid[0],
                plan.params.surf_grid[1],
                view_reach(from_ndc),
                plan.params.surf_grid[3],
            ],
            screen: [
                size[0] as f32,
                size[1] as f32,
                1.0 / size[0] as f32,
                1.0 / size[1] as f32,
            ],
            ..plan.params
        };
        let seen = &mut self.seen[view];
        queue.write_buffer(&seen.params, 0, bytemuck::bytes_of(&params));

        let targets = seen.targets.as_ref().expect("targets");
        let buffers = self.buffers.as_ref().expect("buffers");
        let sim_marks = self
            .sim
            .as_ref()
            .filter(|_| on_gpu)
            .and_then(|s| s.marks_buffer());
        let key = (
            self.buffers_rev,
            sim_marks.map_or(u64::MAX, |_| {
                self.sim.as_ref().map_or(0, |s| s.buffers_rev())
            }),
        );
        if seen.surface_bind.is_none() || seen.bind_key != key {
            let make = |draw: &wgpu::Buffer, marks: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("water-surface-bind"),
                    layout: &self.surface_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: seen.params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: buffers.state.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: buffers.corners.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: buffers.columns.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: draw.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&targets.refract_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&targets.depth_copy_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: marks.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: buffers.edge.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::TextureView(self.surf.field()),
                        },
                    ],
                })
            };
            let marks = sim_marks.unwrap_or(&buffers.marks);
            let binds = Some(make(&buffers.draw, marks));
            let ground = sim_marks.map(|m| make(&buffers.ground, m));
            (seen.surface_bind, seen.ground_bind) = (binds, ground);
            seen.bind_key = key;
        }
        let surface_bind = seen.surface_bind.as_ref().expect("surface bind");

        let copy_scene = |encoder: &mut wgpu::CommandEncoder| {
            encoder.copy_texture_to_texture(
                frame.scene_texture.as_image_copy(),
                targets.refract.as_image_copy(),
                wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
            );
        };

        // Fold the refraction copy into the depth resolve so that one
        // GPU indirect command can skip both when every sheet is hidden.
        // The ocean and simulation can turn on the same resolve bit.
        // Underwater fog needs the full image even without a surface.
        let mut sheet_args = frame.late.and_then(|late| late.water());
        let native = if let (Some(late), true) = (
            frame.late,
            !need_under && !surf.any() && (region_visible || sea_visible) && sheet_args.is_some(),
        ) {
            self.native
                .get_or_insert_with(|| visibility::Native::new(device))
                .encode(device, queue, encoder, late, buffers, &plan)
        } else {
            None
        };
        let gated = !need_under && (!(region_visible || sea_visible) || native.is_some());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water-depth-resolve"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &targets.depth_copy_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &targets.refract_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.water_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &targets.resolve_bind, &[]);
            if let Some((buf, _)) = sheet_args.filter(|_| gated) {
                pass.draw_indirect(buf, 0);
            } else {
                pass.draw(0..3, 0..1);
            }
        }

        // 2. The surface, then the open sea around it.
        if any_surface {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water-surface"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.water_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        // Discard would force a security clear on next frame's Load.
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_bind_group(0, frame.scene_bind, &[]);
            pass.set_bind_group(1, surface_bind, &[]);
            // Wet ground first, so water drawn over it stays on top.
            if region_visible {
                if let (true, Some(ground_bind)) = (on_gpu, seen.ground_bind.as_ref()) {
                    pass.set_bind_group(1, ground_bind, &[]);
                    pass.set_pipeline(&self.ground_pipeline);
                    pass.draw_indirect(native.unwrap_or(&buffers.indirect), 16);
                    pass.set_bind_group(1, surface_bind, &[]);
                    pass.set_pipeline(&self.surface_pipeline);
                    pass.draw_indirect(native.unwrap_or(&buffers.indirect), 0);
                } else if (self.draw.len() as u32) > water_draws {
                    pass.set_pipeline(&self.ground_pipeline);
                    if let Some(buf) = native {
                        pass.draw_indirect(buf, 16);
                    } else {
                        pass.draw(0..6, water_draws..self.draw.len() as u32);
                    }
                }
                // The sheet a wave sends up the sand, then the waves near
                // the eye in fine patches.
                if surf.any() {
                    pass.set_pipeline(&self.swash_pipeline);
                    self.surf.draw_sand(&mut pass, surf);
                    pass.set_pipeline(&self.surf_pipeline);
                    self.surf.draw_sea(&mut pass, surf);
                }
                if water_draws > 0 {
                    pass.set_pipeline(&self.surface_pipeline);
                    if let Some(buf) = native {
                        pass.draw_indirect(buf, 0);
                    } else {
                        pass.draw(0..6, 0..water_draws);
                    }
                }
            }
            if sea_visible {
                pass.set_pipeline(&self.sea_pipeline);
                if let Some(buf) = native {
                    pass.draw_indirect(buf, 32);
                } else {
                    pass.draw(0..6, 0..SEA_RINGS * perimeter as u32);
                }
            }
            // Lakes and rivers beyond the simulated region.
            if any_far_visible {
                pass.set_pipeline(&self.far_pipeline);
                for sheet in self.far.values() {
                    if !sheet.visible(&plan.frustum) {
                        continue;
                    }
                    pass.set_vertex_buffer(0, sheet.vertices.slice(..));
                    pass.set_index_buffer(sheet.indices.slice(..), wgpu::IndexFormat::Uint32);
                    if let Some((buf, offset)) = &mut sheet_args {
                        pass.draw_indexed_indirect(buf, *offset);
                        *offset += super::late_draws::STRIDE;
                    } else {
                        pass.draw_indexed(0..sheet.count, 0, 0..1);
                    }
                }
            }
            // Still water the game placed, inside the region too.
            if any_still_visible {
                pass.set_pipeline(&self.still_pipeline);
                for sheet in self.still.values() {
                    if !sheet.visible(&plan.frustum) {
                        continue;
                    }
                    pass.set_vertex_buffer(0, sheet.vertices.slice(..));
                    pass.set_index_buffer(sheet.indices.slice(..), wgpu::IndexFormat::Uint32);
                    if let Some((buf, offset)) = &mut sheet_args {
                        pass.draw_indexed_indirect(buf, *offset);
                        *offset += super::late_draws::STRIDE;
                    } else {
                        pass.draw_indexed(0..sheet.count, 0, 0..1);
                    }
                }
            }
            // What the breaking waves throw up, over all the water.
            if region_visible && surf.any() {
                pass.set_pipeline(&self.spray_pipeline);
                self.surf.draw_spray(&mut pass, surf);
            }
        }

        // 3. Under water: fog by distance through water.
        if need_under {
            // Without a surface the resolve already captured this colour.
            if any_surface {
                copy_scene(encoder);
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water-under"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.under_pipeline);
            pass.set_bind_group(0, frame.scene_bind, &[]);
            pass.set_bind_group(1, &targets.under_bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// The depth that sets how fast the swell travels in the sea drawn: with surf
/// the same wherever the window lies, as nothing carries the waves on.
fn swell_depth(water: &Water) -> f32 {
    match water.sea() {
        Some(sea) if sea.surf.is_some() => crate::water::SWELL_DEPTH_M,
        _ => water.sea_depth(),
    }
}

/// How far waves reach above or below the still sea (m).
fn wave_reach(sea: &crate::water::Sea) -> f32 {
    sea.swell.iter().map(|s| s.height.abs()).sum::<f32>() + 1.5 * sea.surf.map_or(0.0, |s| s.height)
}

/// A one-cell, dry water far away: what the pass is given in a frame with
/// still water and no simulation.
pub(super) fn still_only_water() -> Water {
    let region = crate::water::WaterRegion::new(
        glam::Vec2::splat(-1.0e6),
        glam::Vec2::splat(-1.0e6 + 1.0),
        1.0,
        -1.0,
        1.0,
    );
    Water::new(region, &crate::water::HeightMapTerrain(|_, _| 0.5))
}

fn compute_region_y_bounds(water: &Water) -> [f32; 2] {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for (&f, &d) in water.floor.iter().zip(&water.depth) {
        if f.is_finite() {
            lo = lo.min(f);
            let top = if d.is_finite() && d > 0.0 { f + d } else { f };
            hi = hi.max(top);
        }
    }
    if let Some(sea) = water.sea() {
        lo = lo.min(sea.level);
        hi = hi.max(sea.level);
    }
    if lo <= hi {
        // Generous margin for waves, surges, and GPU-simulated rises.
        [lo - 4.0, hi + 64.0]
    } else {
        [-1e4, 1e4]
    }
}

/// Fullscreen triangle plus helpers shared by the surface and underwater passes.
const COMMON_WGSL: &str = r#"
struct WaterParams {
    inv_view_proj: mat4x4<f32>,
    region: vec4<f32>,
    absorption: vec4<f32>,
    scatter: vec4<f32>,
    look: vec4<f32>,
    screen: vec4<f32>,
    eye_water: vec4<f32>,
    sea: vec4<f32>,
    region_max: vec4<f32>,
    swell: array<vec4<f32>, 4>,
    ocean: vec4<f32>,
    surf: vec4<f32>,
    surf_grid: vec4<f32>,
    inland_absorption: vec4<f32>,
    inland_scatter: vec4<f32>,
    planet_sea: vec4<f32>,
};

// How far the water in hand is inland water (0 the sea's, 1 a river's), set
// by `at_level` first thing in each pass.
var<private> inland_share: f32 = 0.0;

fn at_level(y: f32) {
    inland_share = select(1.0, smoothstep(0.15, 1.6, abs(y - wp.sea.x)), wp.sea.w > 0.0);
}

fn absorption() -> vec3<f32> {
    return mix(wp.absorption.rgb, wp.inland_absorption.rgb, inland_share);
}

fn scatter() -> vec3<f32> {
    return mix(wp.scatter.rgb, wp.inland_scatter.rgb, inland_share);
}

// Incoming swell above sea level at `p` (matches water::Sea::incoming);
// xyz = height, d/dx, d/dz. Waves shorter than `fade_len` fade out.
fn swell_at(p: vec2<f32>, fade_len: f32) -> vec3<f32> {
    let t = wp.sea.y;
    let c = sqrt(9.81 * max(wp.sea.z, 0.5));
    var out = vec3<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let s = wp.swell[i];
        if s.x == 0.0 {
            continue;
        }
        let omega = 6.2831853 / max(s.y, 0.5);
        let a = radians(s.z);
        let k = vec2<f32>(sin(a), cos(a)) * (omega / c);
        let wavelength = 6.2831853 / length(k);
        let amp = 0.5 * s.x * (1.0 - smoothstep(0.25 * wavelength, 0.5 * wavelength, fade_len));
        let phase = omega * t - dot(k, p) + f32(i) * 1.3;
        out += vec3<f32>(amp * cos(phase), amp * sin(phase) * k);
    }
    return out;
}

// World position of a pixel (uv 0..1, y down) at a raw depth.
fn world_at(uv: vec2<f32>, raw_depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, raw_depth, 1.0);
    let w = wp.inv_view_proj * ndc;
    return land_unbend(w.xyz / w.w, u.eye, u.land_curve);
}

fn sigma_t() -> vec3<f32> {
    return max(absorption() + scatter(), vec3<f32>(1e-4));
}

// Light reaching water near the surface: sun through the surface plus the
// share of the sky that reaches it (`seen`, from `sky_seen`).
fn water_light(vis: f32, seen: f32) -> vec3<f32> {
    let l = normalize(u.light_dir);
    let sun = u.light_color * max(l.y, 0.0) * (1.0 - u.ambient) * vis;
    return sun + u.sky_up * u.ambient * seen;
}

// The sun's part in the light that falls on level ground, against a clear
// day's: 1 under a high sun in a clear sky, 0 where none of it comes through.
fn sun_share(vis: f32) -> f32 {
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let sun = dot(u.light_color, lum) * max(normalize(u.light_dir).y, 0.0) * (1.0 - u.ambient) * vis;
    let sky = dot(u.sky_up, lum) * u.ambient;
    return min(sun / max(sun + sky, 1e-4) * 1.4, 1.0);
}

fn scene_light() -> SceneLight {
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

// How much of the open sky reaches water at `p`, 0..1: the light probes'
// share where they cover it (walls, roofs, a cave), as lit surfaces dim
// their sky light and reflections, and none deep under the land. A pool in
// a cave then neither glows with daylight nor mirrors a sky it cannot see.
fn sky_seen(p: vec3<f32>) -> f32 {
    let up = vec3<f32>(0.0, 1.0, 0.0);
    var seen = 1.0 - under_land(p, up);
    let gi = gi_irradiance(p, up);
    if gi.a > 0.0 {
        let open_sky = sky_irradiance(up, scene_light()) * u.ambient;
        let e = mix(open_sky, gi.rgb, gi.a);
        let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
        seen = min(seen, clamp(dot(e, lum) / max(dot(open_sky, lum), 1e-4), 0.0, 1.0));
    }
    return seen;
}

// Colour scattered toward the eye by `dist` metres of water lit by `light`
// at `below` metres under the surface.
fn inscatter(dist: f32, below: f32, light: vec3<f32>) -> vec3<f32> {
    let st = sigma_t();
    let reach = exp(-st * max(below, 0.0));
    return scatter() / st * (vec3<f32>(1.0) - exp(-st * dist)) * light * reach * 0.6;
}

// Colour scattered toward the eye along `dist` metres of a ray that starts
// `below` metres under the surface and climbs `rise` per metre: brighter
// where it climbs into the light, darker where it goes down into the deep.
fn inscatter_along(dist: f32, below: f32, rise: f32, light: vec3<f32>) -> vec3<f32> {
    let st = sigma_t();
    let dim = st * 0.4;
    var run = dist;
    if rise > 0.0 {
        run = min(run, below / max(rise, 1e-3));
    }
    var k = st - dim * rise;
    k = select(k, vec3<f32>(1e-3), abs(k) < vec3<f32>(1e-3));
    return scatter() * exp(-dim * max(below, 0.0)) * (vec3<f32>(1.0) - exp(-k * run)) / k * light * 0.6;
}

fn water_hash(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(dot(p, vec2<f32>(127.1, 311.7)), dot(p, vec2<f32>(269.5, 183.3)));
    return fract(sin(q) * 43758.5453);
}

fn water_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = water_hash(i).x;
    let b = water_hash(i + vec2<f32>(1.0, 0.0)).x;
    let c = water_hash(i + vec2<f32>(0.0, 1.0)).x;
    let d = water_hash(i + vec2<f32>(1.0, 1.0)).x;
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

// The slope of small ripples, about -1 to 1 each way: two sheets that cross.
fn under_ripple(p: vec2<f32>, t: f32) -> vec2<f32> {
    let a = p + vec2<f32>(0.8, 0.5) * t;
    let b = vec2<f32>(p.y - p.x, p.x + p.y) * 0.8 - vec2<f32>(0.3, 0.9) * t;
    return vec2<f32>(water_noise(a), water_noise(a + 37.0)) + vec2<f32>(water_noise(b + 71.0), water_noise(b + 113.0)) - 1.0;
}

// Bright filaments where light bunches up under a wavy surface: edges of an
// animated Voronoi pattern, two layers drifting apart.
fn caustic_layer(p: vec2<f32>, t: f32) -> f32 {
    return pow(clamp(1.0 - voronoi_gap(p, t) * 2.2, 0.0, 1.0), 5.0);
}

// How far `p` is from the edge between two cells of a drifting Voronoi
// pattern: 0 on the edge, up to about 0.8 in the middle of a cell.
fn voronoi_gap(p: vec2<f32>, t: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let o = vec2<f32>(f32(x), f32(y));
            let h = water_hash(i + o);
            let pt = o + 0.5 + 0.42 * sin(t * (0.6 + h * 0.5) + h * 6.2831);
            let d = distance(f, pt);
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    return d2 - d1;
}

// `vis` is how much of the sun reaches the water here. Only its beam draws
// the net: under a closed sky the light comes from everywhere and draws none.
fn caustics(xz: vec2<f32>, below: f32, vis: f32) -> f32 {
    if below <= 0.02 || wp.look.w <= 0.0 {
        return 0.0;
    }
    let t = wp.eye_water.z;
    let c = caustic_layer(xz * 0.55, t) + caustic_layer(xz * 0.55 * 1.37 + vec2<f32>(7.1, 3.4), t * 1.21);
    let fade = smoothstep(0.02, 0.5, below) * exp(-below * 0.12);
    let l = normalize(u.light_dir);
    return c * fade * max(l.y, 0.0) * wp.look.w * 0.9 * sun_share(vis);
}
"#;

const SURFACE_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> wp: WaterParams;
@group(1) @binding(1) var<storage, read> cells: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> corners: array<u32>;
@group(1) @binding(3) var<storage, read> cell_col: array<u32>;
@group(1) @binding(4) var<storage, read> draw_list: array<u32>;
@group(1) @binding(5) var refract_tex: texture_2d<f32>;
@group(1) @binding(6) var depth_tex: texture_2d<f32>;
@group(1) @binding(7) var lin: sampler;
// Per cell: foam, when it was set, when the cell was last wet.
@group(1) @binding(8) var<storage, read> marks: array<vec4<f32>>;
@group(1) @binding(9) var<storage, read> edge_cells: array<u32>;
@group(1) @binding(10) var surf_tex: texture_2d<f32>;

const NO_CELL: u32 = 0xffffffffu;

fn foam_of(i: u32) -> f32 {
    let m = marks[i];
    return m.x * exp(-(wp.region_max.z - m.y) / FOAM_SECONDS);
}

fn wetness_of(i: u32) -> f32 {
    return exp(-max(wp.region_max.z - marks[i].z, 0.0) / DRYING_SECONDS);
}

fn is_wet(i: u32) -> bool {
    if i == NO_CELL {
        return false;
    }
    return cells[i].y > DRAW_DEPTH;
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_p: vec3<f32>,
    @location(1) grad: vec2<f32>,
    @location(2) flow: vec2<f32>,
    @location(3) depth: f32,
    // Foam (water) or wetness (wet ground, where depth < 0).
    @location(4) foam: f32,
    @location(5) overlay: f32,
    // 1 less the upward part of the normal, whose other parts are -grad: 0
    // but on a breaking wave, whose crest hangs over.
    @location(6) lean: f32,
    // The surf here: whitewater, the lace behind it, the thin top of a crest
    // about to break, and how open the shore lies (0 without surf).
    @location(7) surf: vec4<f32>,
    // How the wave here runs (m/s), and how much of its foam runs with it:
    // all of the tumbling front, none of the lace that is left behind.
    @location(8) run: vec3<f32>,
    // The place here on a sheet laid down over the wave, see `laid_down`.
    @location(9) laid: vec2<f32>,
};

@vertex
fn vs_surface(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let entry = draw_list[ii];
    let cell = entry & ~SAND_BIT;
    var order = array<u32, 6>(0u, 1u, 3u, 0u, 3u, 2u);
    let k = order[vi];
    let cells_x = u32(wp.region.w);
    let col = cell_col[cell];
    let cx = col % cells_x;
    let cz = col / cells_x;
    var xz = wp.region.xy + vec2<f32>(f32(cx + (k & 1u)), f32(cz + (k >> 1u))) * wp.region.z;

    // Wet ground: a quad a little above the ground that darkens what is
    // behind it (the fragment shader checks it is the ground).
    if (entry & SAND_BIT) != 0u {
        var ground = 0.0;
        var wet = 0.0;
        var n = 0.0;
        for (var j = 0u; j < 4u; j++) {
            let c = corners[cell * 16u + k * 4u + j];
            if c != NO_CELL && cells[c].y >= 0.0 && cells[c].y <= DRAW_DEPTH {
                ground += cells[c].x - cells[c].y;
                wet += wetness_of(c);
                n += 1.0;
            }
        }
        var sand: VsOut;
        sand.world_p = vec3<f32>(xz.x, ground / max(n, 1.0) + 0.25, xz.y);
        sand.clip = on_screen(vec4<f32>(sand.world_p, 1.0));
        sand.grad = vec2<f32>(0.0);
        sand.flow = vec2<f32>(0.0);
        sand.depth = -1.0;
        sand.foam = wet / max(n, 1.0);
        return sand;
    }

    // A dry quad beside water sits at its neighbour's level and runs into
    // the bank, where the depth test trims it to the true shoreline.
    var fallback = -1e9;
    if is_wet(cell) {
        fallback = cells[cell].x;
    } else {
        for (var j = 0u; j < 16u; j++) {
            let n = corners[cell * 16u + j];
            if is_wet(n) {
                fallback = max(fallback, cells[n].x);
            }
        }
    }
    // Water level at this corner: mean of the wet cells meeting here.
    var level = 0.0;
    var wet_count = 0.0;
    var flow = vec2<f32>(0.0);
    var depth = 0.0;
    var foam = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let n = corners[cell * 16u + k * 4u + j];
        if is_wet(n) {
            let c = cells[n];
            level += c.x;
            wet_count += 1.0;
            flow += c.zw;
            depth += c.y;
            foam += foam_of(n);
        }
    }
    if wet_count > 0.0 {
        level /= wet_count;
        flow /= wet_count;
        depth /= wet_count;
        foam /= wet_count;
    } else {
        level = fallback;
    }
    // Each cell around the corner votes for a height: wet ones their
    // surface; dry ones the water level where their ground is higher (a
    // bank: the flat plane runs into it and the depth test draws the
    // shoreline), else their ground (a sheet thinning out downhill lies on
    // the slope instead of floating off it).
    var h: array<f32, 4>;
    var sum = 0.0;
    var count = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let n = corners[cell * 16u + k * 4u + j];
        if n == NO_CELL {
            h[j] = level;
            continue;
        }
        let c = cells[n];
        var v = c.x;
        if !is_wet(n) {
            let ground = select(c.x - c.y, c.x, c.y <= 0.0);
            v = min(ground - 0.03, level);
        }
        h[j] = v;
        sum += v;
        count += 1.0;
    }
    var height = select(level, sum / count, count > 0.0);
    let inv = 0.5 / wp.region.z;
    var grad = vec2<f32>((h[1] + h[3]) - (h[0] + h[2]), (h[2] + h[3]) - (h[0] + h[1])) * inv;

    var out: VsOut;
    let at_sea = 1.0 - smoothstep(0.3, 0.6, abs(level - wp.sea.x));
    if wp.surf.w > 0.0 && at_sea > 0.0 {
        if abs(fallback - wp.sea.x) < 0.45 && patch_step(vec2<i32>(i32(cx), i32(cz)) / 8) < 8u {
            // A fine patch draws the sea here.
            out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
            return out;
        }
        xz = gathered_corner(vec2<i32>(i32(cx + (k & 1u)), i32(cz + (k >> 1u))), xz);
        let waves = sea_waves(xz, wp.region.z);
        out.surf = waves.surf;
        out.run = waves.run;
        out.laid = waves.laid;
        let w = waves.slope * at_sea;
        height += w.x;
        grad += w.yz;
        depth = max(depth + w.x, 0.02);
    }
    out.world_p = vec3<f32>(xz.x, height, xz.y);
    out.clip = on_screen(vec4<f32>(out.world_p, 1.0));
    out.grad = grad;
    out.flow = flow;
    out.depth = depth;
    out.foam = foam;
    return out;
}

// Distance of far-sea ring `r` outside the region: 3 m first, then
// growing by 7 % per ring (100 rings reach about 40 km).
fn sea_ring(r: f32) -> f32 {
    return 3.0 * (pow(1.07, r) - 1.0) / 0.07;
}

fn cells_z() -> u32 {
    return u32(round((wp.region_max.y - wp.region.y) / wp.region.z));
}

// The far sea has one segment per edge cell on every ring.
fn perimeter() -> u32 {
    return 2u * (u32(wp.region.w) + cells_z());
}

// Perimeter step `s` as (side, position along it, side length), walking
// +x along z = min, +z along x = max, -x along z = max, -z along x = min.
fn sea_side(s: u32) -> vec3<u32> {
    let nx = u32(wp.region.w);
    let nz = cells_z();
    let p = s % perimeter();
    if p < nx {
        return vec3<u32>(0u, p, nx);
    }
    if p < nx + nz {
        return vec3<u32>(1u, p - nx, nz);
    }
    if p < 2u * nx + nz {
        return vec3<u32>(2u, p - nx - nz, nx);
    }
    return vec3<u32>(3u, p - 2u * nx - nz, nz);
}

// A point on ring `r` at perimeter step `s`.
fn sea_point(s: u32, r: u32) -> vec2<f32> {
    let side = sea_side(s);
    let t = f32(side.y) / f32(side.z);
    let e = sea_ring(f32(r));
    let lo = wp.region.xy - vec2<f32>(e);
    let hi = wp.region_max.xy + vec2<f32>(e);
    switch side.x {
        case 0u: { return vec2<f32>(mix(lo.x, hi.x, t), lo.y); }
        case 1u: { return vec2<f32>(hi.x, mix(lo.y, hi.y, t)); }
        case 2u: { return vec2<f32>(mix(hi.x, lo.x, t), hi.y); }
        default: { return vec2<f32>(lo.x, mix(hi.y, lo.y, t)); }
    }
}

// The simulated water where perimeter step `s` meets the edge, exactly as
// the edge of the surface mesh has it: surface height, depth, current, and
// how many of the two edge cells there are wet.
struct Edge {
    height: f32,
    depth: f32,
    flow: vec2<f32>,
    wet: f32,
};

fn edge_at(s: u32) -> Edge {
    let n = perimeter();
    var e: Edge;
    e.height = 0.0;
    e.depth = 0.0;
    e.flow = vec2<f32>(0.0);
    e.wet = 0.0;
    for (var j = 0u; j < 2u; j++) {
        let c = edge_cells[(s + n - 1u + j) % n];
        if is_wet(c) {
            e.height += cells[c].x;
            e.depth += cells[c].y;
            e.flow += cells[c].zw;
            e.wet += 1.0;
        }
    }
    let k = 1.0 / max(e.wet, 1.0);
    e.height *= k;
    e.depth *= k;
    e.flow *= k;
    return e;
}

// Along the side and outwards, for perimeter step `s`.
fn sea_axes(s: u32) -> array<vec2<f32>, 2> {
    switch sea_side(s).x {
        case 0u: { return array<vec2<f32>, 2>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, -1.0)); }
        case 1u: { return array<vec2<f32>, 2>(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0)); }
        case 2u: { return array<vec2<f32>, 2>(vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 1.0)); }
        default: { return array<vec2<f32>, 2>(vec2<f32>(0.0, -1.0), vec2<f32>(-1.0, 0.0)); }
    }
}

// Width (m) of the band outside the region over which the simulated edge
// (its waves, currents and depth) turns into the open sea.
const SEA_BLEND: f32 = 60.0;

// The open sea beyond the simulated region, with the incoming swell. It
// starts as the simulated edge and turns into the open-sea swell over
// SEA_BLEND metres, so neither the level nor the slope steps at the edge.
@vertex
fn vs_sea(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    var order = array<u32, 6>(0u, 1u, 3u, 0u, 3u, 2u);
    let k = order[vi];
    let per_ring = perimeter();
    let s = ii % per_ring + (k & 1u);
    let r = ii / per_ring + (k >> 1u);
    let xz = sea_point(s, r);
    // Spacing of the mesh here: waves much shorter only alias.
    let spacing = max(sea_ring(f32(r) + 1.0) - sea_ring(f32(r)), distance(sea_point(s + 1u, r), xz));
    let waves = sea_waves(xz, spacing);
    let w = waves.slope;
    // With surf the waves run through the edge; what is blended is the
    // still water under them. Without, the simulated edge has its own.
    let over = select(0.0, 1.0, wp.surf.w > 0.0);
    let open_y = wp.sea.x + w.x * (1.0 - over);
    var y = open_y;
    var grad = w.yz;
    var flow = vec2<f32>(0.0);
    var depth = max(wp.sea.z, 2.0);
    let e = edge_at(s);
    let x = sea_ring(f32(r)) / SEA_BLEND;
    if e.wet > 0.0 && x < 1.0 {
        let f = x * x * (3.0 - 2.0 * x);
        let df = 6.0 * x * (1.0 - x) / SEA_BLEND;
        let axes = sea_axes(s);
        // Slope of the simulated edge along the side.
        let e0 = edge_at(s + per_ring - 1u);
        let e1 = edge_at(s + 1u);
        var along = 0.0;
        if e0.wet > 0.0 && e1.wet > 0.0 {
            along = (e1.height - e0.height) * 0.5 / wp.region.z;
        }
        y = mix(e.height, open_y, f);
        grad = mix(axes[0] * along + w.yz * over, w.yz, f) + axes[1] * (open_y - e.height) * df;
        flow = e.flow * (1.0 - f);
        depth = mix(max(e.depth, 0.05), depth, f);
    }
    y += w.x * over;
    var out: VsOut;
    out.world_p = vec3<f32>(xz.x, y, xz.y);
    out.clip = on_screen(vec4<f32>(out.world_p, 1.0));
    out.grad = grad;
    out.flow = flow;
    out.depth = depth;
    out.foam = 0.0;
    out.surf = waves.surf;
    out.run = waves.run;
    out.laid = waves.laid;
    return out;
}

// Offset of the surf's tables in `edge_cells`: per column the cell that holds
// the sea, per patch of 8x8 cells how finely it is drawn, then the patches
// to draw.
fn patches_across() -> vec2<i32> {
    return vec2<i32>(i32(wp.region.w) / 8, i32(cells_z()) / 8);
}

// Lattice steps (of a 64th of a patch) between the vertices the sea is
// drawn with in patch `c`: 1, 2 or 4, or 8 where the cells draw it.
fn patch_step(c: vec2<i32>) -> u32 {
    let n = patches_across();
    if any(c < vec2<i32>(0)) || any(c >= n) {
        return 8u;
    }
    return edge_cells[perimeter() + u32(wp.region.w) * cells_z() + u32(c.y * n.x + c.x)];
}

fn patch_corner(ii: u32) -> vec2<i32> {
    let n = patches_across();
    let list = perimeter() + u32(wp.region.w) * cells_z() + u32(n.x * n.y);
    let i = i32(edge_cells[list + ii]);
    return vec2<i32>(i % n.x, i / n.x);
}

// What the simulation adds to the still sea at `p` (a wake, a splash):
// height over the still level, foam, current.
fn sea_rest(p: vec2<f32>) -> vec4<f32> {
    let g = (p - wp.region.xy) / wp.region.z - 0.5;
    let i = floor(g);
    let f = g - i;
    let hi = vec2<i32>(i32(wp.region.w), i32(cells_z())) - 1;
    var out = vec4<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        let c = clamp(vec2<i32>(i) + vec2<i32>(k & 1, k >> 1u), vec2<i32>(0), hi);
        let cell = edge_cells[perimeter() + u32(c.y) * u32(wp.region.w) + u32(c.x)];
        if cell == NO_CELL {
            continue;
        }
        let weight = select(1.0 - f.x, f.x, (k & 1) == 1) * select(1.0 - f.y, f.y, k > 1);
        let s = cells[cell];
        if is_wet(cell) {
            let lift = s.x - wp.sea.x;
            if abs(lift) < 0.45 {
                out += weight * vec4<f32>(lift, foam_of(cell), s.zw);
            }
        } else if s.y == 0.0 {
            // Dry ground below the sea stays dry: go under it.
            out.x += weight * min(s.x - 0.3 - wp.sea.x, 0.0);
        }
    }
    return out;
}

fn surf_look(w: Wave, shore: Shore) -> vec4<f32> {
    return vec4<f32>(w.white, w.trail, w.crest, shore.open);
}

// See VsOut.run.
fn surf_running(w: Wave, shore: Shore) -> vec3<f32> {
    return vec3<f32>(surf_run(shore), 1.0 - smoothstep(0.05, 0.5, w.behind));
}

// The waves of the sea at `p` over its still level: height, d/dx, d/dz, for a
// mesh with vertices `spacing` apart.
struct SeaWaves {
    slope: vec3<f32>,
    // See VsOut.surf and VsOut.run.
    surf: vec4<f32>,
    run: vec3<f32>,
    laid: vec2<f32>,
};

fn sea_waves(p: vec2<f32>, spacing: f32) -> SeaWaves {
    var out: SeaWaves;
    let swell = swell_at(p, spacing);
    out.slope = swell;
    out.laid = p;
    if wp.surf.w <= 0.0 {
        return out;
    }
    let shore = shore_at(p);
    let deep = deep_share(shore);
    let share = (1.0 - deep) * (1.0 - smoothstep(2.0, 6.0, spacing));
    if share <= 0.0 {
        out.slope = swell * deep;
        return out;
    }
    let t = wp.sea.y;
    let e = 0.6;
    let wave = surf_wave(p, shore, t, wp.surf.x);
    let w = wave.eta;
    let wx = surf_wave(p + vec2<f32>(e, 0.0), shore_beside(shore, vec2<f32>(e, 0.0)), t, wp.surf.x).eta;
    let wz = surf_wave(p + vec2<f32>(0.0, e), shore_beside(shore, vec2<f32>(0.0, e)), t, wp.surf.x).eta;
    out.slope = swell * deep + vec3<f32>(w, (wx - w) / e, (wz - w) / e) * share;
    out.surf = surf_look(wave, shore);
    out.run = surf_running(wave, shore);
    out.laid = laid_down(p, shore, wave);
    return out;
}

fn shore_beside(shore: Shore, d: vec2<f32>) -> Shore {
    var out = shore;
    out.tau += dot(shore.tau_grad, d);
    out.depth += dot(shore.depth_grad, d);
    return out;
}

// A point of the sea's sheet with its breaking crests: they are thrown
// ahead of themselves, so a point moves sideways too. `lift` comes from
// `sea_rest`.
fn surf_point(p: vec2<f32>, shore: Shore, w: Wave, lift: f32) -> vec3<f32> {
    let t = wp.sea.y;
    let deep = deep_share(shore);
    let ahead = -shore.tau_grad / max(length(shore.tau_grad), 0.02);
    let still = (w.eta - w.drop) * (1.0 - deep);
    var up = 0.0;
    var out = 0.0;
    // Fine churn on top of the falling lip and the surge at its foot.
    let size = heap_size(w);
    if size > 0.0 {
        let heap = surf_heap(laid_down(p, shore, w), surf_run(shore), t, 0.0).x - 0.35;
        up = heap * size;
        out = heap * size * 0.76 * (1.0 - smoothstep(-0.05, 0.2, w.behind));
    }
    // What it leaves stands on for a while and sinks: no edge behind the front.
    let astir = surf_astir(w.trail) * smoothstep(0.0, 0.45, w.behind);
    if astir > 0.02 {
        let drift = surf_drift(p, surf_run(shore), t);
        up += (surf_left(drift, t, 0.0).x - 0.35) * astir * min(0.5 * w.high, 0.26);
    }
    let y = wp.sea.x + lift + still + up * (1.0 - deep) + swell_at(p, 1.0).x * deep;
    let q = p + ahead * ((w.lip + out) * (1.0 - deep));
    return vec3<f32>(q.x, y, q.y);
}

// Where `p` lies on a sheet laid down over the wave, not along the ground: on
// a steep front a pattern would else be drawn out into streaks.
fn laid_down(p: vec2<f32>, shore: Shore, w: Wave) -> vec2<f32> {
    let ahead = -shore.tau_grad / max(length(shore.tau_grad), 0.02);
    return p - ahead * ((w.eta - w.drop) * (1.0 - deep_share(shore)));
}

struct SurfVertex {
    at: vec3<f32>,
    normal: vec3<f32>,
    rest: vec4<f32>,
    depth: f32,
    surf: vec4<f32>,
    run: vec3<f32>,
    laid: vec2<f32>,
};

// The vertex that rests at `rest`, `spacing` from its neighbours, 0 where it
// has to stay there: beside cells, which do not move theirs.
fn surf_vertex(rest: vec2<f32>, spacing: f32) -> SurfVertex {
    var out: SurfVertex;
    var p = rest;
    var shore = shore_at(p);
    if spacing > 0.0 && shore.open > 0.0 {
        p = surf_gather(rest, shore, wp.sea.y, spacing);
        shore = shore_at(p);
    }
    out.rest = sea_rest(p);
    let e = 0.12;
    let ex = vec2<f32>(e, 0.0);
    let ez = vec2<f32>(0.0, e);
    let t = wp.sea.y;
    let wave = surf_wave(p, shore, t, wp.surf.x);
    let sx = shore_beside(shore, ex);
    let sz = shore_beside(shore, ez);
    out.surf = surf_look(wave, shore);
    out.run = surf_running(wave, shore);
    out.laid = laid_down(p, shore, wave);
    out.at = surf_point(p, shore, wave, out.rest.x);
    let a = surf_point(p + ex, sx, surf_wave(p + ex, sx, t, wp.surf.x), out.rest.x);
    let b = surf_point(p + ez, sz, surf_wave(p + ez, sz, t, wp.surf.x), out.rest.x);
    out.normal = normalize(cross(b - out.at, a - out.at));
    out.depth = max(shore.depth + out.at.y - wp.sea.x, 0.02);
    return out;
}

// Metres between the vertices at vertex `at` of patch `c`, the widest of all
// the patches that share it, so that each of them places it alike; 0 where
// cells share it.
fn vertex_spacing(c: vec2<i32>, at: vec2<u32>) -> f32 {
    let side = select(vec2<i32>(0), vec2<i32>(-1), at == vec2<u32>(0u)) + select(vec2<i32>(0), vec2<i32>(1), at == vec2<u32>(64u));
    let step = max(
        max(patch_step(c), patch_step(c + side)),
        max(patch_step(c + vec2<i32>(side.x, 0)), patch_step(c + vec2<i32>(0, side.y))),
    );
    return select(f32(step) * wp.region.z * 0.125, 0.0, step > 4u);
}

// Where the corner `at` of the cells, at `rest`, is drawn while a wave passes.
// A crest is thinner than a cell: corners that stayed where they are would
// catch it here and miss it there, and draw it as a row of lumps. They keep
// still where a fine patch or the open sea outside joins on.
fn gathered_corner(at: vec2<i32>, rest: vec2<f32>) -> vec2<f32> {
    let cells = vec2<i32>(i32(wp.region.w), i32(cells_z()));
    if any(at <= vec2<i32>(0)) || any(at >= cells) {
        return rest;
    }
    let a = (at - 1) / 8;
    let b = at / 8;
    if min(min(patch_step(a), patch_step(b)), min(patch_step(vec2<i32>(a.x, b.y)), patch_step(vec2<i32>(b.x, a.y)))) < 8u {
        return rest;
    }
    let shore = shore_at(rest);
    if shore.open <= 0.0 {
        return rest;
    }
    return surf_gather(rest, shore, wp.sea.y, wp.region.z);
}

// Vertex `at` (0..64 each way) of patch `c`, and the two neighbours along the
// patch's edge that a coarser patch beside it draws a straight line between.
@vertex
fn vs_surf(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let c = patch_corner(ii);
    let at = vec2<u32>(vi % 65u, vi / 65u);
    var step = 1u;
    if at.x == 0u { step = max(step, patch_step(c + vec2<i32>(-1, 0))); }
    if at.x == 64u { step = max(step, patch_step(c + vec2<i32>(1, 0))); }
    var along = vec2<u32>(0u, at.y % step);
    if along.y == 0u {
        step = 1u;
        if at.y == 0u { step = max(step, patch_step(c + vec2<i32>(0, -1))); }
        if at.y == 64u { step = max(step, patch_step(c + vec2<i32>(0, 1))); }
        along = vec2<u32>(at.x % step, 0u);
    }
    let size = wp.region.z * 8.0;
    let corner = wp.region.xy + vec2<f32>(c) * size;
    let scale = size / 64.0;
    let start = at - along;
    var v = surf_vertex(corner + vec2<f32>(start) * scale, vertex_spacing(c, start));
    let f = f32(along.x + along.y) / f32(step);
    if f > 0.0 {
        let end = start + select(vec2<u32>(step, 0u), vec2<u32>(0u, step), along.y > 0u);
        let w = surf_vertex(corner + vec2<f32>(end) * scale, vertex_spacing(c, end));
        v.at = mix(v.at, w.at, f);
        v.normal = normalize(mix(v.normal, w.normal, f));
        v.rest = mix(v.rest, w.rest, f);
        v.depth = mix(v.depth, w.depth, f);
        v.surf = mix(v.surf, w.surf, f);
        v.run = mix(v.run, w.run, f);
        v.laid = mix(v.laid, w.laid, f);
    }
    var out: VsOut;
    out.world_p = v.at;
    out.clip = on_screen(vec4<f32>(v.at, 1.0));
    out.grad = -v.normal.xz;
    out.lean = 1.0 - v.normal.y;
    out.flow = v.rest.zw;
    out.foam = v.rest.y;
    out.surf = v.surf;
    out.run = v.run;
    out.laid = v.laid;
    out.depth = v.depth;
    return out;
}

// How far above the sand the sheet that carries the swash is drawn (m).
const SWASH_OVER: f32 = 0.35;

@vertex
fn vs_swash(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let size = wp.region.z * 8.0;
    let p = wp.region.xy
        + (vec2<f32>(patch_corner(ii)) + vec2<f32>(f32(vi % 65u), f32(vi / 65u)) / 64.0) * size;
    var out: VsOut;
    out.world_p = vec3<f32>(p.x, wp.sea.x - shore_at(p).depth + SWASH_OVER, p.y);
    out.clip = on_screen(vec4<f32>(out.world_p, 1.0));
    return out;
}

struct SprayOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_p: vec3<f32>,
    // Across the splash, -1..1.
    @location(1) across: vec2<f32>,
    // How far it has come apart 0..1, how much of it there is, a number of its
    // own, and how big it is in metres.
    @location(2) @interpolate(flat) state: vec4<f32>,
};

// Splashes of a patch near the eye, and of one farther off.
const SPRAY_NEAR: u32 = 640u;
const SPRAY_MID: u32 = 96u;
const SPRAY_GONE_M: f32 = 72.0;

// What a breaking front throws up. Nobody keeps a list: each splash has a home
// on the water and flies when the front of a wave comes by there, so where it
// is follows from the clock alone.
@vertex
fn vs_spray(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SprayOut {
    var out: SprayOut;
    out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    let many = select(SPRAY_NEAR, SPRAY_MID, vi >= 6u);
    let size = wp.region.z * 8.0;
    let corner = wp.region.xy + vec2<f32>(patch_corner(ii / many)) * size;
    let cell = vec2<i32>(round(corner / size));
    let seed = surf_hash(ii % many + 1u);
    let home = corner + vec2<f32>(surf_unit(seed, cell.x, cell.y), surf_unit(seed + 1u, cell.x, cell.y)) * size;
    let shore = shore_at(home);
    if shore.open <= 0.02 || shore.depth < -0.1 || shore.depth > 4.0 {
        return out;
    }
    let period = wp.surf.y;
    let phi = (wp.sea.y + shore.tau) / period;
    let n = i32(floor(phi + 0.5));
    let own = seed + u32(n) * 31u;
    let r = vec4<f32>(surf_unit(own, cell.x, cell.y), surf_unit(own + 1u, cell.x, cell.y), surf_unit(own + 2u, cell.x, cell.y), surf_unit(own + 3u, cell.x, cell.y));
    let since = (phi - f32(n) + surf_late(home, n)) * period;
    // It flies off somewhere on the front, for less than a second.
    let life = 0.38 + 0.42 * r.x;
    if since < -0.26 || since > life {
        return out;
    }
    let w = surf_wave(home, shore, wp.sea.y - since, wp.surf.x);
    // Take off where the tongue hits the trough, in bursts. Sample the
    // impact only at launch, so it cannot change the path in mid-flight.
    let age = since + min(0.26, w.front * (0.65 + 1.2 * r.y));
    let falls = w.impact;
    if age <= 0.0 || age >= life || w.high < 0.05 || r.z > falls {
        return out;
    }
    let run = surf_run(shore);
    let speed = length(run);
    let ahead = run / max(speed, 0.05);
    let side = vec2<f32>(-ahead.y, ahead.x);
    let own2 = vec3<f32>(surf_unit(own + 4u, cell.x, cell.y), surf_unit(own + 5u, cell.x, cell.y), surf_unit(own + 6u, cell.x, cell.y));
    let lively = sqrt(SURF_G * w.high);
    let flat_v = ahead * speed * (0.85 + 0.65 * own2.x) + side * (own2.y - 0.5) * lively * 1.2;
    let up_v = lively * (0.55 + 0.98 * own2.z * own2.z) * (0.65 + 0.55 * falls);
    let from_y = wp.sea.x + w.high * (0.18 + 0.50 * r.w);
    let at = vec3<f32>(
        home.x + flat_v.x * age,
        from_y + up_v * age - 0.5 * SURF_G * age * age,
        home.y + flat_v.y * age,
    );
    let to_eye = u.eye - at;
    let dist = length(to_eye);
    if dist > SPRAY_GONE_M || dist < 0.6 {
        return out;
    }
    let u1 = age / life;
    // Stretched the way it flies.
    let v = to_eye / dist;
    let flight = vec3<f32>(flat_v.x, up_v - SURF_G * age, flat_v.y);
    var long_ = flight - v * dot(flight, v);
    let pace = length(long_);
    long_ = select(vec3<f32>(0.0, 1.0, 0.0), long_ / max(pace, 1e-3), pace > 0.05);
    let wide = normalize(cross(long_, v));
    let big = (0.05 + 0.15 * r.w * r.w + 0.10 * falls * own2.x) * min(0.5 + w.high, 1.3) * (0.7 + 0.9 * u1) * select(1.0, 1.7, many == SPRAY_MID);
    var order = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let q = order[vi % 6u];
    let p = at + (wide * q.x + long_ * q.y * (1.0 + 0.12 * min(pace, 5.0))) * big;
    out.world_p = p;
    out.clip = on_screen(vec4<f32>(p, 1.0));
    out.across = q;
    let shown = smoothstep(0.0, 0.12, u1) * (1.0 - smoothstep(0.75, 1.0, u1)) * (1.0 - smoothstep(0.8 * SPRAY_GONE_M, SPRAY_GONE_M, dist)) * smoothstep(0.6, 1.4, dist);
    out.state = vec4<f32>(u1, shown, f32(own & 0xffffu), big);
    return out;
}

// Drops of all sizes, up to one in each square of 1: how much of a pixel
// `pixel` wide they cover at `p`, where a share `thick` of the squares has one
// (x), and how bright the drop there is (y).
fn spray_drops(p: vec2<f32>, thick: f32, pixel: f32, seed: u32) -> vec2<f32> {
    let i = floor(p);
    let c = vec2<i32>(i);
    let soft = max(pixel, 0.25);
    var out = vec2<f32>(0.0, 1.0);
    for (var z = -1; z <= 1; z++) {
        for (var x = -1; x <= 1; x++) {
            let k = surf_unit(seed, c.x + x, c.y + z);
            if k >= thick {
                continue;
            }
            let mid = vec2<f32>(f32(x), f32(z)) + 0.2 + 0.6 * vec2<f32>(fract(k * 57.0), fract(k * 911.0));
            let wide = 0.16 + 0.6 * (thick - k);
            let d = distance(p - i, mid);
            let cover = 1.0 - smoothstep(wide - 0.5 * soft, wide + 0.5 * soft, d);
            if cover > out.x {
                // Lighter in its middle than round its rim.
                out = vec2<f32>(cover, 0.95 + 0.4 * fract(k * 177.0) - 0.25 * d / wide);
            }
        }
    }
    // Drops smaller than a pixel only tint it.
    return mix(out, vec2<f32>(thick * 0.5, 1.02), smoothstep(0.5, 1.5, pixel));
}

@fragment
fn fs_spray(in: SprayOut) -> @location(0) vec4<f32> {
    let r = length(in.across);
    if r >= 1.0 {
        discard;
    }
    // A clot of foam that comes apart into drops.
    let q = in.across * in.state.w + vec2<f32>(in.state.z * 0.37, in.state.z * 0.11);
    let pixel = distance(u.eye, in.world_p) * 1.2 * wp.screen.w;
    let thick = (1.0 - r * r) * (1.0 - 0.8 * in.state.x);
    let big = spray_drops(q * 23.0, thick * 0.8, pixel * 23.0, 95u);
    let small = spray_drops(q * 58.0, thick * 0.6 + 0.16 * (1.0 - r), pixel * 58.0, 96u);
    let there = max(big.x, small.x) * in.state.y;
    if there < 0.02 {
        discard;
    }
    let p = in.world_p;
    let v = normalize(u.eye - p);
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), v));
    let n = normalize(v * 0.6 + vec3<f32>(0.0, 0.5, 0.0) + right * in.across.x * 0.6 + vec3<f32>(0.0, in.across.y * 0.5, 0.0));
    let light = scene_light();
    let vis = sun_visibility(p, vec3<f32>(0.0, 1.0, 0.0), u.eye);
    let color = haze(foam_colour(p, select(small.y, big.y, big.x > small.x), n, vis, sky_seen(p), light), p);
    return vec4<f32>(color * there, there);
}

// Foam lies in a net of bubbles that opens up as it dies: 1 where there is
// foam, for `amount` 0..1 of it.
fn foam_net(p: vec2<f32>, amount: f32, footprint: f32) -> f32 {
    if amount <= 0.01 {
        return 0.0;
    }
    let t = wp.eye_water.z;
    // Bent twice, so that no strand runs straight.
    var bent = p + (vec2<f32>(water_noise(p * 0.7), water_noise(p * 0.7 + 31.7)) - 0.5) * 1.5;
    bent += (vec2<f32>(water_noise(p * 2.9 + 5.1), water_noise(p * 2.9 + 47.3)) - 0.5) * 0.42;
    let rough = footprint < 0.25;
    if rough {
        bent += (vec2<f32>(water_noise(p * 9.0 + 2.7), water_noise(p * 9.0 + 19.9)) - 0.5) * 0.1;
    }
    let broad = amount * (0.35 + 1.3 * water_noise(p * 0.37 + 7.3));
    let blur = 0.09 + footprint * 1.4;
    let big = voronoi_gap(bent * 1.5, t * 0.35);
    let reach = broad * 0.62;
    var cover = smoothstep(reach + blur, reach - blur, big);
    if rough {
        // Bubbles make the strands themselves a net.
        let small = voronoi_gap(bent * 5.3 + 3.1, t * 0.6);
        cover *= 0.3 + 0.7 * smoothstep(broad * 1.2 + 0.15, broad * 1.2 - 0.1, small);
        let froth = water_noise(p * 5.7 + 11.3) * water_noise(p * 1.7 + 3.9) * 1.6;
        cover = max(cover, froth * smoothstep(broad * 0.45 + 0.12, broad * 0.45 - 0.05, small) * smoothstep(0.15, 0.6, broad));
    }
    cover = clamp(cover + smoothstep(0.7, 0.95, amount), 0.0, 1.0);
    // Too far off to tell the strands: their share of the surface.
    return mix(cover, smoothstep(0.05, 1.0, amount), smoothstep(0.15, 0.6, footprint));
}

// What lamps and torches add to foam: all the light it has in a cave.
fn foam_lamps(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return lamp_light(vec3<f32>(1.0), n, normalize(u.eye - p), p, 1.0, 0.0);
}

// Light and dark in foam, about 1.
fn foam_grain(p: vec2<f32>) -> f32 {
    return 0.5 + 0.34 * water_noise(p * 0.55 + vec2<f32>(wp.sea.y * 0.35, 0.0)) + 0.24 * water_noise(p * 1.7) + 0.2 * water_noise(p * 7.0) + 0.2 * water_noise(p * 23.0);
}

// Foam at `p`: how much of it (x), its grain (y) and its tilt (zw). `white`
// tumbles with a wave that runs along `run` (see VsOut.run), at `laid` on it;
// `lace` drifts behind it.
fn surf_foam(p: vec3<f32>, white: f32, lace: f32, run: vec3<f32>, laid: vec2<f32>, footprint: f32) -> vec4<f32> {
    let still = max(lace, white * min(2.0 - 2.0 * run.z, 1.0) * 0.66);
    let riding = white * min(2.0 * run.z, 1.0);
    var drift = p.xz;
    if still > 0.01 {
        drift = surf_drift(p.xz, run.xy, wp.sea.y);
    }
    var out = vec4<f32>(foam_net(drift, still, footprint), foam_grain(drift), 0.0, 0.0);
    let fine = 1.0 - smoothstep(0.1, 0.4, footprint);
    // Behind the front its froth is as rough as the front itself, then it
    // settles and tears open, here sooner and there later.
    let astir = clamp(surf_astir(lace) * (0.5 + water_noise(drift * 0.45 + 3.7)), 0.0, 1.0);
    if astir > 0.02 {
        let left = surf_left(drift, wp.sea.y, fine);
        let from_ = mix(1.05, 0.2, sqrt(astir));
        let cover = smoothstep(from_ - 0.12, from_ + 0.14, left.x);
        let rough = smoothstep(0.02, 0.45, astir);
        out.x = max(out.x, cover);
        out.y = mix(out.y, 0.36 + 0.86 * smoothstep(0.22, 0.95, left.x), rough);
        out.z = -left.y * 0.4 * rough;
        out.w = -left.z * 0.4 * rough;
    }
    if riding > 0.01 {
        let heap = surf_heap(laid, run.xy, wp.sea.y, fine);
        // White on its lumps, and the water shows in the creases.
        let from_ = mix(0.85, 0.24, smoothstep(0.0, 0.95, riding));
        let cover = smoothstep(from_ - 0.12, from_ + 0.14, heap.x) * smoothstep(0.0, 0.16, riding);
        let share = cover / max(cover + out.x * (1.0 - cover), 0.001);
        // Its creases lie in the shade of its lumps.
        out.y = mix(out.y, 0.39 + 0.86 * smoothstep(0.22, 0.94, heap.x), share);
        out.z = mix(out.z, -heap.y * 0.4, share);
        out.w = mix(out.w, -heap.z * 0.4, share);
        out.x = max(out.x, cover);
    }
    return out;
}

fn foam_colour(p: vec3<f32>, grain: f32, n: vec3<f32>, vis: f32, seen: f32, light: SceneLight) -> vec3<f32> {
    // Light goes some way into froth and comes out round the corner.
    let lit = clamp((dot(n, light.dir) + 0.25) / 1.25, 0.0, 1.0);
    let sun = u.light_color * (0.25 + 0.75 * lit) * (1.0 - u.ambient) * vis;
    let sky = sky_irradiance(normalize(n + vec3<f32>(0.0, 1.0, 0.0)), light) * u.ambient * seen;
    // Not as white as snow: in the noon sun its lumps and hollows would all
    // burn out to one white.
    return (sun + sky + foam_lamps(p, n)) * grain * 0.86;
}

// Water between the grains deepens a colour.
fn wetted(color: vec3<f32>) -> vec3<f32> {
    return mix(vec3<f32>(dot(color, vec3<f32>(0.333))), color, 1.3);
}

// Foam on the sheet over the bed at `ground`: its foaming edge, the lace
// behind that, and a line of froth that stays where the sheet turned.
fn swash_foam(ground: vec3<f32>, shore: Shore, sheet: Swash, footprint: f32) -> f32 {
    let rise = ground.y - wp.sea.x;
    let film = sheet.reach - rise;
    let up = 0.33 * wp.surf.y;
    let young = 1.0 - smoothstep(0.7 * up, 2.2 * up, sheet.since);
    let edge = smoothstep(-0.004, 0.004, film) * exp(-max(film, 0.0) / mix(0.012, 0.04, young)) * mix(0.55, 1.0, young);
    let lace = smoothstep(0.0, 0.03, film) * (0.18 + 0.4 * young) * (1.0 - smoothstep(2.2, 7.6, sheet.since));
    let line = exp(-pow((rise - sheet.peak) / 0.012, 2.0)) * smoothstep(up, 1.4 * up, sheet.since) * exp(-(sheet.since - up) / 2.5) * 0.6;
    // A wave that only just arrives has not foamed yet.
    let grown = smoothstep(0.0, 0.7, sheet.since);
    return foam_net(ground.xz + swash_ride(shore, sheet), clamp(edge + max(lace, line), 0.0, 1.0) * grown, footprint);
}

// The sand a wave has run over, `scene` being its dry colour: a glossy dark
// band, the thin sheet of water sliding up and back in tongues, `film` metres
// deep, its foaming edge and the lace it leaves. `w` is how wet it is.
fn swash_colour(ground: vec3<f32>, scene: vec3<f32>, shore: Shore, sheet: Swash, film: f32, vis: f32, seen: f32) -> vec4<f32> {
    let rise = ground.y - wp.sea.x;
    let usual = swash_high(0.62 * wp.surf.x * shore.open, swash_slope(shore));
    let ragged = (water_noise(ground.xz * 0.7) - 0.5) * 0.25 + (water_noise(ground.xz * 3.1) - 0.5) * 0.08;
    let wet = max(1.0 - smoothstep(0.75, 1.2, rise / max(usual, 0.01) + ragged), smoothstep(-0.01, 0.005, film));
    if wet < 0.01 {
        return vec4<f32>(scene, 0.0);
    }
    let dist = distance(u.eye, ground);
    let v = (u.eye - ground) / max(dist, 1e-3);
    let footprint = dist * 1.2 * wp.screen.w / max(abs(v.y), 0.08);
    var color = mix(scene, wetted(scene) * 0.5, wet);
    let light = scene_light();
    let over = smoothstep(0.0, 0.03, film);
    // The sheet mirrors the sky; sand it has just left still shines.
    let g = ripple_grad(ground.xz, wp.eye_water.z, 0.37, footprint) * 0.22 * over;
    let sway = (vec2<f32>(water_noise(ground.xz * 0.9 + sheet.since * 0.4), water_noise(ground.xz * 0.9 + 17.0 - sheet.since * 0.3)) - 0.5) * 0.09 * over;
    let n = normalize(vec3<f32>(shore.lie.x - g.x - sway.x, 1.0, shore.lie.y - g.y - sway.y));
    var r = reflect(-v, n);
    r.y = abs(r.y) + 0.02;
    let gloss = wet * mix(0.55 * exp(-max(-film, 0.0) / 0.12), 1.0, over);
    let fresnel = (0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0)) * gloss * wp.region_max.w;
    let sky = sky_radiance(r, 0.12, light) * u.ambient * u.env_strength * seen;
    let screen = screen_sky(from_here(r, ground));
    let mirrored = haze(mix(sky, screen.rgb, screen.a * seen), ground);
    color = mix(color, mirrored, fresnel);
    let ride = swash_ride(shore, sheet);
    let foam = swash_foam(ground, shore, sheet, footprint);
    if foam > 0.0 {
        let white = haze(foam_colour(ground, foam_grain(ground.xz + ride), n, vis, seen, light), ground);
        color = mix(color, white, foam * 0.92);
    }
    return vec4<f32>(color, wet);
}

@fragment
fn fs_swash(in: VsOut) -> @location(0) vec4<f32> {
    let uv = in.clip.xy * wp.screen.zw;
    let d = scene_depth(in.clip.xy);
    if d <= 0.0 {
        discard;
    }
    let ground = world_at(uv, d);
    let rise = ground.y - wp.sea.x;
    // Only the ground itself, not what stands on it.
    if abs(ground.y - (in.world_p.y - SWASH_OVER)) > 0.5 || rise > 1.6 || rise < -1.5 {
        discard;
    }
    let shore = shore_at(ground.xz);
    if shore.open < 0.02 {
        discard;
    }
    let sheet = surf_swash(ground.xz, shore, wp.sea.y, wp.surf.x);
    let scene = textureSampleLevel(refract_tex, lin, uv, 0.0).rgb;
    let vis = sun_visibility(ground, vec3<f32>(0.0, 1.0, 0.0), u.eye);
    let look = swash_colour(ground, scene, shore, sheet, sheet.reach - rise, vis, sky_seen(ground));
    if look.w < 0.01 {
        discard;
    }
    return vec4<f32>(look.rgb, 1.0);
}

// Between the physical swell and the small flow ripples, keep a band
// of crossed wind waves. Evaluate slopes in metres on both sides of the
// simulation boundary. The longest crests bend around drifting gusts.
fn wind_sea(p: vec2<f32>, t: f32, footprint: f32) -> vec2<f32> {
    let along = wp.ocean.xy;
    let across = vec2<f32>(-along.y, along.x);
    let q = vec2<f32>(dot(p, along), dot(p, across));
    let gust = sin(q * vec2<f32>(0.051, 0.087) + q.yx * 0.032 - t * vec2<f32>(0.31, 0.13));
    let d = q + gust.yx * vec2<f32>(3.7, 2.4);
    // Four directions in the swell frame. Deep-water dispersion, w^2 = g k.
    let x = vec4<f32>(0.980, 0.819, 0.643, 0.342);
    let z = vec4<f32>(0.199, -0.574, 0.766, -0.940);
    let lengths = vec4<f32>(31.7, 20.3, 13.1, 8.4);
    let k = vec4<f32>(6.2831853) / lengths;
    let phase = k * (x * d.x + z * d.y) - sqrt(9.81 * k) * t;
    let visible = 1.0 - smoothstep(vec4<f32>(0.16), vec4<f32>(0.49), vec4<f32>(footprint) / lengths);
    let slope = cos(phase) * visible * (0.032 + 0.008 * gust.x);
    return along * dot(x, slope) + across * dot(z, slope);
}

// The wind's waves on a planet's open sea, seen from low over it to far up:
// crests of uneven length across the wind, in place of `wind_sea`, whose few
// even trains look woven over so wide a view.
fn crested_sea(p: vec2<f32>, t: f32, footprint: f32) -> vec2<f32> {
    var slope = vec2<f32>(0.0);
    var len = 34.0;
    for (var i = 0u; i < 6u; i++) {
        let seen = 1.0 - smoothstep(0.14, 0.42, footprint / len);
        if seen > 0.0 {
            let turn = (f32(i % 3u) - 1.0) * 0.42;
            let along = wp.ocean.xy * cos(turn) + vec2<f32>(-wp.ocean.y, wp.ocean.x) * sin(turn);
            let across = vec2<f32>(-along.y, along.x);
            let q = vec2<f32>(dot(p, along) - t * sqrt(1.56 * len), dot(p, across)) / (vec2<f32>(0.6, 1.7) * len);
            let n = lattice_noise(vec2<u32>(0u), q, 931u + i).yz;
            slope += (along * n.x + across * n.y * 0.35) * seen * 0.062;
        }
        len *= 0.47;
    }
    return slope;
}

// Crests of those waves that break here and there, 0 to 1. They run with the
// wind through gusts that drift slower, so each one comes up, runs a little
// way and goes.
fn white_caps(p: vec2<f32>, t: f32, footprint: f32) -> f32 {
    let clear = 1.0 - smoothstep(0.8, 3.0, footprint);
    if clear <= 0.0 {
        return 0.0;
    }
    let along = wp.ocean.xy;
    let q = vec2<f32>(dot(p, along), dot(p, vec2<f32>(-along.y, along.x)));
    let gust = lattice_noise(vec2<u32>(0u), (q - vec2<f32>(t * 2.5, 0.0)) / vec2<f32>(60.0, 85.0), 941u).x;
    let stretch = lattice_noise(vec2<u32>(0u), (q - vec2<f32>(t * 4.0, 0.0)) / vec2<f32>(6.0, 9.0), 942u).x;
    let breaks = smoothstep(0.38, 0.9, stretch + gust * 0.7);
    if breaks <= 0.0 {
        return 0.0;
    }
    // A crest is a line along which this noise passes 0: sharp in front, and
    // thinning out behind.
    let crest = lattice_noise(vec2<u32>(0u), (q - vec2<f32>(t * 5.0, 0.0)) / vec2<f32>(5.0, 14.0), 943u).x;
    let lace = lattice_noise(vec2<u32>(0u), (q - vec2<f32>(t * 3.0, 0.0)) / vec2<f32>(0.9, 0.7), 944u).x
        + 0.5 * lattice_noise(vec2<u32>(0u), q / vec2<f32>(0.37, 0.31), 945u).x;
    let back = crest / (0.06 + 0.16 * breaks);
    let thick = smoothstep(-0.06, 0.04, back) * (1.0 - smoothstep(0.1, 1.0, back)) * breaks;
    return sqrt(thick) * smoothstep(-0.45, 0.55, lace + thick * 0.4) * clear * 0.85;
}

// Slope of a handful of travelling deep-water waves around the wind.
// `footprint` is the size of a pixel on the surface: waves much shorter
// than that only alias, so they fade out.
fn ripple_grad(p: vec2<f32>, t: f32, len: f32, footprint: f32) -> vec2<f32> {
    var g = vec2<f32>(0.0);
    var l = len;
    var angle = 0.4;
    for (var i = 0; i < 6; i++) {
        let d = vec2<f32>(cos(angle), sin(angle));
        let k = 6.2831853 / l;
        let w = sqrt(9.81 * k);
        let phase = k * dot(d, p) - w * t + f32(i) * 1.7;
        let amp = l * 0.011 * smoothstep(2.0 * footprint, 6.0 * footprint, l);
        g += d * (amp * k * cos(phase));
        l *= 0.62;
        angle += 2.39996;
    }
    return g;
}

// Ripples carried along by the current: two copies advected on staggered
// cycles and cross-faded, so they flow without stretching.
fn flowing_ripples(p: vec2<f32>, flow: vec2<f32>, t: f32, len: f32, footprint: f32) -> vec2<f32> {
    let cycle = 3.0;
    let ph0 = fract(t / cycle);
    let ph1 = fract(t / cycle + 0.5);
    let g0 = ripple_grad(p - flow * (ph0 * cycle), t, len, footprint);
    let g1 = ripple_grad(p - flow * (ph1 * cycle) + vec2<f32>(17.3, 9.1), t, len, footprint);
    let w0 = 1.0 - abs(2.0 * ph0 - 1.0);
    return g0 * w0 + g1 * (1.0 - w0);
}

fn flowing_noise(p: vec2<f32>, flow: vec2<f32>, t: f32) -> f32 {
    let cycle = 2.0;
    let ph0 = fract(t / cycle);
    let ph1 = fract(t / cycle + 0.5);
    let a = water_noise(p - flow * (ph0 * cycle)) * 0.65 + water_noise((p - flow * (ph0 * cycle)) * 2.7) * 0.35;
    let b = water_noise(p - flow * (ph1 * cycle) + 5.3) * 0.65 + water_noise((p - flow * (ph1 * cycle)) * 2.7 + 3.1) * 0.35;
    let w0 = 1.0 - abs(2.0 * ph0 - 1.0);
    return a * w0 + b * (1.0 - w0);
}

// A stream's marks, drawn out along its current: x how thick the foam's
// threads lie here (0..1), yz the tilt of the ribs and tongues on the water,
// w a broad patchiness that travels slower than the water.
//
// The pattern is laid in a frame turned to the current. Turning it point by
// point would shear it, so there are sixteen fixed frames, and a point
// blends the two its current lies between.
fn stream_marks(p: vec2<f32>, flow: vec2<f32>, t: f32, footprint: f32) -> vec4<f32> {
    let speed = length(flow);
    let turn = atan2(flow.y, flow.x) / 6.2831853 * 16.0;
    let low = floor(turn);
    var sum = vec4<f32>(0.0);
    for (var i = 0; i < 2; i++) {
        let share = select(turn - low, 1.0 - (turn - low), i == 0);
        if share < 0.02 {
            continue;
        }
        let angle = (low + f32(i)) / 16.0 * 6.2831853;
        let along = vec2<f32>(cos(angle), sin(angle));
        let over = vec2<f32>(-along.y, along.x);
        let q = vec2<f32>(dot(p, along), dot(p, over));
        sum += share * stream_frame(q, along, over, speed, t, footprint);
    }
    return sum;
}

fn stream_frame(q: vec2<f32>, along: vec2<f32>, over: vec2<f32>, speed: f32, t: f32, footprint: f32) -> vec4<f32> {
    // Two copies carried off and started over in turn, as `flowing_ripples`.
    let cycle = 3.4;
    var thread = 0.0;
    var slope = vec2<f32>(0.0);
    for (var k = 0; k < 2; k++) {
        let ph = fract(t / cycle + 0.5 * f32(k));
        let w = 1.0 - abs(2.0 * ph - 1.0);
        let at = q - vec2<f32>(speed * (ph - 0.5) * cycle, 0.0) + f32(k) * vec2<f32>(31.7, 12.9);
        // Threads wander a little across the current.
        let sway = (water_noise(at * vec2<f32>(0.31, 0.55)) - 0.5) * 1.1;
        let y = at.y + sway;
        let long = water_noise(vec2<f32>(at.x * 0.42, y * 3.1));
        let fine = water_noise(vec2<f32>(at.x * 1.15 + 9.1, y * 7.3 + 4.7));
        thread += w * (1.0 - abs(long * 2.0 - 1.0)) * (0.55 + 0.45 * fine);
        // Tongues: long low ridges along the current, seen by their flanks.
        let e = 0.11;
        let ridge = water_noise(vec2<f32>(at.x * 0.6, (y + e) * 2.3)) - water_noise(vec2<f32>(at.x * 0.6, (y - e) * 2.3));
        slope += w * over * ridge * 0.55 * smoothstep(0.35, 0.1, footprint);
        // Chop: the quick small ripples of water running over stones.
        let near = smoothstep(0.09, 0.025, footprint);
        if near > 0.0 {
            let c = at * vec2<f32>(3.1, 6.4) + vec2<f32>(3.7, 0.6);
            let here = water_noise(c);
            let tilt = vec2<f32>(water_noise(c + vec2<f32>(0.35, 0.0)), water_noise(c + vec2<f32>(0.0, 0.35))) - here;
            slope += w * near * (along * tilt.x * 0.55 + over * tilt.y * 0.8);
        }
    }
    // Standing waves: they stay where the bed raises them while the water
    // runs through, bowed across the current, each a little out of line.
    let len = clamp(0.64 * speed * speed, 0.35, 3.2);
    let bow = (water_noise(q * vec2<f32>(0.45, 0.8) + 3.3) - 0.5) * 2.6;
    let phase = 6.2831853 * q.x / len + bow * 2.4 + 0.5 * sin(t * 1.7 + q.y);
    let group = smoothstep(0.42, 0.72, water_noise(q * vec2<f32>(0.16, 0.42) + 21.0));
    let height = 0.022 * len * group * smoothstep(5.0, 2.5, footprint * 10.0 / len);
    slope += along * height * 6.2831853 / len * cos(phase);
    let patches = water_noise(vec2<f32>(q.x * 0.11 - t * speed * 0.03, q.y * 0.35) + 5.0);
    return vec4<f32>(thread, slope, patches);
}

fn scene_depth(pix: vec2<f32>) -> f32 {
    let size = vec2<i32>(wp.screen.xy);
    let c = clamp(vec2<i32>(pix), vec2<i32>(0), size - vec2<i32>(1));
    return textureLoad(depth_tex, c, 0).r;
}

// The sky as drawn on screen in direction `r`: the pixel where that
// direction lies (clamped to the screen edge), if it shows sky. Matches the
// drawn sky far better than evaluating a sky model. w = 0 if not found.
fn screen_sky(r: vec3<f32>) -> vec4<f32> {
    let c = u.view_proj * vec4<f32>(r, 0.0);
    if c.w <= 1e-4 {
        return vec4<f32>(0.0);
    }
    let ndc = c.xy / c.w;
    let uv = clamp(vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), vec2<f32>(0.002), vec2<f32>(0.998));
    // Step toward the top of the screen until the sky shows.
    var q = uv;
    for (var i = 0; i < 6; i++) {
        if scene_depth(q * wp.screen.xy) <= 0.0 {
            // A summit touching the top edge can hide the last pixel of sky
            // in a single column. Ease out before that column becomes a dark
            // cord down the whole reflection. The last search step fades too.
            let weight = smoothstep(0.002, 0.13, q.y) * (1.0 - smoothstep(3.0, 5.0, f32(i)));
            return vec4<f32>(textureSampleLevel(refract_tex, lin, q, 0.0).rgb, weight);
        }
        q.y = max(q.y - 0.08, 0.002);
    }
    return vec4<f32>(0.0);
}

// What stands far beyond the water in direction `r`: a cliff over a lagoon
// lies past the end of the marched ray, and with no sky above it on screen
// the water under it mirrored open sky, with a hard upright edge where the
// next column had some. So far off, the ray meets what the eye sees in the
// same direction. w = 0 where that is near, or not land.
fn far_ashore(p: vec3<f32>, r: vec3<f32>) -> vec4<f32> {
    let c = u.view_proj * vec4<f32>(r, 0.0);
    if c.w <= 1e-4 {
        return vec4<f32>(0.0);
    }
    let ndc = c.xy / c.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let q = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
    let d = scene_depth(q * wp.screen.xy);
    if d <= 0.0 {
        return vec4<f32>(0.0);
    }
    // It takes over as the march gives up (reflect_ray), and goes on a
    // little past the edge of the screen.
    let past = distance(u.eye, world_at(q, d)) - distance(u.eye, p);
    let out_by = max(abs(uv.x - q.x), abs(uv.y - q.y));
    return vec4<f32>(textureSampleLevel(refract_tex, lin, q, 0.0).rgb,
        smoothstep(20.0, 80.0, past) * (1.0 - smoothstep(0.0, 0.25, out_by)));
}

// Screen-space reflection: march the reflected ray against the scene depth.
// Resolve uncertain hits against the same sky as a miss. `seen` is how much
// of the sky reaches `p` (`sky_seen`): under a roof or in a cave the sky
// drawn on screen (a shaft, a cave mouth) is not what the water mirrors.
fn reflect_ray(p: vec3<f32>, r_flat: vec3<f32>, fallback: vec3<f32>, seen: f32) -> vec3<f32> {
    let r = from_here(r_flat, p);
    // The last march step used to leave a hard dark shelf parallel to
    // every coast. Lose confidence before reaching the end of the ray.
    let screen = screen_sky(r);
    let ashore = far_ashore(p, r);
    let sky = mix(mix(fallback, screen.rgb, screen.a * seen), ashore.rgb, ashore.a * seen);
    // The ray in clip space: a line, so each step is one multiply and add.
    let start = seen_at(p);
    let c0 = u.view_proj * vec4<f32>(start, 1.0);
    let cr = u.view_proj * vec4<f32>(r, 0.0);
    var t = 0.4;
    for (var i = 0; i < 28; i++) {
        let c = c0 + cr * t;
        if c.w <= 0.0 {
            break;
        }
        let ndc = c.xyz / c.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
            break;
        }
        let d = scene_depth(uv * wp.screen.xy);
        if d > 0.0 {
            // Both lie on one line of sight: the ray is behind what is drawn
            // there exactly when its depth (1 near, 0 far) is the smaller.
            if ndc.z < d {
                let behind = distance(u.eye, start + r * t) - distance(u.eye, seen_at(world_at(uv, d)));
                if behind < t * 0.35 + 0.3 {
                    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
                    let confidence = smoothstep(0.0, 0.08, edge) * (1.0 - smoothstep(21.0, 27.0, f32(i)));
                    let hit = textureSampleLevel(refract_tex, lin, uv, 0.0).rgb;
                    return mix(sky, hit, confidence);
                }
            }
        } else if t > 30.0 {
            // Reached open sky: nothing nearer is reflected. The sky is at
            // infinity, so it is the sky in the ray's direction, not the
            // sky behind this point on screen (that would be the haze at
            // the horizon).
            break;
        }
        t *= 1.22;
    }
    return sky;
}

// Ground that water has just left: darker and a little glossy, drying out.
fn wet_ground(in: VsOut, uv: vec2<f32>) -> vec4<f32> {
    let d = scene_depth(in.clip.xy);
    if d <= 0.0 || in.foam < 0.02 {
        discard;
    }
    let ground = world_at(uv, d);
    // Only the ground itself, not things standing on it.
    if abs(ground.y - (in.world_p.y - 0.25)) > 0.3 {
        discard;
    }
    let scene = textureSampleLevel(refract_tex, lin, uv, 0.0).rgb;
    let wet = clamp(in.foam, 0.0, 1.0);
    // Water in the pores: darker, more saturated; a sheen while very wet.
    let grey = dot(scene, vec3<f32>(0.333));
    var color = mix(scene, mix(vec3<f32>(grey), scene, 1.25) * 0.55, wet);
    let v = normalize(u.eye - ground);
    let r = reflect(-v, vec3<f32>(0.0, 1.0, 0.0));
    let sky = screen_sky(from_here(r, ground));
    let fresnel = 0.02 + 0.98 * pow(max(1.0 - max(v.y, 0.0), 0.0), 5.0);
    if sky.w > 0.0 {
        color = mix(color, sky.rgb, fresnel * sky.w * smoothstep(0.7, 1.0, wet) * 0.15);
    }
    return vec4<f32>(color, 1.0);
}

// A lake or river beyond the simulated region: a still sheet from the far
// tiles (position and depth per vertex).
fn sheet_vertex(v: vec4<f32>, current: vec3<f32>) -> VsOut {
    var out: VsOut;
    out.world_p = v.xyz;
    out.clip = on_screen(vec4<f32>(v.xyz, 1.0));
    out.grad = vec2<f32>(0.0);
    out.flow = current.xy * 8.;
    out.depth = max(v.w, 0.05);
    out.foam = current.z;
    return out;
}

@vertex
fn vs_far(@location(0) v: vec4<f32>) -> VsOut {
    return sheet_vertex(v, vec3<f32>(0.));
}

@vertex
fn vs_still(@location(0) v: vec4<f32>, @location(1) current: vec4<f32>) -> VsOut {
    var out = sheet_vertex(v, current.xyz);
    out.overlay = current.w;
    return out;
}

@fragment
fn fs_surface(in: VsOut) -> @location(0) vec4<f32> {
    return water_colour(in, true);
}

// White lines along a coast too far off for the shore field: the waves of a
// beach that shelves like most, by the depth of the water alone.
fn far_breakers(p: vec2<f32>, depth: f32) -> f32 {
    if depth > 2.4 || depth < 0.02 {
        return 0.0;
    }
    let period = wp.surf.y;
    let phi = (wp.sea.y + 8.0 * sqrt(depth)) / period;
    let n = i32(floor(phi));
    let age = (phi - floor(phi)) * period;
    let size = surf_size(p, n);
    return smoothstep(2.4, 1.2, depth / size) * exp(-age / 1.3) * 0.6;
}

// The far sheets stop where the simulated region draws the water itself.
@fragment
fn fs_far(in: VsOut) -> @location(0) vec4<f32> {
    let q = in.world_p.xz;
    if wp.region.w > 0.0 && all(q > wp.region.xy) && all(q < wp.region_max.xy) {
        discard;
    }
    return water_colour(in, false);
}

// Where a planet's own sea takes over from this one, 0 here .. 1 there. Both
// lie at the same height, and where both are drawn they flicker: this one ends
// while the other still lies some metres under it (globe.wgsl, `vs_ground`).
fn planets_share(p: vec3<f32>) -> f32 {
    let ends = wp.surf_grid.w;
    if ends == 0.0 {
        return 0.0;
    }
    return smoothstep(0.93, 1.05, distance(p.xz, u.eye.xz) / max(ends, 1e-3));
}

fn water_colour(in: VsOut, sea_surface: bool) -> vec4<f32> {
    let p = in.world_p;
    let planets = planets_share(p);
    if planets >= 1.0 {
        discard;
    }
    at_level(p.y);
    let pix = in.clip.xy;
    let uv = pix * wp.screen.zw;
    if in.depth < 0.0 {
        return wet_ground(in, uv);
    }
    let to_eye = to_eye_from(p) * distance(u.eye, p);
    let dist = length(to_eye);
    let v = to_eye / max(dist, 1e-4);
    let t = wp.eye_water.z;

    let ng = normalize(vec3<f32>(-in.grad.x, 1.0 - in.lean, -in.grad.y));
    // The hollow under a crest that hangs over is seen from the air.
    let above = dot(to_eye, ng) > 0.0 || (in.lean > 0.0 && wp.eye_water.y < 0.5);

    // What lies behind the surface along this pixel.
    let d0 = scene_depth(pix);
    var behind = p + (p - u.eye) / max(dist, 1e-4) * 1e4;
    if d0 > 0.0 {
        behind = world_at(uv, d0);
    }
    let thickness = max(distance(p, behind) , 0.0);
    // Vertical water depth under this pixel (for shores and foam).
    let pix_depth = clamp(p.y - behind.y, 0.0, 1e3);

    // Ripples: wind, flow turbulence and depth, fading out with distance
    // before they alias.
    let speed = length(in.flow);
    let calm_shallow = smoothstep(0.0, 0.25, min(in.depth, pix_depth));
    let strength = wp.scatter.w * (0.45 + 0.55 * u.wind + 0.5 * min(speed, 3.0))
        * calm_shallow * clamp(1.0 - dist / 600.0, 0.15, 1.0);
    // Pixel size on the surface, stretched at grazing angles.
    let footprint = dist * 1.2 * wp.screen.w / max(abs(v.y), 0.08);
    let len = max(wp.look.x, 0.3);
    // The open sea of a planet has waves of its own down to this length.
    let deep_sea = select(0.0, wp.planet_sea.w * smoothstep(1.0, 4.0, min(pix_depth, in.depth)), sea_surface);
    var g = flowing_ripples(p.xz, in.flow, t, len, footprint) * strength * (1.0 - 0.8 * deep_sea * min(wp.ocean.z, 1.0));
    // Running water, off the sea: how much it shows its current.
    let inland = select(1.0, smoothstep(0.25, 0.6, abs(p.y - wp.sea.x)), wp.surf.w > 0.0 || wp.ocean.z > 0.0);
    let running = smoothstep(0.12, 0.7, speed) * inland * (1.0 - smoothstep(90.0, 220.0, dist));
    var marks = vec4<f32>(0.0);
    if running > 0.0 {
        marks = stream_marks(p.xz, in.flow, t, footprint);
        let shallow = smoothstep(2.6, 0.5, in.depth);
        g = g * (1.0 - 0.45 * running) + marks.yz * running * wp.scatter.w * (0.5 + 0.5 * shallow) * smoothstep(0.02, 0.14, pix_depth);
    }
    var unresolved = 0.0;
    // Far off a planet's sea has the waves of the globe's, which goes on
    // behind it; near by they are the swell and the wind's.
    let like_globe = wp.planet_sea.w * smoothstep(500.0, 3000.0, dist);
    if sea_surface && like_globe > 0.0 {
        let deep = like_globe * smoothstep(0.25, 2.0, min(pix_depth, in.depth));
        for (var i = 0u; i < SEA_WAVES; i++) {
            let wave = sea_wave_m(i);
            let seen = sea_wave_seen(wave, footprint);
            if seen > 0.0 {
                g += sea_wave(vec2<u32>(0u), p.xz / wave, i, t) * seen * deep;
            }
        }
    }
    if sea_surface && wp.ocean.z > 0.0 && wp.scatter.w > 0.0 {
        // Leave inland water, films and the swash to the simulation.
        let level = 1.0 - smoothstep(wp.ocean.w, wp.ocean.w + 0.8, abs(p.y - wp.sea.x));
        let sea = wp.ocean.z * level * smoothstep(0.25, 2.0, min(pix_depth, in.depth));
        let energy = sea * min(1.0, wp.scatter.w) * (0.58 + 0.42 * u.wind);
        if energy > 0.0 {
            if wp.planet_sea.w > 0.0 {
                g += energy * crested_sea(p.xz, t, footprint);
            } else {
                g += energy * wind_sea(p.xz, t, footprint);
            }
            // Once the short waves no longer resolve, leave their roughness
            // in the reflection and glint instead of reverting to a mirror.
            unresolved = energy * smoothstep(0.08, 0.52, footprint / len);
        }
    }
    var n = normalize(vec3<f32>(-(in.grad.x + g.x), 1.0 - in.lean, -(in.grad.y + g.y)));
    let light = scene_light();
    let l = from_there(light.dir, p);
    let vis = sun_visibility(p, ng, u.eye);
    let st = sigma_t();
    var color: vec3<f32>;

    if above {
        // Surf: whitewater, the lace behind it, and the light that shines
        // through the thin top of a wave about to break.
        var surf_white = 0.0;
        var surf_lace = 0.0;
        var surf_crest = 0.0;
        // How much the thin end of the sea looks like the sheet on the sand.
        var as_sheet = 0.0;
        var wet_sand = 1.0;
        if sea_surface && wp.surf.w > 0.0 && abs(p.y - wp.sea.x) < 2.5 * wp.surf.x + 0.6 {
            let open = in.surf.w;
            if open > 0.0 {
                // The last of the water runs out thin and bare: the sheet on
                // the sand brings its own foam.
                let runs_out = smoothstep(0.0, 0.28, pix_depth);
                surf_white = in.surf.x * runs_out;
                surf_lace = in.surf.y * 0.62 * runs_out;
                surf_crest = in.surf.z;
                wet_sand = mix(1.0, 0.5, min(open * 2.0, 1.0));
                as_sheet = min(open * 10.0, 1.0) * (1.0 - smoothstep(0.03, 0.3, pix_depth));
            }
            // Past the shore field, and only there: a calm lagoon inside it
            // stays calm. (Only over a bed that is drawn: where none is, out
            // on the horizon, there is no depth to tell a beach by.)
            let beyond = 1.0 - shore_known(p.xz);
            if beyond > 0.0 && d0 > 0.0 {
                surf_lace = max(surf_lace, beyond * far_breakers(p.xz, pix_depth));
            }
        }

        // Refraction: bend the view by the surface tilt, more for thicker water.
        let bend = wp.look.y * 0.035 * clamp(thickness * mix(0.5, 1.4, running), 0.0, 1.0) / (1.0 + dist * 0.03);
        var uv_r = uv + n.xz * bend;
        var d_r = scene_depth(uv_r * wp.screen.xy);
        var behind_r = behind;
        if d_r > 0.0 {
            behind_r = world_at(uv_r, d_r);
        }
        // Something above the water at the bent spot: do not pull it in.
        if distance(u.eye, behind_r) < dist {
            uv_r = uv;
            behind_r = behind;
        }
        var refr = textureSampleLevel(refract_tex, lin, uv_r, 0.0).rgb;
        let path = distance(p, behind_r);
        let bed_below = max(p.y - behind_r.y, 0.0);
        // Caustics brighten lit ground under the water.
        refr *= 1.0 + caustics(behind_r.xz, bed_below, vis);
        // The bed of a river is wet stone, darker than the dry stones beside it.
        refr = mix(refr, wetted(refr) * 0.66, inland * smoothstep(0.0, 0.06, bed_below));
        // At the waterline of a beach the bed is as dark as the wet sand
        // beside it, and pales with the water over it.
        let sodden = 1.0 - smoothstep(0.0, 0.55, bed_below);
        refr = mix(refr, wetted(refr) * wet_sand, sodden * step(wet_sand, 0.999));
        // Light reaching the bed was dimmed on the way down as well.
        let sun_path = bed_below / max(l.y, 0.25);
        let trans = exp(-st * (path + sun_path));
        let seen = sky_seen(p);
        let daylight = water_light(vis, seen);
        let through = daylight * exp(-st * 4.0) * surf_crest * 0.6;
        // Rough water is full of air: it glows a pale green from within.
        let froude = speed / sqrt(9.81 * max(in.depth, 0.01));
        let air = running * smoothstep(0.3, 1.1, froude) * smoothstep(0.1, 1.2, path);
        var body = mix(refr * trans + inscatter(path, 0.0, daylight), daylight * vec3<f32>(0.085, 0.15, 0.095), 0.45 * air) + through;
        if sea_surface && wp.planet_sea.w > 0.0 {
            // Deep water far off has the colour of the planet's own sea: seen
            // from high up this one lay in that as a disc of another blue.
            // Towards this sea's end the bed is that planet, on its way up to
            // the surface (vs_ground in globe.wgsl): not a shoal.
            let to_end = distance(p.xz, u.eye.xz) / max(wp.surf_grid.w, 1.0);
            let sunk = select(1.0 - smoothstep(0.86, 1.15, to_end), 1.0, wp.surf_grid.w == 0.0);
            let open = smoothstep(4.0, 15.0, bed_below / max(sunk, 0.05)) * smoothstep(900.0, 3800.0, dist);
            body = mix(body, wp.planet_sea.rgb * daylight, open);
            // From above water mirrors little, and its waves show by the
            // light in them: bright towards the sun, dark away from it. Far
            // off it looks as the globe's does.
            let lean = dot(n.xz, normalize(l.xz + vec2<f32>(1e-4, 0.0)));
            body *= 1.0 + clamp(lean * 5.0, -0.45, 0.8) * deep_sea * (1.0 - like_globe) * (0.35 + 0.65 * vis);
        }

        // Reflection: screen-space where possible, sky elsewhere.
        var r = reflect(-v, n);
        r.y = abs(r.y);
        let rough = min(1.0, wp.absorption.w + unresolved * 0.19);
        let sky = sky_radiance(r, rough, light) * u.ambient * u.env_strength * seen;
        let reflected = reflect_ray(p + n * 0.05, r, sky, seen);
        let refl = mix(reflected, sky, 0.60 * unresolved);
        let nv = max(dot(n, v), 0.0);
        // A film over grass and stones is broken up, not a mirror.
        let sheet = smoothstep(0.02, 0.3, min(in.depth, pix_depth));
        // Scum and film on still bog water: less mirror, more of its own colour.
        let fresnel = (0.02 + 0.98 * pow(max(1.0 - nv, 0.0), 5.0)) * mix(mix(0.25, 0.8, running), 1.0, sheet) * wp.region_max.w;

        // Sun glint (GGX).
        var spec = vec3<f32>(0.0);
        let nl = dot(n, l);
        if nl > 0.0 {
            let hv = (l + v) * inverseSqrt(max(dot(l + v, l + v), 1e-12));
            let nh = max(dot(n, hv), 0.0);
            let a = max(rough * rough, 0.002);
            let a2 = a * a;
            let dd = nh * nh * (a2 - 1.0) + 1.0;
            let ggx = a2 / (3.14159 * dd * dd);
            let kk = (rough + 1.0) * (rough + 1.0) / 8.0;
            let gv = (nv / (nv * (1.0 - kk) + kk)) * (nl / (nl * (1.0 - kk) + kk));
            spec = u.light_color * (1.0 - u.ambient) * vis * ggx * gv * fresnel / (4.0 * max(nv, 1e-3)) * 3.14159;
        }
        color = mix(body, refl, fresnel) + spec;

        // A film of water at the very edge shows only what is under it.
        let film = smoothstep(0.0, 0.04, pix_depth);
        let plain = textureSampleLevel(refract_tex, lin, uv, 0.0).rgb;
        color = mix(select(plain, wetted(plain) * wet_sand, wet_sand < 1.0), color, film);
        // Foam: breaking fronts, fast water, shorelines.
        // Supercritical flow (Froude number above 1) is where water breaks:
        // rapids, hydraulic jumps, bores and fronts running up a beach.
        // (A river's edge runs out in a film over its bank: no foam there.)
        let film_m = mix(vec2<f32>(0.02, 0.15), vec2<f32>(0.06, 0.28), inland);
        let turbulence = smoothstep(mix(0.7, 0.52, running), mix(1.8, 1.25, running), froude) * smoothstep(film_m.x, film_m.y, in.depth)
            + smoothstep(2.5, 6.0, speed);
        let shore = select(1.0 - smoothstep(0.0, 0.25, pix_depth), 0.0, wet_sand < 1.0) * (1.0 - 0.7 * inland);
        let amount = clamp((turbulence * 0.7 + shore * 0.25 + in.foam) * wp.look.z, 0.0, 1.0);
        // Lacy whitewater: broad patches broken into bubbly strands, which
        // close up into solid white where the foam is thick.
        let broad = flowing_noise(p.xz * 0.9, in.flow * 0.9, t);
        let fine = flowing_noise(p.xz * 4.1 + 13.7, in.flow * 4.1, t * 1.3);
        let strands = 1.0 - abs(fine * 2.0 - 1.0);
        // A river's white is drawn out along the current, and dark water
        // shows between the streaks even in the wildest of it.
        let lace = mix(broad * 0.55 + strands * 0.45, broad * 0.3 + strands * 0.22 + marks.x * 0.48, running);
        let edge = 0.86 - amount * mix(0.42, 0.32, running);
        let whitewater = smoothstep(edge, edge + mix(0.1, 0.2, running), lace) * min(amount * 1.5, mix(0.95, 0.82, running));
        // Below a riffle the foam trails away down the current in threads.
        let trail = running * smoothstep(0.4, 1.6, speed) * (0.12 + 0.88 * smoothstep(0.25, 0.8, froude));
        let ragged = 0.93 - 0.36 * trail * smoothstep(0.3, 0.75, marks.w);
        let threads = smoothstep(ragged, ragged + 0.22, marks.x) * smoothstep(0.25, 0.8, strands) * trail * wp.look.z * 0.7;
        var foam = max(whitewater, min(threads, 0.8) * smoothstep(0.03, 0.12, pix_depth));
        foam = max(foam, white_caps(p.xz, t, footprint) * deep_sea * wp.ocean.z * wp.look.z);
        if foam > 0.0 {
            let sun = u.light_color * max(nl, 0.0) * (1.0 - u.ambient) * vis;
            let sky = sky_irradiance(vec3<f32>(0.0, 1.0, 0.0), light) * u.ambient * seen;
            let white = (sun + sky + foam_lamps(p, n)) * 0.95;
            // Foam rides even the thinnest swash.
            color = mix(color, white, clamp(foam, 0.0, 1.0) * smoothstep(0.0, 0.01, pix_depth));
        }

        if surf_white + surf_lace > 0.0 {
            let foam = surf_foam(p, surf_white, surf_lace, in.run, in.laid, footprint);
            let heaped = normalize(n + vec3<f32>(foam.z, 0.0, foam.w));
            // The plunging lip entrains air below the visible flecks. The gaps
            // in the froth show aerated water, softening flashes of reflected
            // sky as the foot rolls over. Leave the unbroken face clear.
            let bubbles = smoothstep(0.0, 0.56, surf_white);
            let churn = daylight * (0.32 + 0.32 * exp(-st * 2.0));
            color = mix(color, churn, 0.67 * bubbles);
            color = mix(color, foam_colour(p, foam.y, heaped, vis, seen, light), foam.x * 0.95);
        }

        color = haze(color, p);
        // Where the sea ends the sheet on the sand goes on, and the sea thins
        // out into its very look: the line between the two follows the cells
        // of the simulation, and nobody shall see it.
        if as_sheet > 0.0 {
            let shore = shore_at(behind.xz);
            // Only on the sand itself, not on what stands in the water.
            if abs(behind.y - (wp.sea.x - shore.depth)) < 0.5 {
                let sheet = surf_swash(behind.xz, shore, wp.sea.y, wp.surf.x);
                let film = sheet.reach - (behind.y - wp.sea.x) + pix_depth;
                color = mix(color, swash_colour(behind, plain, shore, sheet, film, vis, seen).rgb, as_sheet);
            }
        }
        // The last strip of sea before the horizon mirrors the brightest rim
        // of the sky. It melts into the sky that is drawn there instead of
        // ruling a white line under it.
        let rim = smoothstep(500.0, 1500.0, dist) * (1.0 - smoothstep(0.001, 0.012, v.y));
        if rim > 0.0 {
            let above_it = screen_sky(from_here(normalize(vec3<f32>(-v.x, 0.012, -v.z)), p));
            color = mix(color, above_it.rgb, above_it.a * rim);
        }
        // From high up the sea ends well under the horizon, where the
        // picture's view distance does. It melts into the sky behind that end.
        let reach = wp.surf_grid.z;
        let ending = smoothstep(0.55, 0.96, 1.0 / (in.clip.w * max(reach, 1.0)))
            * smoothstep(0.004, 0.016, (u.eye.y - p.y) / max(reach, 1.0));
        if reach > 0.0 && ending > 0.0 {
            let past_it = screen_sky(from_here(-v, p));
            color = mix(color, past_it.rgb, past_it.a * ending);
        }
        // Unrefracted scene colour carries the animated spill. At a join
        // the water must yield to it, including reflections and pool foam.
        // Fade back to the full sheet before distant spill meshes retire.
        color = mix(color, plain, max(planets, in.overlay * (1.0 - smoothstep(650., 850., dist))));
    } else {
        // A camera on the bank can see the underside of an upstream pool
        // through the falling water. Leave the curtain and its depth intact
        // across the join. A swimmer still sees the real water surface.
        //
        // Far off, a dry eye sees the underside of a pool on higher ground
        // only where the land under it is drawn too coarsely to hide it: as
        // unfogged dashes on the horizon. There, too, the scene stays.
        let dry = wp.eye_water.y < 0.5 && p.y > u.eye.y;
        let stray = select(0.0, smoothstep(12.0, 25.0, dist), dry);
        if (in.overlay > 0.0 && wp.eye_water.y < 0.5) || stray >= 1.0 {
            discard;
        }
        // Seen from below: Snell's window to the air, mirror outside it.
        // Ripples look steeper from here, so the window's rim breaks up.
        // The small ones, finer than the waves' own normal, make it wobble
        // and break the sun in it into dancing pieces.
        let fine = smoothstep(45.0, 6.0, dist)
            * (0.16 * under_ripple(p.xz * 1.3, t * 0.7) + 0.09 * under_ripple(p.xz * 3.7 + 19.0, t * 1.3));
        let nb = -normalize(vec3<f32>(n.x * 1.6 + fine.x, n.y, n.z * 1.6 + fine.y));
        let ri = refract(-v, nb, 1.33);
        let seen = sky_seen(u.eye);
        let daylight = water_light(1.0, seen);
        // The mirror shows the water below: dark at its feet, and brighter
        // where a facet throws light back from the lit shallows.
        let down = reflect(-v, nb);
        let bent = p.xz + n.xz * 1.5 + 1.4 * vec2<f32>(water_noise(p.xz * 0.6 + t * 0.2), water_noise(p.xz * 0.6 + 13.0 - t * 0.17))
            + 0.5 * vec2<f32>(water_noise(p.xz * 1.9 - t * 0.3), water_noise(p.xz * 1.9 + 29.0 + t * 0.26));
        let glint = caustic_layer(bent * 0.55, t * 0.8) + 0.5 * caustic_layer(bent * 1.3, t * 1.1);
        let deep = inscatter_along(1e3, 0.0, min(down.y, -0.02), daylight) * (0.9 + 0.8 * glint * smoothstep(30.0, 6.0, dist));
        if dot(ri, ri) < 1e-6 {
            color = deep;
        } else {
            let nv = max(dot(nb, v), 0.0);
            // All of the light is thrown back as the refracted ray nears the
            // surface, not as the ray in the water does.
            let grazing = 1.0 - clamp(ri.y, 0.0, 1.0);
            let fresnel = 0.02 + 0.98 * grazing * grazing * grazing * grazing * grazing;
            let uv_r = uv + n.xz * 0.05 * wp.look.y;
            var air = textureSampleLevel(refract_tex, lin, uv_r, 0.0).rgb;
            if scene_depth(uv_r * wp.screen.xy) <= 0.0 {
                // The whole sky, pressed into the window, and the sun in it.
                let sun_at = max(dot(normalize(ri), l), 0.0);
                let sun = pow(sun_at, 180.0) * 0.5 + pow(sun_at, 1500.0) * 4.0;
                let sky = sky_radiance(normalize(ri), 0.1, light) * u.env_strength;
                // What stands behind the surface on a straight line gives the
                // clouds, never the sun's disc: that one is bent with the sky.
                air = mix(min(air, sky * 1.5 + 0.05), sky, 0.75) + u.light_color * (1.0 - u.ambient) * sun * 3.0;
            }
            color = mix(air, deep, clamp(fresnel, 0.0, 1.0));
        }
        color = mix(color, textureSampleLevel(refract_tex, lin, uv, 0.0).rgb, stray);
    }
    return vec4<f32>(color, 1.0);
}
"#;

const UNDER_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> wp: WaterParams;
@group(1) @binding(1) var scene_tex: texture_2d<f32>;
@group(1) @binding(2) var depth_tex: texture_depth_2d;
@group(1) @binding(3) var lin: sampler;

struct FsIn {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> FsIn {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: FsIn;
    out.clip = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(xy.x, 1.0 - xy.y);
    return out;
}

// Sunbeams: the waves gather the light into beams that slant down through
// the water, wander with the waves and fade with depth and distance.
fn shafts(ray: vec3<f32>, dist: f32, below_eye: f32, pix: vec2<f32>) -> vec3<f32> {
    let l = normalize(u.light_dir);
    if l.y < 0.05 || u.ambient >= 1.0 {
        return vec3<f32>(0.0);
    }
    // The beam's direction under water (Snell).
    let flat_part = l.xz / 1.33;
    let sun = vec3<f32>(flat_part.x, sqrt(1.0 - dot(flat_part, flat_part)), flat_part.y);
    let st = sigma_t();
    let far = min(dist, 34.0);
    let steps = 20;
    var lit = 1.0;
    // Even steps in the light that still reaches the eye.
    let start = fract(52.9829189 * fract(dot(pix, vec2<f32>(0.06711056, 0.00583715))));
    let t = wp.eye_water.z;
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < steps; i++) {
        let f = (f32(i) + 0.25 + 0.5 * start) / f32(steps);
        let along = far * f * f;
        let step = far * 2.0 * f / f32(steps);
        let q = u.eye + ray * along;
        let below = wp.eye_water.x - q.y;
        if below < 0.0 {
            break;
        }
        if i % 4 == 0 {
            lit = sun_visibility(q, vec3<f32>(0.0, 1.0, 0.0), u.eye);
        }
        let top = q.xz + sun.xz / sun.y * below;
        let a = water_noise(top * 0.55 + vec2<f32>(t * 0.11, -t * 0.07));
        let b = water_noise(top * 1.37 + vec2<f32>(-t * 0.16, t * 0.12) + 9.7);
        let beam = smoothstep(0.34, 0.62, a * b * 1.45);
        if beam <= 0.0 {
            continue;
        }
        sum += exp(-st * (along + below * 0.6)) * (beam * lit * step * smoothstep(0.0, 1.0, below));
    }
    // Water scatters forward: beams glow most toward the sun.
    let toward = 0.5 + 0.5 * dot(ray, sun);
    let phase = 0.35 + 1.5 * toward * toward * toward;
    let own = scatter();
    let most = max(max(own.r, own.g), max(own.b, 1e-4));
    // A beam is seen by what it lights in the water: clear water shows it
    // faintly, and coast water (0.026) in full.
    let murk = pow(min(most / 0.026, 1.0), 2.0);
    return sum * u.light_color * (1.0 - u.ambient) * mix(own / most, vec3<f32>(1.0), 0.35 * murk) * phase * 0.085 * murk * wp.inland_scatter.w;
}

// Specks adrift in the water, close to the eye.
fn specks(ray: vec3<f32>, dist: f32, below_eye: f32) -> vec3<f32> {
    let t = wp.eye_water.z;
    var sum = 0.0;
    var away = 0.55;
    for (var i = 0; i < 5; i++) {
        let size = 0.16 + 0.12 * away;
        let q = u.eye + ray * away + vec3<f32>(t * 0.02, t * 0.013, -t * 0.016);
        let c = floor(q / size);
        let h = water_hash(c.xz + c.y * vec2<f32>(37.3, 17.9));
        let g = water_hash(c.xz * 1.7 + c.y * vec2<f32>(11.1, 23.7) + 4.4);
        if h.x < 0.62 {
            let wander = 0.12 * sin(t * (0.3 + 0.4 * g) + g.yx * 6.28);
            let at = (c + 0.5 + vec3<f32>(g.x - 0.5 + wander.x, h.y - 0.5, g.y - 0.5 + wander.y) * 0.62) * size
                - vec3<f32>(t * 0.02, t * 0.013, -t * 0.016) - u.eye;
            let off = length(cross(ray, at));
            let radius = (0.0011 + 0.0016 * h.y) * (0.6 + 0.4 * away);
            let soft = max(radius, away * 1.2 * wp.screen.w);
            sum += (1.0 - smoothstep(0.35 * soft, soft, off)) * (radius / soft)
                * step(length(at), dist) * smoothstep(0.25, 0.6, length(at)) * (0.35 + 0.65 * h.x);
        }
        away *= 1.62;
    }
    let st = sigma_t();
    return water_light(1.0, 1.0) * exp(-st * (0.75 * below_eye + 1.0)) * sum * 0.28;
}

@fragment
fn fs_full(in: FsIn) -> @location(0) vec4<f32> {
    let pix = vec2<i32>(in.clip.xy);
    let uv = in.clip.xy * wp.screen.zw;
    let scene = textureLoad(scene_tex, pix, 0).rgb;
    let surface_y = wp.eye_water.x;
    at_level(surface_y);
    // Which side of the waterline this pixel's view starts on.
    let near = world_at(uv, 1.0);
    if wp.eye_water.y < 0.5 && near.y > surface_y {
        return vec4<f32>(scene, 1.0);
    }
    if near.y > surface_y {
        return vec4<f32>(scene, 1.0);
    }
    let raw = textureLoad(depth_tex, pix, 0);
    var p = u.eye + normalize(world_at(uv, 0.5) - u.eye) * 1e3;
    if raw > 0.0 {
        p = world_at(uv, raw);
    }
    let d = distance(u.eye, p);
    let below_eye = max(surface_y - u.eye.y, 0.0);
    var color = scene;
    let bed_below = surface_y - p.y;
    color *= 1.0 + caustics(p.xz, bed_below, cloud_light(p)) * 0.8;
    let st = sigma_t();
    let trans = exp(-st * (d + max(bed_below, 0.0) * 0.5));
    let seen = sky_seen(u.eye);
    let ray = (p - u.eye) / max(d, 1e-3);
    color = color * trans + inscatter_along(d, below_eye, ray.y, water_light(1.0, seen));
    color += shafts(ray, d, below_eye, in.clip.xy) * seen;
    color += specks(ray, d, below_eye) * seen;
    return vec4<f32>(color, 1.0);
}
"#;

const RESOLVE_WGSL: &str = r#"
@group(0) @binding(1) var scene_tex:texture_2d<f32>;
@group(0) @binding(0) var depth_tex: DEPTH_TYPE;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

struct Out {
    @location(0) raw: vec4<f32>,
    @location(1) colour: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_full(@builtin(position) pos: vec4<f32>) -> Out {
    let d = textureLoad(depth_tex, vec2<i32>(pos.xy), 0);
    var out: Out;
    out.raw = vec4<f32>(d, 0.0, 0.0, 0.0);
    out.colour=textureLoad(scene_tex,vec2<i32>(pos.xy),0);
    out.depth = d;
    return out;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::water::{Sea, Swell};

    #[test]
    fn refraction_and_depth_resolve_accept_both_depth_targets() {
        for kind in ["texture_depth_2d", "texture_depth_multisampled_2d"] {
            crate::render::assert_valid_wgsl(&RESOLVE_WGSL.replace("DEPTH_TYPE", kind));
        }
    }

    #[test]
    #[ignore = "full"]
    fn the_sea_knows_where_the_picture_ends() {
        let camera =
            crate::camera::Camera::look_at((900.0, 300.0, -7000.0), (910.0, 299.0, -7000.0))
                .with_lens(60.0, 0.1, 4000.0);
        let reach = view_reach(camera.view_projection(16.0 / 9.0).inverse());
        assert!((reach - 4000.0).abs() < 60.0, "{reach}");
        assert_eq!(view_reach(Mat4::ZERO), 0.0);
    }

    #[test]
    #[ignore = "full"]
    fn ocean_band_follows_swell_and_both_sea_meshes_share_the_surface() {
        let sea = Sea::calm(3.);
        assert_eq!(ocean_band(None, 60.), [0.; 4]);
        assert_eq!(ocean_band(Some(&sea), 60.), [0.; 4]);
        let sea = sea.with_swell(Swell {
            height: 0.5,
            period: 7.,
            direction_deg: 90.,
        });
        assert_eq!(ocean_band(Some(&sea), 0.)[2], 0.);
        let [x, z, strength, reach] = ocean_band(Some(&sea), sea.ramp_seconds);
        assert!(x > 0.999 && z.abs() < 1e-5);
        assert_eq!((strength, reach), (1., 0.5));
        assert_eq!(SURFACE_WGSL.matches("wind_sea(p.xz,").count(), 1);
        assert!(SURFACE_WGSL.contains("return water_colour(in, false)"));
        // Foam in a cave has only lamps to be seen by: pools and surf both ask.
        assert_eq!(SURFACE_WGSL.matches("+ foam_lamps(p, n))").count(), 2);
        // The spray must take the same impact as the rolling front, at launch.
        let spray = SURFACE_WGSL.split_once("fn vs_spray(").unwrap().1;
        let spray = spray.split_once("@fragment").unwrap().0;
        assert!(spray.contains("surf_wave(home, shore, wp.sea.y - since, wp.surf.x)"));
        assert!(spray.contains("w.impact") && !spray.contains("w.drop"));
    }

    /// Every program built from COMMON_WGSL: a helper there may only call
    /// what COMMON_WGSL or the prefix defines.
    // Over budget: 25 to 40 ms; a shader that does not build stops every game that draws with it.
    #[test]
    fn the_water_shaders_validate() {
        let prefix = super::super::pipeline::scene_shader_prefix();
        let numbers = crate::water::render_data::wgsl_numbers();
        for body in [
            format!("{OPEN_SEA_WGSL}{SURF_WGSL}{SURFACE_WGSL}"),
            UNDER_WGSL.into(),
        ] {
            crate::render::assert_valid_wgsl(&format!("{prefix}{numbers}{COMMON_WGSL}{body}"));
        }
    }
}
