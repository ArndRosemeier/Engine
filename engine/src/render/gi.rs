//! Global illumination from a voxel copy of the scene.
//!
//! A box of voxels follows the camera. It is rebuilt from the scene's meshes
//! (rasterised once along each axis) and the terrain height whenever geometry
//! or the box position changes, so a blasted hole or a new wall changes the
//! lighting within a few frames. No baking. The rebuild is spread over
//! several frames ([`VoxelTurns`]): it goes into a second set of
//! voxels, and the probes trace the finished one until that is done.
//!
//! A coarser grid of light probes sits in the same box. Every frame each
//! probe traces a handful of rays through the voxels: a ray that escapes sees
//! the sky, a ray that hits a voxel picks up the sun light falling on that
//! face plus the probes' own light there from the last frame. That last part
//! makes light bounce more than once over a few frames. Each probe keeps its
//! result as linear (L1) spherical harmonics, blended over time.
//!
//! Lit shaders read the probes through `gi_irradiance` (see `shadow.rs`) in
//! place of the plain sky dome.
//!
//! There are two such boxes ([`Level`]), one in the other: the near one, and
//! a far one of [`FAR`] times its size with probes and voxels as much
//! coarser. With the near one alone a street 32 m away lay in the light of
//! the whole open sky, however narrow it was, and lost it as one came near:
//! a ball of dimmer, warmer light that one pushed along (Arnd, 2026-12-28).
//! The near box fades into the far one, and that into the open sky where
//! what stands round a point is small to look at. The far box is made anew
//! seldom, in small steps, and only in frames in which the near one rests.
//!
//! Under the land (a cave, where the scene knows the land's top: `land_top`
//! in `shadow.rs`) a ray that leaves the box, or runs out of steps, has not
//! found the sky: the cave goes on past the box. It brings no light.
//!
//! Leaves are no wall. A voxel is a metre wide, and a willow's hanging
//! leaves or a crown fill a dome of them: taken for solid they shut all
//! light out, and a trunk in there was pitch black. Leaves leave thin voxels
//! ([`THIN`]): a probe may stand in one, and only some of the rays that
//! cross one end there. They are drawn before everything solid, so a hedge
//! at a wall never makes a hole in it.
//!
//! Nor does a probe that is itself under the land take the sky's light, by
//! whatever way a ray of its gets out. The probes end some way
//! from the camera, and past them a place under the land is dark: so the daylight a
//! probe found down a tunnel's mouth went with the camera, a lit stretch
//! that ended in black and moved off as one walked in (Arnd, 2026-12-18:
//! "light receding from me"). How far the day reaches into a mouth is the
//! land top's to say, the same from every camera: `under_land_at` rises
//! over the first metres under the roof. What a probe there still gets is
//! what comes off lit surfaces: the sunlit ground outside, a lamp, a shaft.

use crate::mesh::{GpuVertex, InstanceRaw};
use crate::render::gpu_kit as kit;
use bytemuck::{Pod, Zeroable};
use glam::{UVec3, Vec3};
use wgpu::util::DeviceExt;

/// Probes along x, y, z. Voxels are twice as fine.
pub const PROBE_DIMS: [u32; 3] = [32, 16, 32];
/// How much larger the far box is than the near one, and its probes farther
/// apart.
pub const FAR: f32 = 3.0;
/// The boxes, near and far. Their probes lie in the same textures, the far
/// ones behind the near ones along z.
pub const LEVELS: usize = 2;
const VOXEL_DIMS: [u32; 3] = [PROBE_DIMS[0] * 2, PROBE_DIMS[1] * 2, PROBE_DIMS[2] * 2];
/// Rays per probe per frame.
const RAYS: u32 = 16;
/// Voxel steps a ray may take before it counts as escaped.
const MAX_STEPS: u32 = 48;
/// The alpha of a voxel that holds only leaves: under a half, which is
/// what the rays take for a wall.
const THIN: f32 = 0.3;
/// How many of the rays that cross a metre of leaves end in it. A crown
/// five metres deep lets a quarter of the light through.
const LEAF_STOP: f32 = 0.25;
/// Weight of this frame's rays in the probes; history keeps the rest.
const BLEND: f32 = 0.12;
/// The weight once nothing has moved or changed for [`SETTLE_FRAMES`]: a
/// longer history, so the few rays that find a small bright patch (a
/// picture light on a wall) no longer make the bounce shimmer in a room
/// full of them (Arnd: floor and ceiling flicker in big rooms).
const BLEND_STILL: f32 = 0.03;
/// Frames over which the weight eases from [`BLEND`] to [`BLEND_STILL`].
const SETTLE_FRAMES: u32 = 60;
/// Probes farther from the eye than this (in probes, along x and z; half of
/// it along y) take turns: one in [`TURNS`] of them traces its rays each
/// frame, the others keep their light. They light what is far off, where a
/// pixel is small and the light changes slowly; the near ones trace every
/// frame as before. About a third of the rays of tracing them all.
const NEAR_PROBES: u32 = 8;
/// How many frames the far probes share their turns over.
const TURNS: u32 = 4;
/// The same for all probes of the far box.
const FAR_TURNS: u32 = 8;

/// This frame's weight, `still` frames after the box last moved or the
/// scene last changed.
fn blend_after(still: u32) -> f32 {
    if still >= SETTLE_FRAMES {
        return BLEND_STILL;
    }
    let t = still as f32 / SETTLE_FRAMES as f32;
    BLEND + (BLEND_STILL - BLEND) * t
}

/// The weight of a far probe's rays when it takes its turn, `still` frames
/// after the last change. Once settled it is the near probes' weight: the
/// history holds as many rays as before, gathered over [`TURNS`] times as
/// long, so the light is as calm as it was. Right after a change it counts
/// as two frames of the near probes' weight, easing to one as the scene
/// settles: far light follows a change at half the near probes' pace.
fn far_blend_after(still: u32) -> f32 {
    let t = (still as f32 / SETTLE_FRAMES as f32).min(1.0);
    let frames = 2.0 - t;
    1.0 - (1.0 - blend_after(still)).powf(frames)
}

/// How many probes the box moved by, from `old` to `new`, when the probes
/// can keep their history across the move (same spacing and size).
fn probe_shift(old: &GiPlacement, new: &GiPlacement) -> Option<[i32; 3]> {
    if (old.spacing - new.spacing).abs() > 1e-6 || old.dims != new.dims {
        return None;
    }
    let d = ((new.origin - old.origin) / new.spacing).round();
    Some([d.x as i32, d.y as i32, d.z as i32])
}
/// How often a box's voxels are rebuilt, and in how many pieces.
#[derive(Clone, Copy, Debug)]
struct Pace {
    /// Frames a changed scene waits for new voxels after the last rebuild.
    scene_change_wait: u32,
    /// Frames after which they are rebuilt anyway, for props that moved.
    refresh: u32,
    /// Frames that what is solid is spread over along each axis.
    parts: usize,
}

const PACES: [Pace; LEVELS] = [
    Pace {
        scene_change_wait: 8,
        refresh: 30,
        parts: 1,
    },
    // Nine times the ground, so many times the draws: a sixth of them a
    // frame, and what changes out there may take seconds to show.
    Pace {
        scene_change_wait: 120,
        refresh: 600,
        parts: 6,
    },
];

/// Whether the voxels must be rebuilt this frame: `built` is the box and
/// scene they were last built for, `frames` ago.
///
/// A moved box needs its voxels at once. A changed scene waits a few
/// frames: a streamed world spawns and drops something somewhere on most
/// frames, nearly always far from the box, and each rebuild draws every
/// mesh near it three times. The probes blend over many frames anyway, so
/// the wait does not show.
fn voxels_are_stale(
    built: Option<(GiPlacement, u64)>,
    placement: GiPlacement,
    scene_epoch: u64,
    frames: u32,
    pace: Pace,
) -> bool {
    built.is_none_or(|(p, epoch)| {
        p != placement
            || (epoch != scene_epoch && frames >= pace.scene_change_wait)
            || frames >= pace.refresh
    })
}

impl Pace {
    /// Frames a rebuild of the voxels is spread over: the leaves, then what
    /// is solid along each axis. In a town that is thousands of draws, 5 ms
    /// in one frame now and then, and a frame that takes 5 ms more than the
    /// one before is one the player feels.
    fn steps(&self) -> usize {
        1 + 3 * self.parts
    }
}

/// The box follows the camera a rebuild late while it is at most this many
/// probes behind. Farther (a jump through a gate) it is rebuilt at once.
const FOLLOW_PROBES: i32 = 4;

/// What a frame draws into the voxels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VoxelStep {
    Nothing,
    /// The ground's own height and the leaves, along every axis.
    Leaves,
    /// Everything solid along this axis: this one of so many parts of it.
    Solid {
        axis: usize,
        part: usize,
        parts: usize,
    },
    /// All of it at once.
    All,
}

/// Whose turn it is in the voxels, frame by frame.
#[derive(Debug)]
struct VoxelTurns {
    pace: Pace,
    /// Placement and scene epoch of the finished voxels.
    built: Option<(GiPlacement, u64)>,
    /// The same of those under way, and their next step.
    building: Option<(GiPlacement, u64, usize)>,
    /// Frames since the last ones were finished.
    frames: u32,
}

impl VoxelTurns {
    fn new(pace: Pace) -> Self {
        Self {
            pace,
            built: None,
            building: None,
            frames: 0,
        }
    }

    /// A frame in which the other box is drawn. Only a jump cannot wait.
    fn rest(&mut self, wanted: GiPlacement, scene_epoch: u64) -> (VoxelStep, GiPlacement) {
        if !self.follows(wanted) {
            return self.next(wanted, scene_epoch);
        }
        self.frames += 1;
        (VoxelStep::Nothing, wanted)
    }

    /// Whether the box can come to `wanted` a rebuild late.
    fn follows(&self, wanted: GiPlacement) -> bool {
        (self.built)
            .and_then(|(p, _)| probe_shift(&p, &wanted))
            .is_some_and(|by| by.iter().all(|d| d.abs() <= FOLLOW_PROBES))
    }

    /// This frame's step, and where the voxels it draws into stand.
    fn next(&mut self, wanted: GiPlacement, scene_epoch: u64) -> (VoxelStep, GiPlacement) {
        if !self.follows(wanted) {
            self.finish(wanted, scene_epoch);
            return (VoxelStep::All, wanted);
        }
        if self.building.is_none()
            && voxels_are_stale(self.built, wanted, scene_epoch, self.frames, self.pace)
        {
            self.building = Some((wanted, scene_epoch, 0));
        }
        self.frames += 1;
        let Some((placement, epoch, step)) = self.building else {
            return (VoxelStep::Nothing, wanted);
        };
        if step + 1 == self.pace.steps() {
            self.finish(placement, epoch);
        } else {
            self.building = Some((placement, epoch, step + 1));
        }
        let parts = self.pace.parts;
        let step = (step.checked_sub(1)).map_or(VoxelStep::Leaves, |k| VoxelStep::Solid {
            axis: k / parts,
            part: k % parts,
            parts,
        });
        (step, placement)
    }

    fn finish(&mut self, placement: GiPlacement, scene_epoch: u64) {
        self.built = Some((placement, scene_epoch));
        self.building = None;
        self.frames = 0;
    }
}

const RASTER_SIZE: u32 = 128;
const PROBE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GiParams {
    origin: [f32; 3],
    voxel: f32,
    vox_dims: [u32; 3],
    frame: u32,
    probe_dims: [u32; 3],
    blend: f32,
    eye: [f32; 3],
    ambient: f32,
    light_color: [f32; 3],
    lamp_bounce: f32,
    sky_up: [f32; 3],
    /// Probes the box moved by since last frame: the history of new probe
    /// `c` is at old probe `c + shift`.
    shift_x: i32,
    sky_horizon: [f32; 3],
    shift_y: i32,
    sky_down: [f32; 3],
    shift_z: i32,
    light_dir: [f32; 3],
    /// The weight of a far probe's rays on its turn ([`far_blend_after`]).
    far_blend: f32,
    /// The round place everything stands on ([`crate::round::Round::raw`]).
    round: [[f32; 4]; 2],
    /// Where this box's probes begin along z in the probe textures.
    probe_z: u32,
    /// Probes round the eye that trace every frame ([`NEAR_PROBES`]).
    near_probes: u32,
    /// Frames the others take turns over.
    turns: u32,
    _pad: u32,
    /// The lands set down in the world ([`crate::lands::raw`]).
    lands: crate::lands::LandsRaw,
}

/// Where the probe box sits this frame; also written to the shadow uniforms
/// so every lit shader can find the probes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiPlacement {
    pub origin: Vec3,
    pub spacing: f32,
    pub dims: UVec3,
}

impl GiPlacement {
    /// Box of `PROBE_DIMS` probes around `focus`, snapped to whole probes so
    /// it only moves in steps and the voxels stay put in between.
    pub fn around(focus: Vec3, spacing: f32) -> Self {
        let dims = UVec3::from(PROBE_DIMS);
        let half = dims.as_vec3() * spacing * 0.5;
        // Keep more of the box above the ground the camera stands on.
        let centre = focus + Vec3::new(0.0, half.y * 0.4, 0.0);
        let origin = ((centre - half) / spacing).floor() * spacing;
        Self {
            origin,
            spacing,
            dims,
        }
    }

    /// The box the probes fill: lowest and highest corner.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        (
            self.origin,
            self.origin + self.dims.as_vec3() * self.spacing,
        )
    }
}

/// Frame inputs for the probe update.
pub struct GiFrame {
    pub eye: Vec3,
    pub light_dir: Vec3,
    pub light_color: Vec3,
    pub ambient: f32,
    pub sky: super::SkyLight,
    /// Strength of the lamplight bounce (`GlobalIllumination::lamp_bounce`).
    pub lamp_bounce: f32,
    /// The round place everything stands on, whose up the sky's light asks.
    pub round: Option<crate::round::Round>,
    /// The lands set down in the world, likewise.
    pub lands: crate::lands::LandsRaw,
}

/// `ENGINE_GI_LAMPS=0` leaves lamps out of the bounce (for comparisons);
/// another number scales it.
pub fn lamps_env_scale() -> f32 {
    crate::env::number::<f32>("ENGINE_GI_LAMPS")
        .filter(|s| s.is_finite() && *s >= 0.0)
        .unwrap_or(1.0)
}

/// One box of probes round the camera, with its voxels.
struct Level {
    params: wgpu::Buffer,
    /// The same for the voxels that are being drawn, which may already lie
    /// a step ahead of the probes.
    voxel_params: wgpu::Buffer,
    /// By set of voxels, like the next two.
    fill_binds: [wgpu::BindGroup; 2],
    /// Bind groups writing into `probes[0]` and `probes[1]` respectively.
    update_binds: [[wgpu::BindGroup; 2]; 2],
    voxel_binds: [[wgpu::BindGroup; 3]; 2],
    /// The finished set of voxels, which the probes trace.
    front: usize,
    turns: VoxelTurns,
    /// This frame's step and where its voxels stand.
    step: (VoxelStep, GiPlacement),
    /// By how many probes the box moved this frame (`None`: no history).
    shift: Option<[i32; 3]>,
    /// Frames since the box moved or the scene changed (for the blend).
    still: u32,
}

pub struct GiVolume {
    /// Two sets of probe textures (red, green, blue SH) ping-ponged each frame:
    /// `probes[phase]` is the latest history the lit shaders sample, while the
    /// update compute pass writes into `probes[1 - phase]` and flips `phase`.
    _probes: [[wgpu::Texture; 3]; 2],
    probe_views: [[wgpu::TextureView; 3]; 2],
    fill_pipeline: wgpu::ComputePipeline,
    update_pipeline: wgpu::ComputePipeline,
    voxel_pipeline: wgpu::RenderPipeline,
    leaf_voxel_pipeline: wgpu::RenderPipeline,
    terrain_voxel_pipeline: wgpu::RenderPipeline,
    /// Index of the probe set currently holding the latest history (0 or 1).
    phase: usize,
    raster_view: wgpu::TextureView,
    frame: u32,
    /// The near box and the far one.
    levels: [Level; LEVELS],
}

fn texture_3d(
    device: &wgpu::Device,
    label: &str,
    dims: [u32; 3],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: dims[0],
            height: dims[1],
            depth_or_array_layers: dims[2],
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage,
        view_formats: &[],
    })
}

fn storage_entry(
    binding: u32,
    format: wgpu::TextureFormat,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    kit::storage_texture(
        binding,
        visibility,
        wgpu::StorageTextureAccess::WriteOnly,
        format,
        wgpu::TextureViewDimension::D3,
    )
}

/// The scene's shadow and terrain declarations, moved from the scene bind
/// group (0, after its uniform at binding 0) to the shadow resource group 1.
fn shadow_resources_as_group1() -> String {
    let mut wgsl = super::shadow::SCENE_SHADOW_WGSL.to_string();
    for binding in [23].into_iter().chain((1..=14).rev()) {
        wgsl = wgsl.replace(
            &format!("@group(0) @binding({binding})"),
            &format!("@group(1) @binding({})", binding - 1),
        );
    }
    wgsl
}

impl GiVolume {
    pub fn new(
        device: &wgpu::Device,
        shadow_layout: &wgpu::BindGroupLayout,
        surfaces: &super::surface_rows::SurfaceTable,
    ) -> Self {
        let probes: [[wgpu::Texture; 3]; 2] = std::array::from_fn(|p| {
            std::array::from_fn(|i| {
                texture_3d(
                    device,
                    &format!("gi-probes-{p}-{i}"),
                    [PROBE_DIMS[0], PROBE_DIMS[1], PROBE_DIMS[2] * LEVELS as u32],
                    PROBE_FORMAT,
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                )
            })
        });
        let probe_views: [[wgpu::TextureView; 3]; 2] = std::array::from_fn(|p| {
            std::array::from_fn(|i| probes[p][i].create_view(&Default::default()))
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi-shader"),
            source: wgpu::ShaderSource::Wgsl(gi_source().into()),
        });
        let voxel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi-voxelize-shader"),
            source: wgpu::ShaderSource::Wgsl(voxel_source().into()),
        });

        let cs = wgpu::ShaderStages::COMPUTE;
        let fill_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi-fill-layout"),
            entries: &[kit::uniform(0, cs), storage_entry(1, ALBEDO_FORMAT, cs)],
        });
        let update_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi-update-layout"),
            entries: &[
                kit::uniform(0, cs),
                kit::texture(5, cs, wgpu::TextureViewDimension::D3),
                storage_entry(2, PROBE_FORMAT, cs),
                storage_entry(3, PROBE_FORMAT, cs),
                storage_entry(4, PROBE_FORMAT, cs),
            ],
        });
        let fs = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let voxel_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi-voxelize-layout"),
            entries: &[
                kit::uniform(0, fs),
                kit::uniform(1, fs),
                storage_entry(2, ALBEDO_FORMAT, wgpu::ShaderStages::FRAGMENT),
                super::surface_rows::layout_entry(3),
            ],
        });

        let compute = |label: &str, layouts: &[&wgpu::BindGroupLayout], entry: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let fill_pipeline = compute("gi-fill", &[&fill_layout, shadow_layout], "cs_fill");
        let update_pipeline = compute("gi-update", &[&update_layout, shadow_layout], "cs_update");

        let voxel_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gi-voxelize"),
                bind_group_layouts: &[&voxel_layout],
                push_constant_ranges: &[],
            });
        let voxelizer = |label: &str, entry: &str, buffers: &[wgpu::VertexBufferLayout<'_>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&voxel_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &voxel_shader,
                    entry_point: Some(entry),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &voxel_shader,
                    entry_point: Some("fs_voxel"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::empty(),
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        let mesh_buffers = [
            GpuVertex::LAYOUT,
            InstanceRaw::LAYOUT,
            GpuVertex::EXTRA_LAYOUT,
        ];
        let voxel_pipeline = voxelizer("gi-voxelize", "vs_solid", &mesh_buffers);
        let leaf_voxel_pipeline = voxelizer("gi-voxelize-leaves", "vs_leaves", &mesh_buffers);
        let terrain_voxel_pipeline = voxelizer(
            "gi-voxelize-terrain",
            "vs_terrain",
            &super::voxel_terrain::VOXEL_BUFFERS,
        );
        let raster_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("gi-voxelize-target"),
                size: wgpu::Extent3d {
                    width: RASTER_SIZE,
                    height: RASTER_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let axis_bufs = [0u32, 1, 2].map(|axis| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gi-voxelize-axis"),
                contents: bytemuck::bytes_of(&[axis, 0, 0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        let level = |pace: Pace| {
            let [params, voxel_params] = ["gi-params", "gi-voxel-params"].map(|label| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::bytes_of(&GiParams::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                })
            });
            let voxel_views: [wgpu::TextureView; 2] = std::array::from_fn(|_| {
                texture_3d(
                    device,
                    "gi-voxels",
                    VOXEL_DIMS,
                    ALBEDO_FORMAT,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                )
                .create_view(&Default::default())
            });

            let fill_binds = voxel_views.each_ref().map(|voxels| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gi-fill"),
                    layout: &fill_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: voxel_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(voxels),
                        },
                    ],
                })
            });
            let update_bind = |voxels: &wgpu::TextureView, p: usize| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(if p == 0 { "gi-update-0" } else { "gi-update-1" }),
                    layout: &update_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(voxels),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&probe_views[p][0]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&probe_views[p][1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&probe_views[p][2]),
                        },
                    ],
                })
            };
            let update_binds =
                (voxel_views.each_ref()).map(|voxels| [0, 1].map(|p| update_bind(voxels, p)));
            let voxel_bind = |voxels: &wgpu::TextureView, axis_buf: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gi-voxelize"),
                    layout: &voxel_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: voxel_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: axis_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(voxels),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: surfaces.buffer.as_entire_binding(),
                        },
                    ],
                })
            };
            let voxel_binds = (voxel_views.each_ref())
                .map(|voxels| axis_bufs.each_ref().map(|axis| voxel_bind(voxels, axis)));

            Level {
                params,
                voxel_params,
                fill_binds,
                update_binds,
                voxel_binds,
                front: 0,
                turns: VoxelTurns::new(pace),
                step: (VoxelStep::Nothing, GiPlacement::around(Vec3::ZERO, 1.0)),
                shift: None,
                still: 0,
            }
        };
        let levels = PACES.map(level);

        Self {
            _probes: probes,
            probe_views,
            fill_pipeline,
            update_pipeline,
            voxel_pipeline,
            leaf_voxel_pipeline,
            terrain_voxel_pipeline,
            phase: 0,
            raster_view,
            frame: 0,
            levels,
        }
    }

    /// Both ping-pong sets of probe texture views the lit shaders sample from.
    pub fn probe_view_pair(&self) -> &[[wgpu::TextureView; 3]; 2] {
        &self.probe_views
    }

    /// Which probe set (`0` or `1`) currently holds the latest history.
    pub fn phase(&self) -> usize {
        self.phase
    }

    /// Begin a frame: the probes nearest to `eye` stand `spacing` metres
    /// apart, `scene_epoch` counts changes to the scene. Returns where the
    /// probes of each box lie this frame: that of the voxels they trace,
    /// which may be a few frames behind.
    pub fn begin_frame(
        &mut self,
        eye: Vec3,
        spacing: f32,
        scene_epoch: u64,
    ) -> [GiPlacement; LEVELS] {
        let [near, far] = &mut self.levels;
        let now = near.begin_frame(GiPlacement::around(eye, spacing), scene_epoch, true);
        let free = near.step.0 == VoxelStep::Nothing;
        let wanted = GiPlacement::around(eye, spacing * FAR);
        [now, far.begin_frame(wanted, scene_epoch, free)]
    }

    /// Write this frame's inputs. Returns what there is to draw into the
    /// voxels of each box, and where they stand.
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        frame: &GiFrame,
    ) -> [(VoxelStep, GiPlacement); LEVELS] {
        self.frame = self.frame.wrapping_add(1);
        for (k, level) in self.levels.iter().enumerate() {
            level.write(queue, frame, self.frame, k);
        }
        [self.levels[0].step, self.levels[1].step]
    }

    /// Clear the voxels and fill everything under the terrain surface.
    pub fn encode_fill(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shadow_bind: &wgpu::BindGroup,
        level: usize,
    ) {
        let level = &self.levels[level];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gi-fill"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.fill_pipeline);
        pass.set_bind_group(0, &level.fill_binds[1 - level.front], &[]);
        pass.set_bind_group(1, shadow_bind, &[]);
        pass.dispatch_workgroups(VOXEL_DIMS[0] / 8, VOXEL_DIMS[2] / 8, 1);
    }

    /// A render pass that writes every fragment of the meshes drawn in it
    /// into the voxels of box `level`, projected along `axis` (0 x, 1 y, 2 z). Draw the
    /// scene's opaque meshes with `Vertex` and `InstanceRaw` buffers.
    pub fn begin_voxelize<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        level: usize,
        axis: usize,
    ) -> wgpu::RenderPass<'e> {
        let level = &self.levels[level];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gi-voxelize"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.raster_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.voxel_pipeline);
        pass.set_bind_group(0, &level.voxel_binds[1 - level.front][axis], &[]);
        pass
    }

    /// Switch a voxelize pass over to the leaves of meshes: they leave thin
    /// voxels. A pass of its own, before everything solid is drawn: two
    /// writes to one voxel keep their order only across passes.
    pub fn use_leaf_voxelizer(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.leaf_voxel_pipeline);
    }

    /// Switch a voxelize pass over to voxel-terrain geometry.
    pub fn use_terrain_voxelizer(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.terrain_voxel_pipeline);
    }

    /// Back to regular meshes after [`Self::use_terrain_voxelizer`].
    pub fn use_mesh_voxelizer(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.voxel_pipeline);
    }

    /// This frame's steps are drawn: the voxels they finished are the probes'.
    pub fn end_voxelize(&mut self) {
        for level in &mut self.levels {
            let last = match level.step.0 {
                VoxelStep::All => true,
                VoxelStep::Solid { axis, part, parts } => axis == 2 && part + 1 == parts,
                VoxelStep::Leaves | VoxelStep::Nothing => false,
            };
            if last {
                level.front = 1 - level.front;
            }
        }
    }

    /// Trace this frame's probe rays, reading the current history via
    /// `shadow_bind` and writing the blended result into the other probe set,
    /// then flip [`Self::phase`] and return the new read phase.
    pub fn encode_update(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        shadow_bind: &wgpu::BindGroup,
    ) -> usize {
        let write = 1 - self.phase;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gi-update"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.update_pipeline);
            pass.set_bind_group(1, shadow_bind, &[]);
            for level in &self.levels {
                pass.set_bind_group(0, &level.update_binds[level.front][write], &[]);
                pass.dispatch_workgroups(PROBE_DIMS[0] / 4, PROBE_DIMS[1] / 4, PROBE_DIMS[2] / 4);
            }
        }
        self.phase = write;
        write
    }
}

impl Level {
    /// See [`GiVolume::begin_frame`]. `free`: this box may be drawn now.
    fn begin_frame(&mut self, wanted: GiPlacement, scene_epoch: u64, free: bool) -> GiPlacement {
        let before = self.turns.built;
        self.step = if free {
            self.turns.next(wanted, scene_epoch)
        } else {
            self.turns.rest(wanted, scene_epoch)
        };
        let (now, _) = self.turns.built.expect("a first step builds at once");
        // A box that moved keeps the history of the probes that are still
        // inside it (shifted); before, every probe started again from one
        // frame's rays at each step of the box, a flicker while walking.
        self.shift = before.and_then(|(old, _)| probe_shift(&old, &now));
        if before.is_some_and(|(p, epoch)| p == now && epoch == scene_epoch) {
            self.still = self.still.saturating_add(1);
        } else {
            self.still = 0;
        }
        now
    }

    /// Write the inputs of box `k` for frame `count`.
    fn write(&self, queue: &wgpu::Queue, frame: &GiFrame, count: u32, k: usize) {
        let (placement, _) = self.turns.built.expect("begin_frame came first");
        let shift = self.shift;
        let far = k > 0;
        // No history at all (first frame, other spacing): fresh rays.
        let weight = |w: f32| if shift.is_none() { 1.0 } else { w };
        let params = GiParams {
            origin: placement.origin.into(),
            voxel: placement.spacing * 0.5,
            vox_dims: VOXEL_DIMS,
            frame: count,
            probe_dims: PROBE_DIMS,
            blend: weight(blend_after(self.still)),
            eye: frame.eye.into(),
            ambient: frame.ambient,
            light_color: frame.light_color.into(),
            // The far box does without lamps: only those in view or near are
            // on the frame's list, so its light would change as one turns.
            lamp_bounce: if far { 0.0 } else { frame.lamp_bounce },
            sky_up: frame.sky.up,
            shift_x: shift.map_or(0, |s| s[0]),
            sky_horizon: frame.sky.horizon,
            shift_y: shift.map_or(0, |s| s[1]),
            sky_down: frame.sky.down,
            shift_z: shift.map_or(0, |s| s[2]),
            light_dir: frame.light_dir.normalize_or_zero().into(),
            far_blend: weight(far_blend_after(self.still)),
            round: crate::round::Round::raw(frame.round),
            probe_z: k as u32 * PROBE_DIMS[2],
            near_probes: if far { 0 } else { NEAR_PROBES },
            turns: if far { FAR_TURNS } else { TURNS },
            _pad: 0,
            lands: frame.lands,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        if matches!(self.step.0, VoxelStep::All | VoxelStep::Leaves) {
            let params = GiParams {
                origin: self.step.1.origin.into(),
                voxel: self.step.1.spacing * 0.5,
                ..params
            };
            queue.write_buffer(&self.voxel_params, 0, bytemuck::bytes_of(&params));
        }
    }
}

/// The shader that writes meshes into the voxels.
fn voxel_source() -> String {
    format!(
        "{PARAMS_WGSL}{}{}{}",
        super::surface_rows::wgsl(0, 3),
        crate::mesh::INSTANCE_MODEL_WGSL,
        VOXEL_WGSL.replace("THIN", &format!("{THIN:?}"))
    )
}

/// The probe update shader with everything it includes.
fn gi_source() -> String {
    format!(
        "{}{}{}{}{}{}{PARAMS_WGSL}{}{}{GI_WGSL}",
        super::pipeline::LIGHTING_WGSL,
        crate::land_curve::land_curve_wgsl!(),
        super::shadow::SHADOW_UNIFORMS_WGSL,
        shadow_resources_as_group1(),
        super::shadow::SHADOW_EVAL_WGSL,
        super::lights::LAMP_EVAL_WGSL,
        crate::round::round_wgsl!(),
        crate::lands::lands_wgsl!("gi"),
    )
    .replace("LEAF_STOP", &format!("{LEAF_STOP:?}"))
    .replace("RAYS", &RAYS.to_string())
    .replace("MAX_STEPS", &MAX_STEPS.to_string())
}

const PARAMS_WGSL: &str = r#"
struct Lands {
    n: vec4<f32>,
    rows: array<vec4<f32>, 24>,
};
struct GiParams {
    origin: vec3<f32>,
    voxel: f32,
    vox_dims: vec3<u32>,
    frame: u32,
    probe_dims: vec3<u32>,
    blend: f32,
    eye: vec3<f32>,
    ambient: f32,
    light_color: vec3<f32>,
    lamp_bounce: f32,
    sky_up: vec3<f32>,
    shift_x: i32,
    sky_horizon: vec3<f32>,
    shift_y: i32,
    sky_down: vec3<f32>,
    shift_z: i32,
    light_dir: vec3<f32>,
    far_blend: f32,
    round_at: vec4<f32>,
    round_axis: vec4<f32>,
    probe_z: u32,
    near_probes: u32,
    turns: u32,
    pad: u32,
    lands: Lands,
};
@group(0) @binding(0) var<uniform> gi: GiParams;
"#;

const GI_WGSL: &str = r#"
@group(0) @binding(1) var voxels_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(5) var voxels: texture_3d<f32>;
@group(0) @binding(2) var probe_r_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var probe_g_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var probe_b_out: texture_storage_3d<rgba16float, write>;

const GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.32, 0.30, 0.22);

// One thread per voxel column: empty above the terrain, ground below it.
// Meshes are rasterised into the volume afterwards.
@compute @workgroup_size(8, 8, 1)
fn cs_fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= gi.vox_dims.x || id.y >= gi.vox_dims.z {
        return;
    }
    let xz = gi.origin.xz + (vec2<f32>(f32(id.x), f32(id.y)) + vec2<f32>(0.5)) * gi.voxel;
    let ground = shadow_ground(xz);
    for (var y = 0u; y < gi.vox_dims.y; y++) {
        let centre_y = gi.origin.y + (f32(y) + 0.5) * gi.voxel;
        var v = vec4<f32>(0.0);
        if centre_y < ground {
            v = vec4<f32>(GROUND_ALBEDO, 1.0);
        }
        textureStore(voxels_out, vec3<u32>(id.x, y, id.y), v);
    }
}

fn voxel_at(c: vec3<i32>) -> vec4<f32> {
    return textureLoad(voxels, c, 0);
}

fn inside(c: vec3<i32>) -> bool {
    return all(c >= vec3<i32>(0)) && all(c < vec3<i32>(gi.vox_dims));
}

fn gi_sky(dir: vec3<f32>) -> vec3<f32> {
    var light: SceneLight;
    light.sky_up = gi.sky_up;
    light.sky_horizon = gi.sky_horizon;
    light.sky_down = gi.sky_down;
    return sky_radiance(dir, 0.0, light) * gi.ambient;
}

// Light leaving a voxel face toward the probe: the sun on that face plus last
// frame's probe light there (which carries all earlier bounces).
fn hit_radiance(albedo: vec3<f32>, p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let l = gi.light_dir;
    let ndl = max(dot(n, l), 0.0);
    var sun = vec3<f32>(0.0);
    if ndl > 0.0 {
        sun = gi.light_color * (1.0 - gi.ambient) * ndl * sun_visibility_tap(p, n, gi.eye);
    }
    let bounce = gi_irradiance(p, n);
    return albedo * (sun + gi_lamps(p, n) * gi.lamp_bounce + bounce.rgb * bounce.a);
}

// Lamplight on a voxel face: diffuse only (a highlight does not bounce far),
// with one shadow tap for lamps that cast. The tap is taken a quarter voxel
// off the face, because the real surface lies somewhere inside the voxel.
fn gi_lamps(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if gi.lamp_bounce <= 0.0 || shadow.lamp_origin0.w < 0.5 {
        return vec3<f32>(0.0);
    }
    let cell = lamp_cell(p);
    if cell == 0xffffffffu {
        return vec3<f32>(0.0);
    }
    let head = lamp_cells[cell];
    let count = head & 255u;
    let offset = head >> 8u;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        let lamp = lamps[lamp_cells[offset + i]];
        // A voxel face stands for a patch a voxel wide, not a point: soften
        // the falloff by its size, or the faces right by a small lamp (a
        // picture light a hand from the wall) burn hundreds of times
        // brighter than the patch really is, and the few probe rays that
        // hit one each frame make the bounce flicker.
        let falloff = lamp_falloff(lamp, p, gi.voxel * gi.voxel);
        let nl = dot(n, falloff.xyz);
        var a = falloff.w * nl;
        if a <= lamp_faint(lamp) {
            continue;
        }
        if lamp.color.w >= 0.0 {
            let q = p + n * gi.voxel * 0.25;
            a *= lamp_visibility_tap(i32(lamp.color.w), lamp.extra.y > 0.5, lamp.pos_range.xyz, q);
        }
        sum += lamp.color.rgb * a;
    }
    return sum;
}

// Points spread evenly over the sphere, turned a little every frame so the
// history averages many more directions than one frame traces.
fn ray_dir(i: u32, frame: u32) -> vec3<f32> {
    let golden = 2.39996323;
    let fi = f32(i) + 0.5;
    let z = 1.0 - 2.0 * fi / f32(RAYS);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let spin = fract(f32(frame) * 0.618034) * 6.2831853;
    let phi = fi * golden + spin;
    let tilt = fract(f32(frame) * 0.754878) * 2.0 - 1.0;
    let d = vec3<f32>(cos(phi) * r, z, sin(phi) * r);
    // Rotate about x by a per-frame angle so the poles move too.
    let a = tilt * 1.5;
    return vec3<f32>(d.x, d.y * cos(a) - d.z * sin(a), d.y * sin(a) + d.z * cos(a));
}

// A number from 0 to 1 for ray `i` in this voxel of leaves, another one
// every frame: the history turns it into the share of light that passes.
fn leaf_die(cell: vec3<i32>, i: u32) -> f32 {
    let c = vec3<u32>(cell);
    var h = c.x + 73u * c.y + 5407u * c.z + 0x9e3779b9u * (i + 16u * (gi.frame & 0xffffu));
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    return f32((h ^ (h >> 16u)) & 0xffffu) / 65536.0;
}

// Whether probe `id` lies near the eye (gi.near_probes): those trace every
// frame, the farther ones in turns.
fn gi_near(id: vec3<u32>) -> bool {
    let eye = (gi.eye - gi.origin) / (gi.voxel * 2.0) - vec3<f32>(0.5);
    let reach = vec3<f32>(1.0, 0.5, 1.0) * f32(gi.near_probes);
    return gi.near_probes > 0u && all(abs(vec3<f32>(id) - eye) <= reach);
}

// A far probe's turn: neighbours take different frames, so each frame's
// fresh probes are spread evenly through the box.
fn gi_turn(id: vec3<u32>) -> bool {
    let k = (id.x & 1u) + 2u * (id.z & 1u) + id.y + 4u * ((id.x >> 1u) & 1u);
    return k % gi.turns == gi.frame % gi.turns;
}

@compute @workgroup_size(4, 4, 4)
fn cs_update(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= gi.probe_dims) {
        return;
    }
    let c = vec3<i32>(id);
    // This probe's history: where it stood in last frame's box.
    let h = c + vec3<i32>(gi.shift_x, gi.shift_y, gi.shift_z);
    let has_history = gi.blend < 1.0 && all(h >= vec3<i32>(0)) && all(h < vec3<i32>(gi.probe_dims));
    // The texels of this box's probes, in the textures both boxes share.
    let first = vec3<i32>(0, 0, i32(gi.probe_z));
    let hc = first + clamp(h, vec3<i32>(0), vec3<i32>(gi.probe_dims) - vec3<i32>(1));
    let texel = first + c;
    let near = gi_near(id);
    if has_history && !near && !gi_turn(id) {
        // Not this probe's turn: it keeps its light (a buried one stays
        // marked), unless that history is broken.
        let kept_r = textureLoad(gi_probe_r, hc, 0);
        let kept_g = textureLoad(gi_probe_g, hc, 0);
        let kept_b = textureLoad(gi_probe_b, hc, 0);
        if gi_finite4(kept_r) && gi_finite4(kept_g) && gi_finite4(kept_b) {
            textureStore(probe_r_out, texel, kept_r);
            textureStore(probe_g_out, texel, kept_g);
            textureStore(probe_b_out, texel, kept_b);
            return;
        }
    }
    // A probe sits where eight voxels meet. It traces from the middle of the
    // first of them that is empty: a probe under a ceiling or beside a wall
    // still sees the room. Only one with all eight solid is buried; mark it
    // so shading skips it rather than leaking darkness.
    let corner = vec3<i32>(id) * 2 + vec3<i32>(1);
    var start_cell = vec3<i32>(-1);
    for (var k = 0; k < 8; k++) {
        let c = corner - vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        if inside(c) && voxel_at(c).a <= 0.5 {
            start_cell = c;
            break;
        }
    }
    if start_cell.x < 0 {
        let dead = vec4<f32>(-1.0, 0.0, 0.0, 0.0);
        textureStore(probe_r_out, texel, dead);
        textureStore(probe_g_out, texel, dead);
        textureStore(probe_b_out, texel, dead);
        return;
    }
    let start = vec3<f32>(start_cell) + vec3<f32>(0.5);
    // A probe under the land takes no light straight from the sky, though a
    // ray of its finds a way out (see the head of this file).
    let open = 1.0 - under_land_at(gi.origin + start * gi.voxel);

    let at = gi.origin + start * gi.voxel;
    let land = land_at(at);
    here_up = round_up(at, gi.round_at, gi.round_axis);
    if land >= 0 {
        here_up = round_up(at, gi.lands.rows[land], gi.lands.rows[land + 1]);
    }
    var mean = vec3<f32>(0.0);
    var lin_r = vec3<f32>(0.0);
    var lin_g = vec3<f32>(0.0);
    var lin_b = vec3<f32>(0.0);
    for (var i = 0u; i < RAYS; i++) {
        let dir = ray_dir(i, gi.frame);
        // Grid traversal (Amanatides-Woo) in voxel units.
        var cell = start_cell;
        let step = vec3<i32>(sign(dir));
        let inv = 1.0 / max(abs(dir), vec3<f32>(1e-6));
        let frac = start - floor(start);
        var t_max = select(frac, vec3<f32>(1.0) - frac, dir > vec3<f32>(0.0)) * inv;
        var radiance = gi_sky(dir);
        var t_end = 0.0;
        var hit_something = false;
        for (var s = 0u; s < MAX_STEPS; s++) {
            // The axis to step along, as a 0/1 mask: DirectX's FXC compiler
            // cannot write vector components picked by a runtime index.
            var mask = vec3<f32>(1.0, 0.0, 0.0);
            if t_max.y < t_max.x && t_max.y <= t_max.z {
                mask = vec3<f32>(0.0, 1.0, 0.0);
            } else if t_max.z < t_max.x && t_max.z < t_max.y {
                mask = vec3<f32>(0.0, 0.0, 1.0);
            }
            let t = dot(t_max, mask);
            cell += step * vec3<i32>(mask);
            t_max += inv * mask;
            t_end = t;
            if !inside(cell) {
                break;
            }
            let v = voxel_at(cell);
            let leaves = v.a > 0.1 && v.a <= 0.5;
            if v.a > 0.5 || (leaves && leaf_die(cell, i) < LEAF_STOP) {
                let n = select(vec3<f32>(0.0), -vec3<f32>(step), mask > vec3<f32>(0.5));
                let hit = gi.origin + (start + dir * t) * gi.voxel;
                radiance = hit_radiance(v.rgb, hit + n * 0.05, n);
                hit_something = true;
                break;
            }
        }
        if !hit_something {
            // The ray saw the sky, unless it began or ended under the land.
            let end = gi.origin + (start + dir * t_end) * gi.voxel;
            radiance *= open * (1.0 - under_land_at(end));
        }
        mean += radiance;
        lin_r += radiance.r * dir;
        lin_g += radiance.g * dir;
        lin_b += radiance.b * dir;
    }
    let k = 1.0 / f32(RAYS);
    // L(w) ~ mean + lin . w; see gi_irradiance for the cosine convolution.
    let fresh_r = vec4<f32>(mean.r * k, lin_r * 3.0 * k);
    let fresh_g = vec4<f32>(mean.g * k, lin_g * 3.0 * k);
    let fresh_b = vec4<f32>(mean.b * k, lin_b * 3.0 * k);
    var old_r = textureLoad(gi_probe_r, hc, 0);
    var old_g = textureLoad(gi_probe_g, hc, 0);
    var old_b = textureLoad(gi_probe_b, hc, 0);
    // A NaN or infinite value must never stay in the history: it would
    // spread to every probe and every lit pixel. A broken fresh value is
    // dropped this frame; a broken old one is replaced. `mix` with a blend
    // of 1 still multiplies the old value by 0, which keeps a NaN, so the
    // fresh value is picked outright then.
    if !(gi_finite4(fresh_r) && gi_finite4(fresh_g) && gi_finite4(fresh_b)) {
        return;
    }
    var blend = select(gi.far_blend, gi.blend, near);
    if !has_history || old_r.x < 0.0 || !(gi_finite4(old_r) && gi_finite4(old_g) && gi_finite4(old_b)) {
        blend = 1.0;
    }
    let fresh_only = blend >= 1.0;
    textureStore(probe_r_out, texel, select(mix(old_r, fresh_r, blend), fresh_r, fresh_only));
    textureStore(probe_g_out, texel, select(mix(old_g, fresh_g, blend), fresh_g, fresh_only));
    textureStore(probe_b_out, texel, select(mix(old_b, fresh_b, blend), fresh_b, fresh_only));
}

// Tested on the bits: a compiler may assume floats are finite.
fn gi_finite4(v: vec4<f32>) -> bool {
    let e = bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u);
    return all(e != vec4<u32>(0x7f800000u));
}
"#;

const VOXEL_WGSL: &str = r#"
struct Axis {
    axis: u32,
};
@group(0) @binding(1) var<uniform> proj: Axis;
@group(0) @binding(2) var voxels_out: texture_storage_3d<rgba8unorm, write>;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(2) color: vec4<f32>,
    // The instance's model matrix, top three rows (InstanceRaw).
    @location(6) r0: vec4<f32>,
    @location(7) r1: vec4<f32>,
    @location(8) r2: vec4<f32>,
    @location(10) tint: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_p: vec3<f32>,
    @location(1) color: vec3<f32>,
    // 1 for a wall, THIN for leaves.
    @location(2) @interpolate(flat) solid: f32,
};

// Orthographic view of the voxel box along one axis; each axis gets its own
// pass so surfaces facing any way leave fragments in the volume.
fn in_volume(v: VsIn, solid: f32) -> VsOut {
    let model = instance_model(v.r0, v.r1, v.r2);
    let world = (model * vec4<f32>(v.position, 1.0)).xyz;
    let local = (world - gi.origin) / (vec3<f32>(gi.vox_dims) * gi.voxel);
    var flat = vec3<f32>(local.x, local.y, local.z);
    if proj.axis == 0u {
        flat = vec3<f32>(local.z, local.y, local.x);
    } else if proj.axis == 1u {
        flat = vec3<f32>(local.x, local.z, local.y);
    }
    var out: VsOut;
    out.clip = vec4<f32>(flat.xy * 2.0 - vec2<f32>(1.0), flat.z, 1.0);
    out.world_p = world;
    out.color = (v.color * v.tint).rgb;
    out.solid = solid;
    return out;
}

// Leaf cards (profile 8) and the filling of crowns (10); bark (9) is solid.
fn is_leaf(surface_row: u32) -> bool {
    let profile = half4(surface_rows[surface_row].surface34.xy).w;
    return (profile > 7.5 && profile < 8.5) || (profile > 9.5 && profile < 10.5);
}

fn nowhere() -> VsOut {
    var out: VsOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    return out;
}

@vertex
fn vs_terrain(v: VsIn) -> VsOut {
    return in_volume(v, 1.0);
}

@vertex
fn vs_solid(v: VsIn, @location(4) surface_row: u32) -> VsOut {
    if is_leaf(surface_row) {
        return nowhere();
    }
    return in_volume(v, 1.0);
}

@vertex
fn vs_leaves(v: VsIn, @location(4) surface_row: u32) -> VsOut {
    if !is_leaf(surface_row) {
        return nowhere();
    }
    return in_volume(v, THIN);
}

fn gi_voxel_finite(v: vec3<f32>) -> bool {
    let e = bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u);
    return all(e != vec3<u32>(0x7f800000u));
}

@fragment
fn fs_voxel(in: VsOut) -> @location(0) vec4<f32> {
    let c = vec3<i32>(floor((in.world_p - gi.origin) / gi.voxel));
    if all(c >= vec3<i32>(0)) && all(c < vec3<i32>(gi.vox_dims)) {
        // A broken (NaN or infinite) colour would reach every probe.
        var colour = in.color;
        if !gi_voxel_finite(colour) {
            colour = vec3<f32>(0.0);
        }
        textureStore(voxels_out, c, vec4<f32>(colour, in.solid));
    }
    return vec4<f32>(0.0);
}
"#;

#[cfg(test)]
mod tests {
    // Over budget: 10 to 12 ms; the whole probe shader with its lamps and shadows, which every frame needs.
    #[test]
    fn the_probe_shader_is_valid_wgsl() {
        crate::render::assert_valid_wgsl(&super::gi_source());
    }

    #[test]
    fn the_voxel_shader_is_valid_wgsl() {
        crate::render::assert_valid_wgsl(&super::voxel_source());
    }

    use super::*;

    #[test]
    fn placement_snaps_to_whole_probes_and_contains_focus() {
        let spacing = 2.0;
        let focus = Vec3::new(13.3, 4.7, -21.9);
        let p = GiPlacement::around(focus, spacing);
        let cells = p.origin / spacing;
        assert!((cells - cells.round()).abs().max_element() < 1e-4);
        let far = p.origin + p.dims.as_vec3() * spacing;
        assert!(focus.cmpge(p.origin).all() && focus.cmplt(far).all());
        // Small moves inside one probe cell keep the box (and its voxels).
        let nudged = GiPlacement::around(focus + Vec3::splat(0.01), spacing);
        assert_eq!(p, nudged);
    }

    #[test]
    fn a_changed_scene_waits_for_voxels_and_a_moved_box_does_not() {
        let here = GiPlacement::around(Vec3::ZERO, 2.0);
        let there = GiPlacement::around(Vec3::splat(40.0), 2.0);
        assert!(voxels_are_stale(None, here, 1, 0, PACES[0]));
        assert!(!voxels_are_stale(Some((here, 1)), here, 1, 5, PACES[0]));
        assert!(voxels_are_stale(Some((here, 1)), there, 1, 0, PACES[0]));
        // Something spawned: not on the very next frames, but soon.
        assert!(!voxels_are_stale(
            Some((here, 1)),
            here,
            2,
            PACES[0].scene_change_wait - 1,
            PACES[0]
        ));
        assert!(voxels_are_stale(
            Some((here, 1)),
            here,
            2,
            PACES[0].scene_change_wait,
            PACES[0]
        ));
        // Nothing changed: still refreshed for things that moved.
        assert!(voxels_are_stale(
            Some((here, 1)),
            here,
            1,
            PACES[0].refresh,
            PACES[0]
        ));
    }

    /// The one step of the near box along `axis`.
    fn solid(axis: usize) -> VoxelStep {
        VoxelStep::Solid {
            axis,
            part: 0,
            parts: 1,
        }
    }

    #[test]
    fn the_far_box_draws_every_part_once_and_rests_while_the_near_one_is_drawn() {
        let here = GiPlacement::around(Vec3::ZERO, 8.0);
        let step = GiPlacement::around(Vec3::new(8.0, 0.0, 0.0), 8.0);
        let far = GiPlacement::around(Vec3::splat(4000.0), 8.0);
        let parts = PACES[1].parts;
        let mut turns = VoxelTurns::new(PACES[1]);
        assert_eq!(turns.next(here, 1).0, VoxelStep::All);
        assert_eq!(turns.rest(step, 1).0, VoxelStep::Nothing);
        assert_eq!(turns.next(step, 1).0, VoxelStep::Leaves);
        for k in 0..3 * parts {
            assert_eq!(turns.rest(step, 1).0, VoxelStep::Nothing);
            assert_eq!(turns.built, Some((here, 1)));
            let (axis, part) = (k / parts, k % parts);
            let solid = VoxelStep::Solid { axis, part, parts };
            assert_eq!(turns.next(step, 1), (solid, step));
        }
        assert_eq!(turns.built, Some((step, 1)));
        // A jump waits for nobody.
        assert_eq!(turns.rest(far, 1), (VoxelStep::All, far));
    }

    #[test]
    fn new_voxels_come_in_steps_and_the_probes_stay_until_they_are_done() {
        let here = GiPlacement::around(Vec3::ZERO, 2.0);
        let step = GiPlacement::around(Vec3::new(2.0, 0.0, 0.0), 2.0);
        let far = GiPlacement::around(Vec3::splat(400.0), 2.0);
        let mut turns = VoxelTurns::new(PACES[0]);
        assert_eq!(turns.next(here, 1), (VoxelStep::All, here));
        assert_eq!(turns.next(here, 1).0, VoxelStep::Nothing);
        // The box moves: its voxels come over the next frames, also when it
        // wants to move on meanwhile.
        assert_eq!(turns.next(step, 1), (VoxelStep::Leaves, step));
        assert_eq!(turns.next(step, 1), (solid(0), step));
        assert_eq!(turns.next(here, 2), (solid(1), step));
        assert_eq!(turns.built, Some((here, 1)));
        assert_eq!(turns.next(here, 2), (solid(2), step));
        assert_eq!(turns.built, Some((step, 1)));
        // Then the next one begins, and a jump stops for nothing.
        assert_eq!(turns.next(here, 2), (VoxelStep::Leaves, here));
        assert_eq!(turns.next(far, 2), (VoxelStep::All, far));
        assert_eq!(turns.next(far, 2).0, VoxelStep::Nothing);
    }

    #[test]
    fn probes_keep_their_history_when_the_box_steps_and_settle_when_still() {
        let here = GiPlacement::around(Vec3::ZERO, 2.0);
        let step = GiPlacement::around(Vec3::new(2.0, 0.0, -4.0), 2.0);
        assert_eq!(probe_shift(&here, &step), Some([1, 0, -2]));
        assert_eq!(probe_shift(&here, &here), Some([0, 0, 0]));
        assert_eq!(
            probe_shift(&here, &GiPlacement::around(Vec3::ZERO, 1.0)),
            None
        );
        assert_eq!(blend_after(0), BLEND);
        assert!(
            blend_after(SETTLE_FRAMES / 2) < BLEND && blend_after(SETTLE_FRAMES / 2) > BLEND_STILL
        );
        assert_eq!(blend_after(SETTLE_FRAMES * 10), BLEND_STILL);
        // Far probes trace one frame in TURNS: right after a change their
        // rays count as two of the near probes' frames, once settled as one.
        let two = 1.0 - (1.0 - BLEND) * (1.0 - BLEND);
        assert!((far_blend_after(0) - two).abs() < 1e-6);
        assert!((far_blend_after(SETTLE_FRAMES * 10) - BLEND_STILL).abs() < 1e-6);
    }

    #[test]
    fn shadow_bindings_move_to_group_one() {
        let wgsl = shadow_resources_as_group1();
        assert!(!wgsl.contains("@group(0)"));
        assert!(wgsl.contains("@group(1) @binding(0) var<uniform> shadow"));
        assert!(wgsl.contains("@group(1) @binding(9) var gi_probe_b"));
    }
}
