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

use crate::fx_volumes::{FxLook, FxVolume, MAX_FX_VOLUMES};
use crate::local_fog::{FogShape, LocalFog, MAX_LOCAL_FOGS};
use glam::{Mat4, Vec3};
use std::mem::size_of;

const NOISE_SIZE: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VolumeRaw {
    center_radius: [f32; 4],
    axis_half: [f32; 4],
    color_density: [f32; 4],
    flow_heat: [f32; 4],
    params: [f32; 4],
    meta: [u32; 4],
    /// Local fog: glow (rgb). Effect volumes leave it zero.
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
        extra: [0.0; 4],
    }
}

/// A local fog in the volume row layout:
/// centre and yaw (radians), half size and edge, colour and density, wind
/// and falloff, (patch size, patchiness, forward, opacity), (kind 10, seed,
/// shape, 0), glow.
fn fog_raw(f: &LocalFog) -> VolumeRaw {
    let c = f.color;
    let g = f.glow;
    VolumeRaw {
        center_radius: [f.center.x, f.center.y, f.center.z, f.yaw_deg.to_radians()],
        axis_half: [f.half_size.x, f.half_size.y, f.half_size.z, f.edge_m],
        color_density: [c.r, c.g, c.b, f.density],
        flow_heat: [f.wind.x, f.wind.y, f.wind.z, f.falloff_m],
        params: [f.patch_m, f.patchiness, f.forward, f.opacity],
        meta: [
            FOG_CODE,
            f.seed,
            match f.shape {
                FogShape::Box => 0,
                FogShape::Ellipsoid => 1,
            },
            0,
        ],
        extra: [g.r, g.g, g.b, 0.0],
    }
}

/// The row kind of a local fog.
const FOG_CODE: u32 = 10;

/// Far to near from `eye`, so overlapping volumes blend in order.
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
    fog_pipeline: wgpu::RenderPipeline,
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
    time: f32,
    frame: u32,
    /// Where each volume was at the last sync, to tell moving ones apart.
    last_centres: std::collections::HashMap<u64, Vec3>,
    /// Body looks: a shell over a skinned mesh (see `crate::body_fx`).
    body_pipeline: wgpu::RenderPipeline,
    body_layout: wgpu::BindGroupLayout,
    body_params: wgpu::Buffer,
    body_bind: Option<wgpu::BindGroup>,
}

impl FxVolumeGpu {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        scene: &wgpu::BindGroupLayout,
        joints: &wgpu::BindGroupLayout,
        depth: &wgpu::Texture,
    ) -> Self {
        let multisampled = depth.sample_count() > 1;
        let volumes = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fx-volumes"),
            size: ((2 * MAX_FX_VOLUMES + MAX_LOCAL_FOGS) * size_of::<VolumeRaw>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fx-volume-view"),
            size: size_of::<ViewRaw>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vs_fs,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vs_fs,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: vs_fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture(
                    5,
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D2,
                    false,
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fx-noise-bake-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D3,
                },
                count: None,
            }],
        });
        let depth_type = if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        };
        let src = format!(
            "{}{}{}{}{}{}{}{RENDER_WGSL}",
            super::pipeline::LIGHTING_WGSL,
            super::pipeline::SCENE_UNIFORMS_WGSL,
            super::pipeline::AIR_PERSPECTIVE_WGSL,
            super::shadow::SHADOW_UNIFORMS_WGSL,
            super::shadow::SCENE_SHADOW_WGSL,
            super::shadow::SHADOW_EVAL_WGSL,
            super::lights::LAMP_EVAL_WGSL,
        )
        .replace("DEPTH_TYPE", depth_type);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fx-volumes"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fx-volume-pipeline-layout"),
            bind_group_layouts: &[scene, &layout],
            push_constant_ranges: &[],
        });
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
                    targets: &[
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
                    ],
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
        let fog_pipeline = pipeline(
            "local-fog",
            "vs_fog",
            "fs_fog",
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let (body_pipeline, body_layout, body_params) =
            body_pipeline(device, format, scene, joints, &layout, depth_type);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fx-noise-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let linear_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fx-scene-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            volumes,
            view,
            layout,
            volume_pipeline,
            shimmer_pipeline,
            fog_pipeline,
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
            time: 0.0,
            frame: 0,
            last_centres: Default::default(),
            body_pipeline,
            body_layout,
            body_params,
            body_bind: None,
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
        let mut centres = std::collections::HashMap::new();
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
        self.fog.extend(fogs.map(fog_raw));
    }

    pub fn active(&self) -> bool {
        !self.draw.is_empty() || !self.shimmer.is_empty() || !self.fog.is_empty()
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
        let size = self.prepare(device, queue, encoder, scene_texture, view_proj, eye);
        // Fogs first, then volumes (each sorted), shimmers after them in
        // the same buffer.
        let mut rows = sorted(&self.fog, eye);
        let fog_end = rows.len() as u32;
        rows.extend(sorted(&self.draw, eye));
        let shimmer_start = rows.len() as u32;
        rows.extend(sorted(&self.shimmer, eye));
        queue.write_buffer(&self.volumes, 0, bytemuck::cast_slice(&rows));
        let bind = self.bind.as_ref().expect("bind made");
        if !self.shimmer.is_empty() {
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
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, bind, &[]);
        if !self.shimmer.is_empty() {
            pass.set_pipeline(&self.shimmer_pipeline);
            pass.draw(0..36, shimmer_start..rows.len() as u32);
        }
        // Fog behind the effects: a fireball in the mist stays bright.
        if fog_end > 0 {
            pass.set_pipeline(&self.fog_pipeline);
            pass.draw(0..36, 0..fog_end);
        }
        if shimmer_start > fog_end {
            pass.set_pipeline(&self.volume_pipeline);
            pass.draw(0..36, fog_end..shimmer_start);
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
        view_proj: Mat4,
        eye: Vec3,
        bodies: &[(&super::skinned::GpuSkinnedEntity, BodyRaw)],
    ) {
        if bodies.is_empty() {
            return;
        }
        self.prepare(device, queue, encoder, scene_texture, view_proj, eye);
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
        let bind = self.bind.as_ref().expect("bind made");
        let body_bind = self.body_bind.as_ref().expect("body bind made");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("body-fx"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene_view,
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
        pass.set_pipeline(&self.body_pipeline);
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(2, bind, &[]);
        for (i, (gpu, _)) in bodies.iter().take(count).enumerate() {
            pass.set_bind_group(1, &gpu.joint_bind, &[]);
            pass.set_bind_group(3, body_bind, &[(i * BODY_STRIDE) as u32]);
            pass.set_vertex_buffer(1, gpu.instance_buf.slice(..));
            for mesh in &gpu.meshes {
                pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }
    }

    /// Noise, scene copy, bind group and view constants for this frame.
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_texture: &wgpu::Texture,
        view_proj: Mat4,
        eye: Vec3,
    ) -> (u32, u32) {
        self.ensure_noise(device, encoder);
        let size = (scene_texture.width(), scene_texture.height());
        // The copy is only read by shimmers, but the bind group always
        // needs one: a 1×1 stand-in until a shimmer appears.
        let copy_size = if self.shimmer.is_empty() {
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

/// One body look as the shell shader reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BodyRaw {
    /// x: look (0 frost, 1 char, 2 veins, 3 holy, 4 glow), y: seed.
    pub look_seed: [u32; 4],
    /// rgb: linear colour, a: amount.
    pub color_amount: [f32; 4],
    /// x: glow, y: how far the shell stands off the skin (metres).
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
        };
        let c = fx.color;
        Self {
            look_seed: [look, fx.seed, 0, 0],
            color_amount: [c.r, c.g, c.b, fx.amount],
            params: [fx.glow, lift, 0.0, 0.0],
        }
    }
}

/// Bytes between body looks in the parameter buffer (the uniform offset
/// alignment).
const BODY_STRIDE: usize = 256;

fn body_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    scene: &wgpu::BindGroupLayout,
    joints: &wgpu::BindGroupLayout,
    fx: &wgpu::BindGroupLayout,
    depth_type: &str,
) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout, wgpu::Buffer) {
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
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("body-fx-params"),
        size: (crate::body_fx::MAX_BODY_FX * BODY_STRIDE) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let src = format!(
        "{}{}{BODY_WGSL}",
        super::pipeline::scene_shader_prefix(),
        super::skinned::SKIN_WGSL,
    )
    .replace("DEPTH_TYPE", depth_type);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("body-fx"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("body-fx-pipeline-layout"),
        bind_group_layouts: &[scene, joints, fx, &layout],
        push_constant_ranges: &[],
    });
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<crate::mesh::InstanceRaw>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            6 => Float32x4,
            7 => Float32x4,
            8 => Float32x4,
            9 => Float32x4,
        ],
    };
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("body-fx"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_body"),
            buffers: &[super::skinned::SkinnedVertex::LAYOUT, instance_layout],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_body"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::COLOR,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            // The far side of the shell is hidden by the body's own depth.
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: crate::render::pipeline_cache::get(device).as_ref(),
    });
    (pipeline, layout, params)
}

const BODY_WGSL: &str = r#"
struct FxView { inv_vp: mat4x4<f32>, eye: vec3<f32>, time: f32, size: vec2<f32>, frame: f32, pad: f32 };
@group(2) @binding(1) var<uniform> fxv: FxView;
@group(2) @binding(2) var depth_tex: DEPTH_TYPE;
@group(2) @binding(3) var noise_tex: texture_3d<f32>;
@group(2) @binding(4) var noise_samp: sampler;
struct Body { look_seed: vec4<u32>, color_amount: vec4<f32>, params: vec4<f32> };
@group(3) @binding(0) var<uniform> body: Body;

struct BodyIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
    @location(15) morph: u32,
};
struct BodyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_p: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    // Where on the body (bind pose, metres): the pattern sticks to the skin.
    @location(2) obj: vec3<f32>,
};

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
    var skin = bones.m[v.joints.x] * v.weights.x;
    skin += bones.m[v.joints.y] * v.weights.y;
    skin += bones.m[v.joints.z] * v.weights.z;
    skin += bones.m[v.joints.w] * v.weights.w;
    let bind = morph_vertex(v.morph, v.position, v.normal);
    let world = model * (skin * vec4<f32>(bind.p, 1.0));
    let n = safe_normal((model * (skin * vec4<f32>(bind.n, 0.0))).xyz);
    let scale = length(model[0].xyz);
    let obj = bind.p * scale + body_seed();
    // The shell stands off the skin; rime grows thicker in clumps.
    var lift = body.params.y;
    if (body.look_seed.x == 0u) {
        let a = body.color_amount.a;
        lift += body_noise(obj * 1.3).r * 0.012 * a;
    }
    var out: BodyOut;
    let p = world.xyz + n * lift;
    out.clip = u.view_proj * vec4<f32>(p, 1.0);
    out.world_p = p;
    out.world_n = n;
    out.obj = obj;
    return out;
}

// Hidden behind something nearer than the body (its own far side too).
fn body_hidden(frag: vec4<f32>, world_p: vec3<f32>) -> bool {
    let d = textureLoad(depth_tex, vec2<i32>(frag.xy), 0);
    if (d <= 0.0) { return false; }
    let ndc = vec2<f32>(frag.x / fxv.size.x * 2.0 - 1.0, 1.0 - frag.y / fxv.size.y * 2.0);
    let h = fxv.inv_vp * vec4<f32>(ndc, d, 1.0);
    let scene = distance(h.xyz / h.w, u.eye);
    return distance(world_p, u.eye) > scene + 0.02;
}

fn body_fire(t: f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.6, 0.04, 0.0);
    let c1 = vec3<f32>(1.0, 0.3, 0.03);
    let c2 = vec3<f32>(1.0, 0.75, 0.35);
    if (t < 0.5) { return mix(c0, c1, t * 2.0); }
    return mix(c1, c2, (t - 0.5) * 2.0);
}

@fragment
fn fs_body(in: BodyOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (body_hidden(in.clip, in.world_p)) { discard; }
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
        return vec4<f32>(haze(lit, in.world_p) * alpha + emit, alpha);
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
        return vec4<f32>(haze(lit, in.world_p) * alpha + emit, alpha);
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
        return vec4<f32>(haze(lit, in.world_p) * alpha + emit, alpha);
    }
    if (look == 3u) {
        // Holy: a golden rim and drifting filigree of light, no cover.
        let fil = body_noise(o * 1.9 + vec3<f32>(0.0, -t * 0.12, 0.0)).a;
        let lace = smoothstep(0.94, 0.995, fil);
        let emit = tint * glow * amount * (pow(1.0 - ndv, 4.0) * 1.1 + lace * 0.5);
        return vec4<f32>(emit, 0.0);
    }
    // Glow: a soft rim.
    let emit = tint * glow * amount * (fres * 1.5 + 0.01);
    return vec4<f32>(emit, 0.0);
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
  o.clip = u.view_proj * vec4<f32>(p, 1.0);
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
  let d = textureLoad(depth_tex, vec2<i32>(frag.xy), 0);
  if (d <= 0.0) { return 1e9; }
  let ndc = vec2<f32>(frag.x / view.size.x * 2.0 - 1.0, 1.0 - frag.y / view.size.y * 2.0);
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
// The medium at `p`: how much of it there is, how hot (fire) and how much
// filament (mist, glow). `detail` is billows across the volume's width, so
// a bigger volume keeps its look.
fn medium(v: Vol, p: vec3<f32>, look: u32) -> Medium {
  var m: Medium;
  let sh = shape(v, p);
  let s = sh.x;
  m.tail = sh.y;
  if (s <= 0.0) { return m; }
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
fn haze_amount(world_p: vec3<f32>) -> f32 {
  if (u.haze_density <= 0.0) { return 0.0; }
  let d = distance(u.eye, world_p);
  let h = max(u.haze_height_m, 1.0);
  let a0 = exp(-max(u.eye.y - u.haze_base_y, 0.0) / h);
  let a1 = exp(-max(world_p.y - u.haze_base_y, 0.0) / h);
  let rise = world_p.y - u.eye.y;
  var air = d * a0;
  if (abs(rise) > 1.0) { air = d * h * (a0 - a1) / rise; }
  let optical = air * u.haze_density;
  return clamp(1.0 - exp(-optical * optical), 0.0, 1.0);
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
    let m = medium(v, p, look);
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
      let s1 = medium(v, p + sun_dir * r * 0.12, look).density;
      let s2 = medium(v, p + sun_dir * r * 0.35, look).density;
      let s3 = medium(v, p + sun_dir * r * 0.8, look).density;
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
        let l1 = medium(v, p + ld * reach * 0.25, look).density;
        let l2 = medium(v, p + ld * reach * 0.7, look).density;
        lamp_vis = exp(-(l1 * 0.3 + l2 * 0.5) * sigma_scale * reach * 1.5);
      }
      scatter = albedo * (sun * phase_hg(cos_t, g) * 4.0 * sun_vis * powder + sky + lamps * lamp_vis * powder);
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
  let hz = haze_amount(centre);
  let rgb = mix(light, u.haze_color * (1.0 - trans), hz * 0.8) * opacity;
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
  let scale = v.params.x / (8.0 * v.center_radius.w);
  let q = (mid - v.center_radius.xyz) * scale - v.flow_heat.xyz * scale * view.time
    + seed_offset(v.kind.y);
  let n = noise(q).gb - noise(q * 1.9 + vec3<f32>(0.5, 0.2, 0.7)).br;
  let dist = max(distance(view.eye, v.center_radius.xyz), 0.5);
  let bend = n * v.flow_heat.w * cover * 0.06 * v.center_radius.w / dist;
  let uv = in.clip.xy / view.size;
  let rgb = textureSampleLevel(scene_copy, scene_samp, clamp(uv + bend, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
  return FxOut(vec4<f32>(rgb, 1.0), vec4<f32>(cover, 0.0, 0.0, 0.0));
}

// ---- Local fog (crate::LocalFog) ----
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
  o.clip = u.view_proj * vec4<f32>(p, 1.0);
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
// and the top fade in over the edge.
fn fog_density(v: Vol, q: vec3<f32>, p: vec3<f32>) -> f32 {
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
  let patchy = v.params.y;
  if (patchy > 0.0 && dens > 1e-5) {
    // Patches wider than tall, drifting with the wind; the noise tile
    // holds four billows, so a tile is four patches across.
    var b = (p - v.flow_heat.xyz * view.time) / (4.0 * v.params.x);
    b.y *= 1.8;
    b += seed_offset(v.kind.y);
    let n0 = noise(b);
    let n1 = noise(b * 2.7 + vec3<f32>(0.31, 0.57, 0.13) + vec3<f32>(0.0, view.time * 0.004, 0.0));
    let n = n0.r * 0.7 + n1.g * 0.3;
    let cover = smoothstep(0.18, 0.7, n) * 1.6;
    dens *= mix(1.0, cover, patchy);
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
      let clip = cascade_vp(layer) * vec4<f32>(p, 1.0);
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
// The haze and the atmosphere between the eye and `p` over the fog's own
// colour `col` (not premultiplied).
fn fog_distance(col: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
  var c = col;
  if (u.atmo_sun.w > 0.5) { c = air_perspective(c, p); }
  return mix(c, u.haze_color, haze_amount(p));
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

@fragment fn fs_fog(in: BoxOut) -> FxOut {
  let v = vols[in.id];
  let rd = normalize(in.world - view.eye);
  let lo = fog_to_local(v, view.eye - v.center_radius.xyz);
  let ld = fog_to_local(v, rd);
  let hit = fog_hit(v, lo, ld);
  let t0 = max(hit.x, 0.0);
  let t1 = min(hit.y, scene_distance(in.clip, rd));
  if (t1 <= t0) { discard; }
  let len = t1 - t0;
  // About a step a metre up close, at most 32 (long rays take longer
  // steps; the jitter and TAA hide them).
  let steps = clamp(i32(ceil(len)), 6, 32);
  let dt = len / f32(steps);
  let jitter = ign(in.clip.xy + vec2<f32>(view.frame * 5.588238, view.frame * 3.1));
  let albedo = v.color_density.rgb;
  let g = v.params.z;
  let sun_dir = normalize(u.light_dir);
  let sun = (1.0 - u.ambient) * u.light_color * fog_phase(dot(rd, sun_dir), g) * PI;
  let sky = u.ambient * (u.sky_up * 0.6 + u.sky_down * 0.4);
  let glow = v.extra.rgb;
  // Sky and bounce from the light probes where there are any (rooms,
  // ruins), otherwise the open sky: taken at two points along the ray and
  // blended (the probes are metres apart; per step it would cost more than
  // the rest of the march).
  let amb_near = fog_ambient(view.eye + rd * mix(t0, t1, 0.15), sky);
  let amb_far = fog_ambient(view.eye + rd * mix(t0, t1, 0.85), sky);
  var trans = 1.0;
  var light = vec3<f32>(0.0);
  var depth_sum = 0.0;
  var weight = 0.0;
  for (var i = 0; i < steps; i++) {
    let t = t0 + (f32(i) + jitter) * dt;
    let p = view.eye + rd * t;
    let q = lo + ld * t;
    let sigma = fog_density(v, q, p);
    if (sigma <= 1e-5) { continue; }
    // The fog's own shade toward the sun: two looks up the sun's ray.
    let qs = fog_to_local(v, sun_dir);
    let s1 = fog_density(v, q + qs * 1.5, p + sun_dir * 1.5);
    let s2 = fog_density(v, q + qs * 5.0, p + sun_dir * 5.0);
    let self_shade = exp(-(s1 * 2.0 + s2 * 4.5));
    let vis = fog_sun_visibility(p, t) * self_shade;
    let amb = mix(amb_near, amb_far, f32(i) / f32(steps));
    let scatter = albedo * (sun * vis + amb + fog_lamps(p, rd, g)) + glow;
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
  let col = fog_distance(light / max(1.0 - trans, 1e-4), mid);
  // Still fog keeps the TAA history (which smooths the march's noise).
  return FxOut(vec4<f32>(hdr_safe(col) * alpha, alpha), vec4<f32>(0.0));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn volumes_sort_far_to_near() {
        let a = to_raw(&FxVolume::fire((0.0, 0.0, 1.0), 1.0));
        let b = to_raw(&FxVolume::fire((0.0, 0.0, 9.0), 1.0));
        let s = sorted(&[a, b], Vec3::ZERO);
        assert_eq!(s[0].center_radius[2], 9.0);
    }

    #[test]
    #[ignore = "full"]
    fn the_volume_shaders_validate() {
        for depth in ["texture_depth_2d", "texture_depth_multisampled_2d"] {
            let src = format!(
                "{}{}{}{}{}{}{}{RENDER_WGSL}",
                super::super::pipeline::LIGHTING_WGSL,
                super::super::pipeline::SCENE_UNIFORMS_WGSL,
                super::super::pipeline::AIR_PERSPECTIVE_WGSL,
                super::super::shadow::SHADOW_UNIFORMS_WGSL,
                super::super::shadow::SCENE_SHADOW_WGSL,
                super::super::shadow::SHADOW_EVAL_WGSL,
                super::super::lights::LAMP_EVAL_WGSL,
            )
            .replace("DEPTH_TYPE", depth);
            crate::render::assert_valid_wgsl(&src);
        }
        crate::render::assert_valid_wgsl(BAKE_WGSL);
    }
}
