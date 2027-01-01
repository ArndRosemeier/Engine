//! The giant of gas a view is near ([`crate::gas_giant`]): brings its flow
//! up to date ([`super::gas_giant_gpu`]) and marches its clouds as volume,
//! for `space_sky.wgsl` to lay into the sky.

use super::gas_giant_gpu::{GasGiantGpu, Moment};
use super::gpu_kit as kit;
use crate::gas_giant::{self, flow::Climate, flow::WindMap};
use crate::parallel::Job;
use crate::space_sky::Planet;
use glam::{DVec3, Quat};
use std::sync::Mutex;

const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Steps of the flow in one frame while it catches up.
const AT_ONCE: u32 = 6;
/// Frames the flow takes to appear once it is there.
const FADE: f32 = 40.0;
/// Calls without any giant near after which its cubes are given back.
const IDLE: u32 = 1500;
/// The clouds' shapes repeat after this many kilometres (gas_dive.wgsl).
const TILE_KM: f64 = 2048.0;

/// What a giant's weather and the volume's shapes are made from, off the
/// frame.
struct Made {
    map: WindMap,
    noise: Vec<u8>,
}

/// The numbers of the sky's shader for the giant near the eye.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct GasRows {
    pub gas: [f32; 4],
    pub life: [f32; 4],
    pub dive: [f32; 4],
    pub up: [f32; 4],
    pub eye: [f32; 4],
}

impl GasRows {
    /// No giant near.
    pub fn none() -> Self {
        Self {
            gas: [-1.0, 0.0, 0.0, 0.0],
            dive: [0.0, 1.0, 0.0, 0.0],
            ..Default::default()
        }
    }
}

/// The volume of one view: its picture, and how large it is.
struct Dive {
    size: (u32, u32),
    view: wgpu::TextureView,
}

pub(super) struct GasSky {
    flow: Option<(Climate, GasGiantGpu)>,
    /// (Locked only to let the renderer be looked at from several threads.)
    job: Option<(Climate, Mutex<Job<Made>>)>,
    shown: f32,
    idle: u32,
    noise: Option<wgpu::TextureView>,
    noise_sampler: wgpu::Sampler,
    edge_sampler: wgpu::Sampler,
    layout: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    dives: Vec<Option<Dive>>,
    blank: wgpu::TextureView,
    blank_cube: wgpu::TextureView,
    /// Counts up when what a bind group holds was replaced.
    pub version: u64,
}

fn picture(device: &wgpu::Device, (width, height): (u32, u32)) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas-clouds-half"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: LIGHT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    texture.create_view(&Default::default())
}

fn noise_texture(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::TextureView {
    use wgpu::util::DeviceExt;
    let n = crate::clouds::NOISE_SIZE as u32;
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("gas-clouds-noise"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytes,
    );
    texture.create_view(&Default::default())
}

impl GasSky {
    pub fn new(device: &wgpu::Device, shader: &wgpu::ShaderModule, slots: usize) -> Self {
        let seen = wgpu::ShaderStages::FRAGMENT;
        let round = wgpu::TextureViewDimension::Cube;
        let smooth = wgpu::SamplerBindingType::Filtering;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gas-clouds-layout"),
            entries: &[
                kit::uniform(0, seen),
                kit::sampler(2, seen, smooth),
                kit::texture(4, seen, round),
                kit::texture(6, seen, round),
                kit::texture(8, seen, round),
                kit::texture(9, seen, wgpu::TextureViewDimension::D3),
                kit::sampler(10, seen, smooth),
            ],
        });
        let whole = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gas-clouds-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let march = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gas-clouds"),
            layout: Some(&whole),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_dive"),
                targets: &[Some(LIGHT.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });
        let sampler = |name, mode| kit::linear_sampler(device, name, mode, 1);
        Self {
            flow: None,
            job: None,
            shown: 0.0,
            idle: 0,
            noise: None,
            noise_sampler: sampler("gas-clouds-noise-sampler", wgpu::AddressMode::Repeat),
            edge_sampler: sampler("gas-clouds-sampler", wgpu::AddressMode::ClampToEdge),
            layout,
            march,
            dives: (0..slots).map(|_| None).collect(),
            blank: picture(device, (1, 1)),
            blank_cube: super::gas_giant_gpu::blank(device),
            version: 0,
        }
    }

    /// What the sky's bind group holds of it: the wind, where from and
    /// colours of two pictures, and the volume of `slot`.
    pub fn views(&self, slot: usize) -> [&wgpu::TextureView; 6] {
        let dive = self.dives[slot].as_ref().map_or(&self.blank, |d| &d.view);
        match &self.flow {
            Some((_, f)) => {
                let [a, b, c, d] = f.views();
                [&f.wind, a, b, c, d, dive]
            }
            None => [&self.blank_cube; 5]
                .into_iter()
                .chain([dive])
                .collect::<Vec<_>>()
                .try_into()
                .expect("six of them"),
        }
    }

    /// Take the weather of `climate` from its job, starting it if need be.
    fn weather(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, climate: Climate) -> bool {
        if self.flow.as_ref().is_some_and(|f| f.0 == climate) {
            return true;
        }
        if self.job.as_ref().is_none_or(|j| j.0 != climate) {
            let work = move || Made {
                map: WindMap::new(climate),
                noise: crate::clouds::cloud_noise(),
            };
            self.job = Job::start("gas-giant-winds", work)
                .ok()
                .map(|j| (climate, Mutex::new(j)));
        }
        let Some((_, job)) = self.job.take() else {
            return false;
        };
        let job = job.into_inner().expect("never held while something fails");
        let made = if crate::verify::steady_frames() {
            job.wait()
        } else if let Some(made) = job.poll() {
            made
        } else {
            self.job = Some((climate, Mutex::new(job)));
            return false;
        };
        let Ok(made) = made else {
            return false;
        };
        self.flow = None;
        let gpu = GasGiantGpu::new(device, queue, &made.map, climate.seed);
        self.flow = Some((climate, gpu));
        if self.noise.is_none() {
            self.noise = Some(noise_texture(device, queue, &made.noise));
        }
        self.shown = 0.0;
        self.version += 1;
        true
    }

    /// Bring the giant that looks largest from `eye` up to date. `planets`
    /// are in the shader's order. Gives the shader's numbers.
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planets: &[&Planet],
        eye: DVec3,
        seconds: f64,
        main: bool,
    ) -> GasRows {
        // The nearest come last.
        let wide = |p: &Planet| p.radius_m / (p.at - eye).length().max(1.0);
        let near = (0..planets.len())
            .filter(|&i| gas_giant::flows(planets[i], eye) > 0.0)
            .max_by(|&a, &b| wide(planets[a]).total_cmp(&wide(planets[b])));
        let Some(n) = near else {
            self.idle += 1;
            if self.idle > IDLE && self.flow.take().is_some() {
                self.version += 1;
            }
            return GasRows::none();
        };
        self.idle = 0;
        let p = planets[n];
        let climate = Climate {
            seed: p.face.seed,
            storms: p.face.storms,
        };
        if !self.weather(device, queue, climate) {
            return GasRows::none();
        }
        let Some((_, flow)) = &mut self.flow else {
            return GasRows::none();
        };
        let turns = gas_giant::turns(p);
        let now = Moment::at(turns);
        let steady = crate::verify::steady_frames();
        let most = if steady { u32::MAX } else { AT_ONCE };
        let (moved, whole) = flow.go(device, queue, &now, most);
        self.version += u64::from(moved);
        if !whole && self.shown <= 0.0 {
            return GasRows::none();
        }
        if steady {
            self.shown = 1.0;
        } else if main {
            self.shown = (self.shown + 1.0 / FADE).min(1.0);
        }
        let high = gas_giant::height(p, eye);
        let volume = gas_giant::volume(high);
        // In the giant's own axes, with its spin.
        let turn = (p.turn * Quat::from_rotation_y(p.spin_deg.to_radians())).as_dquat();
        let own = turn.normalize().inverse() * (eye - p.at) / 1000.0;
        let own = [own.x, own.y, own.z].map(|v| v.rem_euclid(TILE_KM) as f32);
        let up = (eye - p.at).normalize_or(DVec3::Y).as_vec3();
        GasRows {
            gas: [n as f32, now.since, now.shows[0], now.shows[1]],
            life: [
                now.life[0].rem_euclid(256) as f32,
                now.life[1].rem_euclid(256) as f32 + 0.5,
                self.shown * gas_giant::flows(p, eye),
                (turns * 2.0).rem_euclid(1.0) as f32,
            ],
            dive: [
                volume,
                1.0 - volume * (1.0 - (high / 8.0e4).clamp(0.0, 1.0) as f32),
                (high / 1000.0) as f32,
                ((p.radius_m + high) / 1000.0) as f32,
            ],
            up: up.extend(seconds.rem_euclid(3600.0) as f32).to_array(),
            eye: [own[0], own[1], own[2], 0.0],
        }
    }

    /// Make the picture of `slot`'s volume as large as its view needs.
    pub fn size(
        &mut self,
        device: &wgpu::Device,
        slot: usize,
        rows: &GasRows,
        aspect: f32,
        high: u32,
    ) {
        let size = (
            (high as f32 * aspect / 2.0).ceil().max(1.0) as u32,
            high.div_ceil(2).max(1),
        );
        let wanted = rows.dive[0] > 0.0;
        let has = self.dives[slot].as_ref().map(|d| d.size);
        if has != wanted.then_some(size) {
            self.dives[slot] = wanted.then(|| Dive {
                size,
                view: picture(device, size),
            });
            self.version += 1;
        }
    }

    /// March the clouds of `slot`, whose uniforms were just written.
    pub fn march(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: usize,
        uniforms: &wgpu::Buffer,
    ) {
        let (Some(dive), Some((_, flow)), Some(noise)) =
            (&self.dives[slot], &self.flow, &self.noise)
        else {
            return;
        };
        let [_, look_a, _, look_b] = flow.views();
        let view = wgpu::BindingResource::TextureView;
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gas-clouds-bind"),
            layout: &self.layout,
            entries: &[
                entry(0, uniforms.as_entire_binding()),
                entry(2, wgpu::BindingResource::Sampler(&self.edge_sampler)),
                entry(4, view(&flow.wind)),
                entry(6, view(look_a)),
                entry(8, view(look_b)),
                entry(9, view(noise)),
                entry(10, wgpu::BindingResource::Sampler(&self.noise_sampler)),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gas-clouds"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gas-clouds"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dive.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.march);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
    }
}
