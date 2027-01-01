//! Moves the gas of a giant along its wind ([`crate::gas_giant`]) and keeps
//! two pictures of it, each in a cube of its own. Gas that goes on for ever
//! is stirred to one grey, so each picture starts afresh after
//! [`LIFE`] turns, while the other is in its prime and hides it.

use super::gpu_kit as kit;
use crate::gas_giant::flow::{WindMap, SIDE as WIND_SIDE};
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("gas_giant.wgsl");
/// Texels along a side of a picture's faces.
const SIDE: u32 = 768;
/// How long a picture lives, in turns of the wind, and in how many steps.
const LIFE: f64 = 3.0;
const STEPS: i64 = 96;
const FROM: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const GAS: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Flow {
    step: [f32; 4],
    lives: [f32; 4],
}

/// One picture: where the gas came from and its colours.
struct Picture {
    from: wgpu::TextureView,
    gas: wgpu::TextureView,
    faces: Vec<[wgpu::TextureView; 2]>,
}

fn cube(
    device: &wgpu::Device,
    side: u32,
    format: wgpu::TextureFormat,
    drawn: bool,
) -> wgpu::Texture {
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING;
    if drawn {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gas-giant-flow"),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn all_round(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    })
}

fn uploaded(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    bytes: &[u8],
) -> wgpu::TextureView {
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("gas-giant-wind"),
            size: wgpu::Extent3d {
                width: WIND_SIDE as u32,
                height: WIND_SIDE as u32,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytes,
    );
    all_round(&texture)
}

/// A black cube, where there is no giant.
pub(super) fn blank(device: &wgpu::Device) -> wgpu::TextureView {
    all_round(&cube(device, 1, GAS, false))
}

impl Picture {
    fn new(device: &wgpu::Device, side: u32) -> Self {
        let (from, gas) = (
            cube(device, side, FROM, true),
            cube(device, side, GAS, true),
        );
        let face = |t: &wgpu::Texture, f: u32| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: f,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        Self {
            faces: (0..6).map(|f| [face(&from, f), face(&gas, f)]).collect(),
            from: all_round(&from),
            gas: all_round(&gas),
        }
    }
}

/// Where the clouds of a moment stand in the two pictures' lives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Moment {
    /// The life each lives, how many steps into it, and the turns since.
    pub life: [i64; 2],
    pub step: [i64; 2],
    pub since: f32,
    /// How much each shows; they add up to 1.
    pub shows: [f32; 2],
}

impl Moment {
    pub fn at(turns: f64) -> Self {
        let one = LIFE / STEPS as f64;
        let whole = (turns / one).floor();
        let gone = [whole as i64, whole as i64 + STEPS / 2];
        let step = gone.map(|g| g.rem_euclid(STEPS));
        let since = (turns - whole * one) as f32;
        // Each fades in from its birth and out to its end.
        let prime = |s: i64| {
            let t = ((s as f64 * one) as f32 + since) / LIFE as f32;
            crate::rng::smoothstep(0.0, 1.0, 1.0 - (2.0 * t - 1.0).abs())
        };
        let a = prime(step[0]);
        Self {
            life: gone.map(|g| g.div_euclid(STEPS)),
            step,
            since,
            shows: [a, 1.0 - a],
        }
    }
}

pub(super) struct GasGiantGpu {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniforms: wgpu::Buffer,
    pub wind: wgpu::TextureView,
    start: wgpu::TextureView,
    /// Two that are shown and one to draw the next step into.
    pictures: [Picture; 3],
    /// Which picture is whose, and the last is the spare.
    place: [usize; 3],
    /// How far each has come: its life and steps.
    done: [Option<(i64, i64)>; 2],
    seed: f32,
}

impl GasGiantGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, map: &WindMap, seed: u32) -> Self {
        let seen = wgpu::ShaderStages::FRAGMENT;
        let round = wgpu::TextureViewDimension::Cube;
        let mut entries = vec![
            kit::uniform(0, seen),
            kit::sampler(1, seen, wgpu::SamplerBindingType::Filtering),
        ];
        entries.extend((2..6).map(|i| kit::texture(i, seen, round)));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gas-giant-layout"),
            entries: &entries,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gas-giant-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let whole = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gas-giant-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gas-giant-flow"),
            layout: Some(&whole),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[Some(FROM.into()), Some(GAS.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let wind: Vec<u16> = map
            .wind
            .iter()
            .flatten()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        Self {
            layout,
            pipeline,
            sampler: kit::linear_sampler(
                device,
                "gas-giant-sampler",
                wgpu::AddressMode::ClampToEdge,
                1,
            ),
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gas-giant-uniforms"),
                size: std::mem::size_of::<Flow>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            wind: uploaded(device, queue, FROM, bytemuck::cast_slice(&wind)),
            start: uploaded(
                device,
                queue,
                wgpu::TextureFormat::Rgba8Unorm,
                bytemuck::cast_slice(&map.gas),
            ),
            pictures: std::array::from_fn(|_| Picture::new(device, SIDE)),
            place: [0, 1, 2],
            done: [None; 2],
            seed: (crate::rng::lowbias32(seed) % 4096) as f32,
        }
    }

    /// The pictures shown now: where from and colours of each.
    pub fn views(&self) -> [&wgpu::TextureView; 4] {
        let [a, b] = [&self.pictures[self.place[0]], &self.pictures[self.place[1]]];
        [&a.from, &a.gas, &b.from, &b.gas]
    }

    /// Bring the gas to `now`, in at most `most` steps. Whether the pictures
    /// changed places, and whether all is done.
    pub fn go(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        now: &Moment,
        most: u32,
    ) -> (bool, bool) {
        let mut left = most;
        let mut steps = Vec::new();
        for i in 0..2 {
            let (life, goal) = (now.life[i], now.step[i]);
            let mut at = match self.done[i] {
                Some((l, s)) if l == life && s <= goal => s,
                _ => -1,
            };
            while at < goal && left > 0 {
                at += 1;
                left -= 1;
                steps.push((i, at == 0));
            }
            if at >= 0 {
                self.done[i] = Some((life, at));
            }
        }
        let whole = (0..2).all(|i| self.done[i] == Some((now.life[i], now.step[i])));
        if steps.is_empty() {
            return (false, whole);
        }
        let flow = Flow {
            step: [
                (LIFE / STEPS as f64) as f32,
                self.seed,
                std::f32::consts::FRAC_PI_2 / SIDE as f32,
                0.0,
            ],
            lives: [
                now.life[0].rem_euclid(256) as f32,
                now.life[1].rem_euclid(256) as f32 + 0.5,
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&flow));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gas-giant-flow"),
        });
        for (i, born) in steps {
            self.step(device, &mut encoder, i, born);
        }
        queue.submit([encoder.finish()]);
        (true, whole)
    }

    fn step(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        i: usize,
        born: bool,
    ) {
        let was = &self.pictures[self.place[i]];
        let next = &self.pictures[self.place[2]];
        let view = wgpu::BindingResource::TextureView;
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gas-giant-bind"),
            layout: &self.layout,
            entries: &[
                entry(0, self.uniforms.as_entire_binding()),
                entry(1, wgpu::BindingResource::Sampler(&self.sampler)),
                entry(2, view(&self.wind)),
                entry(3, view(&self.start)),
                entry(4, view(&was.from)),
                entry(5, view(&was.gas)),
            ],
        });
        for (face, [from, gas]) in next.faces.iter().enumerate() {
            let onto = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gas-giant-flow"),
                color_attachments: &[onto(from), onto(gas)],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            let n = face as u32 + if born { 6 * (i as u32 + 1) } else { 0 };
            pass.draw(0..3, n..n + 1);
        }
        self.place.swap(i, 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gas_shader_validates() {
        crate::render::assert_valid_wgsl(SHADER);
    }

    #[test]
    fn a_picture_is_born_and_ends_unseen() {
        for (turns, hidden) in [(0.0, 0), (LIFE * 7.0, 0), (LIFE * 0.5, 1), (-LIFE * 1.5, 1)] {
            let m = Moment::at(turns);
            assert_eq!(m.step[hidden], 0, "{m:?}");
            assert!(
                m.shows[hidden] < 1e-4 && m.shows[1 - hidden] > 0.999,
                "{m:?}"
            );
        }
        let (a, b) = (Moment::at(2.999_999), Moment::at(3.0));
        assert_eq!(b.life[0], a.life[0] + 1);
        assert!((a.shows[0] - b.shows[0]).abs() < 1e-4);
    }
}
