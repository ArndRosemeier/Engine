//! The pictures of the sky's nebulae ([`crate::nebula`]): marched by
//! `nebula.wgsl` tile by tile, so no frame pays for a whole one, and made
//! anew when one has travelled far enough to see round them.

use super::gpu_kit as kit;
use crate::nebula::{Nebula, Sight, MAX_NEBULAE};
use crate::space_sky::SpaceSky;
use glam::Vec3;
use wgpu::util::DeviceExt;

const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SHADER: &str = concat!(
    include_str!("space_noise.wgsl"),
    include_str!("nebula.wgsl"),
);
/// A tile's side in texels, and how many are marched in a frame: a picture
/// takes some seconds and no frame is late for it.
const TILE: u32 = 64;
const AT_ONCE: u32 = 2;
const SMALLEST: u32 = 256;
const LARGEST: u32 = 2048;
/// Frames new pictures take to come in.
const FADE: f32 = 40.0;

/// One nebula in the uniforms of `space_sky.wgsl`.
pub(super) type Row = [[f32; 4]; 3];
/// The numbers of the sky's shader: how many there are in each of the two
/// sets of pictures, how much of the second shows; then both sets' rows.
pub(super) struct Rows {
    pub count: [f32; 4],
    pub rows: [[Row; MAX_NEBULAE]; 2],
}

/// A picture of every nebula in the sky, one on a layer.
struct Set {
    list: Vec<Nebula>,
    from: Vec<Sight>,
    size: u32,
    whole: wgpu::TextureView,
    layers: Vec<wgpu::TextureView>,
    /// Tiles that are done, over all layers.
    done: u32,
}

pub(super) struct NebulaeGpu {
    layout: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    /// What shows, and what comes after it.
    now: Option<Set>,
    next: Option<Set>,
    /// How much of `next` shows.
    shown: f32,
    blank: wgpu::TextureView,
    /// Counts up when what a bind group holds was replaced.
    pub version: u64,
}

fn pictures(
    device: &wgpu::Device,
    size: u32,
    layers: u32,
) -> (wgpu::TextureView, Vec<wgpu::TextureView>) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("nebulae"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: LIGHT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let whole = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let one = |layer| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        })
    };
    (whole, (0..layers).map(one).collect())
}

/// How many texels a side the pictures need to be as sharp as a screen with
/// pixels `pixel` wide at a distance of 1.
fn side(sights: &[Sight], pixel: f32) -> u32 {
    let widest = sights.iter().fold(0.0_f32, |w, s| w.max(s.half));
    let wanted = (2.0 * widest / pixel.max(1e-6)).min(LARGEST as f32) as u32;
    wanted.next_multiple_of(SMALLEST).clamp(SMALLEST, LARGEST)
}

impl Set {
    fn new(device: &wgpu::Device, list: &[Nebula], from: Vec<Sight>, size: u32) -> Self {
        let (whole, layers) = pictures(device, size, list.len() as u32);
        Self {
            list: list.to_vec(),
            from,
            size,
            whole,
            layers,
            done: 0,
        }
    }

    fn tiles(&self) -> u32 {
        (self.size / TILE).pow(2)
    }

    fn is_whole(&self) -> bool {
        self.done >= self.tiles() * self.list.len() as u32
    }

    /// What a shader needs to lay these pictures into the sky.
    fn rows(&self, moved: Vec3) -> [Row; MAX_NEBULAE] {
        let mut rows = [Row::default(); MAX_NEBULAE];
        for (row, n) in rows.iter_mut().zip(&self.list) {
            let s = n.seen_from(moved);
            *row = [
                s.sky.z_axis.extend(s.half).to_array(),
                s.sky.x_axis.extend(n.away).to_array(),
                s.sky.y_axis.extend(0.0).to_array(),
            ];
        }
        rows
    }

    /// The uniforms of `nebula.wgsl` for one layer.
    fn uniforms(&self, layer: usize) -> [[f32; 4]; 8] {
        let (n, s) = (&self.list[layer], &self.from[layer]);
        let row = |v: Vec3, w: f32| v.extend(w).to_array();
        let size = self.size as f32;
        [
            row(s.eye, n.kind as u32 as f32),
            row(s.own.x_axis, 0.0),
            row(s.own.y_axis, 0.0),
            row(s.own.z_axis, s.half),
            row(n.colors[0].to_vec3(), (n.seed % 4096) as f32),
            row(n.colors[1].to_vec3(), n.dust),
            row(n.colors[2].to_vec3(), n.brightness),
            [
                2.0 * s.half / size,
                1.0 / size,
                (size / 5.0).clamp(90.0, 200.0),
                0.0,
            ],
        ]
    }
}

impl NebulaeGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nebula-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nebula-layout"),
            entries: &[kit::uniform(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let whole = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nebula-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let march = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nebula"),
            layout: Some(&whole),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(LIGHT.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });
        Self {
            layout,
            march,
            now: None,
            next: None,
            shown: 0.0,
            blank: pictures(device, 1, 1).0,
            version: 0,
        }
    }

    pub fn views(&self) -> [&wgpu::TextureView; 2] {
        [&self.now, &self.next].map(|s| s.as_ref().map_or(&self.blank, |s| &s.whole))
    }

    /// Bring the pictures up to date with the sky, a few tiles a frame, for a
    /// screen with pixels `pixel` wide at a distance of 1. `main`: the view
    /// of the screen, not one through a doorway.
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sky: &SpaceSky,
        pixel: f32,
        main: bool,
    ) -> Rows {
        if main {
            self.follow(device, sky, pixel);
            self.work(device, queue);
        }
        let set = |s: &Option<Set>| s.as_ref().map_or(Default::default(), |s| s.rows(sky.moved));
        let many = |s: &Option<Set>| s.as_ref().map_or(0.0, |s| s.list.len() as f32);
        Rows {
            count: [
                many(&self.now),
                many(&self.next),
                crate::rng::smoothstep(0.0, 1.0, self.shown),
                0.0,
            ],
            rows: [set(&self.now), set(&self.next)],
        }
    }

    /// Ask for new pictures when those at hand no longer do.
    fn follow(&mut self, device: &wgpu::Device, sky: &SpaceSky, pixel: f32) {
        let list = &sky.nebulae;
        if self.next.as_ref().is_some_and(|s| s.list != *list) {
            self.next = None;
            self.shown = 0.0;
            self.version += 1;
        }
        if list.is_empty() {
            self.version += u64::from(self.now.take().is_some());
            return;
        }
        if self.next.is_some() {
            return;
        }
        let from: Vec<Sight> = list.iter().map(|n| n.seen_from(sky.moved)).collect();
        let size = side(&from, pixel);
        let good = self.now.as_ref().is_some_and(|s| {
            s.list == *list
                && s.size >= size
                && s.from.iter().zip(&from).all(|(a, b)| !a.is_stale(b))
        });
        if !good {
            self.next = Some(Set::new(device, list, from, size));
            self.shown = 0.0;
            self.version += 1;
        }
    }

    /// March the next tile, or let the finished pictures come in.
    fn work(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let steady = crate::verify::steady_frames();
        let Some(next) = &mut self.next else {
            return;
        };
        if !next.is_whole() {
            let most = if steady { u32::MAX } else { AT_ONCE };
            march(device, queue, &self.layout, &self.march, next, most);
            if !steady {
                return;
            }
        }
        self.shown += if steady { 1.0 } else { 1.0 / FADE };
        if self.shown >= 1.0 {
            self.now = self.next.take();
            self.shown = 0.0;
            self.version += 1;
        }
    }
}

/// March up to `most` tiles of `set`.
fn march(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    pipeline: &wgpu::RenderPipeline,
    set: &mut Set,
    most: u32,
) {
    let (tiles, across) = (set.tiles(), set.size / TILE);
    let end = (tiles * set.list.len() as u32).min(set.done.saturating_add(most));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("nebula"),
    });
    while set.done < end {
        let layer = (set.done / tiles) as usize;
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nebula-uniforms"),
            contents: bytemuck::bytes_of(&set.uniforms(layer)),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = kit::buffer_bind(device, "nebula-bind", layout, &uniforms, None);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nebula"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &set.layers[layer],
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        while set.done < end && (set.done / tiles) as usize == layer {
            let i = set.done % tiles;
            pass.set_scissor_rect(i % across * TILE, i / across * TILE, TILE, TILE);
            pass.draw(0..3, 0..1);
            set.done += 1;
        }
    }
    queue.submit([encoder.finish()]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nebula::NebulaKind;

    #[test]
    fn the_nebula_shader_validates() {
        crate::render::assert_valid_wgsl(SHADER);
    }

    #[test]
    fn a_picture_is_as_sharp_as_the_screen_and_no_sharper() {
        let n = Nebula::new(NebulaKind::Dark, 1, Vec3::Z, 15.0).seen_from(Vec3::ZERO);
        // 30 degrees of a screen 1080 pixels and 60 degrees high.
        let pixel = 2.0 * 30.0_f32.to_radians().tan() / 1080.0;
        assert_eq!(side(&[n], pixel), 512);
        assert_eq!(side(&[n], pixel / 100.0), LARGEST);
        assert_eq!(side(&[n], 1.0), SMALLEST);
    }
}
