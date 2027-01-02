//! The pictures of planets that have one ([`crate::planet_picture`]), as a
//! texture for `space_sky.wgsl`.

use crate::planet_picture::{PlanetPicture, LEVELS, SIDE};
use crate::space_sky::Planet;
use std::sync::Arc;

/// Six faces of two layers each.
const LAYERS: usize = 12;

pub(super) struct PicturesGpu {
    held: Vec<Arc<PlanetPicture>>,
    pub view: wgpu::TextureView,
    /// Counts up when what a bind group holds was replaced.
    pub version: u64,
}

fn texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    held: &[Arc<PlanetPicture>],
) -> wgpu::TextureView {
    use wgpu::util::DeviceExt;
    let (side, levels, layers) = match held.len() {
        0 => (1, 1, 1),
        n => (SIDE as u32, LEVELS as u32, (n * LAYERS) as u32),
    };
    let mut bytes: Vec<u8> = held.iter().flat_map(|p| p.layers.iter().copied()).collect();
    if bytes.is_empty() {
        bytes = vec![0; 4];
    }
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("planet-pictures"),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: layers,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &bytes,
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

impl PicturesGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            held: Vec::new(),
            view: texture(device, queue, &[]),
            version: 0,
        }
    }

    fn place(&self, picture: &Arc<PlanetPicture>) -> Option<usize> {
        self.held.iter().position(|p| Arc::ptr_eq(p, picture))
    }

    /// See that every picture in the sky is on the card. One that left stays
    /// until another comes: a planet goes and comes back.
    pub fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, planets: &[&Planet]) {
        let shown: Vec<_> = planets.iter().filter_map(|p| p.picture.as_ref()).collect();
        if shown.iter().all(|p| self.place(p).is_some()) {
            return;
        }
        self.held.clear();
        for p in shown {
            if self.place(p).is_none() {
                self.held.push(p.clone());
            }
        }
        self.view = texture(device, queue, &self.held);
        self.version += 1;
    }

    /// The first of a planet's layers and 1; 0 without a picture.
    pub fn first(&self, planet: &Planet) -> f32 {
        let at = planet.picture.as_ref().and_then(|p| self.place(p));
        at.map_or(0.0, |i| (i * LAYERS + 1) as f32)
    }
}
