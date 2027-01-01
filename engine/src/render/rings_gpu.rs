//! What the planets' rings are made of, as a texture for `space_sky.wgsl`
//! ([`crate::rings`]), and where the eye is over the rings it is near.

use crate::rings::{Profile, STEPS};
use crate::space_sky::{Planet, MAX_PLANETS};
use glam::{DVec3, Vec3};
use half::f16;

/// The shapes of the chunks repeat after this many metres (`RING_TILE`).
const TILE_M: f64 = 65_536.0;
/// From this height over their plane down the rings are told in metres.
const NEAR_M: f64 = 2.0e6;

/// The rings near the eye, for the sky's shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct RingRows([[f32; 4]; 4]);

impl RingRows {
    /// `planets` in the shader's order.
    pub fn new(planets: &[&Planet], eye: DVec3) -> Self {
        let near = planets.iter().enumerate().filter_map(|(i, p)| {
            let rings = p.rings?;
            let at = rings.axes(p).inverse() * (eye - p.at);
            let out = at.x.hypot(at.z);
            let over = out / p.radius_m;
            let (lo, hi) = (f64::from(rings.inner) - 0.1, f64::from(rings.outer) + 0.1);
            (at.y.abs() < NEAR_M && (lo..hi).contains(&over)).then_some((i, *p, rings, at, out))
        });
        let Some((i, p, rings, at, out)) = near.min_by(|a, b| a.3.y.abs().total_cmp(&b.3.y.abs()))
        else {
            return Self([[0.0, 0.0, 0.0, -1.0], [0.0; 4], [0.0; 4], [0.0; 4]]);
        };
        let axes = rings.axes(p);
        let way = |v: DVec3| (axes * v).as_vec3().extend(0.0).to_array();
        let tile = |v: f64| v.rem_euclid(TILE_M) as f32;
        Self([
            [tile(at.x), tile(at.z), at.y as f32, i as f32],
            way(DVec3::X),
            way(DVec3::Z),
            Vec3::new((at.x / out) as f32, (at.z / out) as f32, out as f32)
                .extend(0.0)
                .to_array(),
        ])
    }
}

/// The tables of the rings in the sky, a layer for each face.
pub(super) struct RingsGpu {
    seeds: Vec<u32>,
    pub view: wgpu::TextureView,
    /// Counts up when what a bind group holds was replaced.
    pub version: u64,
}

fn table(device: &wgpu::Device, queue: &wgpu::Queue, seeds: &[u32]) -> wgpu::TextureView {
    use wgpu::util::DeviceExt;
    let levels = STEPS.ilog2() + 1;
    let mut bytes: Vec<u16> = Vec::new();
    for layer in 0..seeds.len().max(1) {
        let mut row = match seeds.get(layer) {
            Some(&seed) => Profile::of(seed).0.clone(),
            None => vec![[0.0; 2]; STEPS],
        };
        loop {
            bytes.extend(row.iter().flatten().map(|&v| f16::from_f32(v).to_bits()));
            if row.len() == 1 {
                break;
            }
            let mean = |two: &[[f32; 2]]| [0, 1].map(|k| (two[0][k] + two[1][k]) * 0.5);
            row = row.chunks_exact(2).map(mean).collect();
        }
    }
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("planet-rings"),
            size: wgpu::Extent3d {
                width: STEPS as u32,
                height: 1,
                depth_or_array_layers: seeds.len().max(1) as u32,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&bytes),
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

impl RingsGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            seeds: Vec::new(),
            view: table(device, queue, &[]),
            version: 0,
        }
    }

    /// See that every ringed planet has its table.
    pub fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, planets: &[&Planet]) {
        let ringed = planets.iter().filter(|p| p.rings.is_some());
        let mut seeds: Vec<u32> = ringed.map(|p| p.face.seed).collect();
        seeds.sort_unstable();
        seeds.dedup();
        debug_assert!(seeds.len() <= MAX_PLANETS);
        if seeds.iter().any(|s| !self.seeds.contains(s)) {
            self.view = table(device, queue, &seeds);
            self.seeds = seeds;
            self.version += 1;
        }
    }

    /// The layer a planet's rings are on.
    pub fn layer(&self, planet: &Planet) -> f32 {
        let own = |s: &u32| *s == planet.face.seed;
        self.seeds.iter().position(own).unwrap_or(0) as f32
    }
}
