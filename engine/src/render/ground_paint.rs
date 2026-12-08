//! The painted streamed ground on the GPU (see [`crate::ground_paint`]):
//! the texture sets as arrays, the near and far paint maps as textures, and
//! the numbers the voxel shader needs, in one bind group (group 2 of the
//! voxel pipelines, bindings 8 and up so they never meet a custom
//! material's group 2).

use std::sync::Arc;

use wgpu::util::DeviceExt;

use crate::ground_paint::{GroundLayers, PaintMap, MAX_GROUND_LAYERS};

/// The paint weights travel four to a texel: this many array layers per map.
const QUADS: usize = MAX_GROUND_LAYERS / 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParamsUniform {
    /// Near map: origin x, origin z, cell (m), samples per side (0: none).
    near: [f32; 4],
    far: [f32; 4],
    /// x: layer count (0: not painted).
    info: [f32; 4],
    inv_tile: [[f32; 4]; QUADS],
    normal_scale: [[f32; 4]; QUADS],
    /// Per layer: the crop's colour (linear) and the distance it takes over at (0: none).
    crop: [[f32; 4]; MAX_GROUND_LAYERS],
    /// Per layer: how thickly grass grows in its joints (0: none).
    joints: [[f32; 4]; QUADS],
    /// The map round the first far view (a portal's far end), like `near`.
    view: [f32; 4],
    /// Per layer: strata bed metres (0: none), strength, gentle-slope
    /// amount, the set's mean linear luma.
    strata: [[f32; 4]; MAX_GROUND_LAYERS],
    /// Per layer, four bed colours (linear).
    beds: [[f32; 4]; MAX_GROUND_LAYERS * 4],
}

/// [`ParamsUniform`] in WGSL, for the voxel ground and the grass on it.
pub(crate) const GROUND_PAINT_WGSL: &str = r#"
// Painted streamed ground (crate::ground_paint): texture sets laid where the
// generator's paint maps say, height-blended.
struct GroundPaint {
    // origin x, origin z, cell metres, samples per side (0: no map).
    near: vec4<f32>,
    far: vec4<f32>,
    // x: layer count (0: not painted), y: 1 when any layer has joints.
    info: vec4<f32>,
    inv_tile: array<vec4<f32>, 4>,
    normal_scale: array<vec4<f32>, 4>,
    // Per layer: crop colour (linear) and the distance it takes over at (0: none).
    crop: array<vec4<f32>, 16>,
    // Per layer: grass in the joints (0..1).
    joints: array<vec4<f32>, 4>,
    // The map round the first far view (a portal's far end), like near.
    view: vec4<f32>,
    // Per layer: strata bed metres (0: none), strength, gentle-slope
    // amount, the set's mean linear luma.
    strata: array<vec4<f32>, 16>,
    // Per layer, four bed colours (linear).
    beds: array<vec4<f32>, 64>,
};
"#;

pub(crate) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let tex = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    };
    let sampler = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ground-paint-layout"),
        entries: &[
            tex(8),
            tex(9),
            tex(10),
            sampler(11),
            tex(12),
            tex(13),
            sampler(14),
            tex(16),
            wgpu::BindGroupLayoutEntry {
                binding: 15,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

struct MapTex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    n: u32,
    /// The map uploaded (Arc address), 0 for none.
    for_map: usize,
}

impl MapTex {
    fn new(device: &wgpu::Device, n: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ground-paint-map"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: QUADS as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Self {
            texture,
            view,
            n,
            for_map: 0,
        }
    }

    fn upload(&self, queue: &wgpu::Queue, map: &PaintMap) {
        for quad in 0..QUADS {
            let bytes: Vec<u8> = map
                .weights
                .iter()
                .flat_map(|w| w[quad * 4..quad * 4 + 4].iter().copied())
                .collect();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: quad as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(map.n * 4),
                    rows_per_image: Some(map.n),
                },
                wgpu::Extent3d {
                    width: map.n,
                    height: map.n,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

pub(crate) struct GroundPaintGpu {
    bind: wgpu::BindGroup,
    arrays: [wgpu::TextureView; 3],
    layer_sampler: wgpu::Sampler,
    map_sampler: wgpu::Sampler,
    maps: [MapTex; 3],
    params: wgpu::Buffer,
    /// The texture sets uploaded (Arc address), 0 for none.
    layers_for: usize,
    /// Goes up whenever a texture or map is replaced, so binds made from
    /// them elsewhere (the grass) know to rebuild.
    generation: u64,
}

impl GroundPaintGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout) -> Self {
        let arrays = super::clipmap::layer_arrays(device, queue, &[], "ground-paint-layers");
        let layer_sampler = super::clipmap::layer_sampler(device);
        let map_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ground-paint-map-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let maps = [
            MapTex::new(device, 1),
            MapTex::new(device, 1),
            MapTex::new(device, 1),
        ];
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ground-paint-params"),
            contents: bytemuck::bytes_of(&ParamsUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind = Self::make_bind(
            device,
            layout,
            &arrays,
            &layer_sampler,
            &maps,
            &map_sampler,
            &params,
        );
        Self {
            bind,
            arrays,
            layer_sampler,
            map_sampler,
            maps,
            params,
            layers_for: 0,
            generation: 1,
        }
    }

    /// What the grass needs to find the joints of the painted sets: the
    /// relief (normal array, height in alpha), the near paint map, their
    /// samplers and the parameters.
    pub fn grass_resources(
        &self,
    ) -> (
        &wgpu::TextureView,
        &wgpu::TextureView,
        &wgpu::Sampler,
        &wgpu::Sampler,
        &wgpu::Buffer,
    ) {
        (
            &self.arrays[1],
            &self.maps[0].view,
            &self.layer_sampler,
            &self.map_sampler,
            &self.params,
        )
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn make_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        arrays: &[wgpu::TextureView; 3],
        layer_sampler: &wgpu::Sampler,
        maps: &[MapTex; 3],
        map_sampler: &wgpu::Sampler,
        params: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        fn view(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(v),
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground-paint-bind"),
            layout,
            entries: &[
                view(8, &arrays[0]),
                view(9, &arrays[1]),
                view(10, &arrays[2]),
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::Sampler(layer_sampler),
                },
                view(12, &maps[0].view),
                view(13, &maps[1].view),
                view(16, &maps[2].view),
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::Sampler(map_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: params.as_entire_binding(),
                },
            ],
        })
    }

    pub fn bind(&self) -> &wgpu::BindGroup {
        &self.bind
    }

    /// Upload what changed: the texture sets, any paint map.
    pub fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        layers: Option<&Arc<GroundLayers>>,
        paint: &[Option<Arc<PaintMap>>; 3],
    ) {
        let mut rebind = false;
        let layers_key = layers.map_or(0, |l| Arc::as_ptr(l) as usize);
        if layers_key != self.layers_for {
            let sets = layers.map_or(&[][..], |l| l.layers());
            self.arrays = super::clipmap::layer_arrays(device, queue, sets, "ground-paint-layers");
            self.layers_for = layers_key;
            rebind = true;
        }
        for (level, map) in paint.iter().enumerate() {
            let key = map.as_ref().map_or(0, |m| Arc::as_ptr(m) as usize);
            if key == self.maps[level].for_map {
                continue;
            }
            if let Some(m) = map {
                if self.maps[level].n != m.n {
                    self.maps[level] = MapTex::new(device, m.n);
                    rebind = true;
                }
                self.maps[level].upload(queue, m);
            }
            self.maps[level].for_map = key;
        }
        let mut p = ParamsUniform::zeroed();
        let painted = layers.filter(|_| paint.iter().any(|m| m.is_some()));
        if let Some(l) = painted {
            p.info[0] = l.len().min(MAX_GROUND_LAYERS) as f32;
            for (i, t) in l.layers().iter().enumerate() {
                p.inv_tile[i / 4][i % 4] = 1.0 / t.tile_metres.max(0.01);
                p.normal_scale[i / 4][i % 4] = t.normal_scale;
            }
            for (i, &j) in l.joints().iter().enumerate() {
                p.joints[i / 4][i % 4] = j;
                if j > 0.0 {
                    p.info[1] = 1.0;
                }
            }
            for (i, st) in l.strata().iter().enumerate() {
                if let Some(st) = st {
                    let luma = l.strata_luma()[i];
                    p.strata[i] = [st.bed_m, st.strength, st.on_slopes, luma.max(0.01)];
                    for (k, c) in st.beds.iter().enumerate() {
                        p.beds[i * 4 + k] = [c.r, c.g, c.b, 1.0];
                    }
                    p.info[2] = 1.0;
                }
            }
            for (i, c) in l.crops().iter().enumerate() {
                if let Some(c) = c {
                    p.crop[i] = [c.color.r, c.color.g, c.color.b, c.distance];
                }
            }
            let at = |m: &Option<Arc<PaintMap>>| {
                m.as_ref()
                    .map_or([0.0; 4], |m| [m.origin.x, m.origin.y, m.cell, m.n as f32])
            };
            p.near = at(&paint[0]);
            p.far = at(&paint[1]);
            p.view = at(&paint[2]);
        }
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        if rebind {
            self.generation += 1;
            self.bind = Self::make_bind(
                device,
                layout,
                &self.arrays,
                &self.layer_sampler,
                &self.maps,
                &self.map_sampler,
                &self.params,
            );
        }
    }
}

use bytemuck::Zeroable;
