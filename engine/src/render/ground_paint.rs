//! The painted streamed ground on the GPU (see [`crate::ground_paint`]):
//! the texture sets as arrays, the near and far paint maps as textures, and
//! the numbers the voxel shader needs, in one bind group (group 2 of the
//! voxel pipelines, bindings 8 and up so they never meet a custom
//! material's group 2).

use std::sync::Arc;

use wgpu::util::DeviceExt;

use crate::ground_paint::{GroundLayers, PaintMap, MAX_GROUND_LAYERS};

/// Per-layer numbers travel four to a vec4.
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
    /// The sward (see [`Sward`]): the grass map and the coarse far map
    /// (origin x, origin z, cell, samples per side; 0: none), the dry
    /// colour and the noise seed (bits), and the grass's reach: where
    /// blades start to thin, where they end, how strongly the ground takes
    /// the sward's colour.
    sward_near: [f32; 4],
    sward_far: [f32; 4],
    sward_dry: [f32; 4],
    sward_band: [f32; 4],
    /// Per layer: loose stones' colour (linear) and amount (0: none).
    stones: [[f32; 4]; MAX_GROUND_LAYERS],
    /// Per layer: the largest loose stones' size (m).
    stone_size: [[f32; 4]; QUADS],
}

/// The seed of the sward's colour noise, shared by the blades and the
/// ground beyond them.
pub(crate) const SWARD_SEED: u32 = 0x51A7_0D5E;

/// What the ground needs to wear the grass's colour beyond the blades.
pub(crate) struct Sward<'a> {
    pub near: &'a Arc<crate::ground_map::GroundMap>,
    pub far: Option<&'a Arc<crate::ground_map::GroundMap>>,
    /// The dry ground's colour (linear).
    pub dry: [f32; 3],
    /// Where the grass ends (m from the camera).
    pub outer: f32,
}

/// [`ParamsUniform`] in WGSL, for the voxel ground and the grass on it.
pub(crate) const GROUND_PAINT_WGSL: &str = r#"
// Painted streamed ground (crate::ground_paint): texture sets laid where the
// generator's paint maps say, height-blended.
struct GroundPaint {
    // origin x, origin z, cell metres, samples per side (0: no map).
    near: vec4<f32>,
    far: vec4<f32>,
    // x: layer count (0: not painted), y: 1 when any layer has joints,
    // z: 1 when any layer has strata.
    info: vec4<f32>,
    inv_tile: array<vec4<f32>, 16>,
    normal_scale: array<vec4<f32>, 16>,
    // Per layer: crop colour (linear) and the distance it takes over at (0: none).
    crop: array<vec4<f32>, 64>,
    // Per layer: grass in the joints (0..1).
    joints: array<vec4<f32>, 16>,
    // The map round the first far view (a portal's far end), like near.
    view: vec4<f32>,
    // Per layer: strata bed metres (0: none), strength, gentle-slope
    // amount, the set's mean linear luma.
    strata: array<vec4<f32>, 64>,
    // Per layer, four bed colours (linear).
    beds: array<vec4<f32>, 256>,
    // The grass map and the coarse far map round the camera: origin x,
    // origin z, cell metres, samples per side (0: none).
    sward_near: vec4<f32>,
    sward_far: vec4<f32>,
    // The dry ground's colour (linear); w: the noise seed (bits).
    sward_dry: vec4<f32>,
    // x: where blades start to thin, y: where they end (m from the eye),
    // z: how strongly the ground beyond takes the sward's colour (0: off),
    // w: where it has given way to the painted ground again.
    sward_band: vec4<f32>,
    // Per layer: loose stones' colour (linear) and amount (0: none).
    stones: array<vec4<f32>, 64>,
    // Per layer: the largest loose stones' size (m).
    stone_size: array<vec4<f32>, 16>,
};

fn sw_hash(ix: i32, iy: i32, seed: u32) -> f32 {
    var n = u32(ix) * 1597334677u + u32(iy) * 3812015801u + seed * 2747636419u;
    n = n ^ (n >> 16u);
    n = n * 2246822519u;
    n = n ^ (n >> 13u);
    return f32(n >> 8u) / 16777215.0;
}

fn sw_noise(p: vec2<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let ix = i32(i.x);
    let iy = i32(i.y);
    let a = sw_hash(ix, iy, seed);
    let b = sw_hash(ix + 1, iy, seed);
    let c = sw_hash(ix, iy + 1, seed);
    let d = sw_hash(ix + 1, iy + 1, seed);
    let v = a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
    return v * 2.0 - 1.0;
}

// The sward's own colour at xz (linear): the green of living grass, drying
// to the ground's dry colour where it is less green. The blades vary round
// it one by one; the ground beyond them wears it, so the grass does not end
// in a line.
fn sward_green(at: vec2<f32>, cover: f32, leafy: f32, dry: vec3<f32>, seed: u32) -> vec3<f32> {
    let broad = sw_noise(at * 0.11, seed ^ 0x7171u) * 0.5 + 0.5;
    let green = mix(vec3<f32>(0.20, 0.33, 0.10), vec3<f32>(0.36, 0.42, 0.16), broad);
    return mix(dry, green, smoothstep(0.0, 1.0, cover) * leafy);
}

// Straw gold of ripe grain at xz, paler towards the ears (t 0..1).
fn sward_straw(at: vec2<f32>, t: f32, seed: u32) -> vec3<f32> {
    let broad = sw_noise(at * 0.11, seed ^ 0x7171u) * 0.5 + 0.5;
    return mix(vec3<f32>(0.50, 0.33, 0.10), vec3<f32>(0.72, 0.52, 0.20), broad) * mix(0.85, 1.25, t);
}

// Broad light and dark patches in the sward (-1..1), as the blades show them.
fn sward_patches(at: vec2<f32>, seed: u32) -> f32 {
    return sw_noise(at * 0.05, seed ^ 0x5151u);
}

// Drier clumps of grass in the sward (0..1), as the blades show them.
fn sward_clump(at: vec2<f32>, seed: u32) -> f32 {
    return smoothstep(0.55, 0.9, sw_noise(at * 0.11, seed ^ 0x9191u) * 0.5 + 0.5);
}

// The sets present at a point (at most 8), from the paint maps' cells,
// which each keep their 4 heaviest sets: array layer 0 the set ids, layer 1
// their weights (0..255).
struct GpWeights {
    id: array<i32, 8>,
    w: array<f32, 8>,
    n: i32,
};

fn gp_add(o: ptr<function, GpWeights>, id: i32, w: f32) {
    let n = (*o).n;
    for (var k = 0; k < n; k++) {
        if (*o).id[k] == id {
            (*o).w[k] += w;
            return;
        }
    }
    if n < 8 {
        (*o).id[n] = id;
        (*o).w[n] = w;
        (*o).n = n + 1;
        return;
    }
    // Full: the new one takes the lightest's place if it outweighs it.
    var lo = 0;
    for (var k = 1; k < 8; k++) {
        if (*o).w[k] < (*o).w[lo] {
            lo = k;
        }
    }
    if (*o).w[lo] < w {
        (*o).id[lo] = id;
        (*o).w[lo] = w;
    }
}

// One paint map's sets at xz, bilinear over its cells, times k, added to o.
// m: origin x, origin z, cell metres, samples per side. Ids from `count`
// up are no set and left out.
fn gp_map_add(o: ptr<function, GpWeights>, map: texture_2d_array<u32>, m: vec4<f32>, xz: vec2<f32>, k: f32, count: i32) {
    let top = m.w - 1.0;
    let f = clamp((xz - m.xy) / m.z, vec2<f32>(0.0), vec2<f32>(top));
    let i = vec2<i32>(min(floor(f), vec2<f32>(top - 1.0)));
    let t = f - vec2<f32>(i);
    for (var c = 0; c < 4; c++) {
        let d = vec2<i32>(c & 1, c >> 1u);
        let b = select(1.0 - t.x, t.x, d.x == 1) * select(1.0 - t.y, t.y, d.y == 1) * k;
        if b <= 0.0 {
            continue;
        }
        let ids = textureLoad(map, i + d, 0, 0);
        let ws = textureLoad(map, i + d, 1, 0);
        for (var e = 0; e < 4; e++) {
            if ws[e] > 0u && i32(ids[e]) < count {
                gp_add(o, i32(ids[e]), f32(ws[e]) / 255.0 * b);
            }
        }
    }
}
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
    // The paint maps: set ids and weights, read whole (never filtered).
    let map = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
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
    let ground_map = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ground-paint-layout"),
        entries: &[
            tex(8),
            tex(9),
            tex(10),
            sampler(11),
            map(12),
            map(13),
            sampler(14),
            map(16),
            // The sward's grass map and far map (height, green, grain,
            // wild; read texel by texel).
            ground_map(17),
            ground_map(18),
            // The ground's value-noise lattice (see GROUND_NOISE_WGSL).
            wgpu::BindGroupLayoutEntry {
                binding: 19,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            sampler(20),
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
                // Layer 0 the set ids, layer 1 their weights.
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Uint,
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
        for layer in 0..2 {
            let bytes: Vec<u8> = map
                .cells
                .iter()
                .flat_map(|c| if layer == 0 { c.ids } else { c.weights })
                .collect();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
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

/// A ground map (crate::ground_map) as a texture: height, green, grain and
/// wild per texel.
struct SwardTex {
    view: wgpu::TextureView,
    texture: wgpu::Texture,
    n: u32,
    /// The map uploaded (Arc address), 0 for none.
    for_map: usize,
}

impl SwardTex {
    fn new(device: &wgpu::Device, n: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ground-paint-sward"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            view,
            texture,
            n,
            for_map: 0,
        }
    }

    /// Upload `map` if it is not the one held; true when the texture was
    /// replaced (the bind group must be made again).
    fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &Arc<crate::ground_map::GroundMap>,
    ) -> bool {
        let key = Arc::as_ptr(map) as usize;
        if key == self.for_map {
            return false;
        }
        let replaced = self.n != map.n;
        if replaced {
            *self = Self::new(device, map.n);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&map.data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(map.n * 16),
                rows_per_image: Some(map.n),
            },
            wgpu::Extent3d {
                width: map.n,
                height: map.n,
                depth_or_array_layers: 1,
            },
        );
        self.for_map = key;
        replaced
    }
}

pub(crate) struct GroundPaintGpu {
    bind: wgpu::BindGroup,
    /// The value-noise lattice and its repeating, filtering sampler.
    noise: (wgpu::TextureView, wgpu::Sampler),
    /// The sward's grass map and far map.
    swards: [SwardTex; 2],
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
        let swards = [SwardTex::new(device, 1), SwardTex::new(device, 1)];
        let noise = noise_lattice(device, queue);
        let bind = Self::make_bind(
            device,
            layout,
            &arrays,
            &layer_sampler,
            &maps,
            &swards,
            &map_sampler,
            &params,
            &noise,
        );
        Self {
            bind,
            noise,
            swards,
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

    #[allow(clippy::too_many_arguments)]
    fn make_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        arrays: &[wgpu::TextureView; 3],
        layer_sampler: &wgpu::Sampler,
        maps: &[MapTex; 3],
        swards: &[SwardTex; 2],
        map_sampler: &wgpu::Sampler,
        params: &wgpu::Buffer,
        noise: &(wgpu::TextureView, wgpu::Sampler),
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
                view(17, &swards[0].view),
                view(18, &swards[1].view),
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::Sampler(map_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: params.as_entire_binding(),
                },
                view(19, &noise.0),
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::Sampler(&noise.1),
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
        sward: Option<Sward<'_>>,
    ) {
        let mut rebind = false;
        if let Some(s) = &sward {
            rebind |= self.swards[0].sync(device, queue, s.near);
            if let Some(far) = s.far {
                rebind |= self.swards[1].sync(device, queue, far);
            }
        }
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
            for (i, st) in l.stones().iter().enumerate() {
                if let Some(st) = st {
                    p.stones[i] = [st.color.r, st.color.g, st.color.b, st.amount];
                    p.stone_size[i / 4][i % 4] = st.size;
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
        if let Some(s) = &sward {
            let at =
                |m: &crate::ground_map::GroundMap| [m.origin.x, m.origin.y, m.cell, m.n as f32];
            p.sward_near = at(s.near);
            p.sward_far = s.far.map_or([0.0; 4], |m| at(m));
            p.sward_dry = [s.dry[0], s.dry[1], s.dry[2], f32::from_bits(SWARD_SEED)];
            p.sward_band = [
                s.outer * SWARD_THIN_FROM,
                s.outer,
                SWARD_STRENGTH,
                s.outer * SWARD_GONE_AT,
            ];
        } else {
            p.sward_dry[3] = f32::from_bits(SWARD_SEED);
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
                &self.swards,
                &self.map_sampler,
                &self.params,
                &self.noise,
            );
        }
    }
}

/// Lattice cells along each side of the ground's noise texture.
pub(crate) const NOISE_CELLS: u32 = 64;

/// Random values at the lattice points of the ground's value noise, four
/// independent ones per point (one scalar noise, one three-channel noise),
/// in a repeating 3D texture. Filtered at a smoothstepped coordinate, one
/// fetch gives what eight hashes and a trilinear blend gave before: the
/// voxel ground's noise was a sixth of its cost (Oakhaven market, RTX 5070
/// at 4K). Seeded, so every run draws the same ground.
fn noise_lattice(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::TextureView, wgpu::Sampler) {
    use wgpu::util::DeviceExt;
    let n = NOISE_CELLS;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        // splitmix64
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as u8
    };
    let bytes: Vec<u8> = (0..n * n * n * 4).map(|_| next()).collect();
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("ground-noise-lattice"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &bytes,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ground-noise-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (view, sampler)
}

/// Where the blades start to thin, as a share of the grass's reach.
pub(crate) const SWARD_THIN_FROM: f32 = 0.45;
/// Where the ground has given way to its painted colours again, as a
/// multiple of the grass's reach (it starts at 1.5).
pub(crate) const SWARD_GONE_AT: f32 = 4.0;
/// How strongly the ground beyond the blades takes the sward's colour.
const SWARD_STRENGTH: f32 = 0.85;

use bytemuck::Zeroable;
