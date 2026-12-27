//! Material maps compressed on the GPU (BC7).
//!
//! An RGBA8 map takes 4 bytes a texel; BC7 takes 1. Material sets, imported
//! albedo and character maps are the bulk of a game's video memory, so
//! they are stored compressed where the GPU can sample BC7 (every desktop
//! GPU). The map is still uploaded and mipmapped as RGBA8 (see `mipgen`);
//! a compute pass then encodes every level into BC7 blocks and the RGBA8
//! copy is dropped. No CPU work per texel, so no frame stalls.
//!
//! The encoder uses BC7 mode 6 only: one pair of RGBA endpoints per 4x4
//! block, 7 bits plus a shared bit each, and 16 steps between them. The
//! endpoints come from the block's main axis (power iteration on its
//! covariance), are refined by least squares (the bounding box's corners are tried too) and quantised with the
//! best shared bits. That is a fraction of what a full BC7 encoder tries,
//! but it keeps soft colour, normals and data maps close (38.6 dB on the
//! test's grainy map; blocks whose colours spread two ways, mostly in the
//! smallest levels, lose detail but keep their mean colour).
//!
//! `ENGINE_TEXTURE_COMPRESSION=0` keeps maps uncompressed, to compare. A
//! software renderer (lavapipe) skips it unless `ENGINE_TEXTURE_COMPRESSION=1`.

use crate::render::gpu_kit as kit;
use wgpu::util::DeviceExt;

use super::material::MapKind;

const SHADER: &str = r#"
struct Level {
    blocks_x: u32,
    blocks_y: u32,
    width: u32,
    height: u32,
    row_blocks: u32,
    first_block: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> blocks: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> level: Level;

const WEIGHTS = array<f32, 16>(0.0, 4.0, 9.0, 13.0, 17.0, 21.0, 26.0, 30.0,
    34.0, 38.0, 43.0, 47.0, 51.0, 55.0, 60.0, 64.0);

var<private> bits: array<u32, 4>;
var<private> at: u32;

fn put(value: u32, count: u32) {
    let word = at >> 5u;
    let shift = at & 31u;
    bits[word] = bits[word] | (value << shift);
    if (shift + count > 32u) {
        bits[word + 1u] = bits[word + 1u] | (value >> (32u - shift));
    }
    at = at + count;
}

// The endpoint pair as stored: 7 bits a channel plus one shared bit each.
struct Quant {
    c0: vec4<u32>,
    c1: vec4<u32>,
    p0: u32,
    p1: u32,
};

fn quant_one(e: vec4<f32>, p: u32) -> vec4<u32> {
    return vec4<u32>(clamp(round((e - f32(p)) * 0.5), vec4<f32>(0.0), vec4<f32>(127.0)));
}

fn dequant(c: vec4<u32>, p: u32) -> vec4<f32> {
    return vec4<f32>((c << vec4<u32>(1u)) | vec4<u32>(p));
}

fn best_quant(e: vec4<f32>, alpha: vec2<f32>) -> vec4<u32> {
    // Seven-bit channels, with the shared bit in w's top bit. Preserve
    // coverage for solid and empty blocks. Trading one alpha step for
    // lower RGB error would route opaque pixels into the glass dither.
    if (alpha.x == 255.0) {
        return vec4<u32>(quant_one(e, 1u).rgb, 255u);
    }
    if (alpha.y == 0.0) {
        return vec4<u32>(quant_one(e, 0u).rgb, 0u);
    }
    let a = quant_one(e, 0u);
    let b = quant_one(e, 1u);
    let da = dequant(a, 0u) - e;
    let db = dequant(b, 1u) - e;
    if (dot(da, da) <= dot(db, db)) {
        return a;
    }
    return b | vec4<u32>(0u, 0u, 0u, 0x80u);
}

fn lerp_endpoints(q0: vec4<f32>, q1: vec4<f32>, i: u32) -> vec4<f32> {
    let w = WEIGHTS[i];
    return floor(((64.0 - w) * q0 + w * q1 + 32.0) / 64.0);
}

var<private> px: array<vec4<f32>, 16>;
var<private> idx: array<u32, 16>;

// Indices for decoded endpoints; returns the squared error.
fn assign(q0: vec4<f32>, q1: vec4<f32>) -> f32 {
    var total = 0.0;
    for (var i = 0u; i < 16u; i++) {
        var best = 1e30;
        var bi = 0u;
        for (var s = 0u; s < 16u; s++) {
            let d = lerp_endpoints(q0, q1, s) - px[i];
            let e = dot(d, d);
            if (e < best) {
                best = e;
                bi = s;
            }
        }
        idx[i] = bi;
        total += best;
    }
    return total;
}

fn split(q: vec4<u32>) -> vec4<u32> {
    return q & vec4<u32>(0x7fu);
}

fn shared_bit(q: vec4<u32>) -> u32 {
    return q.w >> 7u;
}

@compute @workgroup_size(8, 8, 1)
fn encode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= level.blocks_x || gid.y >= level.blocks_y) {
        return;
    }
    // The block's texels. Levels smaller than 4x4 repeat (not clamp), so
    // every texel counts the same in the fit.
    var mean = vec4<f32>(0.0);
    var lo = vec4<f32>(255.0);
    var hi = vec4<f32>(0.0);
    for (var i = 0u; i < 16u; i++) {
        let x = (gid.x * 4u + (i & 3u)) % level.width;
        let y = (gid.y * 4u + (i >> 2u)) % level.height;
        let c = round(textureLoad(src, vec2<u32>(x, y), 0) * 255.0);
        px[i] = c;
        mean += c;
        lo = min(lo, c);
        hi = max(hi, c);
    }
    mean = mean / 16.0;

    // Main axis: power iteration on the covariance, from the bounding box.
    var cov = mat4x4<f32>();
    for (var i = 0u; i < 16u; i++) {
        let d = px[i] - mean;
        cov += mat4x4<f32>(d * d.x, d * d.y, d * d.z, d * d.w);
    }
    var axis = hi - lo;
    for (var k = 0; k < 6; k++) {
        let next = cov * axis;
        let len = length(next);
        if (len < 1e-6) {
            break;
        }
        axis = next / len;
    }
    let alen = length(axis);
    var e0 = mean;
    var e1 = mean;
    if (alen > 1e-6) {
        axis = axis / alen;
        var tmin = 1e30;
        var tmax = -1e30;
        for (var i = 0u; i < 16u; i++) {
            let t = dot(px[i] - mean, axis);
            tmin = min(tmin, t);
            tmax = max(tmax, t);
        }
        e0 = clamp(mean + axis * tmin, vec4<f32>(0.0), vec4<f32>(255.0));
        e1 = clamp(mean + axis * tmax, vec4<f32>(0.0), vec4<f32>(255.0));
    }

    let alpha = vec2<f32>(lo.a, hi.a);
    var a = best_quant(e0, alpha);
    var b = best_quant(e1, alpha);
    var err = assign(dequant(split(a), shared_bit(a)), dequant(split(b), shared_bit(b)));
    var best_idx = idx;
    // The bounding box's corners, for blocks the main axis misses.
    let ba = best_quant(lo, alpha);
    let bb = best_quant(hi, alpha);
    let berr = assign(dequant(split(ba), shared_bit(ba)), dequant(split(bb), shared_bit(bb)));
    if (berr < err) {
        a = ba;
        b = bb;
        err = berr;
        best_idx = idx;
    }

    // Least-squares passes on the endpoints for the chosen indices.
    for (var round = 0; round < 3; round++) {
        var s00 = 0.0;
        var s01 = 0.0;
        var s11 = 0.0;
        var x0 = vec4<f32>(0.0);
        var x1 = vec4<f32>(0.0);
        for (var i = 0u; i < 16u; i++) {
            let w = WEIGHTS[best_idx[i]] / 64.0;
            let v = 1.0 - w;
            s00 += v * v;
            s01 += v * w;
            s11 += w * w;
            x0 += v * px[i];
            x1 += w * px[i];
        }
        let det = s00 * s11 - s01 * s01;
        if (abs(det) < 1e-3) {
            break;
        }
        let f0 = clamp((s11 * x0 - s01 * x1) / det, vec4<f32>(0.0), vec4<f32>(255.0));
        let f1 = clamp((s00 * x1 - s01 * x0) / det, vec4<f32>(0.0), vec4<f32>(255.0));
        let ra = best_quant(f0, alpha);
        let rb = best_quant(f1, alpha);
        let rerr = assign(dequant(split(ra), shared_bit(ra)), dequant(split(rb), shared_bit(rb)));
        if (rerr >= err) {
            break;
        }
        a = ra;
        b = rb;
        err = rerr;
        best_idx = idx;
    }

    // Texel 0's index has an implied top bit of 0: swap the ends if needed.
    if (best_idx[0] >= 8u) {
        let t = a;
        a = b;
        b = t;
        for (var i = 0u; i < 16u; i++) {
            best_idx[i] = 15u - best_idx[i];
        }
    }

    bits = array<u32, 4>(0u, 0u, 0u, 0u);
    at = 0u;
    put(64u, 7u); // mode 6
    let ca = split(a);
    let cb = split(b);
    put(ca.x, 7u); put(cb.x, 7u);
    put(ca.y, 7u); put(cb.y, 7u);
    put(ca.z, 7u); put(cb.z, 7u);
    put(ca.w, 7u); put(cb.w, 7u);
    put(shared_bit(a), 1u);
    put(shared_bit(b), 1u);
    put(best_idx[0], 3u);
    for (var i = 1u; i < 16u; i++) {
        put(best_idx[i], 4u);
    }
    blocks[level.first_block + gid.y * level.row_blocks + gid.x] =
        vec4<u32>(bits[0], bits[1], bits[2], bits[3]);
}
"#;

/// Two channels (a normal map's x and y) as BC5: each channel of a 4x4
/// block between its least and greatest value, in 8 steps.
const BC5_SHADER: &str = r#"
struct Level {
    blocks_x: u32,
    blocks_y: u32,
    width: u32,
    height: u32,
    row_blocks: u32,
    first_block: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> blocks: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> level: Level;

fn channel(v: array<u32, 16>) -> vec2<u32> {
    var px = v;
    var lo = 255u;
    var hi = 0u;
    for (var i = 0u; i < 16u; i++) {
        lo = min(lo, px[i]);
        hi = max(hi, px[i]);
    }
    var bits = vec2<u32>(hi | (lo << 8u), 0u);
    if (hi == lo) {
        return bits;
    }
    for (var i = 0u; i < 16u; i++) {
        // Steps down from the greatest; its code is 0, the least's is 1.
        let q = ((hi - px[i]) * 14u + (hi - lo)) / (2u * (hi - lo));
        var code = q + 1u;
        if (q == 0u) {
            code = 0u;
        } else if (q == 7u) {
            code = 1u;
        }
        let at = 16u + i * 3u;
        if (at < 32u) {
            bits.x |= code << at;
            if (at > 29u) {
                bits.y |= code >> (32u - at);
            }
        } else {
            bits.y |= code << (at - 32u);
        }
    }
    return bits;
}

@compute @workgroup_size(8, 8, 1)
fn encode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= level.blocks_x || gid.y >= level.blocks_y) {
        return;
    }
    var r: array<u32, 16>;
    var g: array<u32, 16>;
    for (var i = 0u; i < 16u; i++) {
        let x = (gid.x * 4u + (i & 3u)) % level.width;
        let y = (gid.y * 4u + (i >> 2u)) % level.height;
        let c = vec2<u32>(round(textureLoad(src, vec2<u32>(x, y), 0).rg * 255.0));
        r[i] = c.x;
        g[i] = c.y;
    }
    blocks[level.first_block + gid.y * level.row_blocks + gid.x] =
        vec4<u32>(channel(r), channel(g));
}
"#;

/// One size level of a picture on its way into blocks: where the level's
/// blocks go in the buffer they are written to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockLevel {
    pub width: u32,
    pub height: u32,
    pub first_block: u32,
}

impl BlockLevel {
    pub fn blocks(&self) -> [u32; 2] {
        [self.width.div_ceil(4), self.height.div_ceil(4)]
    }

    /// Blocks from one row to the next: rows start at multiples of 256
    /// bytes, as copies into a texture need them.
    pub fn row_blocks(&self) -> u32 {
        self.blocks()[0].div_ceil(16) * 16
    }

    /// Blocks the level takes in the buffer.
    pub fn len(&self) -> u32 {
        self.row_blocks() * self.blocks()[1]
    }
}

/// The BC7 encoder of one device.
pub(crate) struct Bc7Encoder {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// Whether maps are compressed on a device with `features`.
pub(crate) fn wanted(features: wgpu::Features) -> bool {
    features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        && crate::env::flag("ENGINE_TEXTURE_COMPRESSION", true)
}

impl Bc7Encoder {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self::of(device, SHADER)
    }

    /// The same machinery with [`BC5_SHADER`]: two channels, for bumps.
    pub(crate) fn bc5(device: &wgpu::Device) -> Self {
        Self::of(device, BC5_SHADER)
    }

    fn of(device: &wgpu::Device, shader: &'static str) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bc7-encoder"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bc7-encoder-layout"),
            entries: &[
                kit::texture_of(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                ),
                kit::storage(1, wgpu::ShaderStages::COMPUTE, false),
                kit::uniform(2, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bc7-encoder-pl"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bc7-encoder"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("encode"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { layout, pipeline }
    }

    /// What one level's encoding reads and writes, to keep and use again
    /// ([`Bc7Encoder::encode`]). `view` shows raw bytes (not sRGB).
    pub(crate) fn bind(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        blocks: &wgpu::Buffer,
        level: BlockLevel,
    ) -> wgpu::BindGroup {
        let [bx, by] = level.blocks();
        let params = [
            bx,
            by,
            level.width,
            level.height,
            level.row_blocks(),
            level.first_block,
            0,
            0,
        ];
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bc7-level"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bc7-bind"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: blocks.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        })
    }

    /// Encode the first `blocks_x` columns of a level's blocks.
    pub(crate) fn encode(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bind: &wgpu::BindGroup,
        blocks_x: u32,
        blocks_y: u32,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(blocks_x.div_ceil(8), blocks_y.div_ceil(8), 1);
    }

    /// A BC7 copy of `source` (RGBA8, every level and layer filled, created with an
    /// `Rgba8Unorm` view format), or `None` when its size is not a whole
    /// number of blocks. The work is submitted; `source` may be dropped.
    pub(crate) fn compress(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Texture,
        kind: MapKind,
    ) -> Option<wgpu::Texture> {
        let (w, h) = (source.width(), source.height());
        if w % 4 != 0 || h % 4 != 0 {
            return None;
        }
        let levels = source.mip_level_count();
        let layers = source.depth_or_array_layers();
        // Each level's blocks per layer, rows padded to the 256-byte copy
        // alignment.
        let mut plan = Vec::with_capacity((levels * layers) as usize);
        let mut first_block = 0u32;
        for layer in 0..layers {
            for level in 0..levels {
                let to = BlockLevel {
                    width: (w >> level).max(1),
                    height: (h >> level).max(1),
                    first_block,
                };
                plan.push((level, layer, to));
                first_block += to.len();
            }
        }
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bc7-blocks"),
            size: first_block as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let format = match kind {
            MapKind::Color => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
            MapKind::Data | MapKind::Normal => wgpu::TextureFormat::Bc7RgbaUnorm,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mesh-material-map-bc7"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: layers,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bc7-encode"),
        });
        // One pass for all levels: the driver keeps half a megabyte of RAM for
        // every pass of a submit, for good (a game's ground has 858 levels).
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bc7-encode"),
            timestamp_writes: None,
        });
        for &(level, layer, to) in &plan {
            // Raw bytes, also for sRGB maps: the blocks store sRGB values.
            let view = source.create_view(&wgpu::TextureViewDescriptor {
                label: Some("bc7-source"),
                format: Some(wgpu::TextureFormat::Rgba8Unorm),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let [bx, by] = to.blocks();
            let bind = self.bind(device, &view, &output, to);
            self.encode(&mut pass, &bind, bx, by);
        }
        drop(pass);
        for &(level, layer, to) in &plan {
            let [bx, by] = to.blocks();
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &output,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: to.first_block as u64 * 16,
                        bytes_per_row: Some(to.row_blocks() * 16),
                        rows_per_image: Some(by),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: bx * 4,
                    height: by * 4,
                    depth_or_array_layers: 1,
                },
            );
        }
        let t = crate::platform::time::Instant::now();
        queue.submit(Some(encoder.finish()));
        super::uploads::cost::add(super::uploads::cost::Part::Submits, t);
        Some(texture)
    }
}

/// Bytes of a map of this size with its full mip chain, as it is stored:
/// `bc7` 1 byte a texel in 4x4 blocks, otherwise RGBA8.
pub(crate) fn map_bytes(width: u32, height: u32, levels: u32, bc7: bool) -> u64 {
    (0..levels.max(1))
        .map(|l| {
            let w = (width >> l).max(1) as u64;
            let h = (height >> l).max(1) as u64;
            if bc7 {
                w.div_ceil(4) * h.div_ceil(4) * 16
            } else {
                w * h * 4
            }
        })
        .sum()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Decode one BC7 mode 6 block (the only mode the encoder writes).
    pub(crate) fn decode_mode6(block: &[u8; 16]) -> [[u8; 4]; 16] {
        let v = u128::from_le_bytes(*block);
        assert_eq!(v & 0x7f, 64, "not a mode 6 block");
        let mut at = 7;
        let mut take = |n: u32| {
            let x = ((v >> at) & ((1u128 << n) - 1)) as u32;
            at += n;
            x
        };
        let mut c = [[0u32; 2]; 4];
        for ch in c.iter_mut() {
            ch[0] = take(7);
            ch[1] = take(7);
        }
        let p = [take(1), take(1)];
        let mut idx = [0u32; 16];
        for (i, slot) in idx.iter_mut().enumerate() {
            *slot = take(if i == 0 { 3 } else { 4 });
        }
        const W: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
        let mut out = [[0u8; 4]; 16];
        for (i, texel) in out.iter_mut().enumerate() {
            for ch in 0..4 {
                let e0 = (c[ch][0] << 1) | p[0];
                let e1 = (c[ch][1] << 1) | p[1];
                let w = W[idx[i] as usize];
                texel[ch] = (((64 - w) * e0 + w * e1 + 32) >> 6) as u8;
            }
        }
        out
    }

    #[test]
    fn stored_bytes_are_a_quarter_with_bc7() {
        assert_eq!(map_bytes(4, 4, 1, false), 64);
        assert_eq!(map_bytes(4, 4, 1, true), 16);
        // Levels under 4x4 still take a whole block.
        assert_eq!(map_bytes(4, 4, 3, true), 48);
        let (plain, packed) = (
            map_bytes(2048, 2048, 12, false),
            map_bytes(2048, 2048, 12, true),
        );
        assert!(packed * 4 <= plain + 128, "{packed} of {plain}");
    }

    /// Maps come back as BC7 at a quarter of the size and close to the
    /// RGBA8 levels they replace, for colour, data and normals.
    #[test]
    #[ignore = "full"]
    fn compressed_maps_stay_close_to_the_originals() {
        use crate::mesh::AlbedoMap;
        use crate::render::material::{mip_chain, upload_map};
        if !crate::gpu_field::verify::gpu_tests_enabled() {
            return;
        }
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
        if !adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        {
            eprintln!("no BC7 on this GPU; skipped");
            return;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
            ..Default::default()
        }))
        .expect("device");
        let _one = crate::render::mipgen::TEST_DEVICE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _reg = crate::render::mipgen::register(&device);
        // Even RGB and odd alpha (and the reverse) favour the wrong
        // shared bit if quantisation scores RGBA error alone. Include
        // sub-block levels. Genuine translucency must also survive.
        for pixel in [[90u8, 70, 50, 255], [91, 71, 51, 0], [91, 71, 51, 128]] {
            let map = AlbedoMap {
                width: 8,
                height: 8,
                rgba: pixel.repeat(64).into(),
            };
            let texture = upload_map(&device, &queue, &map, MapKind::Color);
            assert!(texture.format().is_compressed());
            for level in 0..texture.mip_level_count() {
                let w = 8 >> level;
                let got = read_bc7(&device, &queue, &texture, level, w, w);
                let tolerance = u8::from(pixel[3] == 128);
                for p in got.chunks_exact(4) {
                    assert!(
                        p[3].abs_diff(pixel[3]) <= tolerance,
                        "{pixel:?} decoded to {p:?} at level {level}"
                    );
                }
            }
        }
        // Soft gradients with grain and a few hard edges, like real maps.
        let (w, h) = (64u32, 32u32);
        let mut seed = 777u32;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let grain = ((seed >> 26) as i32) - 32;
                let edge = if (x / 16 + y / 8) % 2 == 0 { 0 } else { 60 };
                let base = [
                    x * 3 + edge,
                    y * 6,
                    128 + (x as i32 - y as i32).unsigned_abs(),
                    255,
                ];
                for (c, b) in base.iter().enumerate() {
                    let v = if c == 3 { 255 } else { *b as i32 + grain / 2 };
                    rgba.push(v.clamp(0, 255) as u8);
                }
            }
        }
        let map = AlbedoMap {
            width: w,
            height: h,
            rgba: rgba.into(),
        };
        for kind in [MapKind::Color, MapKind::Data, MapKind::Normal] {
            let texture = upload_map(&device, &queue, &map, kind);
            assert!(texture.format().is_compressed(), "{kind:?} not compressed");
            let cpu = mip_chain(&map, kind);
            assert_eq!(texture.mip_level_count() as usize, cpu.len());
            // Level 0 against the source, every level for coverage.
            for (level, (lw, lh, want)) in cpu.iter().enumerate() {
                let got = read_bc7(&device, &queue, &texture, level as u32, *lw, *lh);
                assert!(
                    got.chunks_exact(4).all(|p| p[3] == 255),
                    "{kind:?} level {level} lost opaque coverage"
                );
                let mse: f64 = got
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                    .sum::<f64>()
                    / got.len() as f64;
                let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10();
                // Normals are renormalised per level, data and colour not.
                // Full size: close. Small levels (a block holds most of
                // the map) can lose detail but never shift the colour.
                if level == 0 {
                    assert!(psnr >= 36.0, "{kind:?} level 0: {psnr:.1} dB");
                }
                for c in 0..4 {
                    let mean = |v: &[u8]| {
                        v.iter().skip(c).step_by(4).map(|x| *x as f64).sum::<f64>()
                            / (v.len() / 4) as f64
                    };
                    let shift = (mean(&got) - mean(want)).abs();
                    // The GPU's normal mips already differ from the CPU's by up to 6.
                    let allowed = if kind == MapKind::Normal { 8.0 } else { 5.0 };
                    assert!(
                        shift <= allowed,
                        "{kind:?} level {level} channel {c}: mean off by {shift:.1}"
                    );
                }
            }
        }
    }

    /// Two channels come back from BC5 blocks within a step of the block's
    /// own range, codes that lie across two words included.
    #[test]
    #[ignore = "full"]
    fn bumps_come_back_from_their_blocks() {
        if !crate::gpu_field::verify::gpu_tests_enabled() {
            return;
        }
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("device");
        let (w, h) = (32u32, 16u32);
        let texels: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                // The first block is flat, the others slope and jump.
                if x < 4 && y < 4 {
                    return [128, 7];
                }
                [
                    (x * 7 + y * 3) as u8,
                    if (x + y) % 3 == 0 {
                        250
                    } else {
                        (y * 11) as u8
                    },
                ]
            })
            .collect();
        let source = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rg8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &texels,
        );
        let level = BlockLevel {
            width: w,
            height: h,
            first_block: 0,
        };
        let size = u64::from(level.len()) * 16;
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let blocks = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let back = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let encoder = Bc7Encoder::bc5(&device);
        let bind = encoder.bind(
            &device,
            &source.create_view(&Default::default()),
            &blocks,
            level,
        );
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            encoder.encode(&mut pass, &bind, level.blocks()[0], level.blocks()[1]);
        }
        enc.copy_buffer_to_buffer(&blocks, 0, &back, 0, size);
        queue.submit(Some(enc.finish()));
        back.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device.poll(wgpu::PollType::Wait).expect("poll");
        let data = back.slice(..).get_mapped_range();
        for by in 0..h / 4 {
            for bx in 0..w / 4 {
                let at = ((by * level.row_blocks() + bx) * 16) as usize;
                for channel in 0..2usize {
                    let bytes = &data[at + channel * 8..at + channel * 8 + 8];
                    let (hi, lo) = (f32::from(bytes[0]), f32::from(bytes[1]));
                    assert!(hi >= lo);
                    let bits = u64::from_le_bytes(bytes.try_into().expect("8 bytes")) >> 16;
                    for i in 0..16u32 {
                        let code = (bits >> (i * 3) & 7) as f32;
                        let got = match code as u32 {
                            0 => hi,
                            1 => lo,
                            _ => ((8.0 - code) * hi + (code - 1.0) * lo) / 7.0,
                        };
                        let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                        let want = f32::from(texels[((y * w + x) * 2) as usize + channel]);
                        assert!(
                            (got - want).abs() <= (hi - lo) / 14.0 + 0.6,
                            "{x},{y} channel {channel}: {got} for {want} ({lo}..{hi})"
                        );
                    }
                }
            }
        }
    }

    /// Read a BC7 level back and decode it to RGBA8 (w x h texels).
    fn read_bc7(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        level: u32,
        w: u32,
        h: u32,
    ) -> Vec<u8> {
        let (bx, by) = (w.div_ceil(4), h.div_ceil(4));
        let row = (bx * 16).div_ceil(256) * 256;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * by) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(by),
                },
            },
            wgpu::Extent3d {
                width: bx * 4,
                height: by * 4,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        buf.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device.poll(wgpu::PollType::Wait).expect("poll");
        let data = buf.slice(..).get_mapped_range();
        let mut out = vec![0u8; (w * h * 4) as usize];
        for y in 0..by {
            for x in 0..bx {
                let s = (y * row + x * 16) as usize;
                let block: [u8; 16] = data[s..s + 16].try_into().expect("block");
                for (i, texel) in decode_mode6(&block).iter().enumerate() {
                    let (tx, ty) = (x * 4 + i as u32 % 4, y * 4 + i as u32 / 4);
                    if tx < w && ty < h {
                        let o = ((ty * w + tx) * 4) as usize;
                        out[o..o + 4].copy_from_slice(texel);
                    }
                }
            }
        }
        out
    }
}
