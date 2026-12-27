//! Surface texture sets for meshes: albedo plus glTF-style normal,
//! occlusion-roughness-metallic and emissive maps, with a small uniform of
//! factors. One bind group per set, shared by the static and skinned shaders.

use super::uploads::Portions;
use crate::fast_map::HashMap;
use crate::mesh::{AlbedoMap, MapBytes, MaterialMaps};
use crate::render::gpu_kit as kit;
use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, Weak};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MaterialParams {
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    /// Used by meshes without per-vertex material (skinned characters).
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: [f32; 3],
    /// 1 when a normal map is bound.
    pub has_normal: f32,
    /// Normal map UV scale (xy) and offset (zw).
    pub normal_uv: [f32; 4],
    /// Triplanar mapping: x tiles per metre (0: mesh UVs), y close detail,
    /// z breakup, w relief depth in metres (see [`MaterialMaps`]).
    pub triplanar: [f32; 4],
    pub triplanar_offset: [f32; 4],
    /// Skin scatter per channel (rgb) and light through (a); see `SurfaceLook`.
    pub scatter: [f32; 4],
    /// Cloth sheen colour (rgb) and roughness (a).
    pub sheen: [f32; 4],
    /// Hair: strand highlight strength (x) and the strands' angle from +U
    /// (y); eye: the cornea's reflection gain (z) and the iris's radius on
    /// the mesh in UV (w).
    pub strand: [f32; 4],
    /// Age: moss (x), lichen (y), rain stains (z); see `Growth`.
    pub growth: [f32; 4],
    /// Eye: the two iris centres in UV (see `EyeLook`).
    pub eye: [f32; 4],
    /// Eye: iris radius in UV (x, 0: not an eye), depth in metres (y),
    /// limbal ring (z), lid shade (w).
    pub eye_shape: [f32; 4],
    /// Level beds of rock as the ground's `gp.strata` (x 0: none), and their
    /// colours, the first with the layer they come from (a); see `RockBeds`.
    pub beds: [f32; 4],
    pub bed_colors: [[f32; 4]; 4],
}

impl MaterialParams {
    pub fn neutral() -> Self {
        Self::from_maps(&MaterialMaps::default())
    }

    pub fn from_maps(maps: &MaterialMaps) -> Self {
        let (beds, bed_colors) = maps
            .rock_beds
            .map_or_else(Default::default, |b| b.uniform());
        Self {
            beds,
            bed_colors,
            normal_scale: maps.normal_scale,
            occlusion_strength: maps.occlusion_strength,
            roughness: maps.roughness,
            metallic: maps.metallic,
            emissive: maps.emissive_factor,
            has_normal: if maps.normal.is_some() { 1.0 } else { 0.0 },
            normal_uv: maps.normal_uv,
            triplanar: [
                if maps.triplanar > 0.0 {
                    1.0 / maps.triplanar
                } else {
                    0.0
                },
                maps.close_detail,
                maps.breakup,
                maps.relief,
            ],
            triplanar_offset: glam::Vec3::from(maps.triplanar_offset)
                .extend(0.)
                .to_array(),
            scatter: [
                maps.look.scatter[0],
                maps.look.scatter[1],
                maps.look.scatter[2],
                maps.look.through,
            ],
            sheen: [
                maps.look.sheen[0],
                maps.look.sheen[1],
                maps.look.sheen[2],
                maps.look.sheen_roughness,
            ],
            strand: [
                maps.look.strands,
                maps.look.strand_rotation,
                maps.look.eye.map_or(0.0, |e| e.wet.max(0.0)),
                maps.look.eye.map_or(0.0, |e| {
                    if e.iris_size > 0.0 {
                        e.iris_size
                    } else {
                        e.iris_radius
                    }
                }),
            ],
            growth: [
                maps.growth.moss,
                maps.growth.lichen,
                maps.growth.stains,
                f32::from(u8::from(maps.sheds_snow)),
            ],
            eye: maps.look.eye.map_or([0.0; 4], |e| {
                [
                    e.iris_centers[0][0],
                    e.iris_centers[0][1],
                    e.iris_centers[1][0],
                    e.iris_centers[1][1],
                ]
            }),
            eye_shape: maps.look.eye.map_or([0.0; 4], |e| {
                [e.iris_radius.max(0.0), e.depth_m, e.limbus, e.lid_shade]
            }),
        }
    }
}

/// Bindings 2..=5 of the mesh material group, and the helpers that read them.
/// Binding 0 is the albedo and 1 the sampler, declared by each shader.
pub fn material_wgsl(group: u32) -> String {
    format!(
        r#"
struct MaterialParams {{
    normal_scale: f32,
    occlusion_strength: f32,
    roughness: f32,
    metallic: f32,
    emissive: vec3<f32>,
    has_normal: f32,
    normal_uv: vec4<f32>,
    triplanar: vec4<f32>,
    triplanar_offset: vec4<f32>,
    scatter: vec4<f32>,
    sheen: vec4<f32>,
    strand: vec4<f32>,
    growth: vec4<f32>,
    eye: vec4<f32>,
    eye_shape: vec4<f32>,
    beds: vec4<f32>,
    bed_colors: array<vec4<f32>, 4>,
}};
@group({group}) @binding(2) var normal_tex: texture_2d<f32>;
@group({group}) @binding(3) var orm_tex: texture_2d<f32>;
@group({group}) @binding(4) var emissive_tex: texture_2d<f32>;
@group({group}) @binding(5) var<uniform> mat: MaterialParams;

struct Cotangent {{
    t: vec3<f32>,
    b: vec3<f32>,
}};

fn cotangent_frame(n: vec3<f32>, dp1: vec3<f32>, dp2: vec3<f32>, duv1: vec2<f32>, duv2: vec2<f32>) -> Cotangent {{
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    // Screen y runs down in wgpu, which turns the textbook frame round; and
    // glTF UVs run down the image, so the bitangent points against +v. Both
    // together leave the tangent negated and the bitangent as is. Checked
    // against Khronos' NormalTangentMirrorTest.
    return Cotangent(
        -(dp2perp * duv1.x + dp1perp * duv2.x),
        dp2perp * duv1.y + dp1perp * duv2.y,
    );
}}

fn apply_normal_sample(n: vec3<f32>, s: vec4<f32>, tangent: vec3<f32>, bitangent: vec3<f32>) -> vec4<f32> {{
    var t = s.xyz * 2.0 - 1.0;
    t = vec3<f32>(t.xy * mat.normal_scale, t.z);
    let scale = max(dot(tangent, tangent), dot(bitangent, bitangent));
    if scale < 1e-20 {{
        return vec4<f32>(n, s.a);
    }}
    let inv = inverseSqrt(scale);
    let mapped = tangent * (t.x * inv) + bitangent * (t.y * inv) + n * t.z;
    let len2 = dot(mapped, mapped);
    if len2 < 1e-12 {{
        return vec4<f32>(n, s.a);
    }}
    return vec4<f32>(mapped * inverseSqrt(len2), s.a);
}}

// Shading normal (xyz) and relief height (w) from the tangent-space normal map.
// The tangent frame comes from screen-space derivatives of position and UV (a
// cotangent frame), so meshes need no stored tangents and mirrored UVs just work.
// `p` is the place seen from the eye (`seen_p`): exact enough to differentiate.
fn mapped_normal(n: vec3<f32>, p: vec3<f32>, mesh_uv: vec2<f32>) -> vec4<f32> {{
    if mat.has_normal < 0.5 {{
        return vec4<f32>(n, 1.0);
    }}
    let uv = mesh_uv * mat.normal_uv.xy + mat.normal_uv.zw;
    let s = textureSampleBias(normal_tex, albedo_sampler, uv, u.weathering.w);
    let frame = cotangent_frame(n, dpdx(p), dpdy(p), dpdx(uv), dpdy(uv));
    return apply_normal_sample(n, s, frame.t, frame.b);
}}

// Like `mapped_normal`, reusing a precomputed cotangent frame and explicit UV
// gradients (for use after an early alpha discard).
fn mapped_normal_frame(n: vec3<f32>, mesh_uv: vec2<f32>, frame: Cotangent, duv_x: vec2<f32>, duv_y: vec2<f32>) -> vec4<f32> {{
    if mat.has_normal < 0.5 {{
        return vec4<f32>(n, 1.0);
    }}
    let uv = mesh_uv * mat.normal_uv.xy + mat.normal_uv.zw;
    let s = textureSampleGrad(normal_tex, albedo_sampler, uv, duv_x * mat.normal_uv.xy, duv_y * mat.normal_uv.xy);
    return apply_normal_sample(n, s, frame.t * mat.normal_uv.x, frame.b * mat.normal_uv.y);
}}

// The world direction of the texture's axis at `angle` radians from +U from an
// already-computed cotangent frame, flattened onto `n`: the strands' direction
// on hair cards. Zero where the UVs degenerate.
fn uv_direction_frame(n: vec3<f32>, frame: Cotangent, angle: f32) -> vec3<f32> {{
    // +U is frame.t; +V points against frame.b because glTF's V runs down the image.
    let d = frame.t * cos(angle) - frame.b * sin(angle);
    let flat = d - n * dot(d, n);
    let len2 = dot(flat, flat);
    if len2 < 1e-24 {{
        return vec3<f32>(0.0);
    }}
    return flat * inverseSqrt(len2);
}}

// Occlusion (x), roughness and metallic multipliers (y, z) at `uv`.
fn material_orm(uv: vec2<f32>) -> vec3<f32> {{
    let s = textureSampleBias(orm_tex, albedo_sampler, uv, u.weathering.w).rgb;
    return vec3<f32>(mix(1.0, s.r, mat.occlusion_strength), s.g, s.b);
}}

fn material_orm_grad(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> vec3<f32> {{
    let s = textureSampleGrad(orm_tex, albedo_sampler, uv, gx, gy).rgb;
    return vec3<f32>(mix(1.0, s.r, mat.occlusion_strength), s.g, s.b);
}}

fn material_emission(uv: vec2<f32>) -> vec3<f32> {{
    if all(mat.emissive == vec3<f32>(0.0)) {{
        return vec3<f32>(0.0);
    }}
    return textureSampleBias(emissive_tex, albedo_sampler, uv, u.weathering.w).rgb * mat.emissive;
}}

fn material_emission_grad(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> vec3<f32> {{
    if all(mat.emissive == vec3<f32>(0.0)) {{
        return vec3<f32>(0.0);
    }}
    return textureSampleGrad(emissive_tex, albedo_sampler, uv, gx, gy).rgb * mat.emissive;
}}
"#
    )
}

pub fn material_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let texture = |binding| {
        kit::texture(
            binding,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::D2,
        )
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mesh-material-layout"),
        entries: &[
            texture(0),
            kit::sampler(
                1,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::SamplerBindingType::Filtering,
            ),
            texture(2),
            texture(3),
            texture(4),
            kit::uniform(5, wgpu::ShaderStages::FRAGMENT),
        ],
    })
}

/// Repeating, anisotropic sampler for imported material textures (glTF's
/// default wrap is repeat).
pub fn material_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    kit::linear_sampler(
        device,
        "mesh-material-sampler",
        wgpu::AddressMode::Repeat,
        8,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MapKind {
    /// sRGB colour (albedo, emissive).
    Color,
    /// Linear data (occlusion-roughness-metallic).
    Data,
    /// Tangent-space normals: linear, renormalised per mip.
    Normal,
}

/// Upload an RGBA8 map with a full CPU-built mip chain.
pub fn upload_map(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    map: &AlbedoMap,
    kind: MapKind,
) -> wgpu::Texture {
    let began = crate::platform::time::Instant::now();
    let gpu_mips = super::mipgen::get(device);
    let level_count = if gpu_mips.is_some() {
        mip_level_count(map.width, map.height)
    } else {
        0
    };
    let levels = if gpu_mips.is_some() {
        Vec::new()
    } else {
        mip_chain(map, kind)
    };
    let format = match kind {
        MapKind::Color => wgpu::TextureFormat::Rgba8UnormSrgb,
        MapKind::Data | MapKind::Normal => wgpu::TextureFormat::Rgba8Unorm,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mesh-material-map"),
        size: wgpu::Extent3d {
            width: map.width,
            height: map.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: if gpu_mips.is_some() {
            level_count
        } else {
            levels.len() as u32
        },
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | if gpu_mips.is_some() {
                // Drawn into by the mip passes (COPY_SRC lets tests read it back).
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::empty()
            },
        // The BC7 encoder reads sRGB maps' raw bytes.
        view_formats: if format == wgpu::TextureFormat::Rgba8UnormSrgb {
            &[wgpu::TextureFormat::Rgba8Unorm]
        } else {
            &[]
        },
    });
    use super::uploads::cost;
    if let Some(gen) = gpu_mips {
        // Level 0 only; the GPU draws the smaller ones (no CPU work per texel).
        write_level(
            queue,
            &texture,
            0,
            map.width,
            map.height,
            &map.rgba.take_texels(),
        );
        cost::add(cost::Part::Write, began);
        let t = crate::platform::time::Instant::now();
        gen.generate(device, queue, &texture, kind);
        cost::add(cost::Part::Mips, t);
        // Stored as BC7 where the GPU can: a quarter of the memory.
        let t = crate::platform::time::Instant::now();
        let packed = gen
            .bc7
            .as_ref()
            .and_then(|bc| bc.compress(device, queue, &texture, kind));
        cost::add(cost::Part::Pack, t);
        return packed.unwrap_or(texture);
    }
    for (level, (w, h, data)) in levels.iter().enumerate() {
        write_level(queue, &texture, level as u32, *w, *h, data);
    }
    texture
}

/// Levels of a full mip chain down to 1x1 (as `mip_chain` makes).
fn mip_level_count(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

fn write_level(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    level: u32,
    w: u32,
    h: u32,
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

use crate::color::{linear_to_srgb, srgb_to_linear};

/// Box-filtered mip levels, level 0 first. Colour is averaged in linear
/// light, normals are renormalised so distant bumps flatten correctly.
pub(crate) fn mip_chain(map: &AlbedoMap, kind: MapKind) -> Vec<(u32, u32, MapBytes)> {
    // (Level 0 is the map's own bytes, shared, not a copy.)
    let mut levels = vec![(map.width, map.height, map.rgba.clone())];
    loop {
        let (w, h, src) = levels.last().expect("level 0");
        if *w == 1 && *h == 1 {
            break;
        }
        let (w, h, texels) = next_mip(*w, *h, &src.texels(), kind);
        levels.push((w, h, texels.into()));
    }
    levels
}

/// Coverage-preserving alpha blend weight for `MapKind::Color` mip halving
/// (kept in lockstep with `fs_color` in `mipgen.rs`):
/// `mix(avg_a, sqrt(avg_a * max_a), w)`. Bit-identical at `a = 0` and `a = 1`.
const COLOR_MIP_ALPHA_KEEP: f32 = 0.45;
/// Alpha threshold (`>= 0.3`) used to preserve cutout coverage in [`limit_map`].
const LIMIT_COVERAGE_CUTOFF: u8 = 77;

fn next_mip(w: u32, h: u32, src: &[u8], kind: MapKind) -> (u32, u32, Vec<u8>) {
    /// Each byte as light (sRGB) and as a share of 255.
    static OF_BYTE: std::sync::OnceLock<([f32; 256], [f32; 256])> = std::sync::OnceLock::new();
    let (light, share) = OF_BYTE.get_or_init(|| {
        (
            std::array::from_fn(|i| srgb_to_linear(i as u8)),
            std::array::from_fn(|i| i as f32 / 255.0),
        )
    });
    let (w, h) = (w as usize, h as usize);
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let texels = &src.as_chunks::<4>().0[..w * h];
    let mut out = vec![0u8; nw * nh * 4];
    for (y, line) in out.chunks_exact_mut(nw * 4).enumerate() {
        let row = |y: usize| &texels[y.min(h - 1) * w..][..w];
        let (top, low) = (row(y * 2), row(y * 2 + 1));
        for (x, texel) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (left, right) = (x * 2, (x * 2 + 1).min(w - 1));
            let four = [top[left], top[right], low[left], low[right]];
            *texel = match kind {
                MapKind::Color => mixed_color(&four, light, share),
                MapKind::Data | MapKind::Normal => {
                    let mut mean = [0.0f32; 4];
                    for t in four {
                        for c in 0..4 {
                            mean[c] += share[t[c] as usize];
                        }
                    }
                    let [x, y, z, w] = mean.map(|sum| sum / 4.0);
                    let xyz = if kind == MapKind::Normal {
                        let n = glam::Vec3::new(x, y, z) * 2.0 - glam::Vec3::ONE;
                        let n = n.try_normalize().unwrap_or(glam::Vec3::Z);
                        n.to_array().map(|v| v * 0.5 + 0.5)
                    } else {
                        [x, y, z]
                    };
                    [xyz[0], xyz[1], xyz[2], w].map(|v| (v * 255.0 + 0.5) as u8)
                }
            };
        }
    }
    (nw as u32, nh as u32, out)
}

/// Four texels of a colour map as one: the light of each counts by its
/// opacity. `light` and `share` are what each byte stands for.
fn mixed_color(four: &[[u8; 4]; 4], light: &[f32; 256], share: &[f32; 256]) -> [u8; 4] {
    let mut rgb_w = [0.0f32; 3];
    let mut rgb_raw = [0.0f32; 3];
    let mut a_sum = 0.0f32;
    let mut a_max = 0.0f32;
    for t in four {
        let a = share[t[3] as usize];
        a_sum += a;
        a_max = a_max.max(a);
        for c in 0..3 {
            let lin = light[t[c] as usize];
            rgb_w[c] += lin * a;
            rgb_raw[c] += lin;
        }
    }
    let [r, g, b] = std::array::from_fn(|c| {
        linear_to_srgb(if a_sum > 1e-5 {
            rgb_w[c] / a_sum
        } else {
            rgb_raw[c] * 0.25
        })
    });
    let avg_a = a_sum * 0.25;
    let cov_a = avg_a + ((avg_a * a_max).sqrt() - avg_a) * COLOR_MIP_ALPHA_KEEP;
    [r, g, b, (cov_a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8]
}

/// Coverage fraction of texels with alpha `>= 0.3` when a map has mixed alpha
/// (some transparent and some non-transparent texels); `None` for opaque or
/// completely empty maps.
fn mixed_alpha_coverage(rgba: &[u8]) -> Option<f32> {
    let pixels = rgba.as_chunks::<4>().0;
    let total = pixels.len();
    if total == 0 {
        return None;
    }
    let mut any_transparent = false;
    let mut any_visible = false;
    let mut covered = 0usize;
    for px in pixels {
        let a = px[3];
        if a < 255 {
            any_transparent = true;
        }
        if a > 0 {
            any_visible = true;
        }
        if a >= LIMIT_COVERAGE_CUTOFF {
            covered += 1;
        }
    }
    if any_transparent && any_visible && covered > 0 && covered < total {
        Some(covered as f32 / total as f32)
    } else {
        None
    }
}

/// Rescale intermediate alpha (`1..=254`) so the fraction of texels `>= 0.3`
/// matches `target_cov` as closely as possible, keeping `0` at `0` and `255`
/// at `255`.
fn preserve_alpha_coverage(rgba: &mut [u8], target_cov: f32) {
    let pixels = rgba.as_chunks_mut::<4>().0;
    let total = pixels.len();
    if total == 0 {
        return;
    }
    let mut hist = [0usize; 256];
    for px in pixels.iter() {
        hist[px[3] as usize] += 1;
    }
    let cov_for = |scale: f32| -> f32 {
        let mut covered = hist[255];
        for (a, &count) in hist.iter().enumerate().take(255).skip(1) {
            if count == 0 {
                continue;
            }
            let scaled = ((a as f32 * scale + 0.5) as u32).min(255) as u8;
            if scaled >= LIMIT_COVERAGE_CUTOFF {
                covered += count;
            }
        }
        covered as f32 / total as f32
    };
    let base_err = (cov_for(1.0) - target_cov).abs();
    let mut lo = 0.25f32;
    let mut hi = 4.0f32;
    let mut best_scale = 1.0f32;
    let mut best_err = base_err;
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        let c = cov_for(mid);
        let err = (c - target_cov).abs();
        if err < best_err {
            best_err = err;
            best_scale = mid;
        }
        if c < target_cov {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if best_err + 1e-6 >= base_err {
        return;
    }
    let mut lut = [0u8; 256];
    lut[255] = 255;
    for (a, slot) in lut.iter_mut().enumerate().take(255).skip(1) {
        *slot = ((a as f32 * best_scale + 0.5) as u32).min(255) as u8;
    }
    for px in pixels {
        px[3] = lut[px[3] as usize];
    }
}

/// Retain only the current level while resizing an asset on its worker.
/// Cloned meshes still reference the original, unmodified pixels.
pub(crate) fn limit_map(m: &mut AlbedoMap, kind: MapKind, cap: u32) {
    let cap = cap.max(1);
    if m.width.max(m.height) <= cap {
        return;
    }
    let texels = m.rgba.texels();
    let target_cov = (kind == MapKind::Color)
        .then(|| mixed_alpha_coverage(&texels))
        .flatten();
    let (mut width, mut height, mut rgba) = next_mip(m.width, m.height, &texels, kind);
    while width.max(height) > cap {
        let next = next_mip(width, height, &rgba, kind);
        width = next.0;
        height = next.1;
        rgba = next.2;
    }
    if let Some(target_cov) = target_cov {
        preserve_alpha_coverage(&mut rgba, target_cov);
    }
    *m = AlbedoMap {
        width,
        height,
        rgba: rgba.into(),
    };
    m.rgba.content_hash();
}

pub(crate) fn limit_maps(albedo: &mut Option<AlbedoMap>, maps: &mut MaterialMaps, cap: u32) {
    for (map, kind) in [
        (albedo, MapKind::Color),
        (&mut maps.normal, MapKind::Normal),
        (&mut maps.orm, MapKind::Data),
        (&mut maps.emissive, MapKind::Color),
    ] {
        if let Some(m) = map {
            limit_map(m, kind, cap);
        }
    }
}

/// 1x1 fallbacks for maps a material does not have.
pub struct NeutralMaps {
    pub white_srgb: wgpu::TextureView,
    pub white_linear: wgpu::TextureView,
    pub flat_normal: wgpu::TextureView,
}

impl NeutralMaps {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let texel = |rgba: [u8; 4], kind| {
            let map = AlbedoMap {
                width: 1,
                height: 1,
                rgba: rgba.to_vec().into(),
            };
            upload_map(device, queue, &map, kind).create_view(&Default::default())
        };
        Self {
            white_srgb: texel([255; 4], MapKind::Color),
            white_linear: texel([255; 4], MapKind::Data),
            flat_normal: texel([128, 128, 255, 255], MapKind::Normal),
        }
    }
}

/// GPU copy of one texture set. The bind group holds the textures alive.
pub struct GpuMaterial {
    pub bind: wgpu::BindGroup,
    /// Albedo, normal, ORM and emissive as bound (neutral texels filled
    /// in), for the material table.
    pub views: [wgpu::TextureView; 4],
    pub params: MaterialParams,
}

impl GpuMaterial {
    /// `albedo` is an already uploaded view (or `None` for white).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        neutral: &NeutralMaps,
        albedo: Option<&wgpu::TextureView>,
        maps: Option<&MaterialMaps>,
    ) -> Self {
        let up = |map: &Option<AlbedoMap>, kind| {
            map.as_ref()
                .map(|m| upload_map(device, queue, m, kind).create_view(&Default::default()))
        };
        let normal = maps.and_then(|m| up(&m.normal, MapKind::Normal));
        let orm = maps.and_then(|m| up(&m.orm, MapKind::Data));
        let emissive = maps.and_then(|m| up(&m.emissive, MapKind::Color));
        Self::from_views(
            device,
            layout,
            sampler,
            neutral,
            [albedo, normal.as_ref(), orm.as_ref(), emissive.as_ref()],
            maps,
        )
    }

    /// A texture set whose maps come from `cache`: maps with the same
    /// texels (the same garment on many characters, the near and far
    /// models of a crowd) are one GPU texture. The returned handles keep
    /// the cache's entries alive as long as the material is used.
    #[allow(clippy::too_many_arguments)]
    pub fn shared(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        neutral: &NeutralMaps,
        cache: &mut MapCache,
        albedo: Option<&AlbedoMap>,
        maps: &MaterialMaps,
    ) -> (Self, Vec<Arc<SharedMap>>) {
        let held: [Option<Arc<SharedMap>>; 4] = map_slots(albedo, maps)
            .map(|slot| slot.map(|(map, kind)| cache.get(device, queue, map, kind)));
        let views = [0, 1, 2, 3].map(|i| held[i].as_ref().map(|m| &m.view));
        let material = Self::from_views(device, layout, sampler, neutral, views, Some(maps));
        (material, held.into_iter().flatten().collect())
    }

    /// The bind group over uploaded views: albedo, normal, ORM, emissive
    /// (`None`: the neutral texel).
    fn from_views(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        neutral: &NeutralMaps,
        [albedo, normal, orm, emissive]: [Option<&wgpu::TextureView>; 4],
        maps: Option<&MaterialMaps>,
    ) -> Self {
        let factors = maps.map_or_else(MaterialParams::neutral, MaterialParams::from_maps);
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-material-params"),
            contents: bytemuck::bytes_of(&factors),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        fn view<'a>(
            v: Option<&'a wgpu::TextureView>,
            fallback: &'a wgpu::TextureView,
        ) -> wgpu::BindingResource<'a> {
            wgpu::BindingResource::TextureView(v.unwrap_or(fallback))
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh-material"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: view(albedo, &neutral.white_srgb),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: view(normal, &neutral.flat_normal),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: view(orm, &neutral.white_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: view(emissive, &neutral.white_srgb),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let views = [
            albedo.unwrap_or(&neutral.white_srgb).clone(),
            normal.unwrap_or(&neutral.flat_normal).clone(),
            orm.unwrap_or(&neutral.white_linear).clone(),
            emissive.unwrap_or(&neutral.white_srgb).clone(),
        ];
        Self {
            bind,
            views,
            params: factors,
        }
    }
}

/// The maps a material samples, in the order of its bindings: albedo,
/// normal, ORM, emissive. The one list of them, for the material and for
/// whoever brings its maps up ahead of it.
pub fn map_slots<'a>(
    albedo: Option<&'a AlbedoMap>,
    maps: &'a MaterialMaps,
) -> [Option<(&'a AlbedoMap, MapKind)>; 4] {
    [
        albedo.map(|m| (m, MapKind::Color)),
        maps.normal.as_ref().map(|m| (m, MapKind::Normal)),
        maps.orm.as_ref().map(|m| (m, MapKind::Data)),
        maps.emissive.as_ref().map(|m| (m, MapKind::Color)),
    ]
}

/// One uploaded map that several materials share (see [`MapCache`]).
pub struct SharedMap {
    pub view: wgpu::TextureView,
    /// Video memory of the texture with its mips (bytes).
    pub bytes: u64,
}

/// Maps uploaded once per content: characters built from the same pack
/// textures (a garment, eyes, teeth, a hair card) carry byte-identical maps,
/// and each would otherwise be its own GPU texture. Entries live while a
/// material holds them.
#[derive(Default)]
pub struct MapCache {
    maps: HashMap<(u64, u32, u32, MapKind), Weak<SharedMap>>,
    inserts: usize,
    /// Time spent finding and uploading maps since it was last taken, in
    /// milliseconds: hashing (a map nobody hashed before) and uploading.
    pub hash_ms: f32,
    pub upload_ms: f32,
    pub uploaded_bytes: u64,
    /// Maps that went up since it was last taken.
    pub uploads: u32,
    /// Set while a loading screen covers the window: hundreds of maps then
    /// go up in one frame, and what waits for the card is kept small.
    portions: Option<Portions>,
}

impl MapCache {
    /// Whether uploads wait for the card now and then (a frame nobody
    /// plays: behind a loading screen, or a verify run's).
    pub(super) fn in_portions(&mut self, on: bool) {
        self.portions = on.then(Portions::default);
    }

    /// The GPU copy of `map`, uploaded now unless one with the same texels
    /// is still in use.
    pub fn get(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &AlbedoMap,
        kind: MapKind,
    ) -> Arc<SharedMap> {
        let t = crate::platform::time::Instant::now();
        let key = (map.rgba.content_hash(), map.width, map.height, kind);
        self.hash_ms += t.elapsed().as_secs_f32() * 1000.0;
        if let Some(m) = self.maps.get(&key).and_then(Weak::upgrade) {
            return m;
        }
        let t = crate::platform::time::Instant::now();
        if let Some(portions) = self.portions.as_mut() {
            portions.before(device, queue, map.rgba.len());
        }
        let texture = upload_map(device, queue, map, kind);
        let bytes = super::texcomp::map_bytes(
            texture.width(),
            texture.height(),
            texture.mip_level_count(),
            texture.format().is_compressed(),
        );
        let view = texture.create_view(&Default::default());
        self.upload_ms += t.elapsed().as_secs_f32() * 1000.0;
        let m = Arc::new(SharedMap { view, bytes });
        self.uploaded_bytes += bytes;
        self.uploads += 1;
        self.inserts += 1;
        if self.inserts.is_multiple_of(64) {
            self.maps.retain(|_, w| w.strong_count() > 0);
        }
        self.maps.insert(key, Arc::downgrade(&m));
        m
    }

    /// The GPU copy of `map` if one is in use, without uploading.
    pub fn held(&mut self, map: &AlbedoMap, kind: MapKind) -> Option<Arc<SharedMap>> {
        let t = crate::platform::time::Instant::now();
        let key = (map.rgba.content_hash(), map.width, map.height, kind);
        self.hash_ms += t.elapsed().as_secs_f32() * 1000.0;
        self.maps.get(&key).and_then(Weak::upgrade)
    }

    /// Maps in use and their video memory (bytes).
    pub fn usage(&self) -> (usize, u64) {
        self.maps
            .values()
            .filter_map(Weak::upgrade)
            .fold((0, 0), |(n, b), m| (n + 1, b + m.bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_chain_reaches_one_texel_and_keeps_normals_unit() {
        let mut rgba = Vec::new();
        for i in 0..(6 * 3) {
            // Alternating tilted normals average to straight up.
            let x = if i % 2 == 0 { 200 } else { 56 };
            rgba.extend_from_slice(&[x, 128, 230, 255]);
        }
        let map = AlbedoMap {
            width: 6,
            height: 3,
            rgba: rgba.into(),
        };
        let levels = mip_chain(&map, MapKind::Normal);
        let sizes: Vec<(u32, u32)> = levels.iter().map(|l| (l.0, l.1)).collect();
        assert_eq!(sizes, vec![(6, 3), (3, 1), (1, 1)]);
        let last = &levels.last().unwrap().2;
        let n = glam::Vec3::new(last[0] as f32, last[1] as f32, last[2] as f32) / 255.0 * 2.0
            - glam::Vec3::ONE;
        assert!((n.length() - 1.0).abs() < 0.02, "unit length: {n:?}");
        assert!(n.z > 0.95, "flattened toward +z: {n:?}");
    }

    #[test]
    #[ignore = "full"]
    fn gpu_mip_level_count_matches_the_cpu_chain() {
        for (w, h) in [
            (1, 1),
            (2, 1),
            (6, 3),
            (7, 5),
            (256, 64),
            (2048, 2048),
            (1000, 3),
        ] {
            let map = AlbedoMap {
                width: w,
                height: h,
                rgba: vec![0u8; (w * h * 4) as usize].into(),
            };
            assert_eq!(
                mip_level_count(w, h) as usize,
                mip_chain(&map, MapKind::Data).len(),
                "{w}x{h}"
            );
        }
    }

    #[test]
    fn colour_mips_average_in_linear_light() {
        // Black and white average to linear 0.5, which is sRGB ~188, not 128.
        let map = AlbedoMap {
            width: 2,
            height: 1,
            rgba: vec![0, 0, 0, 255, 255, 255, 255, 255].into(),
        };
        let levels = mip_chain(&map, MapKind::Color);
        let px = &levels[1].2;
        assert!((185..=190).contains(&px[0]), "got {}", px[0]);
        assert_eq!(px[3], 255, "opaque texels stay opaque");
    }

    #[test]
    fn colour_mips_weight_rgb_by_alpha_without_black_halos() {
        // One bright blonde strand beside three empty black voids: RGB must
        // keep the strand colour (no dark halo), and alpha must stay lifted
        // above the plain 1/4 average (64) to preserve thin-strand coverage.
        let map = AlbedoMap {
            width: 2,
            height: 2,
            rgba: vec![
                240, 200, 120, 255, // visible strand
                0, 0, 0, 0, // empty void
                0, 0, 0, 0, // empty void
                0, 0, 0, 0, // empty void
            ]
            .into(),
        };
        let levels = mip_chain(&map, MapKind::Color);
        let px = &levels[1].2;
        assert!(
            (px[0] as i32 - 240).abs() <= 1
                && (px[1] as i32 - 200).abs() <= 1
                && (px[2] as i32 - 120).abs() <= 1,
            "transparent black voids must not darken strand RGB: got {:?}",
            &px[..3]
        );
        // avg_a = 0.25, max_a = 1.0 -> mix(0.25, 0.5, 0.45) = 0.3625 (~92).
        assert!(
            (90..=95).contains(&px[3]),
            "coverage-preserving alpha expected ~92, got {}",
            px[3]
        );

        // Completely empty block stays exact zero.
        let empty = AlbedoMap {
            width: 2,
            height: 2,
            rgba: vec![0u8; 16].into(),
        };
        assert_eq!(mip_chain(&empty, MapKind::Color)[1].2.texels()[..], [0; 4]);
    }

    #[test]
    fn limit_map_preserves_alpha_coverage_and_keeps_extremes() {
        // 16x16 feathered strand map: empty void (a=0), feathered edges (1..254),
        // and solid strand cores (a=255), all with bright RGB where visible and
        // black RGB where transparent.
        let (w, h) = (16u32, 16u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let a = match x % 8 {
                    0 | 1 => 255,
                    2 => 160,
                    3 => 90,
                    4 => 40,
                    _ => 0,
                };
                if a == 0 {
                    rgba.extend_from_slice(&[0, 0, 0, 0]);
                } else {
                    let g = 180 + (y as u8 % 4) * 5;
                    rgba.extend_from_slice(&[230, g, 110, a]);
                }
            }
        }
        let src_cov = mixed_alpha_coverage(&rgba).expect("mixed alpha");
        let mut map = AlbedoMap {
            width: w,
            height: h,
            rgba: rgba.into(),
        };
        limit_map(&mut map, MapKind::Color, 4);
        assert_eq!((map.width, map.height), (4, 4));
        let mut covered = 0usize;
        for px in map.rgba.as_chunks::<4>().0 {
            if px[3] >= LIMIT_COVERAGE_CUTOFF {
                covered += 1;
                assert!(px[0] >= 220, "strand colour kept bright: {:?}", px);
            }
        }
        let dst_cov = covered as f32 / 16.0;
        assert!(
            (dst_cov - src_cov).abs() <= 0.15,
            "coverage drifted: src={src_cov:.3}, dst={dst_cov:.3}"
        );

        // Opaque map stays strictly alpha == 255 everywhere.
        let mut opaque = AlbedoMap {
            width: 8,
            height: 8,
            rgba: [180u8, 120, 80, 255].repeat(64).into(),
        };
        limit_map(&mut opaque, MapKind::Color, 2);
        assert!(opaque.rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
    }
}

#[cfg(test)]
mod look_tests {
    use super::*;

    /// The Rust struct and the WGSL one must agree byte for byte, or every
    /// material after the first in the table reads its neighbour's numbers.
    #[test]
    fn material_params_match_their_wgsl_layout() {
        // 4 scalars, emissive + has_normal, then six vec4s.
        assert_eq!(std::mem::size_of::<MaterialParams>(), 16 + 16 + 14 * 16);
        assert!(material_wgsl(2).contains(
            "scatter: vec4<f32>,\n    sheen: vec4<f32>,\n    strand: vec4<f32>,\n    growth: vec4<f32>,"
        ));
    }
}
