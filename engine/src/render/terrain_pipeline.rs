//! Terrain albedo pipeline — world-XZ grass/sand/rock blend.

use crate::mesh::{GpuVertex, InstanceRaw};
use crate::render::gpu_kit as kit;
use crate::space::RenderOrigin;
use crate::texture::TerrainMaterialDesc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainParams {
    pub metres_per_tile: f32,
    pub rock_slope_start: f32,
    pub rock_slope_end: f32,
    pub sand_height_band: f32,
    pub sea_surface_z: f32,
    pub tint_strength: f32,
    /// Render origin wrapped into this material's tile period, so texture phase
    /// is continuous across a floating-origin rebase.
    pub world_offset_x: f32,
    pub world_offset_z: f32,
    pub snow_line_m: f32,
    pub snow_full_m: f32,
    pub snow_slope_start: f32,
    pub snow_slope_end: f32,
}

impl TerrainParams {
    pub fn from_desc(d: &TerrainMaterialDesc, origin: RenderOrigin) -> Self {
        let metres_per_tile = d.metres_per_tile.max(0.5);
        let phase = origin.texture_phase(metres_per_tile);
        Self {
            metres_per_tile,
            rock_slope_start: d.rock_slope_start,
            rock_slope_end: d.rock_slope_end.max(d.rock_slope_start + 0.01),
            sand_height_band: d.sand_height_band.max(0.5),
            sea_surface_z: d.sea_surface_z,
            tint_strength: d.tint_strength.clamp(0.0, 1.0),
            world_offset_x: phase[0],
            world_offset_z: phase[1],
            snow_line_m: d.snow_line_m,
            snow_full_m: d.snow_full_m.max(d.snow_line_m + 1.0),
            snow_slope_start: d.snow_slope_start,
            snow_slope_end: d.snow_slope_end.max(d.snow_slope_start + 0.01),
        }
    }
}

const SHADER: &str = r#"
struct TerrainParams {
    metres_per_tile: f32,
    rock_slope_start: f32,
    rock_slope_end: f32,
    sand_height_band: f32,
    sea_surface_z: f32,
    tint_strength: f32,
    world_offset_x: f32,
    world_offset_z: f32,
    snow_line_m: f32,
    snow_full_m: f32,
    snow_slope_start: f32,
    snow_slope_end: f32,
};

@group(1) @binding(0) var grass_tex: texture_2d<f32>;
@group(1) @binding(1) var grass_dry_tex: texture_2d<f32>;
@group(1) @binding(2) var grass_moor_tex: texture_2d<f32>;
@group(1) @binding(3) var mud_tex: texture_2d<f32>;
@group(1) @binding(4) var tundra_tex: texture_2d<f32>;
@group(1) @binding(5) var scree_tex: texture_2d<f32>;
@group(1) @binding(6) var sand_tex: texture_2d<f32>;
@group(1) @binding(7) var rock_tex: texture_2d<f32>;
@group(1) @binding(8) var tex_sampler: sampler;
@group(1) @binding(9) var<uniform> tp: TerrainParams;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    // The instance's model matrix, top three rows (InstanceRaw).
    @location(6) r0: vec4<f32>,
    @location(7) r1: vec4<f32>,
    @location(8) r2: vec4<f32>,
};

struct VsOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world_n: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) world_p: vec3<f32>,
    @location(3) splat: vec2<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let model = instance_model(v.r0, v.r1, v.r2);
    let world = model * vec4<f32>(v.position, 1.0);
    var out: VsOut;
    out.clip = on_screen(world);
    out.world_n = normalize((model * vec4<f32>(v.normal, 0.0)).xyz);
    out.color = v.color;
    out.world_p = world.xyz;
    out.splat = v.uv;
    return out;
}

/// Three octaves of the same tile, plus macro variation.
///
/// One tiling texture repeats visibly within a few metres. Adding a far
/// coarser sample of the same image both fills in large-scale shape and, used
/// as a brightness modulator, breaks the grid the eye would otherwise lock on.
fn sample_albedo(tex: texture_2d<f32>, uv: vec2<f32>, detail: f32) -> vec3<f32> {
    let base = textureSample(tex, tex_sampler, uv).rgb;
    if detail <= 0.01 {
        return base;
    }
    let fine = textureSample(tex, tex_sampler, uv * 3.7 + vec2<f32>(0.17, 0.31)).rgb;
    if detail <= 0.45 {
        return mix(base, fine, 0.22 * detail);
    }
    let wide = textureSample(tex, tex_sampler, uv * 0.137 + vec2<f32>(0.61, 0.44)).rgb;
    let c = base * 0.64 + fine * 0.24 + wide * 0.12;
    let macro_luma = dot(wide, vec3<f32>(0.299, 0.587, 0.114));
    return c * (0.90 + 0.20 * macro_luma);
}

fn saturate_rgb(c: vec3<f32>, amount: f32) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    return mix(vec3<f32>(luma), c, amount);
}

fn terrain_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn terrain_value(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let local = fract(p);
    let smooth_local = local * local * (3.0 - 2.0 * local);
    let a = terrain_hash(cell);
    let b = terrain_hash(cell + vec2<f32>(1.0, 0.0));
    let c = terrain_hash(cell + vec2<f32>(0.0, 1.0));
    let d = terrain_hash(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, smooth_local.x), mix(c, d, smooth_local.x), smooth_local.y);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_n);
    let view_distance = distance(in.world_p, u.eye);
    let terrain_detail = 1.0 - smoothstep(180.0, 900.0, view_distance);
    // Add the wrapped render origin so tiling follows world space, not the
    // camera-local frame: rebasing must not slide the ground texture.
    let world_xz = in.world_p.xz + vec2<f32>(tp.world_offset_x, tp.world_offset_z);
    let uv = world_xz / tp.metres_per_tile;
    // Grass tiles are olive-noise; a little extra chroma stops the sward
    // reading as dirt from a few hundred metres.
    let grass_lush = saturate_rgb(sample_albedo(grass_tex, uv, terrain_detail), 1.18);
    let grass_dry = saturate_rgb(sample_albedo(grass_dry_tex, uv * 1.07, terrain_detail), 1.06);
    let grass_moor = sample_albedo(grass_moor_tex, uv * 0.92, terrain_detail);
    // Vertex UV carries soil weights from the cover field: x = dry sward,
    // y = peat/duff. Remainder is lush. Empty UVs (Engine demos) stay lush.
    let dry_w = clamp(in.splat.x, 0.0, 1.0);
    let moor_w = clamp(in.splat.y, 0.0, 1.0);
    let lush_w = max(1.0 - dry_w - moor_w, 0.0);
    let grass = grass_lush * lush_w + grass_dry * dry_w + grass_moor * moor_w;
    let mud = sample_albedo(mud_tex, uv * 1.08, terrain_detail);
    let tundra = sample_albedo(tundra_tex, uv * 0.94, terrain_detail);
    let scree = sample_albedo(scree_tex, uv * 0.78, terrain_detail);
    let sand = sample_albedo(sand_tex, uv * 1.15, terrain_detail);
    let rock = sample_albedo(rock_tex, uv * 0.85, terrain_detail);

    let slope = 1.0 - clamp(n.y, 0.0, 1.0);
    // Wobble the slope threshold with the ground itself, so the rock line is a
    // ragged edge instead of a contour drawn around the hill.
    let rock_luma = dot(rock, vec3<f32>(0.333, 0.333, 0.333));
    let edge = (rock_luma - 0.35) * 0.22;
    let h = in.world_p.y - tp.sea_surface_z;
    // High ground bares at gentler slopes, so an upland is rock and snow rather
    // than the same grass as the valley. The snow line is the game's; when it
    // sits above any real terrain this mix is a no-op.
    let alpine = smoothstep(tp.snow_line_m * 0.55, tp.snow_line_m, h);
    let rock_lo = mix(tp.rock_slope_start, tp.rock_slope_start * 0.50, alpine);
    let rock_hi = mix(tp.rock_slope_end, max(rock_lo + 0.08, tp.rock_slope_end * 0.72), alpine);
    let rock_w = smoothstep(rock_lo, rock_hi, slope + edge);
    let sand_w = (1.0 - smoothstep(0.0, tp.sand_height_band, h)) * (1.0 - rock_w);
    let grass_w = max(1.0 - rock_w - sand_w, 0.0);
    let moisture = clamp(1.0 - h / 42.0, 0.0, 1.0);
    let mud_w = smoothstep(0.28, 0.92, moisture) * (1.0 - smoothstep(0.16, 0.42, slope)) * (1.0 - rock_w);
    let cold = smoothstep(tp.snow_line_m * 0.28, tp.snow_line_m * 0.82, h);
    let tundra_w = cold * (1.0 - rock_w) * (1.0 - sand_w) * (1.0 - mud_w * 0.65);
    let scree_w = smoothstep(0.32, 0.78, slope) * (0.24 + 0.76 * cold) * (1.0 - sand_w);
    let base_sum = max(grass_w + sand_w + rock_w + mud_w + tundra_w + scree_w, 0.0001);
    let grass_n = grass_w / base_sum;
    let sand_n = sand_w / base_sum;
    let rock_n = rock_w / base_sum;
    let mud_n = mud_w / base_sum;
    let tundra_n = tundra_w / base_sum;
    let scree_n = scree_w / base_sum;

    var albedo = grass * grass_n + sand * sand_n + rock * rock_n + mud * mud_n + tundra * tundra_n + scree * scree_n;
    // A derivative-gated procedural modulation adds readable close-range
    // structure without letting high-frequency noise shimmer at distance.
    let uv_dx = dpdx(uv);
    let uv_dy = dpdy(uv);
    let footprint = max(length(uv_dx), length(uv_dy));
    let fine_lod = terrain_detail * (1.0 - smoothstep(0.012, 0.075, footprint));
    let medium = terrain_value(uv * 5.0) * 2.0 - 1.0;
    let fine = terrain_value(uv * 31.0) * 2.0 - 1.0;
    let detail = medium * 0.035 * terrain_detail + fine * 0.018 * fine_lod;
    albedo *= 1.0 + detail;
    // River / lake bed. Alpha says so outright: a caller that wants a dark
    // forest floor and a caller that wants a streambed cannot be told apart by
    // how brown their vertex colour is, and guessing gave the darker of the two
    // a bed it never asked for.
    let bed_w = clamp(1.0 - in.color.a, 0.0, 1.0);
    let mud_bed = sand * vec3<f32>(0.42, 0.34, 0.26) + rock * vec3<f32>(0.18, 0.14, 0.12);
    albedo = mix(albedo, mud_bed, bed_w);
    // Mild vertex-color tint (biome / slope authoring) — skip on beds, and
    // never on snow: multiplying grey rock into the cap is what made it ash.
    albedo = mix(albedo, albedo * in.color.rgb, tp.tint_strength * (1.0 - bed_w));

    let l = sun_from(in.world_p);
    let ndl = max(dot(n, l), 0.0);
    let wrap = ndl * 0.65 + 0.35;
    // Shade is sky, not mud. A north slope of grass or snow has to stay the
    // colour it is, just dimmer.
    var vis = 1.0;
    if view_distance < 260.0 {
        vis = sun_visibility(in.world_p, n, u.eye);
    }
    // Rough, non-metal ground: the sky dome supplies the shade colour.
    var lit = shade_surface(albedo, n, in.world_p, 0.92, 0.0, vis, wrap * wrap, in.clip.xy);

    // Snow is its own material. Mixing a grey into dark rock and lighting the
    // result as dirt is why caps read as ash; light a bright, sky-filled
    // surface and composite that.
    let shade = 1.0 - ndl;
    let line = mix(tp.snow_line_m + 160.0, tp.snow_line_m - 240.0, shade);
    var snow_w = smoothstep(line, tp.snow_full_m, h);
    let cling = 1.0 - smoothstep(tp.snow_slope_start, tp.snow_slope_end, slope);
    snow_w = snow_w * cling + snow_w * snow_w * 0.22 * (1.0 - cling);
    snow_w *= 0.82 + 0.28 * (rock_luma - 0.28);
    snow_w = clamp(snow_w, 0.0, 1.0) * (1.0 - bed_w);
    let view = to_eye_from(in.world_p);
    let half_v = (l + view) * inverseSqrt(max(dot(l + view, l + view), 1e-12));
    let sparkle = pow(max(dot(n, half_v), 0.0), 48.0) * (0.12 + 0.28 * rock_luma);
    let snow_sky = mix(vec3<f32>(0.70, 0.80, 0.96), vec3<f32>(1.04, 1.04, 1.06), ndl);
    let snow_light = u.ambient * 1.2 * snow_sky + wrap * (1.0 - u.ambient * 0.45) * u.light_color * vis;
    let snow_lit = vec3<f32>(0.93, 0.96, 0.99) * snow_light + sparkle * u.light_color * vis;
    lit = mix(lit, snow_lit, snow_w);
    // A lantern at night should pool on the ground underfoot.
    lit += albedo * torch_light(in.world_p, n);

    return vec4<f32>(hdr_safe(haze(lit, in.world_p)), 1.0);
}
"#;

#[derive(Clone)]
pub struct GpuTexture {
    pub view: wgpu::TextureView,
    pub texture: wgpu::Texture,
    pub width: u32,
    pub height: u32,
}

pub struct GpuTerrainMaterial {
    pub bind_group: wgpu::BindGroup,
    /// Kept alive for the bind-group uniform binding, and rewritten on rebase.
    pub params_buf: wgpu::Buffer,
    pub desc: TerrainMaterialDesc,
}

impl GpuTerrainMaterial {
    /// Re-derive the texture phase after the render origin moved.
    pub fn write_origin(&self, queue: &wgpu::Queue, origin: RenderOrigin) {
        let params = TerrainParams::from_desc(&self.desc, origin);
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
    }
}

pub struct TerrainPipelines {
    pub opaque: wgpu::RenderPipeline,
    pub opaque_portal: wgpu::RenderPipeline,
    /// Depth-only twin of `opaque` for the depth prepass.
    pub depth_prepass: wgpu::RenderPipeline,
    pub mat_bind_layout: wgpu::BindGroupLayout,
    pub sampler: wgpu::Sampler,
}

pub fn create_terrain_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    scene_bind_layout: &wgpu::BindGroupLayout,
) -> TerrainPipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("terrain-lit-shader"),
        source: wgpu::ShaderSource::Wgsl(
            format!("{}{SHADER}", super::pipeline::scene_shader_prefix()).into(),
        ),
    });

    let mat_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("terrain-mat-layout"),
        entries: &[
            tex_entry(0),
            tex_entry(1),
            tex_entry(2),
            tex_entry(3),
            tex_entry(4),
            tex_entry(5),
            tex_entry(6),
            tex_entry(7),
            kit::sampler(
                8,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::SamplerBindingType::Filtering,
            ),
            kit::uniform(9, wgpu::ShaderStages::FRAGMENT),
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("terrain-pipeline-layout"),
        bind_group_layouts: &[scene_bind_layout, &mat_bind_layout],
        push_constant_ranges: &[],
    });

    let make = |label: &str, depth_stencil: wgpu::DepthStencilState, shaded: bool| {
        let color_targets = [Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[
                    GpuVertex::LAYOUT,
                    InstanceRaw::LAYOUT,
                    GpuVertex::EXTRA_LAYOUT,
                ],
                compilation_options: Default::default(),
            },
            fragment: shaded.then(|| wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &color_targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil),
            multisample: super::stencil::scene_multisample(false),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };

    let opaque = make(
        "terrain-opaque",
        super::stencil::scene_depth_stencil_unmasked(),
        true,
    );
    let opaque_portal = make(
        "terrain-opaque-portal",
        super::stencil::scene_depth_stencil_masked(),
        true,
    );
    let depth_prepass = make(
        "terrain-depth-prepass",
        super::stencil::scene_depth_stencil_unmasked(),
        false,
    );

    let sampler = kit::linear_sampler(device, "terrain-sampler", wgpu::AddressMode::Repeat, 1);

    TerrainPipelines {
        opaque,
        opaque_portal,
        depth_prepass,
        mat_bind_layout,
        sampler,
    }
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    kit::texture(
        binding,
        wgpu::ShaderStages::FRAGMENT,
        wgpu::TextureViewDimension::D2,
    )
}

/// The smaller copies of a picture whose full size was just written, if it has any.
pub fn shrink_live(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) {
    if let Some(gen) = super::mipgen::get(device).filter(|_| texture.mip_level_count() > 1) {
        gen.generate(device, queue, texture, super::material::MapKind::Color);
    }
}

/// Upload an RGBA texture. `live`: the game rewrites it (`World::update_texture_rgba`), so it keeps
/// its raw texels and gets smaller copies. Any other is stored as BC7 where the GPU can.
pub fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: &[u8],
    live: bool,
) -> GpuTexture {
    assert_eq!(rgba.len(), (width * height * 4) as usize);
    // A picture the game keeps repainting is made smaller anew each time, so
    // that its lettering does not crawl when it is seen from afar.
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    let (levels, usage) = if live && super::mipgen::get(device).is_some() {
        let levels = width.max(height).ilog2() + 1;
        (
            levels,
            usage | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        )
    } else {
        (1, usage)
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain-albedo"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage,
        // The BC7 encoder reads the raw bytes.
        view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    shrink_live(device, queue, &texture);
    // Stored as BC7 where the GPU can: a quarter of the memory.
    let texture = super::mipgen::get(device)
        .filter(|_| !live)
        .and_then(|gen| {
            gen.bc7.as_ref().and_then(|bc| {
                bc.compress(device, queue, &texture, super::material::MapKind::Color)
            })
        })
        .unwrap_or(texture);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    GpuTexture {
        view,
        texture,
        width,
        height,
    }
}

pub fn build_terrain_material(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    // Lush, dry, moor, mud, tundra, scree, sand, rock albedo in that order.
    layers: [&GpuTexture; 8],
    desc: &TerrainMaterialDesc,
    origin: RenderOrigin,
) -> GpuTerrainMaterial {
    let [grass, grass_dry, grass_moor, mud, tundra, scree, sand, rock] = layers;
    let params = TerrainParams::from_desc(desc, origin);
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("terrain-mat-bind"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&grass.view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&grass_dry.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&grass_moor.view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&mud.view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&tundra.view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&scree.view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&sand.view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&rock.view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: params_buf.as_entire_binding(),
            },
        ],
    });
    GpuTerrainMaterial {
        bind_group,
        params_buf,
        desc: desc.clone(),
    }
}
