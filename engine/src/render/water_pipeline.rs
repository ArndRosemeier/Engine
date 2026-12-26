//! Animated water pipeline — analytic waves over a world-XZ sheet.
//!
//! Water is drawn from the same flat sheet geometry the game builds for its
//! shoreline contour; everything that makes it read as water (travelling
//! ripples, sun glint, depth colour, shore foam) happens per pixel here. The
//! sheet carries its depth in vertex alpha, so a hand-deep margin stays clear
//! and a channel goes dark without a second geometry pass.

use crate::mesh::{GpuVertex, InstanceRaw};
use crate::render::gpu_kit as kit;
use crate::space::RenderOrigin;
use crate::texture::WaterMaterialDesc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WaterParams {
    pub shallow: [f32; 3],
    pub depth_scale_m: f32,
    pub deep: [f32; 3],
    pub wave_length_m: f32,
    pub wave_steepness: f32,
    pub wave_speed_m_s: f32,
    pub foam_width_m: f32,
    pub glint: f32,
    /// Render origin in world metres, so waves stay put across a rebase.
    pub world_offset_x: f32,
    pub world_offset_z: f32,
    pub tile_m: f32,
    pub _pad: f32,
}

impl WaterParams {
    pub fn from_desc(d: &WaterMaterialDesc, origin: RenderOrigin) -> Self {
        let shallow = d.shallow.to_vec3();
        let deep = d.deep.to_vec3();
        // Mutate only via WaterParams::from_desc. All wave vectors count
        // whole cycles across this tile, including the slow cross-currents.
        let tile_m = 32.0 * d.wave_length_m.max(0.5);
        let phase = origin.texture_phase(tile_m);
        Self {
            shallow: shallow.into(),
            depth_scale_m: d.depth_scale_m.max(0.05),
            deep: deep.into(),
            wave_length_m: d.wave_length_m.max(0.5),
            wave_steepness: d.wave_steepness.max(0.0),
            wave_speed_m_s: d.wave_speed_m_s,
            foam_width_m: d.foam_width_m.max(0.0),
            glint: d.glint.max(0.0),
            world_offset_x: phase[0],
            world_offset_z: phase[1],
            tile_m,
            _pad: 0.0,
        }
    }
}

const SHADER: &str = r#"
struct WaterParams {
    shallow: vec3<f32>,
    depth_scale_m: f32,
    deep: vec3<f32>,
    wave_length_m: f32,
    wave_steepness: f32,
    wave_speed_m_s: f32,
    foam_width_m: f32,
    glint: f32,
    world_offset_x: f32,
    world_offset_z: f32,
    tile_m: f32,
};

@group(1) @binding(0) var<uniform> wp: WaterParams;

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
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) seen_p: vec3<f32>, // from the eye (see pipeline.rs)
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let model = instance_model(v.r0, v.r1, v.r2);
    let world = model * vec4<f32>(v.position, 1.0);
    var out: VsOut;
    out.clip = on_screen(world);
    out.color = v.color;
    out.seen_p = world.xyz - u.eye;
    return out;
}

// All frequencies are integer pairs in tile space, so both axes wrap
// continuously. Bending the phase keeps crests from crossing a whole pool
// in ruler-straight lines. The shortest waves settle first at grazing angles.
fn ripple(p: vec2<f32>, cycles: vec2<f32>, t: f32, footprint: f32) -> vec2<f32> {
    let k = length(cycles);
    let visible = 1.0 - smoothstep(0.20, 0.55, footprint * k);
    return cycles * (cos(dot(p, cycles) + t * k) * visible / k);
}

fn water_normal(xz: vec2<f32>, fade: f32, height: f32, fall: f32) -> vec3<f32> {
    let tile = xz / wp.tile_m;
    let footprint = max(length(dpdx(tile)), length(dpdy(tile)));
    let tau = 6.28318530718;
    let p = tau * fract(tile);
    let t = tau * u.time * wp.wave_speed_m_s / wp.tile_m;
    let eddy = sin(vec2<f32>(dot(p, vec2<f32>(7, -5)), dot(p, vec2<f32>(4, 9))) + t * vec2<f32>(5, -6));
    let curl = sin(vec2<f32>(dot(p, vec2<f32>(-14, 17)), dot(p, vec2<f32>(21, 11))) + eddy.yx + t * vec2<f32>(13, 9));
    let q = p + eddy * 0.080 + curl * 0.029;
    var g = ripple(q, vec2<f32>(27, 16), t, footprint);
    g += ripple(q, vec2<f32>(-21, 46), t * 1.27, footprint) * 0.91;
    g += ripple(q, vec2<f32>(27, -82), t * 1.63, footprint) * 0.84;
    g += ripple(q, vec2<f32>(-163, -40), t * 2.20, footprint) * 0.65;
    // At a spill the horizontal coordinates barely change. Carry flecks
    // down the sheet in height space instead of freezing a reflection on it.
    let stream = height * tau / wp.wave_length_m + t * 256.0;
    let streak = sin(vec2<f32>(dot(q, vec2<f32>(71, -48)), dot(q, vec2<f32>(89, 61))) + stream * vec2<f32>(0.62, 1.03));
    g = mix(g, streak * 1.8, fall) * (wp.wave_steepness * 0.28 * fade);
    return normalize(vec3<f32>(-g.x, 1.0, -g.y));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let world_p = in.seen_p + u.eye;
    let world_xz = world_p.xz + vec2<f32>(wp.world_offset_x, wp.world_offset_z);
    let view_v = -in.seen_p;
    let dist = length(view_v);
    let view = view_v / max(dist, 0.001);

    // Ripples that are finer than a pixel only alias, so let them settle with
    // distance instead of sparkling.
    let fade = clamp(1.0 - dist / 420.0, 0.12, 1.0);
    let area = cross(dpdx(in.seen_p), dpdy(in.seen_p));
    let slope = length(area.xz) / max(length(area), 1e-12);
    let fall = smoothstep(0.12, 0.78, slope);
    let n = water_normal(world_xz, fade, world_p.y, fall);

    let depth_m = clamp(in.color.a, 0.0, 1.0) * wp.depth_scale_m;
    let deepness = smoothstep(0.0, wp.depth_scale_m * 0.55, depth_m);
    var body = mix(wp.shallow, wp.deep, deepness);
    // The sheet's own tint (river / lake / ocean authoring) nudges the hue.
    body = mix(body, body * (0.55 + in.color.rgb), 0.35);

    let l = normalize(u.light_dir);
    let ndl = max(dot(n, l), 0.0);
    // Sky and sun share one budget, as on land, or water lit from both ends up
    // brighter than the sand beside it.
    let vis = sun_visibility(world_p, n, u.eye);
    var diffuse = u.ambient + (0.35 + 0.65 * ndl) * (1.0 - u.ambient) * u.light_color * vis;
    // The lantern reaches water too: wading a stream at night should show it.
    diffuse += torch_light(world_p, n);

    // Sky reflection at grazing angles is what makes flat water read as water.
    // Capped well below a mirror: with no reflection buffer, a full fresnel
    // turns the far half of a lake into flat sky.
    let fresnel = pow(max(1.0 - max(dot(n, view), 0.0), 0.0), 4.0);
    let sky = vec3<f32>(0.26, 0.44, 0.72);
    var color = mix(body * diffuse, sky, clamp(fresnel * 0.45, 0.0, 0.38));

    let half_v = (l + view) * inverseSqrt(max(dot(l + view, l + view), 1e-12));
    let glint = pow(max(dot(n, half_v), 0.0), 220.0) * wp.glint;
    color += u.light_color * glint * vis;

    // Foam where the bed comes up to meet the sheet, torn along the wave tilt
    // so the shoreline is a moving edge rather than a painted band.
    let shore = 1.0 - smoothstep(0.0, max(wp.foam_width_m, 0.001), depth_m);
    let tilt = smoothstep(0.02, 0.16, 1.0 - n.y);
    let froth = fall * 0.52 * smoothstep(0.007, 0.021, 1.0 - n.y);
    let foam = clamp(shore * shore * (0.35 + 0.75 * tilt) + froth, 0.0, 1.0);
    color = mix(color, vec3<f32>(0.90, 0.94, 0.96), foam);

    // Even a hand's depth of water carries its own colour; fully clear shallows
    // leave nothing but wet sand with a sheen on it.
    var alpha = mix(0.55, 0.96, deepness);
    alpha = max(alpha, foam * 0.85);
    alpha = clamp(alpha + fresnel * 0.20, 0.0, 1.0);
    // Distant sea has to close up as well as pale out, or the haze shows the
    // land through a sheet that should already be sky.
    let air = haze(color, world_p);
    alpha = mix(alpha, 1.0, clamp(length(air - color) * 2.0, 0.0, 1.0));
    return vec4<f32>(air, alpha);
}
"#;

pub struct GpuWaterMaterial {
    pub bind_group: wgpu::BindGroup,
    pub params_buf: wgpu::Buffer,
    pub desc: WaterMaterialDesc,
}

impl GpuWaterMaterial {
    pub fn write_origin(&self, queue: &wgpu::Queue, origin: RenderOrigin) {
        let params = WaterParams::from_desc(&self.desc, origin);
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
    }
}

pub struct WaterPipelines {
    pub blend: wgpu::RenderPipeline,
    pub blend_portal: wgpu::RenderPipeline,
    pub mat_bind_layout: wgpu::BindGroupLayout,
}

pub fn create_water_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    scene_bind_layout: &wgpu::BindGroupLayout,
) -> WaterPipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water-shader"),
        source: wgpu::ShaderSource::Wgsl(
            format!("{}{SHADER}", super::pipeline::scene_shader_prefix()).into(),
        ),
    });

    let mat_bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("water-mat-layout"),
        entries: &[kit::uniform(0, wgpu::ShaderStages::FRAGMENT)],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("water-pipeline-layout"),
        bind_group_layouts: &[scene_bind_layout, &mat_bind_layout],
        push_constant_ranges: &[],
    });

    let make = |label: &str, depth_stencil: wgpu::DepthStencilState| {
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
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                // Readable from below, e.g. standing in a river.
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_stencil),
            multisample: super::stencil::scene_multisample(false),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };

    let blend = make(
        "water-blend",
        super::stencil::scene_depth_stencil_unmasked_write(false),
    );
    let blend_portal = make(
        "water-blend-portal",
        super::stencil::scene_depth_stencil_masked_write(false),
    );

    WaterPipelines {
        blend,
        blend_portal,
        mat_bind_layout,
    }
}

pub fn build_water_material(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    desc: &WaterMaterialDesc,
    origin: RenderOrigin,
) -> GpuWaterMaterial {
    let params = WaterParams::from_desc(desc, origin);
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("water-params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("water-mat-bind"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: params_buf.as_entire_binding(),
        }],
    });
    GpuWaterMaterial {
        bind_group,
        params_buf,
        desc: desc.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::GlobalXZ;

    // Over budget: 10 to 15 ms; a shader that does not build stops every game that draws with it.
    #[test]
    fn analytic_water_wraps_on_the_spectrum_tile_and_validates() {
        let desc = WaterMaterialDesc {
            wave_length_m: 0.57,
            ..Default::default()
        };
        let origin = RenderOrigin::new(GlobalXZ::new(-893.0, 2107.0).unwrap());
        let params = WaterParams::from_desc(&desc, origin);
        // A rebase must preserve phase for off-axis waves too.
        for (shift, offset) in [
            (-893.0_f32, params.world_offset_x),
            (2107.0, params.world_offset_z),
        ] {
            let tiles = (shift - offset) / params.tile_m;
            assert!((tiles - tiles.round()).abs() < 0.00002);
        }
        assert_eq!(params.tile_m, 32.0 * params.wave_length_m);
        crate::render::assert_valid_wgsl(&format!(
            "{}{SHADER}",
            super::super::pipeline::scene_shader_prefix()
        ));
    }
}
