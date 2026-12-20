//! Stencil-masked portal passes: depth write, stencil incr/decr, depth clear.

use super::pipeline::scene_shader_prefix;
use super::stencil::{
    depth_clear_depth_stencil, opening_depth_back_depth_stencil, portal_depth_write_depth_stencil,
    stand_in_depth_stencil, stencil_decr_depth_stencil, stencil_decr_keep_depth_depth_stencil,
    stencil_incr_depth_stencil,
};
use crate::mesh::{GpuVertex, InstanceRaw};

pub struct PortalGpu {
    #[expect(dead_code)]
    pub depth_write: wgpu::RenderPipeline,
    pub stencil_incr: wgpu::RenderPipeline,
    pub stencil_decr: wgpu::RenderPipeline,
    /// [`Self::stencil_decr`] keeping the far side's depth (a screen view).
    pub stencil_decr_keep_depth: wgpu::RenderPipeline,
    /// The opening's depth written back, nothing else (a screen view, after
    /// its effects).
    pub depth_back: wgpu::RenderPipeline,
    pub depth_clear: wgpu::RenderPipeline,
    /// The opening's own colour where its far side is not drawn.
    pub stand_in: wgpu::RenderPipeline,
}

/// An opening whose points have alpha below 1 marks only part of its pixels,
/// in a pattern that moves every frame: TAA blends the far side with what is
/// behind the opening, so a rift is see-through (`Mesh::opening_opacity`).
/// The stencil marked here is unmarked by the same pattern in the same frame.
/// The stand-in (the opening's own colour where its far side is not drawn,
/// see `World::set_portal_view_distance`) covers the same pixels, blended
/// over the far side by `1 - u.sky_side.w`: `sky_side.w` is the share of
/// the far side shown (1 but in a doorway's own slots), so the view fades
/// smoothly into the opening's colour with distance.
const MESH_FS: &str = r#"
// Interleaved gradient noise, shifted each frame.
fn opening_dither(xy: vec2<f32>) -> f32 {
    let frame = floor(u.time * 60.0);
    let p = xy + vec2<f32>(5.588238, 5.588238) * (frame % 64.0);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn fs_main(in: VsOut) {
    if (in.opacity < 0.999) {
        if (opening_dither(in.clip.xy) >= in.opacity) {
            discard;
        }
    }
}

@fragment
fn fs_stand_in(in: VsOut) -> @location(0) vec4<f32> {
    if (in.opacity < 0.999) {
        if (opening_dither(in.clip.xy) >= in.opacity) {
            discard;
        }
    }
    let cover = 1.0 - clamp(u.sky_side.w, 0.0, 1.0);
    return vec4<f32>(air_perspective(in.color, in.world), cover);
}
"#;

const MESH_VS: &str = r#"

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
    @location(0) opacity: f32,
    @location(1) color: vec3<f32>,
    @location(2) world: vec3<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let model = instance_model(v.r0, v.r1, v.r2);
    let outward = normalize(model[2].xyz);
    let world = model * vec4<f32>(v.position, 1.0) + vec4<f32>(outward * STENCIL_NUDGE_M, 0.0);
    var out: VsOut;
    out.clip = u.view_proj * world;
    out.opacity = clamp(v.color.a, 0.0, 1.0);
    out.color = max(v.color.rgb, vec3<f32>(0.0));
    out.world = world.xyz;
    return out;
}
"#;

const DEPTH_CLEAR_FS: &str = r#"
@fragment
fn fs_main() {}
"#;

const DEPTH_CLEAR_WGSL: &str = r#"
struct VsOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  var out: VsOut;
  out.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
  return out;
}
"#;

impl PortalGpu {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        scene_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("portal-mesh-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    // Pull the opening slightly along its local +Z so coplanar
                    // floors do not block stencil marking with depth testing.
                    "{}const STENCIL_NUDGE_M: f32 = {:?};\n{MESH_VS}{MESH_FS}",
                    scene_shader_prefix(),
                    crate::portal::PORTAL_STENCIL_NUDGE_M
                )
                .into(),
            ),
        });
        let clear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("portal-depth-clear-shader"),
            source: wgpu::ShaderSource::Wgsl(format!("{DEPTH_CLEAR_WGSL}{DEPTH_CLEAR_FS}").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("portal-pass-layout"),
            bind_group_layouts: &[scene_layout],
            push_constant_ranges: &[],
        });
        let mesh_vertex = wgpu::VertexState {
            module: &mesh_shader,
            entry_point: Some("vs_main"),
            buffers: &[
                GpuVertex::LAYOUT,
                InstanceRaw::LAYOUT,
                GpuVertex::EXTRA_LAYOUT,
            ],
            compilation_options: Default::default(),
        };
        Self {
            depth_write: mesh_pipeline(
                device,
                &layout,
                &mesh_vertex,
                format,
                portal_depth_write_depth_stencil(),
                wgpu::ColorWrites::empty(),
                "portal-depth-write",
            ),
            stencil_incr: mesh_pipeline(
                device,
                &layout,
                &mesh_vertex,
                format,
                stencil_incr_depth_stencil(),
                wgpu::ColorWrites::empty(),
                "portal-stencil-incr",
            ),
            stencil_decr: mesh_pipeline(
                device,
                &layout,
                &mesh_vertex,
                format,
                stencil_decr_depth_stencil(),
                wgpu::ColorWrites::empty(),
                "portal-stencil-decr",
            ),
            stencil_decr_keep_depth: mesh_pipeline(
                device,
                &layout,
                &mesh_vertex,
                format,
                stencil_decr_keep_depth_depth_stencil(),
                wgpu::ColorWrites::empty(),
                "portal-stencil-decr-keep-depth",
            ),
            depth_back: mesh_pipeline(
                device,
                &layout,
                &mesh_vertex,
                format,
                opening_depth_back_depth_stencil(),
                wgpu::ColorWrites::empty(),
                "portal-depth-back",
            ),
            stand_in: mesh_pipeline_with(
                device,
                &layout,
                &mesh_vertex,
                format,
                stand_in_depth_stencil(),
                wgpu::ColorWrites::ALL,
                Some(STAND_IN_BLEND),
                "portal-stand-in",
                "fs_stand_in",
            ),
            depth_clear: clear_pipeline(
                device,
                &clear_shader,
                format,
                depth_clear_depth_stencil(),
                "portal-depth-clear",
            ),
        }
    }

    pub fn resize(&mut self) {}
}

fn mesh_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    vertex: &wgpu::VertexState,
    format: wgpu::TextureFormat,
    depth_stencil: wgpu::DepthStencilState,
    color_mask: wgpu::ColorWrites,
    label: &str,
) -> wgpu::RenderPipeline {
    mesh_pipeline_with(
        device,
        layout,
        vertex,
        format,
        depth_stencil,
        color_mask,
        None,
        label,
        "fs_main",
    )
}

/// The stand-in over the far side: its colour by its alpha (how much of
/// the view has faded), the target's alpha kept.
const STAND_IN_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

#[allow(clippy::too_many_arguments)]
fn mesh_pipeline_with(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    vertex: &wgpu::VertexState,
    format: wgpu::TextureFormat,
    depth_stencil: wgpu::DepthStencilState,
    color_mask: wgpu::ColorWrites,
    blend: Option<wgpu::BlendState>,
    label: &str,
    fragment: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: vertex.clone(),
        fragment: Some(wgpu::FragmentState {
            module: vertex.module,
            entry_point: Some(fragment),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: color_mask,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(depth_stencil),
        multisample: super::stencil::scene_multisample(false),
        multiview: None,
        cache: crate::render::pipeline_cache::get(device).as_ref(),
    })
}

fn clear_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    depth_stencil: wgpu::DepthStencilState,
    label: &str,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("portal-clear-layout"),
        bind_group_layouts: &[],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::empty(),
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(depth_stencil),
        multisample: super::stencil::scene_multisample(false),
        multiview: None,
        cache: crate::render::pipeline_cache::get(device).as_ref(),
    })
}
