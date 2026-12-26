//! An offscreen depth/colour check, sharing the real pre-skinned streams,
//! transform, albedo sampler, alpha test and reversed depth comparison.
//! Lighting is deliberately flat so the colour identifies the nearest layer.
use super::*;
use crate::mesh::AlbedoMap;
use crate::render::{material, DEPTH_CLEAR, DEPTH_COMPARE};

const SIZE: u32 = 64;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const EXTENT: wgpu::Extent3d = wgpu::Extent3d {
    width: SIZE,
    height: SIZE,
    depth_or_array_layers: 1,
};

#[test]
#[ignore = "full"]
fn skinned_cutouts_keep_their_coverage_over_an_opaque_surface() {
    let adapter = pollster::block_on(wgpu::Instance::default().request_adapter(
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        },
    ))
    .expect("GPU adapter");
    eprintln!("Testing on {:?}", adapter.get_info());
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    for samples in [1, 4] {
        // The red wisp (40%) and the darker crossing one (30%) are
        // both in front of green. A depth-writing fringe loses the latter.
        for prepass in [false, true] {
            let rgba = draw(&device, &queue, samples, 0, prepass, true);
            let at = |x: usize| &rgba[(32 * 64 + x) * 4..][..3];
            assert_eq!(at(3), [0, 255, 0], "clear texels pass through");
            assert_eq!(at(12), [255, 0, 0], "opaque lock owns depth");
            assert!(
                at(21)[0].abs_diff(102) <= 1 && at(21)[1].abs_diff(153) <= 1,
                "{:?}",
                at(21)
            );
            assert!(
                at(32)[1].abs_diff(107) <= 2,
                "both fringes blend: {:?}",
                at(32)
            );
            assert!(rgba.chunks_exact(4).all(|p| p[2] == 0));
        }
        for frame in [0, 1] {
            let reference = draw(&device, &queue, samples, frame, false, false);
            let actual = draw(&device, &queue, samples, frame, true, false);
            let visible = reference.chunks_exact(4).filter(|p| p[0] > 0).count();
            assert!(visible > 200 && visible < 3000, "{visible} ribbon pixels");
            let mismatch = actual
                .chunks_exact(4)
                .zip(reference.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            eprintln!("{samples}x frame {frame}: {visible} covered, {mismatch} different");
            assert_eq!(mismatch, 0, "{samples}x frame {frame}");
            assert!(
                actual.chunks_exact(4).all(|p| p[2] == 0),
                "blue clear or invisible card leaked through"
            );
        }
    }
}

fn draw(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    samples: u32,
    frame: u32,
    prepass: bool,
    strands: bool,
) -> Vec<u8> {
    let src = format!(
        r#"
        const SKIN_ALPHA_DITHER: bool = {};
        struct Camera {{ view_proj: mat4x4<f32>, dither_frame: f32, eye: vec3<f32>, }};
        const u = Camera(mat4x4<f32>(
            vec4f(1,0,0,0), vec4f(0,1,0,0), vec4f(0,0,1,0), vec4f(0,0,0,1)), {frame}.0, vec3f(0));
        fn safe_normal(n: vec3f) -> vec3f {{ return normalize(n); }}
        fn on_screen(world: vec4f) -> vec4f {{ return u.view_proj * world; }}
        {SKIN_SURFACE}
        @fragment
        fn flat_color(v: VsOut) -> @location(0) vec4f {{
            let c = skin_texel(v.uv, dpdx(v.uv), dpdy(v.uv), v.color.a, v.clip.xy, {strands}, false);
            return vec4f(c.rgb * v.color.rgb, c.a);
        }}
        @fragment
        fn wisp(v: VsOut) -> @location(0) vec4f {{
            let c = skin_texel(v.uv, dpdx(v.uv), dpdy(v.uv), v.color.a, v.clip.xy, true, true);
            return vec4f(c.rgb * v.color.rgb, c.a);
        }}
    "#,
        samples == 1
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = |depth: bool, write: bool, fringe: bool| {
        let targets = [Some(wgpu::ColorTargetState {
            format: FORMAT,
            blend: fringe.then_some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(if depth { "vs_depth_solid" } else { "vs_main" }),
                buffers: if depth {
                    &[DeformedVertex::POS_LAYOUT, SkinnedInstanceRaw::CUR_LAYOUT]
                } else {
                    &[
                        DeformedVertex::LAYOUT,
                        StaticSkinnedVertex::SHADED_LAYOUT,
                        SkinnedInstanceRaw::MOTION_LAYOUT,
                        DeformedVertex::THEN_LAYOUT,
                    ]
                },
                compilation_options: Default::default(),
            },
            fragment: (!depth).then_some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if fringe { "wisp" } else { "flat_color" }),
                targets: &targets,
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: write,
                depth_compare: DEPTH_COMPARE,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: samples > 1 && !depth && !fringe,
            },
            multiview: None,
            cache: None,
        })
    };
    let texture = |format, count| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: EXTENT,
            mip_level_count: 1,
            sample_count: count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let color = texture(FORMAT, 1);
    let view = color.create_view(&Default::default());
    let ms = (samples > 1).then(|| texture(FORMAT, samples).create_view(&Default::default()));
    let depth =
        texture(wgpu::TextureFormat::Depth32Float, samples).create_view(&Default::default());
    let sampler = material::material_sampler(device);
    // A repeating alpha ribbon. At 48 repeats on a 64-pixel surface, the
    // stripe is subpixel and samples from the mip chain.
    let map = AlbedoMap {
        width: 8,
        height: 8,
        rgba: (0..64)
            .flat_map(|i| [255, 255, 255, if i % 8 < 6 { 255 } else { 0 }])
            .collect::<Vec<_>>()
            .into(),
    };
    let albedo = material::upload_map(device, queue, &map, material::MapKind::Color)
        .create_view(&Default::default());
    let mut positions = Vec::new();
    let mut vertices = Vec::new();
    // Front to back: invisible card, moving thin red hair ribbon, darker
    // crossing lock, then a green opaque surface. Clear colour is blue.
    let layers = if strands {
        [
            (0.9, -1.0, 1.0, [0.0, 0.0, 1.0, 0.01], 0.0),
            (0.8, -0.75, -0.5, [1.0, 0.0, 0.0, 0.6], 0.0),
            (0.7, -0.75, 0.25, [1., 0., 0., 0.4], 0.),
            (0.6, -0.25, 0.75, [0.5, 0., 0., 0.3], 0.),
            (0.2, -1.0, 1.0, [0.0, 1.0, 0.0, 1.0], 0.0),
        ]
        .as_slice()
    } else {
        [
            (0.9, -1.0, 1.0, [0.0, 0.0, 1.0, 0.0], 1.0),
            (0.8, -0.75, 0.25, [1.0, 0.0, 0.0, 0.8], 48.0),
            (0.6, -0.25, 0.75, [0.5, 0.0, 0.0, 0.6], 4.0),
            (0.2, -1.0, 1.0, [0.0, 1.0, 0.0, 1.0], 0.0),
        ]
        .as_slice()
    };
    for &(z, x0, x1, color, repeats) in layers {
        for (x, y) in [(0., 0.), (1., 0.), (0., 1.), (1., 0.), (1., 1.), (0., 1.)] {
            let shift = if z > 0.5 {
                frame as f32 * y * 0.17
            } else {
                0.0
            };
            positions.push(DeformedVertex {
                position: [x0 + x * (x1 - x0) + shift, y * 2.0 - 1.0, z],
                normal: pack_normal([0., 0., 1.]),
            });
            vertices.push(StaticSkinnedVertex {
                color: crate::mesh::half4(color),
                uv: [0.25 + x * repeats, y],
                bind_pos: [0.; 3],
            });
        }
    }
    let buf = |contents| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::VERTEX,
        })
    };
    let pos = buf(bytemuck::cast_slice(&positions));
    let attrs = buf(bytemuck::cast_slice(&vertices));
    let inst = buf(bytemuck::bytes_of(&SkinnedInstanceRaw::new(
        Mat4::IDENTITY,
        Mat4::IDENTITY,
    )));
    let mut enc = device.create_command_encoder(&Default::default());
    for depth_only in [true, false] {
        if depth_only && !prepass {
            continue;
        }
        let attachment = [Some(wgpu::RenderPassColorAttachment {
            view: ms.as_ref().unwrap_or(&view),
            resolve_target: ms.as_ref().map(|_| &view),
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                store: wgpu::StoreOp::Store,
            },
        })];
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: if depth_only { &[] } else { &attachment },
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: if !prepass || depth_only {
                        wgpu::LoadOp::Clear(DEPTH_CLEAR)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_vertex_buffer(0, pos.slice(..));
        let end = positions.len() as u32;
        for (solid, fringe, range) in [
            (false, false, 0..end - 6),
            (true, false, end - 6..end),
            (false, true, 0..end - 6),
        ] {
            if fringe && !strands {
                continue;
            }
            let covered = prepassed(solid, prepass);
            if depth_only {
                if covered {
                    pass.set_pipeline(&pipeline(true, true, false));
                    pass.set_vertex_buffer(1, inst.slice(..));
                    pass.draw(range, 0..1);
                }
                continue;
            }
            let pipe = pipeline(false, !covered && !fringe, fringe);
            let empty = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[],
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&albedo),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &empty, &[]);
            pass.set_bind_group(1, &bind, &[]);
            pass.set_vertex_buffer(1, attrs.slice(..));
            pass.set_vertex_buffer(2, inst.slice(..));
            pass.set_vertex_buffer(3, pos.slice(..));
            pass.draw(range, 0..1);
        }
    }
    queue.submit(Some(enc.finish()));
    crate::render::mipgen::tests::read_level(device, queue, &color, 0, SIZE, SIZE)
}
