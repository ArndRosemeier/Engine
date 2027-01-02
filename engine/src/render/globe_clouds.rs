//! A planet's clouds over the finished scene ([`crate::globe`]): marched at
//! half the picture's width and height up to what stands there, then laid
//! over it, each pixel taking the clouds of neighbours as far away as it is.

use super::cloud_shadow::MAP_FORMAT;
use super::gpu_kit as kit;

const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

struct Targets {
    of: (wgpu::Texture, u32, u32),
    light: wgpu::TextureView,
    depth: wgpu::TextureView,
    /// The scene's depth with nothing beside it, and with both halves.
    march: wgpu::BindGroup,
    over: wgpu::BindGroup,
}

pub(super) struct CloudPasses {
    layout: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    over: wgpu::RenderPipeline,
    /// Their shadows, into the map that everything lit reads.
    shadow: wgpu::RenderPipeline,
    blank: wgpu::TextureView,
    /// By the depth they stand before: the main view's and a camera feed's.
    targets: Vec<Targets>,
}

fn target(
    device: &wgpu::Device,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("globe-clouds-half"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl CloudPasses {
    pub fn new(
        device: &wgpu::Device,
        scene: wgpu::TextureFormat,
        globe: &wgpu::BindGroupLayout,
        multisampled: bool,
    ) -> Self {
        let seen = wgpu::ShaderStages::FRAGMENT;
        let flat = wgpu::TextureViewDimension::D2;
        let raw = wgpu::TextureSampleType::Float { filterable: false };
        let mut depth = kit::texture_of(0, seen, wgpu::TextureSampleType::Depth, flat);
        if let wgpu::BindingType::Texture {
            multisampled: many, ..
        } = &mut depth.ty
        {
            *many = multisampled;
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globe-clouds-layout"),
            entries: &[
                depth,
                kit::texture_of(1, seen, raw, flat),
                kit::texture_of(2, seen, raw, flat),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("globe-clouds-shader"),
            source: wgpu::ShaderSource::Wgsl(super::globe_gpu::shader(multisampled).into()),
        });
        let both = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("globe-clouds-pipeline-layout"),
            bind_group_layouts: &[globe, &layout],
            push_constant_ranges: &[],
        });
        let alone = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("globe-cloud-shadow-layout"),
            bind_group_layouts: &[globe],
            push_constant_ranges: &[],
        });
        let pipeline =
            |both: &wgpu::PipelineLayout, fs: &str, targets: &[Option<wgpu::ColorTargetState>]| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(fs),
                    layout: Some(both),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_sky"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(fs),
                        targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview: None,
                    cache: crate::render::pipeline_cache::get(device).as_ref(),
                })
            };
        let to = |format, blend| {
            Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let laid = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        Self {
            march: pipeline(&both, "fs_clouds", &[to(LIGHT, None), to(DEPTH, None)]),
            over: pipeline(&both, "fs_clouds_over", &[to(scene, laid)]),
            shadow: pipeline(&alone, "fs_cloud_shadow", &[to(MAP_FORMAT, None)]),
            blank: target(device, (1, 1), LIGHT),
            layout,
            targets: Vec::new(),
        }
    }

    fn targets(&mut self, device: &wgpu::Device, depth: &wgpu::Texture) -> &Targets {
        let size = (depth.width(), depth.height());
        let same = |t: &Targets| t.of.0 == *depth && (t.of.1, t.of.2) == size;
        if !self.targets.iter().any(same) {
            if self.targets.len() > 1 {
                self.targets.remove(0);
            }
            let half = (size.0.div_ceil(2).max(1), size.1.div_ceil(2).max(1));
            let scene = depth.create_view(&wgpu::TextureViewDescriptor {
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            });
            let (light, held) = (target(device, half, LIGHT), target(device, half, DEPTH));
            let bind = |a: &wgpu::TextureView, b: &wgpu::TextureView| {
                let view = wgpu::BindingResource::TextureView;
                let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("globe-clouds-bind"),
                    layout: &self.layout,
                    entries: &[entry(0, view(&scene)), entry(1, view(a)), entry(2, view(b))],
                })
            };
            self.targets.push(Targets {
                march: bind(&self.blank, &self.blank),
                over: bind(&light, &held),
                of: (depth.clone(), size.0, size.1),
                light,
                depth: held,
            });
        }
        self.targets.iter().find(|t| same(t)).expect("just made")
    }

    /// The whole map of their shadows.
    pub fn encode_shadow(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        globe: &wgpu::BindGroup,
        map: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("globe-cloud-shadow"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: map,
                resolve_target: None,
                ops: wgpu::Operations::default(),
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(0, globe, &[]);
        pass.draw(0..3, 0..1);
    }

    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        globe: &wgpu::BindGroup,
        scene: &wgpu::TextureView,
        depth: &wgpu::Texture,
    ) {
        self.targets(device, depth);
        let same = |t: &&Targets| t.of.0 == *depth;
        let t = self.targets.iter().find(same).expect("just made");
        let onto = |view, load| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        let passes = [
            (
                &self.march,
                &t.march,
                vec![onto(&t.light, clear), onto(&t.depth, clear)],
            ),
            (&self.over, &t.over, vec![onto(scene, wgpu::LoadOp::Load)]),
        ];
        for (pipeline, bind, attachments) in passes {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("globe-clouds"),
                color_attachments: &attachments,
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, globe, &[]);
            pass.set_bind_group(1, bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
