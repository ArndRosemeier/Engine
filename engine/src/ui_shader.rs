//! One procedural rectangle in the existing egui pass, including the
//! independent loading screen. A shader owns its pipelines, never a global
//! cache. Multiple paints can be in flight with different uniforms.
use crate::render::gpu_kit as kit;
use crate::{EngineError, EngineResult};
use egui_wgpu::{Callback, CallbackResources, CallbackTrait, ScreenDescriptor};
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) fn renderer(device: &wgpu::Device, format: wgpu::TextureFormat) -> egui_wgpu::Renderer {
    let mut renderer = egui_wgpu::Renderer::new(device, format, None, 1, false);
    renderer.callback_resources.insert(format);
    renderer
}

/// A reusable fragment program for an egui rectangle. Clone it to share the
/// same pipeline with a loading screen. Draws use straight alpha, linear RGB.
#[derive(Clone)]
pub struct UiShader(Arc<Program>);

struct Program {
    source: String,
    gpu: Mutex<Option<Gpu>>,
}

type Params = [[f32; 4]; 8];

impl UiShader {
    /// Define `fn shade(uv: vec2<f32>, p: array<vec4<f32>, 8>) -> vec4<f32>`.
    /// UV goes from (0,0) top left to (1,1) bottom right. No textures or
    /// additional bindings. Validate once when loading the effect.
    pub fn new(code: &str) -> EngineResult<Self> {
        let source = format!("{code}\n{}", include_str!("ui_shader.wgsl"));
        let module = naga::front::wgsl::parse_str(&source)
            .map_err(|e| EngineError::InvalidValue(e.emit_to_string(&source)))?;
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .map_err(|e| EngineError::InvalidValue(e.emit_to_string(&source)))?;
        if module.global_variables.len() != 1 || module.entry_points.len() != 2 {
            return Err(EngineError::InvalidValue(
                "UI shaders cannot add globals or entry points".into(),
            ));
        }
        Ok(Self(Arc::new(Program {
            source,
            gpu: Mutex::new(None),
        })))
    }

    /// Submit one rectangle at the painter's layer and clip. Each call
    /// has independent parameters even when sharing this shader.
    pub fn paint(&self, painter: &egui::Painter, rect: egui::Rect, params: Params) {
        if rect.is_positive() && painter.is_visible() {
            painter.add(Callback::new_paint_callback(
                rect,
                Draw {
                    shader: self.clone(),
                    params,
                    prepared: OnceLock::new(),
                },
            ));
        }
    }
}

struct Gpu {
    device: wgpu::Device,
    format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    slots: Vec<Arc<Slot>>,
}

struct Slot {
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl Gpu {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, source: &str) -> Self {
        let label = Some("UI shader");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = kit::beside(device, || {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("ui_vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("ui_fs"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("encode_srgb", if format.is_srgb() { 0. } else { 1. })],
                        ..Default::default()
                    },
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        });
        Self {
            device: device.clone(),
            format,
            pipeline,
            slots: Vec::new(),
        }
    }

    fn slot(&mut self) -> Arc<Slot> {
        // A callback holds its slot through painting. Never overwrite another
        // rectangle's parameters during egui's batched prepare stage.
        if let Some(slot) = self.slots.iter().find(|s| Arc::strong_count(s) == 1) {
            return slot.clone();
        }
        let label = Some("UI shader parameters");
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let slot = Arc::new(Slot { uniform, group });
        self.slots.push(slot.clone());
        slot
    }
}

struct Draw {
    shader: UiShader,
    params: Params,
    prepared: OnceLock<(wgpu::RenderPipeline, Arc<Slot>)>,
}

impl CallbackTrait for Draw {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _: &ScreenDescriptor,
        _: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(&format) = resources.get::<wgpu::TextureFormat>() else {
            return Vec::new();
        };
        let program = &self.shader.0;
        let mut cache = program.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if cache
            .as_ref()
            .is_some_and(|g| g.device != *device || g.format != format)
        {
            *cache = None;
        }
        let gpu = cache.get_or_insert_with(|| Gpu::new(device, format, &program.source));
        if !kit::made(&gpu.pipeline) {
            // Its rectangle stays empty until then.
            return Vec::new();
        }
        let slot = gpu.slot();
        queue.write_buffer(&slot.uniform, 0, bytemuck::bytes_of(&self.params));
        let _ = self.prepared.set((gpu.pipeline.clone(), slot));
        Vec::new()
    }

    fn paint(
        &self,
        _: egui::epaint::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        _: &CallbackResources,
    ) {
        if let Some((pipeline, slot)) = self.prepared.get() {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &slot.group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[test]
fn ui_shader_checks_the_fragment_contract() {
    assert!(UiShader::new(
        "fn shade(uv: vec2<f32>, p: array<vec4<f32>,8>) -> vec4<f32> { return p[0]; }"
    )
    .is_ok());
    assert!(UiShader::new("fn shade() -> f32 { return 1.; }").is_err());
}
