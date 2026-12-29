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
    pictured: bool,
    gpu: Mutex<Option<Gpu>>,
}

type Params = [[f32; 4]; 8];

/// A picture for [`UiShader::pictured`]. Clone it to share it: it goes to
/// the card once, when it is first painted, and leaves with its last clone.
#[derive(Clone)]
pub struct UiPicture(Arc<Picture>);

struct Picture {
    size: [u32; 2],
    texels: Vec<u8>,
    gpu: Mutex<Option<(wgpu::Device, wgpu::TextureView)>>,
}

impl UiPicture {
    /// `texels`: sRGB with alpha, row by row from the top left.
    pub fn new(width: u32, height: u32, texels: Vec<u8>) -> EngineResult<Self> {
        let limit = wgpu::Limits::default().max_texture_dimension_2d;
        let fits = (1..=limit).contains(&width) && (1..=limit).contains(&height);
        if !fits || texels.len() != width as usize * height as usize * 4 {
            return Err(EngineError::InvalidValue(format!(
                "a UI picture of {width} x {height} with {} bytes",
                texels.len()
            )));
        }
        Ok(Self(Arc::new(Picture {
            size: [width, height],
            texels,
            gpu: Mutex::new(None),
        })))
    }

    fn view(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
        let mut kept = self.0.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, view)) = kept.as_ref().filter(|(d, _)| d == device) {
            return view.clone();
        }
        let [width, height] = self.0.size;
        let texture = wgpu::util::DeviceExt::create_texture_with_data(
            device,
            queue,
            &wgpu::TextureDescriptor {
                label: Some("UI picture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            Default::default(),
            &self.0.texels,
        );
        let view = texture.create_view(&Default::default());
        *kept = Some((device.clone(), view.clone()));
        view
    }
}

impl UiShader {
    /// Define `fn shade(uv: vec2<f32>, p: array<vec4<f32>, 8>) -> vec4<f32>`.
    /// UV goes from (0,0) top left to (1,1) bottom right. No textures or
    /// additional bindings. Validate once when loading the effect.
    pub fn new(code: &str) -> EngineResult<Self> {
        Self::checked(code, false)
    }

    /// As [`UiShader::new`], and the code reads a picture given with each
    /// [`UiShader::paint_picture`]: `picture(uv) -> vec4<f32>`, linear light,
    /// (0,0) top left, held at its edges.
    pub fn pictured(code: &str) -> EngineResult<Self> {
        Self::checked(code, true)
    }

    fn checked(code: &str, pictured: bool) -> EngineResult<Self> {
        let picture = if pictured {
            include_str!("ui_picture.wgsl")
        } else {
            ""
        };
        let source = format!("{code}\n{picture}\n{}", include_str!("ui_shader.wgsl"));
        let module = naga::front::wgsl::parse_str(&source)
            .map_err(|e| EngineError::InvalidValue(e.emit_to_string(&source)))?;
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .map_err(|e| EngineError::InvalidValue(e.emit_to_string(&source)))?;
        if module.global_variables.len() != 1 + 2 * usize::from(pictured)
            || module.entry_points.len() != 2
        {
            return Err(EngineError::InvalidValue(
                "UI shaders cannot add globals or entry points".into(),
            ));
        }
        Ok(Self(Arc::new(Program {
            source,
            pictured,
            gpu: Mutex::new(None),
        })))
    }

    /// Submit one rectangle at the painter's layer and clip. Each call
    /// has independent parameters even when sharing this shader.
    pub fn paint(&self, painter: &egui::Painter, rect: egui::Rect, params: Params) {
        self.submit(painter, rect, params, None);
    }

    /// [`UiShader::paint`] for a shader made with [`UiShader::pictured`].
    pub fn paint_picture(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        params: Params,
        picture: &UiPicture,
    ) {
        self.submit(painter, rect, params, Some(picture.clone()));
    }

    fn submit(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        params: Params,
        picture: Option<UiPicture>,
    ) {
        assert_eq!(
            self.0.pictured,
            picture.is_some(),
            "a pictured UI shader is painted with paint_picture, any other with paint"
        );
        if rect.is_positive() && painter.is_visible() {
            painter.add(Callback::new_paint_callback(
                rect,
                Draw {
                    shader: self.clone(),
                    params,
                    picture,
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
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    slots: Vec<Arc<Slot>>,
}

struct Slot {
    uniform: wgpu::Buffer,
    /// The picture its group shows, if any.
    picture: Option<wgpu::TextureView>,
    group: wgpu::BindGroup,
}

impl Gpu {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, program: &Program) -> Self {
        let label = Some("UI shader");
        let source = program.source.as_str();
        let seen = wgpu::ShaderStages::FRAGMENT;
        let mut entries = vec![kit::uniform(0, seen)];
        if program.pictured {
            entries.push(kit::texture(1, seen, wgpu::TextureViewDimension::D2));
            entries.push(kit::sampler(2, seen, wgpu::SamplerBindingType::Filtering));
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = kit::beside(device, || {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label,
                layout: Some(&pipeline_layout),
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
            layout,
            sampler: kit::linear_sampler(device, "UI picture", wgpu::AddressMode::ClampToEdge, 1),
            slots: Vec::new(),
        }
    }

    fn slot(&mut self, picture: Option<wgpu::TextureView>) -> Arc<Slot> {
        // A callback holds its slot through painting. Never overwrite another
        // rectangle's parameters during egui's batched prepare stage.
        let free = |s: &Arc<Slot>| Arc::strong_count(s) == 1;
        if let Some(slot) = self.slots.iter().find(|s| free(s) && s.picture == picture) {
            return slot.clone();
        }
        // One that shows another picture would keep it on the card.
        self.slots.retain(|s| !free(s) || s.picture.is_none());
        let label = Some("UI shader parameters");
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let mut entries = vec![entry(0, uniform.as_entire_binding())];
        if let Some(view) = &picture {
            entries.push(entry(1, wgpu::BindingResource::TextureView(view)));
            entries.push(entry(2, wgpu::BindingResource::Sampler(&self.sampler)));
        }
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &self.layout,
            entries: &entries,
        });
        let slot = Arc::new(Slot {
            uniform,
            picture,
            group,
        });
        self.slots.push(slot.clone());
        slot
    }
}

struct Draw {
    shader: UiShader,
    params: Params,
    picture: Option<UiPicture>,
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
        let gpu = cache.get_or_insert_with(|| Gpu::new(device, format, program));
        if !kit::made(&gpu.pipeline) {
            // Its rectangle stays empty until then.
            return Vec::new();
        }
        let slot = gpu.slot(self.picture.as_ref().map(|p| p.view(device, queue)));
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
    let shows =
        "fn shade(uv: vec2<f32>, p: array<vec4<f32>,8>) -> vec4<f32> { return picture(uv); }";
    assert!(UiShader::pictured(shows).is_ok());
    assert!(
        UiShader::new(shows).is_err(),
        "a plain one has no picture to show"
    );
    assert!(UiPicture::new(2, 1, vec![255; 8]).is_ok());
    assert!(UiPicture::new(2, 2, vec![255; 8]).is_err());
}

#[test]
fn oil_paint_goes_on_a_ui_shader() {
    let code = "fn brush_source(p: vec2<f32>) -> vec3<f32> { return picture(p).rgb; }
        fn shade(uv: vec2<f32>, p: array<vec4<f32>,8>) -> vec4<f32> {
            return vec4<f32>(brush(uv, 0.03, p[0].x, 0.5).color, 1.0);
        }";
    let painted = UiShader::pictured(&[crate::brush::BRUSH_WGSL, code].concat());
    assert!(painted.is_ok(), "{:?}", painted.err());
}
