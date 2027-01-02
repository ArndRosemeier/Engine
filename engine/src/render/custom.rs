//! One custom shader job per validated source, one binding per material.

use super::{
    gpu_kit as kit,
    pipeline::{lit_shader_source, MESH_BUFFERS},
    pipeline_cache, HDR_FORMAT,
};
use crate::fast_map::HashMap;
use crate::{custom_material::CustomMaterialId, world::World};
use wgpu::util::DeviceExt;

/// Mutate only via Materials::sync. The renderer owns the device and layouts.
#[derive(Default)]
pub(super) struct Materials {
    world: Option<std::sync::Arc<()>>,
    ready: HashMap<CustomMaterialId, GpuCustomMaterial>,
    pending: HashMap<CustomMaterialId, crate::platform::thread::JoinHandle<GpuCustomMaterial>>,
    /// Made, but the browser still compiles their pipelines beside the page
    /// ([`kit::beside`]). Natively nothing stays here.
    compiling: HashMap<CustomMaterialId, GpuCustomMaterial>,
    layout: Option<wgpu::BindGroupLayout>,
}

impl Materials {
    pub(super) fn ids(&self) -> impl Iterator<Item = CustomMaterialId> + '_ {
        self.ready.keys().copied()
    }

    pub(super) fn len(&self) -> usize {
        self.ready.len()
    }

    pub(super) fn get(&self, id: &CustomMaterialId) -> Option<&GpuCustomMaterial> {
        self.ready.get(id)
    }

    /// Pipelines for new custom materials, params for changed ones.
    ///
    /// One worker per program, including when several materials arrive
    /// before the first compile finishes. Fixed-step runs wait for the jobs.
    pub(super) fn sync(
        &mut self,
        world: &World,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layouts: [&wgpu::BindGroupLayout; 2],
        wait: bool,
    ) {
        let token = world.material_registry_token();
        if !self
            .world
            .as_ref()
            .is_some_and(|last| std::sync::Arc::ptr_eq(last, token))
        {
            self.pending.clear();
            self.compiling.clear();
            self.ready.clear();
            self.world = Some(token.clone());
        }
        // IDs are append-only for the lifetime of the registry.
        if self.ready.len() < world.custom_material_count() {
            self.prepare(world, device, layouts, wait);
        }
        for (id, _, material, revision) in world.registered_materials() {
            let Some(gpu) = self.ready.get_mut(&id) else {
                continue;
            };
            if gpu.revision != revision {
                queue.write_buffer(&gpu.params, 0, bytemuck::cast_slice(&material.params));
                gpu.revision = revision;
            }
        }
    }

    fn prepare(
        &mut self,
        world: &World,
        device: &wgpu::Device,
        [scene, albedo]: [&wgpu::BindGroupLayout; 2],
        wait: bool,
    ) {
        let layout = self
            .layout
            .get_or_insert_with(|| custom_params_layout(device))
            .clone();
        for (id, owner, material, _) in world.registered_materials() {
            let known = self.ready.contains_key(&id)
                || self.pending.contains_key(&id)
                || self.compiling.contains_key(&id);
            if id != owner || known {
                continue;
            }
            let device = device.clone();
            let scene = scene.clone();
            let albedo = albedo.clone();
            let params = layout.clone();
            let material = material.clone();
            let job = crate::parallel::gpu::spawn("engine-custom-material", move || {
                let started =
                    pipeline_cache::log_enabled().then(crate::platform::time::Instant::now);
                let gpu = create_custom_material(
                    &device,
                    HDR_FORMAT,
                    [&scene, &albedo],
                    &params,
                    &material,
                );
                if let Some(t) = started {
                    eprintln!(
                        "[engine] custom compile {:?} {:.3} ms",
                        material.name,
                        t.elapsed().as_secs_f64() * 1000.
                    );
                }
                gpu
            })
            .expect("spawn custom material compile thread");
            self.pending.insert(id, job);
        }
        let ready: Vec<_> = self
            .pending
            .iter()
            .filter(|(_, job)| wait || job.is_finished())
            .map(|(id, _)| *id)
            .collect();
        for id in ready {
            let job = self.pending.remove(&id).expect("listed above");
            let started = pipeline_cache::log_enabled().then(crate::platform::time::Instant::now);
            let gpu = match job.join() {
                Ok(gpu) => gpu,
                // A WGSL mistake is caught by `add_material`; a panic here is a bug.
                Err(panic) => std::panic::resume_unwind(panic),
            };
            if let Some(t) = started {
                eprintln!(
                    "[engine] custom join {:?} {:.3} ms",
                    id,
                    t.elapsed().as_secs_f64() * 1000.
                );
            }
            self.compiling.insert(id, gpu);
        }
        self.ready
            .extend(self.compiling.extract_if(|_, gpu| gpu.pipelines.made()));
        // A new alias can arrive before, during or after the compile. Bind
        // its latest parameters only once the shared pipelines are ready.
        for (id, owner, material, revision) in world.registered_materials() {
            if id == owner || self.ready.contains_key(&id) {
                continue;
            }
            if let Some(program) = self.ready.get(&owner) {
                let gpu = bind_custom_material(
                    device,
                    &layout,
                    program.pipelines.clone(),
                    material,
                    revision,
                );
                self.ready.insert(id, gpu);
            }
        }
    }
}

/// A renderer uses the same device, HDR format, layouts and pipeline states
/// for all custom materials. Only the exact WGSL changes the four variants.
pub(super) struct CustomPipelines {
    pub opaque: wgpu::RenderPipeline,
    pub blend: wgpu::RenderPipeline,
    /// The same two, drawn only inside a portal opening (stencil-masked),
    /// for a space seen through a doorway or a rift.
    pub opaque_portal: wgpu::RenderPipeline,
    pub blend_portal: wgpu::RenderPipeline,
    /// Whether the code leaves every texel where the mesh is, so that its
    /// depth can be laid before it is shaded.
    pub whole: bool,
}

impl CustomPipelines {
    fn made(&self) -> bool {
        [
            &self.opaque,
            &self.blend,
            &self.opaque_portal,
            &self.blend_portal,
        ]
        .into_iter()
        .all(kit::made)
    }
}

/// Parameters and revisions always belong to an individual material ID.
pub(super) struct GpuCustomMaterial {
    revision: u64,
    pub pipelines: std::sync::Arc<CustomPipelines>,
    params: wgpu::Buffer,
    pub bind: wgpu::BindGroup,
}

fn custom_params_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("custom-material-params-layout"),
        entries: &[kit::uniform(0, wgpu::ShaderStages::FRAGMENT)],
    })
}

/// Build the pipelines for one custom material (code already checked by
/// `CustomMaterial::check`).
fn create_custom_material(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    scene_layouts: [&wgpu::BindGroupLayout; 2],
    params_layout: &wgpu::BindGroupLayout,
    material: &crate::custom_material::CustomMaterial,
) -> GpuCustomMaterial {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&format!("custom-material-{}", material.name)),
        source: wgpu::ShaderSource::Wgsl(lit_shader_source(Some(&material.code)).into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("custom-material-layout"),
        bind_group_layouts: &[scene_layouts[0], scene_layouts[1], params_layout],
        push_constant_ranges: &[],
    });
    // A pane is blended and stands in the depth like a solid thing.
    let pane = material.is_pane();
    let make = |blend: wgpu::BlendState, solid: bool, masked: bool| {
        let constants: &[(&str, f64)] = if solid {
            &[("CUSTOM_MATERIAL", 1.0)]
        } else {
            &[("CUSTOM_MATERIAL", 1.0), ("SCENE_AO", 0.0)]
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!(
                "custom-material-{}-{}",
                material.name,
                if solid { "solid" } else { "blend" }
            )),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &MESH_BUFFERS,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: if solid { Some(wgpu::Face::Back) } else { None },
                ..Default::default()
            },
            depth_stencil: Some(if masked {
                super::stencil::scene_depth_stencil_masked_write(solid || pane)
            } else {
                super::stencil::scene_depth_stencil_unmasked_write(solid || pane)
            }),
            multisample: super::stencil::scene_multisample(false),
            multiview: None,
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    };
    let pipelines = kit::beside(device, || CustomPipelines {
        opaque: make(wgpu::BlendState::REPLACE, true, false),
        blend: make(wgpu::BlendState::ALPHA_BLENDING, false, false),
        opaque_portal: make(wgpu::BlendState::REPLACE, true, true),
        blend_portal: make(wgpu::BlendState::ALPHA_BLENDING, false, true),
        whole: !material.code.contains("discard"),
    });
    bind_custom_material(device, params_layout, pipelines.into(), material, 0)
}

fn bind_custom_material(
    device: &wgpu::Device,
    params_layout: &wgpu::BindGroupLayout,
    pipelines: std::sync::Arc<CustomPipelines>,
    material: &crate::custom_material::CustomMaterial,
    revision: u64,
) -> GpuCustomMaterial {
    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("custom-material-params"),
        contents: bytemuck::cast_slice(&material.params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("custom-material-params-bind"),
        layout: params_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: params.as_entire_binding(),
        }],
    });
    GpuCustomMaterial {
        revision,
        pipelines,
        params,
        bind,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom_material::CustomMaterial;
    use std::sync::Arc;

    #[test]
    #[ignore = "full"]
    fn custom_materials_share_four_variants_but_never_bindings_or_worlds() {
        let adapter = pollster::block_on(wgpu::Instance::default().request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            },
        ))
        .expect("GPU adapter");
        let depth = adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
        crate::render::stencil::choose_depth_format(!depth.is_empty());
        crate::render::stencil::init_scene_samples(crate::render::choose_scene_samples(
            &adapter,
            Some(1),
        ));
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: depth,
            required_limits: crate::render::renderer_setup::scene_limits(&adapter),
            ..Default::default()
        }))
        .unwrap();
        let scene = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &crate::render::shadow::ShadowGpu::scene_layout_entries(),
        });
        let albedo = crate::render::material::material_layout(&device);
        let sync = |gpu: &mut Materials, world: &World, wait| {
            gpu.sync(world, &device, &queue, [&scene, &albedo], wait)
        };
        let mut gpu = Materials::default();
        let mut world = World::new();
        let code = "fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut { var o = base; o.color = m.params[0]; return o; }";
        let ids = [0, 1, 2, 3].map(|i| {
            let mat = CustomMaterial::new(format!("flame {i}"), code).param(0, [i as f32; 4]);
            world
                .add_material(if i % 2 == 0 { mat } else { mat.see_through() })
                .unwrap()
        });
        sync(&mut gpu, &world, false);
        assert!(gpu.pending.len() == 1 || (gpu.pending.is_empty() && gpu.len() == 4));
        world.set_material_param(ids[0], 0, [7.; 4]).unwrap();
        world.set_material_param(ids[2], 0, [8.; 4]).unwrap();
        sync(&mut gpu, &world, true);
        world.set_materials_compiled(gpu.ids());
        assert!(world.materials_ready());
        assert_eq!(gpu.len(), 4);
        let owner = gpu.get(&ids[0]).unwrap().pipelines.clone();
        let variants = [
            &owner.opaque,
            &owner.blend,
            &owner.opaque_portal,
            &owner.blend_portal,
        ];
        for (i, pipeline) in variants.iter().enumerate() {
            assert!(!variants[..i].contains(pipeline));
        }
        for (i, id) in ids.iter().enumerate() {
            let g = gpu.get(id).unwrap();
            assert!(Arc::ptr_eq(&owner, &g.pipelines));
            assert_eq!(g.revision, u64::from(i.is_multiple_of(2)));
            for other in &ids[..i] {
                assert_ne!(g.params, gpu.get(other).unwrap().params);
                assert_ne!(g.bind, gpu.get(other).unwrap().bind);
            }
        }
        let late = world
            .add_material(CustomMaterial::new("late", code))
            .unwrap();
        assert!(!world.material_ready(late));
        sync(&mut gpu, &world, false);
        assert!(Arc::ptr_eq(&owner, &gpu.get(&late).unwrap().pipelines));
        let mut next = World::new();
        let reused = next
            .add_material(CustomMaterial::new("other", format!("{code} ")))
            .unwrap();
        assert_eq!(reused, ids[0]);
        sync(&mut gpu, &next, true);
        assert_eq!(gpu.len(), 1);
        assert!(!Arc::ptr_eq(&owner, &gpu.get(&reused).unwrap().pipelines));
    }
}
