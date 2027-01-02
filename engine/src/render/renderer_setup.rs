//! Creating the renderer (GPU, device, pipelines), resizing and the present mode.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::*;

impl Renderer {
    /// The detail level of a character with `bounds` in the main view:
    /// the coarsest whose surface moves less than a scene pixel at its
    /// nearest point. The depth prepass, the world pass and the motion
    /// vectors all ask this, so they draw the same triangles.
    pub(super) fn skin_level_of(&self, bounds: super::frustum::Bounds) -> usize {
        let (eye, per_metre) = self.skin_view;
        let near = (eye.distance(bounds.centre) - bounds.radius).max(0.0);
        skinned::skin_level(near * per_metre)
    }

    /// Why the GPU device was lost (a driver reset after a hang), if it was.
    pub fn device_lost(&self) -> Option<String> {
        crate::gpu_lost::why()
    }

    /// `msaa`: the game's [`crate::Settings::msaa`] (`ENGINE_MSAA` wins).
    pub async fn new(
        window: std::sync::Arc<winit::window::Window>,
        msaa: Option<u32>,
    ) -> EngineResult<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            // `WGPU_BACKEND=dx12|vulkan|metal` picks one (a driver test).
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            backend_options: dx12_options(),
            ..Default::default()
        });
        let surface = instance.create_surface(window.clone()).map_err(|e| {
            EngineError::Window(format!(
                "could not create a drawing surface for the window ({e}). \
                 The engine needs a Vulkan, DirectX 12 or Metal driver: update \
                 the graphics driver. Without a GPU (CI, containers) install \
                 Mesa's software Vulkan driver (lavapipe, package \
                 mesa-vulkan-drivers); on Linux also check that a display (or \
                 Xvfb) is running"
            ))
        })?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| {
                if crate::platform::WEB {
                    return EngineError::Gpu(
                        "this browser offers no graphics card to pages (WebGPU). \
                         A current Chrome or Edge with hardware acceleration \
                         switched on does"
                            .into(),
                    );
                }
                EngineError::Gpu(format!(
                    "no GPU that can draw to this window ({e}). The engine needs \
                     Vulkan, DirectX 12 or Metal: update the graphics driver. \
                     Without a GPU (CI, containers) install Mesa's software \
                     Vulkan driver (lavapipe, package mesa-vulkan-drivers)"
                ))
            })?;

        if adapter.get_info().backend == wgpu::Backend::Gl {
            return Err(EngineError::Gpu(
                "OpenGL is not supported (WGPU_BACKEND=gl?). The engine runs on Vulkan, \
                 DirectX 12 or Metal: unset WGPU_BACKEND or pick one of those"
                    .into(),
            ));
        }
        if adapter.get_info().backend == wgpu::Backend::Dx12
            && matches!(dx12_options().dx12.shader_compiler, wgpu::Dx12Compiler::Fxc)
        {
            // FXC, Windows' old built-in compiler, refuses the lit shader's
            // loops ("unable to unroll loop"): fail here, not on a worker
            // compiling pipelines behind the loading screen.
            return Err(EngineError::Gpu(
                "DirectX 12 needs Microsoft's DXC shader compiler: put dxcompiler.dll \
                 and dxil.dll (github.com/microsoft/DirectXShaderCompiler releases) in a \
                 folder and set ENGINE_DXC_DIR to it, or unset WGPU_BACKEND to run on Vulkan"
                    .into(),
            ));
        }
        let mut gpu_profile_interval = GpuProfiler::requested_interval();
        let portal_depth = wgpu::Features::DEPTH32FLOAT_STENCIL8;
        // Portals and room culling need a stencil next to 32-bit depth. A GPU
        // without it still runs, with plain depth (portals draw without
        // their stencil mask).
        let stencil_ok = adapter.features().contains(portal_depth);
        stencil::choose_depth_format(stencil_ok);
        if !stencil_ok {
            eprintln!(
                "[engine] this GPU has no Depth32FloatStencil8; running with plain depth \
                 (portal masks off)"
            );
        }
        let base_features = if stencil::has_stencil() {
            portal_depth
        } else {
            wgpu::Features::empty()
        };
        let mut required_features = base_features | pipeline_cache::wanted_features(&adapter);
        if adapter
            .features()
            .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        {
            required_features |= wgpu::Features::RG11B10UFLOAT_RENDERABLE;
        }
        // Material maps stored as BC7 (see `texcomp`), where the GPU can.
        // Not on a software renderer (lavapipe: test runs), where encoding
        // a painted ground takes minutes; ENGINE_TEXTURE_COMPRESSION=1 asks
        // for it there too, =0 leaves it out anywhere.
        let software = adapter.get_info().device_type == wgpu::DeviceType::Cpu;
        let compress = crate::env::flag("ENGINE_TEXTURE_COMPRESSION", !software);
        if adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            && compress
        {
            required_features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }
        // Many meshes per draw call (see `MultiDraw`), where the GPU can.
        let multi_draw_features =
            wgpu::Features::MULTI_DRAW_INDIRECT | wgpu::Features::INDIRECT_FIRST_INSTANCE;
        let mut multi_draw =
            adapter.features().contains(multi_draw_features) && multi_draw_env() != Some(false);
        if multi_draw {
            required_features |= multi_draw_features;
        }
        // The GPU scene's multi-draws read their draw counts from the GPU.
        let mut gpu_scene_on = multi_draw && !gpu_scene::disabled_by_env();
        let mut draw_count = gpu_scene_on
            && adapter
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
            && gpu_scene::draw_counts_trusted(&adapter.get_info())
            && !gpu_scene::draw_count_disabled_by_env();
        if draw_count {
            required_features |= wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        }
        let mut required_limits = scene_limits(&adapter);
        let mut texture_arrays = multi_draw
            && adapter
                .features()
                .contains(material_table::MATERIAL_TABLE_FEATURES)
            && adapter.limits().max_binding_array_elements_per_shader_stage
                >= material_table::MATERIAL_TABLE_ELEMENTS
            && adapter
                .limits()
                .max_binding_array_sampler_elements_per_shader_stage
                >= material_table::MATERIAL_TABLE_SAMPLERS
            && material_table::trusted(&adapter.get_info())
            && !material_table::disabled_by_env();
        if texture_arrays {
            required_features |= material_table::MATERIAL_TABLE_FEATURES;
            required_limits.max_binding_array_elements_per_shader_stage =
                material_table::MATERIAL_TABLE_ELEMENTS;
            required_limits.max_binding_array_sampler_elements_per_shader_stage =
                material_table::MATERIAL_TABLE_SAMPLERS;
        }
        // Bind only the table slots in use: wgpu checks every bound texture
        // each time a pass binds the table, so 16k fallback slots cost
        // about a millisecond of CPU per pass.
        let mut partial_table = texture_arrays
            && adapter
                .features()
                .contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY)
            && !material_table::partial_disabled_by_env();
        if partial_table {
            required_features |= wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY;
        }
        if gpu_profile_interval.is_some() {
            let timestamp_features =
                wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
            if !adapter.features().contains(timestamp_features) {
                eprintln!(
                    "[engine] ENGINE_GPU_PROFILE_EVERY: this GPU has no timestamp queries; \
                     GPU timings are off"
                );
                gpu_profile_interval = None;
            } else {
                required_features |= timestamp_features;
                // Splitting the scene pass needs stamps inside it; optional.
                if adapter
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
                {
                    required_features |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
                }
            }
        }
        let describe = |features: wgpu::Features, limits: &wgpu::Limits| wgpu::DeviceDescriptor {
            label: Some("engine-device"),
            required_features: features,
            required_limits: limits.clone(),
            // Buffers and textures under 4 MiB are cut from blocks of device
            // memory (larger ones get their own, see the gpu-alloc patch in
            // third_party/README.md), and a block goes back to the driver only
            // when all of it is free. wgpu's `Performance` blocks grow to 512
            // MiB, so a few long-lived pieces kept whole blocks once a town
            // had left (the driver's use never fell). 4 to 32 MiB blocks free
            // far more often and stay far under the drivers' block count
            // limit (4096).
            memory_hints: wgpu::MemoryHints::Manual {
                suballocated_device_memory_block_size: (4 << 20)..(32 << 20),
            },
            trace: wgpu::Trace::Off,
        };
        #[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
        let mut checkpoints = None;
        let first_try = {
            let desc = describe(required_features, &required_limits);
            #[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
            let made = match gpu_checkpoints::request_device(&adapter, &desc).await {
                Some(Ok((device, queue, marks))) => {
                    checkpoints = Some(std::sync::Arc::new(marks));
                    Ok((device, queue))
                }
                Some(Err(e)) => Err(e),
                None => adapter.request_device(&desc).await,
            };
            #[cfg(any(target_arch = "wasm32", target_vendor = "apple"))]
            let made = adapter.request_device(&desc).await;
            made
        };
        let (device, queue) = match first_try {
            Ok(pair) => pair,
            Err(first) => {
                // The driver refused the extras: run with the plain feature
                // set (one draw call per mesh, textures bound per draw).
                eprintln!(
                    "[engine] the GPU refused the optional features ({first}); \
                     running without multi-draw, the GPU scene and texture arrays"
                );
                multi_draw = false;
                gpu_scene_on = false;
                draw_count = false;
                texture_arrays = false;
                partial_table = false;
                gpu_profile_interval = None;
                required_limits = scene_limits(&adapter);
                adapter
                    .request_device(&describe(base_features, &required_limits))
                    .await
                    .map_err(|e| {
                        EngineError::Gpu(format!(
                            "the GPU ({}) refused to start ({e}). Update the graphics driver",
                            adapter.get_info().name
                        ))
                    })?
            }
        };
        // A driver reset (a GPU hang past the operating system's timeout)
        // loses the device: say so at once and stop the game, instead of
        // drawing nothing for ever.
        {
            let gpu = adapter.get_info().name;
            #[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
            let marks = checkpoints.clone();
            device.set_device_lost_callback(move |reason, message| {
                if reason == wgpu::DeviceLostReason::Destroyed {
                    return;
                }
                #[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
                let at = {
                    let refused = wgpu::hal::vulkan::refusals();
                    let refused = (!refused.is_empty())
                        .then(|| format!(". What the driver refused: {}", refused.join("; ")));
                    let was = marks
                        .as_ref()
                        .map(|m| format!(". Where the GPU was: {}", m.report()));
                    refused.unwrap_or_default() + &was.unwrap_or_default()
                };
                #[cfg(any(target_arch = "wasm32", target_vendor = "apple"))]
                let at = String::new();
                let why = if crate::platform::WEB {
                    format!("the browser lost the graphics card ({message}). Reload the page")
                } else {
                    format!(
                        "the GPU ({gpu}) stopped responding and its driver reset it \
                     (device lost: {message}){at}. This is an engine or driver bug: \
                     keep the crash report and the game's output and report it"
                    )
                };
                eprintln!("error: {why}");
                crate::gpu_lost::tell(why);
            });
            device.on_uncaptured_error(Box::new(crate::gpu_lost::uncaptured));
        }

        let hdr_features = adapter.get_texture_format_features(HDR_FORMAT);
        stencil::init_scene_samples(choose_scene_samples(&adapter, msaa));
        let hdr_usages =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if !hdr_features.allowed_usages.contains(hdr_usages)
            || !hdr_features
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
            || !hdr_features
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::BLENDABLE)
        {
            return Err(EngineError::Gpu(format!(
                "the GPU ({}) cannot draw to filterable, blendable Rgba16Float targets, \
                 which HDR lighting and bloom need. Update the graphics driver",
                adapter.get_info().name
            )));
        }

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| {
                EngineError::Window(format!(
                    "the GPU ({}) cannot draw to this window (no surface formats)",
                    adapter.get_info().name
                ))
            })?;

        // FIFO is the synchronized default: it prevents startup tearing and
        // keeps normal presentation stable across GPUs and window compositors.
        // Uncapped modes remain available explicitly for rendering stress tests.
        let env_present_mode = crate::env::text("ENGINE_PRESENT_MODE").map(|value| match value.as_str() {
            "immediate" => wgpu::PresentMode::Immediate,
            "mailbox" => wgpu::PresentMode::Mailbox,
            "fifo-relaxed" => wgpu::PresentMode::FifoRelaxed,
            "fifo" => wgpu::PresentMode::Fifo,
            _ => panic!(
                "ENGINE_PRESENT_MODE must be one of: fifo, fifo-relaxed, mailbox, immediate; got {value:?}"
            ),
        });
        let present_mode = env_present_mode.unwrap_or(wgpu::PresentMode::Fifo);
        if !caps.present_modes.contains(&present_mode) {
            panic!("requested present mode {present_mode:?} is unsupported by this surface");
        }

        // Screenshots copy the finished frame out of the surface; a surface
        // that cannot be copied still runs, without screenshots.
        let surface_usage = if caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
        } else {
            eprintln!("[engine] this window surface cannot be copied; screenshots are off");
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let drawn = seen_as(format);
        let config = wgpu::SurfaceConfiguration {
            usage: surface_usage,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            // A page's canvas has no sRGB format of its own, only as a view.
            view_formats: if drawn == format { vec![] } else { vec![drawn] },
            // One frame in flight: with two, a vsynced CPU ran several frames
            // ahead and then stalled, so frame times went 5, 5, 6, 50 ms and
            // movement jumped every fourth frame. One also cuts input lag.
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);
        let format = drawn;

        // Every pipeline is built here, before the first frame, so no frame
        // stalls on a shader compile. The disk cache makes later launches skip
        // the driver compile too.
        let pipelines_started = crate::platform::time::Instant::now();
        let pipeline_cache = pipeline_cache::DiskCache::open(&adapter, &device);
        let mipgen = mipgen::register(&device);
        let motion = motion::MotionGpu::new(&device);
        let mut shadow_settings = ShadowSettings::default();
        if let Some(size) = shadow::map_size_env() {
            shadow_settings.map_size = size;
        }
        let mut shadow = ShadowGpu::new(&device, &queue, shadow_settings);
        let shadow_scene = (draw_count && !shadow_scene::disabled_by_env())
            .then(|| shadow_scene::ShadowScene::new(&device));
        // Parts only some apps use are built on worker threads meanwhile.
        let clipmap_pipelines = {
            let device = device.clone();
            let shadow_layout = shadow.resource_layout.clone();
            pipeline_cache::Prewarm::spawn("clipmap", move || {
                std::sync::Arc::new(clipmap::ClipmapPipelines::new(
                    &device,
                    HDR_FORMAT,
                    &shadow_layout,
                ))
            })
        };
        let (depth_texture, depth_view) = create_depth(&device, config.width, config.height);
        let lens = lens_gpu::LensGpu::new(&device, depth_texture.sample_count());
        audit_note(&format!(
            "renderer starts at {}x{}, {:?}, {}x MSAA, depth {:?}, {:?}",
            config.width,
            config.height,
            config.present_mode,
            stencil::scene_samples(),
            depth_format(),
            adapter.get_info()
        ));
        // Independent parts compile on worker threads at once: startup
        // costs about the slowest part instead of the sum of all of them.
        let mega_on = multi_draw && !mega_instance::disabled_by_env();
        let (
            ssao,
            reflect,
            gi,
            voxel,
            sky,
            instance_cull,
            mega_instances,
            mut postprocess,
            taa,
            occlusion,
        ) = crate::parallel::gpu::scope(|s| {
            let (device, queue, depth) = (&device, &queue, &depth_texture);
            let (w, h) = (config.width, config.height);
            let resource_layout = &shadow.resource_layout;
            let surfaces = &shadow.surfaces;
            let ssao = s.spawn(move || ssao::Ssao::new(device, depth, w, h));
            let reflect = s.spawn(move || reflect::Reflect::new(device, queue, depth, w, h));
            let gi = s.spawn(move || gi::GiVolume::new(device, resource_layout, surfaces));
            let voxel = s.spawn(move || voxel_terrain::VoxelTerrainGpu::new(device));
            let sky = s.spawn(move || create_sky_pipelines(device, HDR_FORMAT));
            let cull = s.spawn(move || InstanceCull::new(device));
            let mega = s.spawn(move || mega_on.then(|| mega_instance::MegaInstances::new(device)));
            let post = s.spawn(move || Postprocess::new(device, format, w, h));
            let occlusion = s.spawn(move || {
                let mut o = occlusion::Occlusion::new(device, depth.sample_count());
                o.resize(device, depth);
                o
            });
            let taa = taa::Taa::new(device, depth, w, h);
            (
                join_worker(ssao),
                join_worker(reflect),
                join_worker(gi),
                join_worker(voxel),
                join_worker(sky),
                join_worker(cull),
                join_worker(mega),
                join_worker(post),
                taa,
                join_worker(occlusion),
            )
        });
        postprocess.set_taa_views(&device, taa.history_views());
        shadow.set_ao_view(&device, ssao.view().clone());
        shadow.set_reflection_views(
            &device,
            reflect.ssr_view().clone(),
            reflect.ssr_depth_view().clone(),
            reflect.probe_view().clone(),
        );
        shadow.set_gi_views(&device, gi.probe_view_pair().clone());
        let pipelines = create_pipelines(&device, &queue, HDR_FORMAT, &shadow);
        let mut motion = motion;
        motion.build_rigid(&device, &pipelines.bind_layout);
        let bindless = texture_arrays.then(|| {
            let mut table = material_table::MaterialTable::new(&device, partial_table);
            let white = material::GpuMaterial::new(
                &device,
                &queue,
                &pipelines.albedo_layout,
                &pipelines.albedo_sampler,
                &pipelines.neutral_maps,
                None,
                None,
            );
            table.insert(&queue, None, &white, false);
            let pipes = pipeline::create_bindless_pipelines(
                &device,
                HDR_FORMAT,
                &pipelines.bind_layout,
                &table.layout,
            );
            Bindless { table, pipes }
        });
        let (terrain, water, skinned, crowd, portal, particles, ribbons, water_gpu) =
            crate::parallel::gpu::scope(|s| {
                let (device, queue, depth) = (&device, &queue, &depth_texture);
                let (bind_layout, albedo_layout) =
                    (&pipelines.bind_layout, &pipelines.albedo_layout);
                let motion_layout = &motion.layout;
                let terrain =
                    s.spawn(move || create_terrain_pipelines(device, HDR_FORMAT, bind_layout));
                let water =
                    s.spawn(move || create_water_pipelines(device, HDR_FORMAT, bind_layout));
                let skinned = s.spawn(move || {
                    create_skinned_pipelines(
                        device,
                        HDR_FORMAT,
                        bind_layout,
                        albedo_layout,
                        motion_layout,
                    )
                });
                let crowd = {
                    let cascade_layout = &shadow.cascade_layout;
                    let depth_state = shadow.depth_state.clone();
                    s.spawn(move || {
                        crowd::CrowdGpu::new(
                            device,
                            HDR_FORMAT,
                            bind_layout,
                            albedo_layout,
                            cascade_layout,
                            depth_state,
                            motion_layout,
                        )
                    })
                };
                let portal = s.spawn(move || PortalGpu::new(device, HDR_FORMAT, bind_layout));
                let particles = s
                    .spawn(move || ParticleGpu::new(device, queue, HDR_FORMAT, bind_layout, depth));
                let ribbons = s.spawn(move || RibbonGpu::new(device, HDR_FORMAT, bind_layout));
                let water_gpu =
                    water_gpu::WaterGpu::new(device, bind_layout, depth.sample_count() > 1);
                (
                    join_worker(terrain),
                    join_worker(water),
                    join_worker(skinned),
                    join_worker(crowd),
                    join_worker(portal),
                    join_worker(particles),
                    join_worker(ribbons),
                    water_gpu,
                )
            });
        let fx_volumes = fx_volumes_gpu::FxVolumeGpu::new(
            &device,
            HDR_FORMAT,
            &pipelines.bind_layout,
            &pipelines.albedo_layout,
            &depth_texture,
        );
        let fx_lines = fx_lines_gpu::FxLinesGpu::new(
            &device,
            HDR_FORMAT,
            &pipelines.bind_layout,
            &depth_texture,
            fx_lines_gpu::SealArts::new(&device, &queue),
        );
        shadow.init_cutout(&device, &pipelines.albedo_layout);
        let gpu_profiler = gpu_profile_interval.map(|every| {
            GpuProfiler::new(
                &device,
                queue.get_timestamp_period(),
                every,
                device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
            )
        });
        if pipeline_cache::log_enabled() {
            let info = adapter.get_info();
            eprintln!(
                "[engine] pipelines: built in {:.1} ms on {} ({:?}), disk cache {}",
                pipelines_started.elapsed().as_secs_f64() * 1000.0,
                info.name,
                info.backend,
                if pipeline_cache.is_some() {
                    "on"
                } else {
                    "unavailable"
                },
            );
        }
        let ground_paint =
            ground_paint::GroundPaintGpu::new(&device, &queue, &pipelines.ground_paint_layout);
        let cloud_shadow = cloud_shadow::CloudShadowPass::new(&device);
        let portal_sight = portal_sight::PortalSight::new(&device);
        Ok(Self {
            #[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
            checkpoints,
            frames_encoded: 0,
            frame_encoder: None,
            skin_view: (glam::Vec3::ZERO, 0.0),
            ground_paint,
            pipeline_cache,
            pipeline_cache_settled: false,
            clipmap_pipelines,
            surface: std::sync::Arc::new(std::sync::Mutex::new(surface)),
            presenting: true,
            device,
            queue,
            adapter,
            config,
            env_present_mode,
            synced_vsync: None,
            last_acquire: None,
            acquire_interval: None,
            acquire_wait_ms: 0.0,
            pipelines,
            terrain,
            water,
            skinned,
            crowd,
            sky,
            shadow,
            cloud_shadow,
            shadow_vp: [glam::Mat4::IDENTITY; shadow::CASCADE_COUNT],
            shadow_draw: [true; shadow::CASCADE_COUNT],
            frame_no: 0,
            moved_at: HashMap::default(),
            carried: Default::default(),
            rigid_moves: HashMap::default(),
            new_pictures: HashMap::default(),
            settling: std::collections::VecDeque::new(),
            lost: super::lost::LostWatch::default(),
            static_shadow_epoch: 0,
            lamp_shadow_epoch: 0,
            clipmap: None,
            portal_grass: None,
            portal_grass_input: None,
            portal_grass_live: false,
            portal_grass_used: false,
            scene_view_proj: glam::Mat4::IDENTITY,
            portal,
            depth_view,
            depth_texture,
            water_gpu,
            still_only_water: None,
            main_uniform_slot: 0,
            ssao,
            reflect,
            view_aspect: None,
            ao_active: false,
            gi,
            voxel,
            gpu_meshes: HashMap::default(),
            draw_records: HashMap::default(),
            prepacked: HashMap::default(),
            arenas: geometry::MeshArenas::default(),
            multi_draw,
            gpu_scene: gpu_scene_on.then(gpu_scene::GpuScene::default),
            shadow_scene,
            static_caster_gen: [0; shadow::CASCADE_COUNT],
            shadow_cache_policy: shadow::CascadeCachePolicy::default(),
            materials_synced: 0,
            bindless,
            gpu_instance_batches: HashMap::default(),
            gpu_batch_sources: Vec::new(),
            gpu_batch_sources_stale: false,
            gpu_batch_source_scratch: Vec::new(),
            gpu_skinned: HashMap::default(),
            cloths: HashMap::default(),
            cloth_places: Vec::new(),
            gpu_skinned_meshes: HashMap::default(),
            skinned_reach: HashMap::default(),
            skin_prep: crate::parallel::Beside::new(),
            skin_warm: HashMap::default(),
            uploads: super::uploads::UploadBudget::new(f32::INFINITY),
            skinned_maps: material::MapCache::default(),
            material_maps: material::MapCache::default(),
            held_maps: HashMap::default(),
            _mipgen: mipgen,
            gpu_textures: HashMap::default(),
            gpu_mesh_albedo: HashMap::default(),
            cutout_albedo: HashMap::default(),
            non_opaque_albedo: HashSet::default(),
            audit_frame: 0,
            reupload_seen: (0, 0),
            world_generation: 0,
            gpu_check_seen: 0,
            rebuild_seen: (0, 0),
            gpu_materials: HashMap::default(),
            gpu_water_materials: HashMap::default(),
            synced_render_epoch: 0,
            synced_instance_epoch: 0,
            scene_touched: Vec::new(),
            shadow_touched: Vec::new(),
            scene_added: Vec::new(),
            scene_removed: Vec::new(),
            shadow_added: Vec::new(),
            shadow_removed: Vec::new(),
            full_syncs: 1,
            scene_gen: 1,
            cull_trace: [0; 5],
            full_sync_sites: HashMap::default(),
            synced_resource_epoch: 0,
            terrain_origin: crate::space::RenderOrigin::default(),
            frustum: Frustum::default(),
            view_eye: glam::Vec3::ZERO,
            size,
            instance_scratch: Vec::new(),
            draw_source_epoch: 0,
            source_opaque: Vec::new(),
            source_opaque_direct: Vec::new(),
            source_terrain: Vec::new(),
            source_transparent: Vec::new(),
            source_water: Vec::new(),
            batch_source_opaque: Vec::new(),
            batch_source_terrain: Vec::new(),
            batch_source_transparent: Vec::new(),
            batch_source_water: Vec::new(),
            terrain_bundle_ids: Vec::new(),
            terrain_bundle: [None, None],
            shadow_source_epoch: 0,
            shadow_mesh_sources: Vec::new(),
            shadow_batch_sources: Vec::new(),
            shadow_bundles: (0..STATIC_SHADOW_SLOT + shadow::CASCADE_COUNT)
                .map(|_| ShadowViewBundles::default())
                .collect(),
            opaque_prepass: OpaqueBundles::default(),
            opaque_world: OpaqueBundles::default(),
            opaque_feed: OpaqueBundles::default(),
            main_land_draws: Default::default(),
            lands: Vec::new(),
            draw_opaque: Vec::new(),
            draw_terrain: Vec::new(),
            draw_transparent: Vec::new(),
            draw_water: Vec::new(),
            batch_opaque: Vec::new(),
            batch_terrain: Vec::new(),
            batch_transparent: Vec::new(),
            transparent_order: Vec::new(),
            source_custom: Vec::new(),
            draw_custom: Vec::new(),
            gpu_custom: Default::default(),
            wait_for_workers: false,
            batch_water: Vec::new(),
            gpu_stats: GpuFrameStats::default(),
            bodies_behind: Vec::new(),
            next_scene_uniform_slot: 0,
            globe: None,
            space_sky: None,
            scene_uniforms_written: bytemuck::Zeroable::zeroed(),
            scene_slots_reserved: 0,
            gpu_profiler,
            instance_cull,
            mega_instances,
            mega_active: false,
            instance_tally: Default::default(),
            mega_tally: Default::default(),
            instance_tris: Default::default(),
            occlusion: {
                let mut o = occlusion;
                o.compact = draw_count;
                o
            },
            occlusion_auto: Default::default(),
            late_draws: Default::default(),
            portal_sight,
            occlusion_active: false,
            occlusion_view_proj: glam::Mat4::IDENTITY,
            prepass_done: false,
            last_color: None,
            last_bare: None,
            capture_next_frame: false,
            capture_bare_next: false,
            fx_volumes,
            veiled: HashSet::default(),
            fx_lines,
            screen_view_fx: None,
            feed_targets: None,
            screen_view_drawn: None,
            particles,
            cpu_spans: crate::cpu_trace::Spans::default(),
            ribbons,
            postprocess,
            taa,
            lens,
            motion,
            taa_frame: 0,
            taa_jitter: glam::Vec2::ZERO,
            render_scale: 1.0,
        })
    }

    /// Apply the world's presentation preference to the surface.
    ///
    /// `ENGINE_PRESENT_MODE` pins the mode for stress tests and overrides the
    /// preference. Without the pin, vsync requests FIFO and vsync off requires
    /// Immediate. A surface that cannot present immediately is a loud
    /// configuration error.
    pub(super) fn apply_present_mode(&mut self, vsync: bool) {
        if self.synced_vsync == Some(vsync) {
            return;
        }
        if let Some(pinned) = self.env_present_mode {
            if self.config.present_mode != pinned {
                self.config.present_mode = pinned;
                lock_surface(&self.surface).configure(&self.device, &self.config);
            }
            self.synced_vsync = Some(vsync);
            return;
        }
        let caps = lock_surface(&self.surface).get_capabilities(&self.adapter);
        let requested = resolve_present_mode(vsync, &caps.present_modes);
        if requested != self.config.present_mode {
            self.config.present_mode = requested;
            lock_surface(&self.surface).configure(&self.device, &self.config);
        }
        self.synced_vsync = Some(vsync);
    }

    pub fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.size = new_size;
        self.config.width = new_size.width;
        self.config.height = new_size.height;
        audit_note(&format!(
            "resize to {}x{} (frame {})",
            new_size.width, new_size.height, self.audit_frame
        ));
        lock_surface(&self.surface).configure(&self.device, &self.config);
        self.rebuild_screen_targets();
    }

    /// Debugging aid (see `World::request_renderer_rebuild`).
    pub(crate) fn rebuild_if_asked(&mut self, world: &World) {
        let asked = world.renderer_rebuild;
        if asked.0 != self.rebuild_seen.0 {
            audit_note(&format!(
                "surface reconfigured (frame {})",
                self.audit_frame
            ));
            lock_surface(&self.surface).configure(&self.device, &self.config);
        }
        if asked.1 != self.rebuild_seen.1 {
            audit_note(&format!(
                "screen buffers rebuilt (frame {})",
                self.audit_frame
            ));
            self.rebuild_screen_targets();
        }
        self.rebuild_seen = asked;
    }

    /// The size the scene is drawn at: the window's, scaled by the render
    /// scale.
    pub(super) fn scene_size(&self) -> (u32, u32) {
        taa::scaled_size(self.config.width, self.config.height, self.render_scale)
    }

    /// Follow the world's render scale; a new one rebuilds the scene targets.
    pub(super) fn follow_render_scale(&mut self, vw: &View) {
        let scale = render_scale_env()
            .unwrap_or(vw.render_scale())
            .clamp(taa::MIN_RENDER_SCALE, 1.0);
        if (scale - self.render_scale).abs() > 1e-4 {
            self.render_scale = scale;
            self.rebuild_screen_targets();
        }
    }

    /// Everything sized to the window: depth, AO, reflections, post, TAA.
    /// The scene's targets are drawn at the render scale's share of it.
    pub(super) fn rebuild_screen_targets(&mut self) {
        let (sw, sh) = self.scene_size();
        let (depth_texture, depth_view) = create_depth(&self.device, sw, sh);
        self.depth_texture = depth_texture;
        self.depth_view = depth_view;
        self.particles.set_depth(&self.device, &self.depth_texture);
        self.fx_volumes.set_depth(&self.depth_texture);
        self.fx_lines.set_depth(&self.depth_texture);
        self.screen_view_fx_depth();
        self.occlusion.resize(&self.device, &self.depth_texture);
        self.ssao.resize(&self.device, &self.depth_texture, sw, sh);
        self.shadow
            .set_ao_view(&self.device, self.ssao.view().clone());
        self.reflect.resize(&self.device, sw, sh);
        self.shadow.set_reflection_views(
            &self.device,
            self.reflect.ssr_view().clone(),
            self.reflect.ssr_depth_view().clone(),
            self.reflect.probe_view().clone(),
        );
        self.pipelines
            .rebuild_scene_bind_groups(&self.device, &self.shadow);
        // The terrain bundle holds the old scene bind group.
        self.terrain_bundle_ids.clear();
        self.terrain_bundle = [None, None];
        self.portal.resize();
        self.postprocess.resize(
            &self.device,
            (sw, sh),
            self.config.width,
            self.config.height,
        );
        self.taa.resize(
            &self.device,
            &self.depth_texture,
            self.config.width,
            self.config.height,
        );
        self.postprocess
            .set_taa_views(&self.device, self.taa.history_views());
        self.lens.resize();
        self.last_color = None;
        self.last_bare = None;
        self.water_gpu.resize();
    }

    /// The adapter and driver this renderer runs on.
    pub fn gpu_info(&self) -> crate::gpu_info::GpuInfo {
        let i = self.adapter.get_info();
        crate::gpu_info::GpuInfo {
            name: i.name,
            vendor: i.vendor,
            driver: i.driver,
            driver_info: i.driver_info,
            backend: format!("{:?}", i.backend),
        }
    }

    /// The eye adaptation's correction this frame, in stops.
    pub fn eye_stops(&self) -> f32 {
        self.postprocess.eye_stops()
    }

    /// The custom materials compiled and drawn with.
    pub fn compiled_materials(
        &self,
    ) -> impl Iterator<Item = crate::custom_material::CustomMaterialId> + '_ {
        self.gpu_custom.ids()
    }

    pub fn take_gpu_stats(&mut self) -> GpuFrameStats {
        if self.cpu_spans.print {
            let s = &self.gpu_stats;
            let t = &mut self.cull_trace;
            t[0] += 1;
            t[1] += u64::from(s.cull_views);
            t[2] += u64::from(s.compute_culls);
            t[3] += u64::from(s.cull_dispatches);
            t[4] += s.cull_instances;
            if t[0] >= 120 {
                let n = t[0] as f64;
                eprintln!(
                    "instance cull per frame: {:.1} views, {:.0} batches, {:.0} dispatches, {:.0} instances; {} batches held",
                    t[1] as f64 / n,
                    t[2] as f64 / n,
                    t[3] as f64 / n,
                    t[4] as f64 / n,
                    self.gpu_instance_batches.len()
                );
                *t = [0; 5];
            }
        }
        std::mem::take(&mut self.gpu_stats)
    }
}

/// The format a surface is drawn to. A page's canvas has no sRGB format, but
/// can be seen as one; a window offers its own.
pub(super) fn seen_as(surface: wgpu::TextureFormat) -> wgpu::TextureFormat {
    if crate::platform::WEB {
        surface.add_srgb_suffix()
    } else {
        surface
    }
}

/// The limits every device asks for: the defaults, with room for the
/// textures the lit shaders read (the scene's shadow, light, reflection,
/// decal and cloud shadow maps plus a material's or the ground's own), which
/// is more than the default 16 per stage. Every desktop GPU offers it.
pub(super) fn scene_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let base = wgpu::Limits::default();
    let card = adapter.limits();
    wgpu::Limits {
        max_sampled_textures_per_shader_stage: card
            .max_sampled_textures_per_shader_stage
            .clamp(16, 32),
        // (A browser counts what a pipeline's layout names, used or not.)
        #[cfg(target_arch = "wasm32")]
        max_storage_buffers_per_shader_stage: card
            .max_storage_buffers_per_shader_stage
            .clamp(8, 16),
        // Big scenes outgrow the portable 128 MiB storage binding and 256 MiB
        // buffer (the instance mega-buffer reached 192 MiB after a doorway
        // into a town). Ask for what the card offers, up to 1 GiB / 2 GiB.
        max_storage_buffer_binding_size: card.max_storage_buffer_binding_size.min(1 << 30),
        max_buffer_size: card.max_buffer_size.min(2 << 30),
        ..base
    }
}
