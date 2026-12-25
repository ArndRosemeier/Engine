//! Shared character and ground material transitions on a Vulkan device.
use super::*;

#[test]
#[ignore = "full"]
#[allow(deprecated)]
fn adaptive_gpu() {
    use crate::prelude::*;
    use winit::platform::x11::EventLoopBuilderExtX11;
    if !crate::gpu_field::verify::gpu_tests_enabled() {
        return;
    }
    if !crate::env::is_set("DISPLAY") {
        return;
    }
    let _one = mipgen::TEST_DEVICE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ev = winit::event_loop::EventLoop::builder()
        .with_any_thread(true)
        .build()
        .unwrap();
    let win = ev
        .create_window(
            winit::window::Window::default_attributes()
                .with_inner_size(PhysicalSize::new(240, 160)),
        )
        .unwrap();
    let mut gpu = pollster::block_on(Renderer::new(Arc::new(win), Some(1))).unwrap();
    let mut w = World::default();
    // A skinned triangle with many vertices hidden by its outfit. Two
    // instances share the model, with just one close to the camera.
    let mut model = crate::anim::tests::morph_model(Vec::new(), &[]);
    let m = &mut model.meshes[0];
    m.positions.resize(1100, Vec3::ZERO);
    m.normals.resize(1100, Vec3::Z);
    m.uvs.resize(1100, [0., 0.]);
    m.colors.resize(1100, glam::Vec4::ONE);
    m.weights.resize(1100, [1., 0., 0., 0.]);
    m.joints.resize(1100, [0; 4]);
    m.albedo = Some(crate::mesh::AlbedoMap {
        width: 1024,
        height: 1024,
        rgba: vec![255; 1024 * 1024 * 4].into(),
    });
    for mesh in &mut model.meshes {
        mesh.limit_texture_size(512);
        for map in [
            &mesh.albedo,
            &mesh.maps.normal,
            &mesh.maps.orm,
            &mesh.maps.emissive,
        ]
        .into_iter()
        .flatten()
        {
            assert!(map.width <= 512 && map.height <= 512);
        }
    }
    let model = Arc::new(model);
    let layer = crate::texgen::TextureLayer {
        size: 512,
        tile_metres: 2.,
        normal_scale: 1.,
        albedo: vec![255; 512 * 512 * 4].into(),
        normal: vec![128; 512 * 512 * 4].into(),
        orm: vec![200; 512 * 512 * 4].into(),
    };
    let layers = crate::ground_paint::GroundLayers::new(vec![layer.clone(), layer]).unwrap();
    let terrain = crate::voxel_terrain::VoxelTerrain::new(crate::volume::Volume::new(1.))
        .with_ground_layers(Some(layers));
    w.set_voxel_terrain(Some(terrain));
    w.spawn_animated_shared(model.clone(), Place::new(0., 0., 0.))
        .unwrap();
    w.spawn_animated_shared(model, Place::new(0., 0., -50.))
        .unwrap();
    let mut sizes = Vec::new();
    for (used, distance) in [(3000, 1.5), (7100, 60.), (7800, 60.), (3000, 1.5)] {
        for _ in 0..24 {
            w.set_gpu_census(crate::census::GpuCensus {
                vram_budget_mib: 7188,
                vram_used_mib: used,
                ..Default::default()
            });
        }
        w.look_at_up(Vec3::new(0., 1., distance), Vec3::Y, Vec3::Y);
        let start = crate::platform::time::Instant::now();
        for _ in 0..8 {
            let vw = w.view();
            gpu.sync_world(&mut w, &vw);
        }
        while gpu.skin_prep.len() > 0 {
            assert!(start.elapsed().as_secs() < 30, "model never settled");
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(2));
            let vw = w.view();
            gpu.sync_world(&mut w, &vw);
        }
        let vw = w.view();
        let mut lists = crate::scene::FrameLists::default();
        lists.fill(&w, &vw);
        gpu.sync_land_and_water(&w, &vw);
        gpu.render_with(Scene::new(&w, &vw, &lists), |_, _, _, _| {})
            .unwrap();
        gpu.device.poll(wgpu::PollType::Wait).unwrap();
        let c = gpu.gpu_census(0);
        let b = gpu.character_bytes();
        let layers = gpu.ground_paint.layer_bytes();
        println!(
            "pressure={:?} compact={} buffers={} maps={} ground={}",
            w.memory_pressure(),
            c.compact_models,
            b.0,
            b.1,
            layers
        );
        assert_eq!(c.skinned, 2);
        assert_eq!(c.skinned_models, 1);
        assert_eq!(c.compact_models, usize::from(distance > 50.));
        sizes.push((b, layers));
    }
    assert!(
        sizes[1].0 .0 < sizes[0].0 .0 && sizes[1].0 .1 < sizes[0].0 .1 && sizes[1].1 < sizes[0].1
    );
    assert_eq!(sizes[0], sizes[3]);
    w.set_target_fps(Some(60.)).unwrap();
    for _ in 0..100 {
        w.observe_render_cost(0.04, 31.0);
    }
    for _ in 0..6 {
        let vw = w.view();
        gpu.sync_world(&mut w, &vw);
    }
    assert_eq!(gpu.ground_paint.layer_bytes(), sizes[1].1);
    for _ in 0..1300 {
        w.observe_render_cost(0.01, 6.0);
    }
    for _ in 0..8 {
        let vw = w.view();
        gpu.sync_world(&mut w, &vw);
    }
    assert_eq!(gpu.ground_paint.layer_bytes(), sizes[0].1);
    gpu.device.poll(wgpu::PollType::Wait).unwrap();
}
