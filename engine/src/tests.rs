use crate::advanced::Volume;
use crate::color::{rgb, Color};
use crate::error::EngineError;
use crate::limits::EngineLimits;
use crate::mesh::Mesh;
use crate::model::Model;
use crate::place::Place;
use crate::world::Frame;
use glam::Vec3;
use std::path::PathBuf;

/// An opaque one-metre floor patch, for tests that only need some geometry.
fn unit_quad() -> Mesh {
    let mut m = Mesh::new();
    let a = m.add_point((0.0, 0.0, 0.0)).unwrap();
    let b = m.add_point((1.0, 0.0, 0.0)).unwrap();
    let c = m.add_point((1.0, 0.0, 1.0)).unwrap();
    let d = m.add_point((0.0, 0.0, 1.0)).unwrap();
    m.add_face(&[a, b, c, d]).unwrap();
    m
}

#[test]
fn mesh_quad_builds_two_triangles() {
    let mut m = Mesh::new();
    let a = m.add_point(Vec3::ZERO).unwrap();
    let b = m.add_point(Vec3::X).unwrap();
    let c = m.add_point(Vec3::new(1.0, 1.0, 0.0)).unwrap();
    let d = m.add_point(Vec3::Y).unwrap();
    m.add_face(&[a, b, c, d]).unwrap();
    let built = m.build();
    assert_eq!(built.index_count(), 6);
    assert_eq!(built.vertex_count(), 6);
    assert!(built.normals.iter().all(|n| n.length() > 0.9));
}

#[test]
fn mesh_build_smooth_shares_normals_across_ridge() {
    // Two quads meeting at a ridge — flat build has discontinuous normals;
    // smooth build averages at the shared authoring points.
    let mut m = Mesh::new();
    let p00 = m.add_point(Vec3::new(0.0, 0.0, 0.0)).unwrap();
    let p10 = m.add_point(Vec3::new(1.0, 0.0, 0.0)).unwrap();
    let p20 = m.add_point(Vec3::new(2.0, 0.0, 0.0)).unwrap();
    let p01 = m.add_point(Vec3::new(0.0, 0.5, 1.0)).unwrap();
    let p11 = m.add_point(Vec3::new(1.0, 1.0, 1.0)).unwrap();
    let p21 = m.add_point(Vec3::new(2.0, 0.5, 1.0)).unwrap();
    m.add_quad(p00, p01, p11, p10).unwrap();
    m.add_quad(p10, p11, p21, p20).unwrap();
    let flat = m.build();
    let smooth = m.build_smooth();
    assert_eq!(
        smooth.vertex_count(),
        6,
        "smooth bake shares authoring points"
    );
    assert_eq!(smooth.index_count(), 12);
    assert!(
        smooth.vertex_count() < flat.vertex_count(),
        "indexed smooth must emit fewer GPU verts than the faceted bake"
    );
    // Ridge points p10/p11 are used by both quads; their averaged normal
    // must not match either flat face.
    let ridge = Vec3::new(1.0, 0.0, 0.0);
    let ridge_n = smooth
        .positions
        .iter()
        .zip(smooth.normals.iter())
        .find(|(p, _)| (*p - ridge).length() < 1e-5)
        .map(|(_, n)| *n)
        .expect("ridge vertex");
    let mut max_gap = 0.0_f32;
    for n in &flat.normals {
        max_gap = max_gap.max(1.0 - n.dot(ridge_n));
    }
    assert!(
        max_gap > 0.02,
        "smooth ridge normal should differ from flat faces (gap={max_gap})"
    );
}

#[test]
fn invalid_face_returns_error() {
    let mut m = Mesh::new();
    let a = m.add_point(Vec3::ZERO).unwrap();
    let err = m.add_face(&[a, a]).unwrap_err();
    assert!(matches!(err, EngineError::InvalidMesh(_)));
}

#[test]
fn box_normals_point_outward() {
    let mut m = Mesh::new();
    m.add_box(Vec3::ZERO, Vec3::ONE, Color::WHITE).unwrap();
    let built = m.build();
    for (p, n) in built.positions.iter().zip(built.normals.iter()) {
        assert!(
            p.dot(*n) > 0.0,
            "normal {n} at {p} should point outward from origin-centered box"
        );
    }
}

#[test]
fn volume_sphere_extracts_triangles() {
    let mut v = Volume::new(0.5);
    v.fill_sphere(Vec3::new(8.0, 20.0, 8.0), 3.0);
    let mesh = v.extract_all(rgb(255, 255, 255));
    assert!(mesh.index_count() > 0);
    assert_eq!(mesh.index_count() % 3, 0);
}

#[test]
fn volume_sphere_normals_point_outward() {
    let center = Vec3::new(8.0, 20.0, 8.0);
    let mut v = Volume::new(0.5);
    v.fill_sphere(center, 3.0);
    let mesh = v.extract_all(rgb(255, 255, 255));
    let mut outward = 0;
    let mut total = 0;
    for tri in mesh.indices.chunks_exact(3) {
        let a = mesh.positions[tri[0] as usize];
        let b = mesh.positions[tri[1] as usize];
        let c = mesh.positions[tri[2] as usize];
        let n = (b - a).cross(c - a);
        if n.length_squared() < 1e-10 {
            continue;
        }
        let n = n.normalize();
        let centroid = (a + b + c) / 3.0;
        if (centroid - center).normalize_or_zero().dot(n) > 0.0 {
            outward += 1;
        }
        total += 1;
    }
    assert!(total > 20);
    assert!(
        outward * 100 / total > 80,
        "expected mostly outward faces, got {outward}/{total}"
    );
}

#[test]
fn oversize_paint_hits_resource_limit() {
    let mut v = Volume::new(0.5);
    let limits = EngineLimits {
        max_volume_samples_per_paint: 100,
        ..EngineLimits::default()
    };
    let err = v
        .paint_fn_limited(Vec3::ZERO, Vec3::new(50.0, 50.0, 50.0), &limits, |_| 1.0)
        .unwrap_err();
    assert!(matches!(err, EngineError::ResourceLimit(_)));
}

#[test]
fn gltf_path_escape_rejected() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples/populate_world");
    // Try to escape upward past the allowed root via .. segments after resolve.
    // canonicalize of a file outside base should fail PathNotAllowed when we point
    // at the engine Cargo.toml while base is the example folder.
    let outside = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let err = Model::load_with(&outside, &base, &EngineLimits::default()).unwrap_err();
    assert!(
        matches!(err, EngineError::PathNotAllowed(_)),
        "expected PathNotAllowed, got {err:?}"
    );
}

#[test]
fn gltf_demo_asset_loads() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples/populate_world");
    let path = base.join("assets/lowpoly_tree.gltf");
    let mesh = Model::load_with(path, &base, &EngineLimits::default()).expect("demo glTF");
    assert!(mesh.point_count() > 0);
    assert!(mesh.face_count() > 0);
}

#[test]
fn glb_bin_space_fourcc_is_unknown_chunk_type() {
    let dir = std::env::temp_dir().join(format!("engine-glb-bin-space-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bin_space.glb");
    std::fs::write(&path, crate::model::test_glb_with_bin_space_fourcc()).unwrap();
    let err = Model::load_with(&path, &dir, &EngineLimits::default()).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.to_ascii_lowercase().contains("unknown chunk type"),
        "expected gltf crate unknown chunk type, got {msg}"
    );
}

#[test]
fn blend_or_mask_without_real_alpha_loads_opaque() {
    for mode in ["BLEND", "MASK"] {
        let dir =
            std::env::temp_dir().join(format!("engine-static-{mode}-rgb-{}", std::process::id()));
        crate::model::write_minimal_static_gltf(&dir, mode, true);
        let mesh =
            Model::load_with(dir.join("model.gltf"), &dir, &EngineLimits::default()).unwrap();
        assert!(mesh.face_count() > 0, "{mode}");
    }
}

#[test]
fn place_builds_matrix() {
    let p = Place::new(1.0, 2.0, 3.0).with_yaw_deg(90.0).with_scale(2.0);
    let m = p.to_matrix();
    let t = m.transform_point3(Vec3::ZERO);
    assert!((t - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);
}

#[test]
fn place_stretch_scales_axes_independently() {
    let p = Place::new(0.0, 0.0, 0.0).with_stretch(Vec3::new(2.0, 3.0, 4.0));
    let t = p.to_matrix().transform_point3(Vec3::ONE);
    assert!((t - Vec3::new(2.0, 3.0, 4.0)).length() < 1e-4);
}

#[test]
fn place_pitch_lays_an_opening_on_the_floor() {
    let up = Place::new(0.0, 0.0, 0.0)
        .with_pitch_deg(-90.0)
        .to_matrix()
        .transform_vector3(Vec3::Z);
    assert!(
        up.y > 0.9,
        "pitch −90 must face Mesh::opening +Z at +Y, got {up}"
    );
    let down = Place::new(0.0, 0.0, 0.0)
        .with_pitch_deg(90.0)
        .to_matrix()
        .transform_vector3(Vec3::Z);
    assert!(
        down.y < -0.9,
        "pitch +90 must face Mesh::opening +Z at −Y, got {down}"
    );
}

#[test]
fn frame_first_flag_exists() {
    let f = Frame {
        dt: 0.016,
        time: 0.0,
        fps: 60.0,
        width: 1,
        height: 1,
        aspect: 1.0,
        first: true,
        input: crate::input::Input::new(),
        ui: crate::ui::UiFrame::default(),
        sim: Default::default(),
    };
    assert!(f.first);
}

#[test]
#[ignore = "full"]
fn height_terrain_has_some_water() {
    let t = crate::terrain::HeightTerrain::new(crate::terrain::TerrainRules {
        seed: 9,
        lake_threshold: 0.60,
        ..Default::default()
    });
    let mut water = 0;
    let mut total = 0;
    for z in -120..120 {
        for x in -120..120 {
            if t.sample(x as f32 * 2.0, z as f32 * 2.0).water {
                water += 1;
            }
            total += 1;
        }
    }
    assert!(water > 0, "expected some lake samples");
    assert!(
        water < total / 2,
        "lakes should be occasional, got {water}/{total}"
    );
}

#[test]
#[ignore = "full"]
fn lakes_carve_below_waterline() {
    let water_level = 5.5;
    let t = crate::terrain::HeightTerrain::new(crate::terrain::TerrainRules {
        seed: 19,
        lake_threshold: 0.60,
        water_level,
        ..Default::default()
    });
    let mut water_cells = 0;
    let mut shore_checks = 0;
    for z in -120..120 {
        for x in -120..120 {
            let px = x as f32 * 2.0;
            let pz = z as f32 * 2.0;
            let s = t.sample(px, pz);
            if !s.water {
                assert!(
                    s.height + 1e-3 >= water_level,
                    "dry surface must not undercut the waterline (mesa risk): {}",
                    s.height
                );
                assert!(
                    s.ground + 1e-3 >= water_level,
                    "dry ground must not undercut the waterline: {}",
                    s.ground
                );
                continue;
            }
            water_cells += 1;
            assert!(
                s.ground < water_level,
                "lake bed must sit below waterline (got ground={})",
                s.ground
            );
            assert!(
                (s.height - water_level).abs() < 1e-3,
                "walkable height on water must be water_level"
            );
            for (dx, dz) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                let n = t.sample(px + dx, pz + dz);
                if !n.water {
                    assert!(
                        n.ground + 0.05 >= water_level,
                        "shore undercuts water: shore={} water={}",
                        n.ground,
                        water_level
                    );
                    shore_checks += 1;
                }
            }
        }
    }
    assert!(water_cells > 0, "expected some water");
    assert!(shore_checks > 0, "expected shore samples");
}

#[test]
fn camera_right_xz_matches_follow_view() {
    // look_at_rh side vector is forward × up; for yaw 0 (face +Z) that is −X.
    let right0 = crate::camera::Camera::right_xz(0.0);
    assert!(
        right0.dot(-Vec3::X) > 0.9,
        "yaw 0 follow view: screen-right is −X, got {right0}"
    );
    let f = crate::camera::Camera::facing_xz(35.0);
    let r = crate::camera::Camera::right_xz(35.0);
    let expected = Vec3::new(-f.z, 0.0, f.x);
    assert!(
        r.dot(expected) > 0.99,
        "strafe must match look_at_rh screen-right"
    );
}

#[test]
fn first_person_looks_along_yaw_and_pitch() {
    use crate::camera::{Camera, MAX_PITCH_DEGREES};

    let level = Camera::first_person(Vec3::new(3.0, 2.0, -1.0), 0.0, 0.0);
    assert_eq!(level.eye(), Vec3::new(3.0, 2.0, -1.0));
    let forward = (level.target() - level.eye()).normalize();
    assert!(
        forward.dot(Vec3::Z) > 0.999,
        "yaw 0 must look down +Z, got {forward}"
    );

    let up = Camera::direction(90.0, 45.0);
    assert!(up.y > 0.7 && up.x > 0.7, "yaw 90 pitch 45 goes up and +X");

    // Straight up would collapse the view matrix onto the up axis.
    let steep = Camera::direction(0.0, 200.0);
    assert!(
        steep.y < MAX_PITCH_DEGREES.to_radians().sin() + 1e-6 && steep.y > 0.99,
        "pitch is clamped just short of vertical, got {steep}"
    );
    assert!(steep.is_finite() && steep.length() > 0.99);
}

#[test]
fn walk_height_matches_clipmap_triangle() {
    use crate::proc_terrain::{demo_terrain_rules, ClipmapConfig, HeightField};
    let field = HeightField::new(demo_terrain_rules());
    let cfg = ClipmapConfig {
        rings: 2,
        resolution: 32,
        cell_size: 1.0,
    };
    let focus = Vec3::new(10.0, 0.0, -4.0);
    let x = 12.3;
    let z = -2.7;
    let y = field.walk_height_on_clipmap(x, z, &cfg, focus);
    let cell = cfg.cell_size;
    let cx = (focus.x / cell).floor() * cell;
    let cz = (focus.z / cell).floor() * cell;
    let extent = cell * cfg.resolution as f32;
    let ox = cx - extent * 0.5;
    let oz = cz - extent * 0.5;
    let fx = (x - ox) / cell;
    let fz = (z - oz) / cell;
    let ix = fx.floor();
    let iz = fz.floor();
    let tx = fx - ix;
    let tz = fz - iz;
    let g = |di: f32, dj: f32| {
        field
            .sample(ox + (ix + di) * cell, oz + (iz + dj) * cell)
            .ground
    };
    let h00 = g(0.0, 0.0);
    let h10 = g(1.0, 0.0);
    let h01 = g(0.0, 1.0);
    let h11 = g(1.0, 1.0);
    let expect = if tz >= tx {
        h00 * (1.0 - tz) + h01 * (tz - tx) + h11 * tx
    } else {
        h00 * (1.0 - tx) + h10 * (tx - tz) + h11 * tz
    };
    if !field.sample(x, z).water {
        assert!(
            (y - expect).abs() < 1e-4,
            "walk height {y} != triangle {expect}"
        );
    }
}

#[test]
#[ignore = "full"]
fn terrain_stream_budgets_main_thread_work() {
    use crate::platform::time::{Duration, Instant};
    use crate::terrain::{TerrainRules, TerrainStream};
    use crate::world::World;

    let rules = TerrainRules {
        chunk_cells: 48,
        cell_size: 1.0,
        ..TerrainRules::default()
    };
    // Tiny upload budget so one sync cannot push the whole ring.
    let mut stream = TerrainStream::new(rules, 2).with_budgets(8, 1);
    let mut world = World::new();
    let focus = Vec3::ZERO;

    let t0 = Instant::now();
    stream.sync(&mut world, focus);
    // The budget itself is checked by the counts below. The clock only
    // catches a gross regression: shared CI runners running every test at
    // once made a tight bound (750 ms) fail with nothing wrong.
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "first sync should not build the whole ring on the main thread"
    );
    // Focus chunk is forced in; at most one extra upload same frame.
    assert!(stream.loaded_count() <= 2);
    assert!(stream.loaded_count() >= 1);

    let start = Instant::now();
    while stream.loaded_count() < 25 && start.elapsed() < Duration::from_secs(10) {
        stream.sync(&mut world, focus);
        crate::platform::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        stream.loaded_count(),
        25,
        "ring should fill asynchronously (got {})",
        stream.loaded_count()
    );
}

#[test]
fn height_chunk_builds_quads() {
    let t = crate::terrain::HeightTerrain::new(crate::terrain::TerrainRules::default());
    let mesh = t.build_chunk(0, 0);
    let cells = t.rules().chunk_cells as usize;
    let ground_verts = (cells + 1) * (cells + 1);
    let ground_faces = cells * cells;
    assert!(mesh.point_count() >= ground_verts);
    assert!(mesh.face_count() >= ground_faces);
    let built = mesh.build();
    assert!(built.opaque_index_count > 0);
    assert!(
        built.opaque_index_count <= built.indices.len(),
        "transparent water should partition after opaque land"
    );
}

#[test]
fn rebasing_moves_anchored_entities_but_not_their_global_anchor() {
    use crate::place::GlobalPlace;
    use crate::space::{GlobalPosition, GlobalXZ, RenderOrigin};
    use crate::world::World;

    let mut world = World::new();
    let anchor = GlobalPosition::at(2_500_000.0, 30.0, -1_250_000.0);
    let id = world
        .spawn_anchored(
            Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(200, 200, 200)).unwrap(),
            GlobalPlace::at(anchor).with_yaw_deg(35.0),
        )
        .unwrap();

    world
        .set_render_origin(RenderOrigin::snapped(anchor.horizontal(), 1_000.0).unwrap())
        .unwrap();
    let near = world.entity(id).unwrap().transform.w_axis.truncate();
    assert!(
        near.length() < 2_000.0,
        "anchored entity should sit near the rebased origin, got {near}"
    );

    // A second, far rebase must be derived from the anchor, not from `near`.
    world
        .set_render_origin(RenderOrigin::new(GlobalXZ::at(0.0, 0.0)))
        .unwrap();
    let far = world.entity(id).unwrap().transform.w_axis.truncate();
    assert!((far.x as f64 - anchor.x).abs() < 1.0);
    assert!((far.z as f64 - anchor.z).abs() < 1.0);
    assert!((far.y - 30.0).abs() < 1e-3, "rebase is horizontal only");
}

#[test]
fn anchored_entities_keep_their_mesh_albedo() {
    use crate::place::GlobalPlace;
    use crate::space::GlobalPosition;
    use crate::world::World;

    let mut mesh = Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(255, 255, 255)).unwrap();
    mesh.set_albedo_rgba(
        2,
        2,
        vec![
            120, 70, 30, 255, 160, 100, 45, 255, 90, 45, 20, 255, 190, 130, 65, 255,
        ],
    )
    .unwrap();

    let mut world = World::new();
    let id = world
        .spawn_anchored(
            mesh,
            GlobalPlace::at(GlobalPosition::at(1_000_000.0, 4.0, -2_000_000.0)),
        )
        .unwrap();

    assert!(
        world.entity(id).unwrap().albedo.is_some(),
        "anchored spawn dropped the mesh albedo and would render white"
    );
}

#[test]
fn repeated_rebases_keep_two_anchors_the_same_distance_apart() {
    use crate::place::GlobalPlace;
    use crate::space::{GlobalPosition, GlobalXZ, RenderOrigin};
    use crate::world::World;

    let mut world = World::new();
    let a = GlobalPosition::at(1_000_000.0, 5.0, 1_000_000.0);
    let b = GlobalPosition::at(1_000_037.5, 5.0, 1_000_012.25);
    let ea = world
        .spawn_anchored(
            Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(1, 1, 1)).unwrap(),
            GlobalPlace::at(a),
        )
        .unwrap();
    let eb = world
        .spawn_anchored(
            Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(1, 1, 1)).unwrap(),
            GlobalPlace::at(b),
        )
        .unwrap();

    let expected = ((b.x - a.x).powi(2) + (b.z - a.z).powi(2)).sqrt() as f32;
    for step in 0..6 {
        let origin = GlobalXZ::at(1_000_000.0 + step as f64 * 250_000.0, 1_000_000.0);
        world
            .set_render_origin(RenderOrigin::snapped(origin, 2_000.0).unwrap())
            .unwrap();
        let pa = world.entity(ea).unwrap().transform.w_axis.truncate();
        let pb = world.entity(eb).unwrap().transform.w_axis.truncate();
        let d = (pb - pa).length();
        assert!(
            (d - expected).abs() < 0.01,
            "rebase {step} drifted: {d} vs {expected}"
        );
    }
}

#[test]
fn terrain_texture_phase_is_continuous_across_rebase() {
    use crate::space::{GlobalXZ, RenderOrigin};

    // Two origins one whole tile apart must produce the same sampling phase.
    let tile = 8.0_f32;
    let a = RenderOrigin::new(GlobalXZ::at(1_000_000.0, -3_000.0));
    let b = RenderOrigin::new(GlobalXZ::at(1_000_000.0 + tile as f64 * 512.0, -3_000.0));
    let pa = a.texture_phase(tile);
    let pb = b.texture_phase(tile);
    assert!((pa[0] - pb[0]).abs() < 1e-3);
    assert!((pa[1] - pb[1]).abs() < 1e-3);

    // A world point keeps its UV: render x shrinks by the same amount the phase grows.
    let world_x = 1_000_050.0_f64;
    let ua = (world_x - a.horizontal().x) as f32 + pa[0];
    let ub = (world_x - b.horizontal().x) as f32 + pb[0];
    assert!(
        ((ua - ub) / tile).fract().abs() < 1e-3,
        "uv phase jumped by a fraction of a tile: {ua} vs {ub}"
    );
}

#[test]
fn a_scatter_layer_reuses_its_mesh_when_the_placements_change() {
    use crate::world::World;

    let mut world = World::new();
    let id = world.spawn_instanced(unit_quad());
    assert_eq!(world.entity(id).unwrap().instances.len(), 0);

    let places: Vec<Place> = (0..3)
        .map(|i| Place::new(i as f32 * 2.0, 0.0, 0.0))
        .collect();
    world.set_instances(id, &places).unwrap();
    assert_eq!(world.entity(id).unwrap().instances.len(), 3);

    // Emptying the set hides the layer instead of dropping it back to one copy
    // sitting at the origin.
    world.set_instances(id, &[]).unwrap();
    let e = world.entity(id).unwrap();
    assert!(e.instanced && e.instances.is_empty());
}

#[test]
fn set_instances_keeps_per_instance_tint() {
    use crate::world::World;

    let mut world = World::new();
    let id = world.spawn_instanced(unit_quad());
    let warm = Color {
        r: 1.0,
        g: 0.82,
        b: 0.62,
        a: 1.0,
    };
    let cool = Color {
        r: 0.72,
        g: 0.78,
        b: 0.92,
        a: 1.0,
    };
    world
        .set_instances(
            id,
            &[
                Place::new(0.0, 0.0, 0.0).with_tint(warm),
                Place::new(2.0, 0.0, 0.0).with_tint(cool),
            ],
        )
        .unwrap();
    let e = world.entity(id).unwrap();
    assert_eq!(e.instances.len(), 2);
    assert!((e.instances[0].tint.r - warm.r).abs() < 1e-5);
    assert!((e.instances[0].tint.b - warm.b).abs() < 1e-5);
    assert!((e.instances[1].tint.r - cool.r).abs() < 1e-5);
    assert!((e.instances[1].tint.b - cool.b).abs() < 1e-5);
    assert!(
        (e.instances[0].tint.r - e.instances[1].tint.r).abs() > 0.2,
        "tints must stay distinct on the entity"
    );
}

#[test]
fn an_instance_slot_can_reserve_gpu_capacity_without_drawing() {
    use crate::world::World;

    let mut world = World::new();
    let id = world.spawn_instanced(unit_quad());
    world.reserve_instances(id, 1_024).expect("reserve");
    let entity = world.entity(id).expect("instanced entity");
    assert_eq!(entity.instance_reserve, 1_024);
    assert!(
        entity.instances.is_empty(),
        "reserved capacity must not create visible instances"
    );
}

#[test]
fn static_render_epoch_changes_only_for_effective_render_mutations() {
    use crate::world::World;

    let mut world = World::new();
    let initial = world.render_epoch();
    let id = world.spawn_instanced(unit_quad());
    assert_eq!(world.render_epoch(), initial);
    assert_eq!(world.take_members().0, vec![id]);

    let unchanged = world.render_epoch();
    world.set_casts_shadow(id, true).expect("same shadow state");
    assert_eq!(world.render_epoch(), unchanged);

    // Filling an instanced entity's list is only a touch.
    world
        .set_instances(id, &[Place::new(2.0, 0.0, 0.0)])
        .expect("instance placement");
    assert_eq!(world.render_epoch(), unchanged);
    assert_eq!(world.take_touched(), vec![id]);
}

#[test]
fn resource_epoch_changes_when_a_texture_is_created() {
    use crate::world::World;

    let mut world = World::new();
    let initial = world.resource_epoch();
    world
        .create_texture_rgba(1, 1, vec![255, 255, 255, 255])
        .expect("one-pixel texture");
    assert!(world.resource_epoch() > initial);
}

#[test]
fn a_picture_new_to_the_renderer_comes_with_a_new_thing_or_a_moved_render_epoch() {
    use crate::world::World;

    // The renderer makes materials for the pictures of new things only,
    // unless the render epoch moved: these two must cover every way a
    // thing gets a picture.
    let mut world = World::new();
    let white = world
        .create_texture_rgba(1, 1, vec![255; 4])
        .expect("one-pixel texture");
    let red = world
        .create_texture_rgba(1, 1, vec![255, 0, 0, 255])
        .expect("one-pixel texture");
    let id = world.spawn(unit_quad());
    let epoch = world.render_epoch();
    world.set_entity_texture(id, white).expect("a picture");
    assert_eq!(world.render_epoch(), epoch, "a new thing needs no epoch");
    assert_eq!(world.fresh_albedos().collect::<Vec<_>>(), vec![white]);
    assert!(world.picture_budget_spent(), "two pictures wait to go up");

    // Once the renderer took the new things, none is fresh.
    world.take_members();
    assert!(!world.picture_budget_spent());
    assert_eq!(world.fresh_albedos().count(), 0);
    world.set_entity_texture(id, red).expect("another picture");
    assert!(
        world.render_epoch() > epoch,
        "an older thing moves the epoch"
    );
}

#[test]
fn moving_or_scattering_an_entity_bumps_xform_rev() {
    use crate::world::World;

    let mut world = World::new();
    let id = world.spawn(unit_quad());
    let rev = world.entity(id).unwrap().xform_rev;
    world.set_place(id, Place::new(3.0, 0.0, 1.0)).unwrap();
    assert_ne!(world.entity(id).unwrap().xform_rev, rev);

    let scatter = world.spawn_instanced(unit_quad());
    let rev = world.entity(scatter).unwrap().xform_rev;
    world
        .set_instances(scatter, &[Place::new(1.0, 0.0, 0.0)])
        .unwrap();
    assert_ne!(world.entity(scatter).unwrap().xform_rev, rev);
}

#[test]
fn spawn_instanced_like_shares_albedo_and_owns_no_mesh() {
    use crate::world::World;

    let mut world = World::new();
    let proto = world.spawn_instanced(unit_quad());
    let like = world.spawn_instanced_like(proto).expect("like");
    assert_eq!(world.entity(like).unwrap().instance_of(), Some(proto));
    assert_eq!(world.entity(like).unwrap().mesh().vertex_count(), 0);
    assert!(world.entity(like).unwrap().instanced);
    world
        .set_instances(like, &[Place::new(2.0, 0.0, 0.0)])
        .unwrap();
    assert_eq!(world.entity(like).unwrap().instances.len(), 1);
    assert!(world.spawn_instanced_like(like).is_err());
}

#[test]
fn placing_instances_on_a_plain_entity_is_an_error() {
    use crate::world::World;

    let mut world = World::new();
    let id = world.spawn(unit_quad());
    assert!(world
        .set_instances(id, &[Place::new(1.0, 0.0, 0.0)])
        .is_err());
}

#[test]
fn default_mesh_material_is_the_valid_renderer_default() {
    assert_eq!(
        crate::mesh::Mesh::new().surface_material(),
        crate::mesh::SurfaceMaterial::DEFAULT
    );
    assert_eq!(
        crate::mesh::SurfaceMaterial::default(),
        crate::mesh::SurfaceMaterial::DEFAULT
    );
}

#[test]
fn a_translucent_chunk_layer_becomes_water_and_an_opaque_one_ground() {
    use crate::color::rgba;
    use crate::space::{ChunkCoord, ChunkId, ChunkLayer, GlobalXZ};
    use crate::texture::{TerrainAlbedo, TerrainMaterialDesc, WaterMaterialDesc};
    use crate::world::{SurfaceMaterialRef, World};

    let mut world = World::new();
    let grass = world
        .create_terrain_albedo(TerrainAlbedo::Grass, 16, 1)
        .unwrap();
    let grass_dry = world
        .create_terrain_albedo(TerrainAlbedo::GrassDry, 16, 4)
        .unwrap();
    let grass_moor = world
        .create_terrain_albedo(TerrainAlbedo::GrassMoor, 16, 5)
        .unwrap();
    let mud = world
        .create_terrain_albedo(TerrainAlbedo::Mud, 16, 6)
        .unwrap();
    let tundra = world
        .create_terrain_albedo(TerrainAlbedo::Tundra, 16, 7)
        .unwrap();
    let scree = world
        .create_terrain_albedo(TerrainAlbedo::Scree, 16, 8)
        .unwrap();
    let sand = world
        .create_terrain_albedo(TerrainAlbedo::Sand, 16, 2)
        .unwrap();
    let rock = world
        .create_terrain_albedo(TerrainAlbedo::Rock, 16, 3)
        .unwrap();
    let ground = world
        .create_terrain_material(TerrainMaterialDesc {
            grass,
            grass_dry,
            grass_moor,
            mud,
            tundra,
            scree,
            sand,
            rock,
            ..TerrainMaterialDesc::default()
        })
        .unwrap();
    let water = world
        .create_water_material(WaterMaterialDesc::default())
        .unwrap();
    world.set_default_terrain_material(Some(ground));
    world.set_default_water_material(Some(water));

    let anchor = GlobalXZ::at(0.0, 0.0).with_height(0.0).unwrap();
    let coord = ChunkCoord::new(0, 0);

    let land = world
        .set_anchored_chunk(
            ChunkId::new(coord, ChunkLayer::Land),
            anchor,
            unit_quad().build(),
        )
        .unwrap();
    let mut sheet = Mesh::new();
    let a = sheet.add_point((0.0, 0.0, 0.0)).unwrap();
    let b = sheet.add_point((1.0, 0.0, 0.0)).unwrap();
    let c = sheet.add_point((0.0, 0.0, 1.0)).unwrap();
    for p in [a, b, c] {
        sheet.set_point_color(p, rgba(40, 110, 160, 128)).unwrap();
    }
    sheet.add_triangle(a, b, c).unwrap();
    let wet = world
        .set_anchored_chunk(
            ChunkId::new(coord, ChunkLayer::Water),
            anchor,
            sheet.build(),
        )
        .unwrap();

    assert_eq!(
        world.entity(land).unwrap().material(),
        Some(SurfaceMaterialRef::Terrain(ground))
    );
    assert_eq!(
        world.entity(wet).unwrap().material(),
        Some(SurfaceMaterialRef::Water(water))
    );
}

#[test]
fn a_mouse_click_is_an_edge_and_holding_is_not() {
    use crate::input::MouseButton;
    let mut input = crate::input::Input::new();
    input.set_mouse_button(winit::event::MouseButton::Left, true);
    assert!(input.mouse_clicked(MouseButton::Left));
    assert!(input.mouse_down(MouseButton::Left));

    // Holding the button must not read as a click again, or a game that
    // captures the pointer on click would fight the player every frame.
    input.end_frame();
    assert!(!input.mouse_clicked(MouseButton::Left));
    assert!(input.mouse_down(MouseButton::Left));

    input.set_mouse_button(winit::event::MouseButton::Left, false);
    assert!(!input.mouse_down(MouseButton::Left));
}

#[test]
fn byte_colours_arrive_in_the_same_space_textures_do() {
    // Bytes are authored in sRGB; the GPU shades in linear. Handing 128 through
    // as 0.502 made every hand-written colour render pale and washed out next
    // to a texture, which the hardware decodes properly.
    let c = rgb(255, 0, 128);
    assert!((c.r - 1.0).abs() < 1e-5);
    assert!(c.g.abs() < 1e-5);
    assert!((c.b - 0.2158).abs() < 1e-3, "mid grey came out {}", c.b);
    assert!((c.a - 1.0).abs() < 1e-5);
}

#[test]
fn transparent_faces_draw_after_opaque() {
    use crate::color::rgba;
    let mut m = Mesh::new();
    let a = m.add_point((0.0, 0.0, 0.0)).unwrap();
    let b = m.add_point((1.0, 0.0, 0.0)).unwrap();
    let c = m.add_point((0.0, 0.0, 1.0)).unwrap();
    m.set_point_color(a, rgba(0, 0, 255, 128)).unwrap();
    m.set_point_color(b, rgba(0, 0, 255, 128)).unwrap();
    m.set_point_color(c, rgba(0, 0, 255, 128)).unwrap();
    m.add_triangle(a, b, c).unwrap();
    let d = m.add_point((0.0, 1.0, 0.0)).unwrap();
    let e = m.add_point((1.0, 1.0, 0.0)).unwrap();
    let f = m.add_point((0.0, 1.0, 1.0)).unwrap();
    m.set_point_color(d, rgb(255, 0, 0)).unwrap();
    m.set_point_color(e, rgb(255, 0, 0)).unwrap();
    m.set_point_color(f, rgb(255, 0, 0)).unwrap();
    m.add_triangle(d, e, f).unwrap();
    let built = m.build();
    assert_eq!(built.opaque_index_count, 3);
    assert_eq!(built.indices.len(), 6);
    assert!(built.colors[0].w > 0.99);
    assert!(built.colors[3].w < 0.99);
}

#[test]
fn a_daylight_sky_is_deeper_at_the_zenith() {
    let sky = crate::Sky::daylight();
    let zenith = sky.zenith.r + sky.zenith.g + sky.zenith.b;
    let horizon = sky.horizon.r + sky.horizon.g + sky.horizon.b;
    assert!(
        horizon > zenith,
        "horizon {horizon} should be paler than zenith {zenith}"
    );
    assert!(sky.zenith.b > sky.zenith.r);
    assert!(sky.sun_size_degrees > 0.0);
    assert!(sky.sun_bloom_degrees > sky.sun_size_degrees);
}

#[test]
fn a_world_can_wear_a_sky() {
    let mut world = crate::World::default();
    assert!(world.sky().is_none());
    world.set_sky(Some(crate::Sky::daylight()));
    assert_eq!(world.sky(), Some(crate::Sky::daylight()));
}

#[test]
fn hitch_spans_are_taken_once() {
    let mut world = crate::World::default();
    world.hitch_span("fauna", 4.5, "agents=12 born=2");
    world.hitch_span("stream", 1.0, "resident=8");
    let notes = world.take_hitch_spans();
    assert_eq!(notes.len(), 2);
    assert_eq!(notes[0].name, "fauna");
    assert_eq!(notes[0].ms, 4.5);
    assert!(world.take_hitch_spans().is_empty());
}

#[test]
fn hitch_log_is_off_until_a_path_is_set() {
    let mut world = crate::World::default();
    assert!(world.hitch_log().is_none());
    world.set_hitch_log(Some(std::path::PathBuf::from("hitch.log")));
    assert_eq!(world.hitch_log().unwrap().as_os_str(), "hitch.log");
    world.set_hitch_log(None);
    assert!(world.hitch_log().is_none());
}

#[test]
fn like_entities_inherit_whether_they_cast_shadow() {
    let mut world = crate::World::default();
    let proto = world.spawn_instanced(unit_quad());
    world.set_casts_shadow(proto, false).expect("proto");
    let like = world.spawn_instanced_like(proto).expect("like");
    assert!(!world.entity(like).expect("like").casts_shadow());
    let caster = world.spawn_instanced(unit_quad());
    let like_cast = world.spawn_instanced_like(caster).expect("caster like");
    assert!(world.entity(like_cast).expect("caster like").casts_shadow());
}

#[test]
fn the_default_space_draws_the_outdoor_environment() {
    let world = crate::World::default();
    assert!(world.space_draws_environment(crate::SpaceId::DEFAULT));
}

#[test]
fn a_named_space_can_opt_into_the_outdoor_environment() {
    let mut world = crate::World::default();
    let travel = world.space("travel").unwrap();
    assert!(
        !world.space_draws_environment(travel),
        "a named space starts without sky and clipmap"
    );
    world.set_space_draws_environment(travel, true).unwrap();
    assert!(world.space_draws_environment(travel));
    world.set_space_draws_environment(travel, false).unwrap();
    assert!(!world.space_draws_environment(travel));
    assert!(
        world.space_draws_environment(crate::SpaceId::DEFAULT),
        "opting a named space in or out must not change the default space"
    );
}

#[test]
fn the_default_space_cannot_drop_the_outdoor_environment() {
    let mut world = crate::World::default();
    let err = world
        .set_space_draws_environment(crate::SpaceId::DEFAULT, false)
        .unwrap_err();
    assert!(matches!(err, EngineError::InvalidValue(_)));
    assert!(world.space_draws_environment(crate::SpaceId::DEFAULT));
}

#[test]
fn environment_opt_in_rejects_an_unknown_space() {
    let mut world = crate::World::default();
    let err = world
        .set_space_draws_environment(crate::SpaceId::from_raw(99), true)
        .unwrap_err();
    assert!(matches!(err, EngineError::InvalidValue(_)));
}

#[test]
fn opening_faces_plus_z() {
    let mesh = Mesh::opening(1.2, 2.2).unwrap();
    let built = mesh.build();
    assert_eq!(built.triangle_count(), 2);
    assert!(built.normals.iter().all(|n| n.z > 0.9));
}

#[test]
fn spaces_keep_spawns_apart() {
    let mut world = crate::World::default();
    let house = world.space("house").unwrap();
    let yard = world.spawn(unit_quad());
    let table = world.spawn_in(house, unit_quad()).unwrap();
    assert_eq!(world.entity(yard).unwrap().space(), crate::SpaceId::DEFAULT);
    assert_eq!(world.entity(table).unwrap().space(), house);
    world.live_in(house).unwrap();
    assert_eq!(world.living_in(), house);
}

#[test]
fn portals_doorway_stays_visible_inches_from_plane() {
    use crate::camera::Camera;
    let mut world = crate::World::default();
    let house = world.space("house").unwrap();
    let door_out = world
        .place(
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, -3.0).with_yaw_deg(180.0),
        )
        .unwrap();
    let door_in = world
        .place_in(
            house,
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, -4.0),
        )
        .unwrap();
    world
        .create_portal(door_out, door_in, crate::PortalSettings::TELEPORTING)
        .unwrap();
    let look = Camera::direction(180.0, 0.0);
    let plane = world.portal_plane(door_in).unwrap();
    for z in [-3.96_f32, -3.92, -3.88] {
        let eye = Vec3::new(0.0, 1.6, z);
        let dist = plane.signed_distance(eye);
        let portals = world.visible_portals(eye, look, house).unwrap();
        assert!(
            !portals.is_empty(),
            "portal should stay visible at z={z}, dist={dist}"
        );
    }
}

#[test]
fn walking_through_a_door_switches_space() {
    let mut world = crate::World::default();
    let house = world.space("house").unwrap();
    let outside = world
        .place(
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, -1.2).with_yaw_deg(180.0),
        )
        .unwrap();
    let inside = world
        .place_in(
            house,
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, -3.0),
        )
        .unwrap();
    world
        .create_portal(outside, inside, crate::PortalSettings::TELEPORTING)
        .unwrap();

    let mut pos = Vec3::new(0.0, 1.6, -6.0);
    let mut yaw = 0.0_f32;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.z = 0.0;
    let entered = world.travel(&mut pos, &mut yaw);
    assert_eq!(entered, Some(house));
    assert_eq!(world.living_in(), house);
    assert!(pos.z > -3.0, "should stand inside the room, pos={pos}");
    assert!(yaw.abs() < 5.0, "forward should still be +Z, yaw={yaw}");
}

#[test]
fn view_only_portal_does_not_teleport() {
    let mut world = crate::World::default();
    let house = world.space("house").unwrap();
    let outside = world
        .place(
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, -1.2).with_yaw_deg(180.0),
        )
        .unwrap();
    let inside = world
        .place_in(
            house,
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, -3.0),
        )
        .unwrap();
    world
        .create_portal(outside, inside, crate::PortalSettings::VIEW_ONLY)
        .unwrap();

    let mut pos = Vec3::new(0.0, 1.6, -6.0);
    let mut yaw = 0.0_f32;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.z = 0.0;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    assert_eq!(world.living_in(), crate::SpaceId::DEFAULT);
    assert!(
        !world.portals().is_empty() && !world.portals()[0].teleports(),
        "portal should still render but not teleport"
    );
}

#[test]
fn same_space_portals_work_in_both_directions() {
    let mut world = crate::World::default();
    let a = world
        .place(Mesh::opening(1.2, 2.2).unwrap(), Place::new(0.0, 1.1, -4.0))
        .unwrap();
    let b = world
        .place(
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, 4.0).with_yaw_deg(180.0),
        )
        .unwrap();
    world
        .create_portal(a, b, crate::PortalSettings::TELEPORTING)
        .unwrap();

    let mut pos = Vec3::new(0.0, 1.6, 0.0);
    let mut yaw = 180.0_f32;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.z = -5.0;
    assert_eq!(
        world.travel(&mut pos, &mut yaw),
        Some(crate::SpaceId::DEFAULT)
    );
    assert!(
        pos.z >= 3.0,
        "walking into A should come out near B, pos={pos}"
    );

    pos = Vec3::new(0.0, 1.6, 2.0);
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.z = 5.0;
    assert_eq!(
        world.travel(&mut pos, &mut yaw),
        Some(crate::SpaceId::DEFAULT)
    );
    assert!(
        pos.z <= -3.0,
        "walking into B should come out near A, pos={pos}"
    );
}

#[test]
fn disabled_portal_openings_remain_stencil_only() {
    let mut world = crate::World::default();
    let house = world.space("disabled-portal-house").unwrap();
    let outside = world
        .place(Mesh::opening(1.2, 2.2).unwrap(), Place::default())
        .unwrap();
    world.in_space(house).unwrap();
    let inside = world
        .place(Mesh::opening(1.2, 2.2).unwrap(), Place::default())
        .unwrap();
    world.in_space(crate::SpaceId::DEFAULT).unwrap();
    let portal = world
        .create_portal(outside, inside, crate::PortalSettings::TELEPORTING)
        .unwrap();
    let epoch = world.render_epoch();
    world.set_portal_enabled(portal, false).unwrap();
    assert!(world.is_portal_surface(outside));
    assert!(world.is_portal_surface(inside));
    assert!(world
        .visible_portals(Vec3::Z, -Vec3::Z, crate::SpaceId::DEFAULT)
        .unwrap()
        .is_empty());
    // Switching a portal is cheap: no full renderer rebuild (rifts switch per cast).
    world.set_portal_enabled(portal, true).unwrap();
    assert_eq!(world.render_epoch(), epoch);
}
/// A doorway that works from both sides: two portals back to back.
fn two_sided_doorway(world: &mut crate::World) -> [crate::EntityId; 4] {
    let far = Vec3::new(2000.0, 1.1, 0.0);
    let mut open = |at: Vec3, yaw: f32| {
        world
            .place(
                Mesh::opening(1.2, 2.2).unwrap(),
                Place::new(at.x, at.y, at.z).with_yaw_deg(yaw),
            )
            .unwrap()
    };
    // Fronts: the near end faces +Z, the far end -Z; backs the other way.
    let a = open(Vec3::new(0.0, 1.1, 0.0), 0.0);
    let b = open(far, 180.0);
    let a_back = open(Vec3::new(0.0, 1.1, 0.0), 180.0);
    let b_back = open(far, 0.0);
    world
        .create_portal(a, b, crate::PortalSettings::TELEPORTING)
        .unwrap();
    world
        .create_portal(a_back, b_back, crate::PortalSettings::TELEPORTING)
        .unwrap();
    [a, b, a_back, b_back]
}

#[test]
fn a_two_sided_doorway_shows_one_face_from_each_side() {
    let mut world = crate::World::default();
    let [a, b, a_back, b_back] = two_sided_doorway(&mut world);
    let space = crate::SpaceId::DEFAULT;
    // From the front only the front face is looked through, from behind
    // only the back face.
    let eye = Vec3::new(0.0, 1.6, 5.0);
    // (The list is of openings faced, nearest first: the far end, 2 km to
    // the side, may be in it too; the renderer's frustum drops that one.)
    let front = world.visible_portals(eye, -Vec3::Z, space).unwrap();
    assert_eq!((front[0].src, front[0].dst), (a, b));
    assert!(front.iter().all(|p| p.src != a_back));
    let behind = world
        .visible_portals(Vec3::new(0.0, 1.6, -5.0), Vec3::Z, space)
        .unwrap();
    assert_eq!((behind[0].src, behind[0].dst), (a_back, b_back));
    assert!(behind.iter().all(|p| p.src != a));
    // The view through the front comes out of the far end's front. The far
    // end's back face lies in that same plane, facing the view's eye: it
    // must not be looked through (it would show the near side again).
    let through = crate::portal::portal_matrix(front[0].src_transform, front[0].dst_transform);
    let (eye2, look2) = (
        through.transform_point3(eye),
        through.transform_vector3(-Vec3::Z),
    );
    let unfiltered = world.visible_portals(eye2, look2, space).unwrap();
    assert!(unfiltered.iter().any(|p| p.src == b_back));
    let entry = Some((front[0].dst_center, front[0].dst_normal));
    let past = world
        .visible_portals_past(eye2, look2, space, entry)
        .unwrap();
    assert!(past.iter().all(|p| p.src != b_back && p.src != b));
    // An opening well in front of the plane the view came out of still shows.
    let beyond = world
        .place(
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(2000.0, 1.1, -8.0).with_yaw_deg(0.0),
        )
        .unwrap();
    let elsewhere = world
        .place(
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(-500.0, 1.1, 0.0),
        )
        .unwrap();
    world
        .create_portal(beyond, elsewhere, crate::PortalSettings::TELEPORTING)
        .unwrap();
    let seen = world
        .visible_portals_past(eye2, look2, space, entry)
        .unwrap();
    assert!(seen.iter().any(|p| p.src == beyond));
}

#[test]
fn a_two_sided_doorway_is_walked_through_from_both_sides() {
    // From the front: out of the far end's front, walking on.
    let mut world = crate::World::default();
    two_sided_doorway(&mut world);
    let mut pos = Vec3::new(0.2, 1.6, 1.0);
    let mut yaw = 180.0_f32;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.z = -0.1;
    assert!(world.travel(&mut pos, &mut yaw).is_some());
    // The far end's front faces -Z.
    assert!((pos.x - 2000.2).abs() < 1e-2 && pos.z < 0.0, "at {pos}");
    assert!(crate::angle::turn_deg(yaw, 180.0).abs() < 1e-2);
    // Walking on does not fall back through the far end's back face.
    pos.z -= 0.5;
    assert!(world.travel(&mut pos, &mut yaw).is_none());

    // From behind: out of the far end's back, walking on.
    let mut world = crate::World::default();
    two_sided_doorway(&mut world);
    let mut pos = Vec3::new(0.2, 1.6, -1.0);
    let mut yaw = 0.0_f32;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.z = 0.1;
    assert!(world.travel(&mut pos, &mut yaw).is_some());
    assert!((pos.x - 2000.2).abs() < 1e-2 && pos.z > 0.0, "at {pos}");
    assert!(crate::angle::wrap_deg(yaw).abs() < 1e-2);
    pos.z += 0.5;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
}

#[test]
fn destroy_portal_stops_crossing() {
    let mut world = crate::World::default();
    let house = world.space("house").unwrap();
    let outside = world
        .place(
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, -1.2).with_yaw_deg(180.0),
        )
        .unwrap();
    let inside = world
        .place_in(
            house,
            Mesh::opening(1.2, 2.2).unwrap(),
            Place::new(0.0, 1.1, -3.0),
        )
        .unwrap();
    let id = world
        .create_portal(outside, inside, crate::PortalSettings::TELEPORTING)
        .unwrap();
    world.destroy_portal(id).unwrap();
    assert!(world.portals().is_empty());

    let mut pos = Vec3::new(0.0, 1.6, -6.0);
    let mut yaw = 0.0_f32;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.z = 0.0;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    assert_eq!(world.living_in(), crate::SpaceId::DEFAULT);
}

#[test]
fn create_portal_rejects_a_self_door() {
    let mut world = crate::World::default();
    let door = world.spawn(Mesh::opening(1.0, 2.0).unwrap());
    let err = world
        .create_portal(door, door, crate::PortalSettings::TELEPORTING)
        .unwrap_err();
    assert!(matches!(err, EngineError::InvalidValue(_)));
}

#[test]
fn falling_through_a_hatch_switches_space() {
    let mut world = crate::World::default();
    let dungeon = world.space("dungeon").unwrap();
    let outside = world
        .place(
            Mesh::opening(2.0, 2.0).unwrap(),
            Place::new(0.0, 10.0, 0.0).with_pitch_deg(-90.0),
        )
        .unwrap();
    let inside = world
        .place_in(
            dungeon,
            Mesh::opening(2.0, 2.0).unwrap(),
            Place::new(0.0, 4.0, 0.0).with_pitch_deg(90.0),
        )
        .unwrap();
    world
        .create_portal(outside, inside, crate::PortalSettings::TELEPORTING)
        .unwrap();

    let mut pos = Vec3::new(0.0, 11.0, 0.0);
    let mut yaw = 0.0_f32;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.y = 9.0;
    let entered = world.travel(&mut pos, &mut yaw);
    assert_eq!(entered, Some(dungeon));
    assert_eq!(world.living_in(), dungeon);
    assert!(
        pos.y < 4.0,
        "falling in should come out below the mouth, pos={pos}"
    );
    assert!(yaw.abs() < 5.0, "hatch travel must not spin yaw, got {yaw}");

    pos.y = 3.0;
    assert!(world.travel(&mut pos, &mut yaw).is_none());
    pos.y = 5.0;
    let left = world.travel(&mut pos, &mut yaw);
    assert_eq!(left, Some(crate::SpaceId::DEFAULT));
    assert!(
        pos.y > 10.0,
        "climbing out should come out above the world hatch, pos={pos}"
    );
    assert!(yaw.abs() < 5.0, "climb-out must not spin yaw, got {yaw}");
}

#[test]
fn looking_down_a_hatch_sees_the_destination() {
    let mut world = crate::World::default();
    let dungeon = world.space("dungeon").unwrap();
    let outside = world
        .place(
            Mesh::opening(2.0, 2.0).unwrap(),
            Place::new(0.0, 10.0, 0.0).with_pitch_deg(-90.0),
        )
        .unwrap();
    let inside = world
        .place_in(
            dungeon,
            Mesh::opening(2.0, 2.0).unwrap(),
            Place::new(0.0, 4.0, 0.0).with_pitch_deg(90.0),
        )
        .unwrap();
    world
        .create_portal(outside, inside, crate::PortalSettings::TELEPORTING)
        .unwrap();

    let visible = world
        .visible_portals(Vec3::new(0.0, 12.0, 0.0), -Vec3::Y, crate::SpaceId::DEFAULT)
        .expect("portal visibility must be valid")
        .into_iter()
        .next()
        .expect("looking down at a hatch must see the other space");
    assert_eq!(visible.src, outside);
    assert_eq!(visible.dst, inside);
    assert_eq!(visible.dest_space, dungeon);
}

#[test]
fn lod_set_moves_instances_between_levels_with_the_camera() {
    use crate::mesh::Shape;
    use crate::world::World;
    let mut world = World::new();
    let cube = || Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(200, 200, 200)).unwrap();
    let id = world
        .spawn_lod(vec![
            crate::lod::LodLevel::new(cube(), 20.0),
            crate::lod::LodLevel::new(cube(), 100.0),
        ])
        .unwrap();
    let places: Vec<Place> = [5.0, 50.0, 150.0]
        .iter()
        .map(|x| Place::new(*x, 0.0, 0.0))
        .collect();
    world.set_lod_places(id, &places).unwrap();
    let levels = world.lod_levels(id).unwrap();
    let counts = |w: &World| -> Vec<usize> {
        levels
            .iter()
            .map(|e| w.entity(*e).unwrap().instances.len())
            .collect()
    };

    world.look_first_person((0.0, 0.0, 0.0), 90.0, 0.0);
    world.tick_lods();
    assert_eq!(counts(&world), vec![1, 1], "150 m is past the last level");
    let epoch = world.render_epoch();

    // Walk to x = 55: the far tree comes in, the near one moves to level 1;
    // only instance lists change, so the scene epoch stays.
    world.look_first_person((55.0, 0.0, 0.0), 90.0, 0.0);
    world.tick_lods();
    assert_eq!(counts(&world), vec![1, 2]);
    assert_eq!(world.render_epoch(), epoch);

    assert!(world.set_lod_bias(0.0).is_err());
    world.despawn_lod(id);
    assert!(world.entity(levels[0]).is_err());
}

#[test]
#[ignore = "full"]
fn walking_through_a_compact_lod_group_keeps_both_fades_moving() {
    use crate::{lod::LodLevel, mesh::Shape, world::World};
    let mut world = World::new();
    let level = |end| {
        let mesh = Shape::box_at((0., 0., 0.), (1., 1., 1.), rgb(80, 120, 60)).unwrap();
        LodLevel::new(mesh, end)
    };
    let id = world
        .spawn_lod_at(vec![level(20.), level(100.)], &[Place::new(0., 0., 0.)])
        .unwrap();
    let levels = world.lod_levels(id).unwrap();
    // Two steps inside each 10% band, then back. The set never straddles
    // a threshold, but the outgoing pixels must still follow the eye.
    for (level, end) in levels.iter().zip([20., 100.]) {
        for t in [0.25, 0.5, 0.75, 0.5, 0.25] {
            let x = end * (0.9 + 0.1 * t);
            world.look_first_person((x, 0., 0.), -90., 0.);
            world.tick_lods();
            let code = world.entity(*level).unwrap().instances[0].tint.a;
            assert!(
                (code - crate::lod::fade_code(t, false)).abs() < 1e-5,
                "{x}: {code}"
            );
        }
    }
}

#[test]
#[ignore = "full"]
fn streamed_models_fade_within_the_tile_reach_even_on_ultra() {
    use crate::{lod::LodLevel, mesh::Shape, world::World};
    let mut world = World::new();
    let level = |end| {
        let mesh = Shape::box_at((0., 0., 0.), (1., 1., 1.), rgb(80, 120, 60)).unwrap();
        LodLevel::new(mesh, end)
    };
    let places = [Place::new(0., 0., 0.)];
    let model = world
        .spawn_lod_at(vec![level(120.), level(900.)], &places)
        .unwrap();
    let tile = world.spawn_tile_lod(model, &places, 1200.).unwrap();
    let short = world.spawn_tile_lod(model, &places, 120.).unwrap();
    let template = world.lod_levels(model).unwrap();
    let levels = world.lod_levels(tile).unwrap();
    let clipped = world.lod_levels(short).unwrap();
    world.set_lod_bias(1.5).unwrap();
    for (x, index) in [(114., 0), (1140., 1)] {
        world.look_first_person((x, 0., 0.), -90., 0.);
        world.tick_lods();
        let id = if index == 0 { clipped[0] } else { levels[1] };
        let code = world.entity(id).unwrap().instances[0].tint.a;
        assert!((code + 1.5).abs() < 1e-5);
        assert!(world.entity(clipped[1]).unwrap().instances.is_empty());
        assert_eq!(
            world.entity(template[index]).unwrap().instances[0].tint.a,
            1.
        );
    }
    world.look_first_person((1201., 0., 0.), -90., 0.);
    world.tick_lods();
    assert!(world.entity(levels[1]).unwrap().instances.is_empty());
    assert_eq!(world.entity(template[1]).unwrap().instances.len(), 1);
}

#[test]
fn lod_set_from_prepared_meshes_draws_like_one_from_meshes() {
    use crate::mesh::Shape;
    use crate::world::World;
    let mut world = World::new();
    let cube = || {
        Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(200, 200, 200))
            .unwrap()
            .prepare()
    };
    // Distances must rise, as for spawn_lod.
    assert!(world
        .spawn_lod_prepared(vec![(cube(), 100.0), (cube(), 20.0)])
        .is_err());
    assert!(world.spawn_lod_prepared(Vec::new()).is_err());
    let id = world
        .spawn_lod_prepared(vec![(cube(), 20.0), (cube(), 100.0)])
        .unwrap();
    let places: Vec<Place> = [5.0, 50.0, 150.0]
        .iter()
        .map(|x| Place::new(*x, 0.0, 0.0))
        .collect();
    world.set_lod_places(id, &places).unwrap();
    let levels = world.lod_levels(id).unwrap();
    assert_eq!(levels.len(), 2);
    world.look_first_person((0.0, 0.0, 0.0), 90.0, 0.0);
    world.tick_lods();
    let counts: Vec<usize> = levels
        .iter()
        .map(|e| world.entity(*e).unwrap().instances.len())
        .collect();
    assert_eq!(counts, vec![1, 1], "150 m is past the last level");
    world.despawn_lod(id);
    assert!(world.entity(levels[1]).is_err());
}

#[test]
fn physical_sky_drives_light_and_sky() {
    use crate::sky::PhysicalSky;
    let mut world = crate::world::World::new();
    world.set_physical_sky(Some(PhysicalSky::at_hour(12.0)));
    world.tick_sky();
    let noon = world.light().clone();
    assert!(noon.direction.y > 0.5, "noon sun is high");
    let sky = world.sky().expect("sky derived");
    assert!(sky.zenith.b > sky.zenith.r, "noon zenith is blue");

    world.set_physical_sky(Some(PhysicalSky::at_hour(1.0)));
    world.tick_sky();
    let night = world.light();
    assert!(
        night.color.max_element() < noon.color.max_element() * 0.2,
        "night is much darker than noon"
    );
}

#[test]
fn wind_and_season_are_validated() {
    let mut world = crate::world::World::new();
    assert_eq!(world.wind(), 0.5);
    world.set_wind(1.5).expect("breeze");
    assert_eq!(world.wind(), 1.5);
    assert!(world.set_wind(-1.0).is_err());
    assert!(world.set_wind(f32::NAN).is_err());
    world.set_season(0.7).expect("autumn");
    assert!(world.set_season(1.5).is_err());
    let clear = Some((Vec3::ONE, 2.0));
    world
        .set_leaf_clearance(clear)
        .expect("a camera in a crown");
    assert_eq!(world.leaf_clearance(), clear);
    assert!(world.set_leaf_clearance(Some((Vec3::ONE, -1.0))).is_err());
}

#[test]
#[ignore = "full"]
fn trees_share_one_atlas_texture() {
    use crate::vegetation::{tree_model, TreeSpecies};
    let mut world = crate::world::World::new();
    let oak = tree_model(TreeSpecies::Oak, 0).expect("oak");
    let birch = tree_model(TreeSpecies::Birch, 0).expect("birch");
    let a = world.spawn_lod(oak.lod_levels()).expect("oak lod");
    let b = world.spawn_lod(birch.lod_levels()).expect("birch lod");
    let tex = |w: &crate::world::World, id| {
        let level = w.lod_levels(id).expect("levels")[0];
        w.entity(level).expect("entity").albedo
    };
    assert!(tex(&world, a).is_some());
    assert_eq!(tex(&world, a), tex(&world, b));
}

#[test]
fn a_mesh_prepared_on_another_thread_spawns_like_any_other() {
    use crate::color::rgb;
    use crate::mesh::Mesh;
    let textured = || {
        let mut m = Mesh::box_at(glam::Vec3::ZERO, glam::Vec3::ONE, rgb(200, 200, 200)).unwrap();
        // A facade-sized map (shared by content, as big maps are).
        m.set_albedo_rgba(512, 512, vec![90; 512 * 512 * 4])
            .unwrap();
        m
    };
    let mut world = crate::world::World::new();
    // seam-ok: a test's own thread
    let ready = crate::platform::thread::spawn(move || textured().prepare())
        .join()
        .expect("worker");
    assert_eq!(ready.triangle_count(), 12);
    let a = world.spawn_prepared(ready);
    let b = world.spawn(textured());
    let tex = |id| world.entity(id).expect("entity").albedo;
    assert!(tex(a).is_some());
    assert_eq!(tex(a), tex(b), "the same map is one texture either way");
}

mod physics_world {
    use crate::color::rgb;
    use crate::mesh::Mesh;
    use crate::physics::{Body, PhysicsGround, PhysicsSettings};
    use crate::place::Place;
    use crate::world::World;
    use glam::Vec3;

    fn crate_at(world: &mut World, p: Vec3) -> crate::world::EntityId {
        let id = world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(150, 100, 50)).unwrap());
        world.set_place(id, Place::new(p.x, p.y, p.z)).unwrap();
        id
    }

    fn run(world: &mut World, seconds: f32) {
        for _ in 0..(seconds * 60.0) as usize {
            world.tick_physics(1.0 / 60.0);
        }
    }

    fn y_of(world: &World, id: crate::world::EntityId) -> f32 {
        world.entity(id).unwrap().transform().w_axis.y
    }

    fn voxel_ground(top: f32) -> crate::voxel_terrain::VoxelTerrain {
        let mut volume = crate::volume::Volume::new(0.5);
        volume.ensure_bounds(Vec3::new(-8.0, -4.0, -8.0), Vec3::new(8.0, 20.0, 8.0));
        let keys: Vec<_> = volume.chunk_keys().collect();
        volume.generate_chunks(&keys, |p| top - p.y);
        crate::voxel_terrain::VoxelTerrain::new(volume)
    }

    #[test]
    #[ignore = "full"]
    fn a_crate_rests_on_voxel_ground_and_falls_into_a_dug_hole() {
        let mut world = World::new();
        world.set_voxel_terrain(Some(voxel_ground(2.0)));
        let id = crate_at(&mut world, Vec3::new(0.3, 6.0, 0.3));
        world.add_body(id, Body::dynamic()).unwrap();
        run(&mut world, 3.0);
        let rest = y_of(&world, id);
        assert!((rest - 2.5).abs() < 0.1, "rest height {rest}");
        assert_eq!(world.body_count().1, 0, "should be asleep");
        world
            .voxel_terrain_mut()
            .unwrap()
            .volume_mut()
            .dig_sphere(Vec3::new(0.3, 2.0, 0.3), 2.5);
        run(&mut world, 3.0);
        let after = y_of(&world, id);
        assert!(
            after < rest - 1.0,
            "crate should drop into the hole: {after}"
        );
    }

    /// A ball rolling down a slope right on the seam between two collision
    /// tiles (x = 0) must stay on top. Tiles used to end exactly at the seam
    /// and the internal-edge fix gave no support there: the ball sank through.
    #[test]
    #[ignore = "full"]
    fn a_ball_rolling_along_a_tile_seam_stays_on_the_ground() {
        use crate::physics::BodyShape;
        let mut volume = crate::volume::Volume::new(0.5);
        volume.ensure_bounds(Vec3::new(-8.0, -4.0, -12.0), Vec3::new(8.0, 20.0, 12.0));
        let keys: Vec<_> = volume.chunk_keys().collect();
        // A ridge along the seam, sloping down towards -z.
        let ground = |x: f32, z: f32| 6.0 + z * 0.2 - x * x * 0.05;
        volume.generate_chunks(&keys, |p| ((ground(p.x, p.z) - p.y) * 2.0).clamp(-6.0, 6.0));
        let mut world = World::new();
        world.set_voxel_terrain(Some(crate::voxel_terrain::VoxelTerrain::new(volume)));
        let id = world.spawn(Mesh::ball(Vec3::ZERO, 1.2, rgb(120, 116, 110)).unwrap());
        world
            .set_place(id, Place::new(0.0, ground(0.0, 6.0) + 1.25, 6.0))
            .unwrap();
        world
            .add_body(
                id,
                Body::dynamic().shape(BodyShape::Ball(1.2)).friction(0.9),
            )
            .unwrap();
        for _ in 0..90 {
            world.tick_physics(1.0 / 60.0);
            let p = world.entity(id).unwrap().transform().w_axis;
            assert!(
                p.y - ground(p.x, p.z) > 0.9,
                "ball sank into the ground at {p:?} (ground {})",
                ground(p.x, p.z)
            );
        }
    }

    /// A pile of crates and balls tumbling down height terrain, built once in
    /// `World` and once in a standalone `PhysicsWorld`, stepped 10 s.
    #[test]
    #[ignore = "full"]
    fn standalone_physics_matches_the_world() {
        use crate::physics::{BodyShape, PhysicsWorld};
        let rules = crate::proc_terrain::demo_terrain_rules();
        let field = crate::proc_terrain::HeightField::new(rules.clone());
        let mut world = World::new();
        world.set_proc_terrain(crate::proc_terrain::ProcTerrain::gpu_clipmap(
            rules.clone(),
            Default::default(),
        ));
        let mut alone = PhysicsWorld::new();
        alone.set_height_terrain(crate::proc_terrain::HeightField::new(rules));
        let mut pairs = Vec::new();
        for i in 0..12 {
            let x = (i % 4) as f32 * 1.3 - 2.0;
            let z = (i / 4) as f32 * 1.3 + 3.0;
            let p = Vec3::new(x, field.height_at(x, z) + 2.0 + i as f32 * 0.7, z);
            let mesh = Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(150, 100, 50)).unwrap();
            let body = if i % 3 == 0 {
                Body::dynamic().shape(BodyShape::Ball(0.5)).bounce(0.4)
            } else {
                Body::dynamic().density(0.8 + i as f32 * 0.1)
            };
            let id = world.spawn(mesh.clone());
            world.set_place(id, Place::new(p.x, p.y, p.z)).unwrap();
            world.add_body(id, body.clone()).unwrap();
            let transform = world.entity(id).unwrap().transform();
            let b = alone.add_mesh(&body, transform, &mesh).unwrap();
            pairs.push((id, b, p));
        }
        for frame in 0..600 {
            if frame == 120 {
                world.blast(Vec3::new(-1.0, field.height_at(-1.0, 4.0), 4.0), 6.0, 8.0);
                alone.blast(Vec3::new(-1.0, field.height_at(-1.0, 4.0), 4.0), 6.0, 8.0);
            }
            world.tick_physics(1.0 / 60.0);
            alone.step(1.0 / 60.0);
        }
        let mut travelled = 0.0f32;
        for (id, b, start) in pairs {
            let w = world.entity(id).unwrap().transform();
            let a = alone.transform(b).unwrap();
            assert!(
                w.abs_diff_eq(a, 1e-5),
                "body {b:?} differs:\nworld {w:?}\nalone {a:?}"
            );
            travelled = travelled.max(a.w_axis.truncate().distance(start));
        }
        assert!(travelled > 2.0, "the pile should have tumbled: {travelled}");
        assert!(alone.body_count().0 == 12);
    }

    #[test]
    fn standalone_physics_runs_rays_impacts_and_one_step_at_a_time() {
        use crate::physics::{BodyShape, PhysicsWorld};
        let mut p = PhysicsWorld::new();
        let ball = p
            .add(
                &Body::dynamic().shape(BodyShape::Ball(0.5)),
                glam::Mat4::from_translation(Vec3::new(0.0, 3.0, 0.0)),
            )
            .unwrap();
        assert!(
            p.add(&Body::dynamic(), glam::Mat4::IDENTITY).is_err(),
            "a hull needs a mesh"
        );
        for _ in 0..90 {
            p.step_once();
        }
        let (pos, _) = p.pose(ball).unwrap();
        assert!((pos.y - 0.5).abs() < 0.05, "{pos}");
        assert_eq!(
            p.position(ball).unwrap(),
            pos,
            "step_once shows the last step"
        );
        assert!(p
            .take_impacts()
            .iter()
            .any(|i| i.a == ball && i.b.is_none()));
        let hit = p
            .cast_ray(Vec3::new(0.0, 5.0, 0.0), -Vec3::Y, 10.0)
            .unwrap();
        assert_eq!(hit.body, Some(ball));
        let floor = p
            .cast_ray(Vec3::new(4.0, 5.0, 0.0), -Vec3::Y, 10.0)
            .unwrap();
        assert_eq!(floor.body, None);
        assert!((floor.point.y).abs() < 1e-4);
        assert_eq!(crate::physics::BodyId::from_raw(ball.raw()), ball);
        p.set_transform(ball, glam::Mat4::from_translation(Vec3::new(5.0, 0.5, 0.0)))
            .unwrap();
        p.step_once();
        assert!((p.position(ball).unwrap().x - 5.0).abs() < 1e-3);
        p.remove(ball);
        assert!(!p.contains(ball));
    }

    #[test]
    fn a_crate_lands_on_height_terrain() {
        let mut world = World::new();
        let rules = crate::proc_terrain::demo_terrain_rules();
        let field = crate::proc_terrain::HeightField::new(rules.clone());
        let ground = field.height_at(3.0, 4.0);
        world.set_proc_terrain(crate::proc_terrain::ProcTerrain::gpu_clipmap(
            rules,
            Default::default(),
        ));
        let id = crate_at(&mut world, Vec3::new(3.0, ground + 5.0, 4.0));
        world
            .add_body(
                id,
                Body::dynamic().shape(crate::physics::BodyShape::Ball(0.5)),
            )
            .unwrap();
        run(&mut world, 1.5);
        let y = y_of(&world, id);
        assert!(
            y > ground - 0.6 && y < ground + 2.0,
            "ball at {y}, ground {ground}"
        );
        let hit = world
            .cast_ray(Vec3::new(10.0, ground + 50.0, 10.0), -Vec3::Y, 200.0)
            .unwrap();
        assert!(hit.entity.is_none());
        assert!((hit.point.y - field.height_at(10.0, 10.0)).abs() < 0.05);
    }

    #[test]
    #[ignore = "full"]
    fn shattered_pieces_pile_up_instead_of_overlapping_the_floor() {
        let mut world = World::new();
        let id = crate_at(&mut world, Vec3::new(0.0, 0.5, 0.0));
        let pieces = world
            .shatter(
                id,
                Vec3::new(0.0, 0.8, 0.4),
                crate::debris::Shatter::default(),
            )
            .unwrap();
        assert!(pieces.len() > 4);
        assert_eq!(world.debris_count(), pieces.len());
        run(&mut world, 5.0);
        for p in &pieces {
            let y = y_of(&world, *p);
            assert!(y > -0.05 && y < 1.5, "piece at {y}");
        }
    }

    #[test]
    fn a_fixed_wall_stops_a_thrown_crate_and_reports_the_impact() {
        let mut world = World::new();
        let wall = world
            .spawn(Mesh::box_at(Vec3::ZERO, Vec3::new(0.4, 3.0, 4.0), rgb(128, 128, 128)).unwrap());
        world.set_place(wall, Place::new(4.0, 1.5, 0.0)).unwrap();
        world.add_body(wall, Body::fixed()).unwrap();
        let id = crate_at(&mut world, Vec3::new(0.0, 0.6, 0.0));
        world
            .add_body(id, Body::dynamic().velocity(Vec3::new(12.0, 0.0, 0.0)))
            .unwrap();
        run(&mut world, 2.0);
        let x = world.entity(id).unwrap().transform().w_axis.x;
        assert!(x < 3.4, "crate went through the wall: {x}");
        let hits = world.take_impacts();
        assert!(
            hits.iter().any(|h| h.b == Some(wall) || h.a == wall),
            "no impact with the wall: {hits:?}"
        );
    }

    #[test]
    fn light_crates_float_and_heavy_ones_sink() {
        use crate::water::{HeightMapTerrain, Water, WaterRegion};
        let mut world = World::new();
        let floor = HeightMapTerrain(|_: f32, _: f32| 0.0);
        let region = WaterRegion::new(glam::Vec2::ZERO, glam::Vec2::splat(16.0), 1.0, -1.0, 10.0);
        let mut water = Water::new(region, &floor);
        water.flood(Vec3::new(8.0, 0.5, 8.0), 3.0);
        world.set_water(Some(water));
        let wood = crate_at(&mut world, Vec3::new(6.0, 6.0, 8.0));
        world.add_body(wood, Body::dynamic().density(0.5)).unwrap();
        let stone = crate_at(&mut world, Vec3::new(10.0, 6.0, 8.0));
        world.add_body(stone, Body::dynamic().density(2.4)).unwrap();
        run(&mut world, 8.0);
        let w = y_of(&world, wood);
        let s = y_of(&world, stone);
        assert!(w > 2.6 && w < 3.4, "wood should float at the surface: {w}");
        assert!(s < 0.7, "stone should sink: {s}");
    }

    #[test]
    fn ground_plane_setting_moves_the_floor() {
        let mut world = World::new();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(-3.0),
                ..Default::default()
            })
            .unwrap();
        let id = crate_at(&mut world, Vec3::new(0.0, 1.0, 0.0));
        world.add_body(id, Body::dynamic()).unwrap();
        run(&mut world, 3.0);
        assert!((y_of(&world, id) + 2.5).abs() < 0.05);
        world.despawn(id);
        assert_eq!(world.body_count().0, 0);
    }
}

#[test]
#[ignore]
fn bench_voxel_collision_tile() {
    let mut volume = crate::volume::Volume::new(1.0);
    volume.ensure_bounds(Vec3::new(0.0, 0.0, 0.0), Vec3::new(31.0, 31.0, 31.0));
    let keys: Vec<_> = volume.chunk_keys().collect();
    volume.generate_chunks(&keys, |p| {
        16.0 + (p.x * 0.2).sin() * 4.0 + (p.z * 0.15).cos() * 4.0 - p.y
    });
    let t = crate::platform::time::Instant::now();
    let (v, tris) = volume.collision_region(keys[0]).triangles();
    let mesh_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = crate::platform::time::Instant::now();
    let c = rapier3d::prelude::ColliderBuilder::trimesh_with_flags(
        v.clone(),
        tris.clone(),
        rapier3d::prelude::TriMeshFlags::FIX_INTERNAL_EDGES,
    );
    let build_ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "{} tris: marching {mesh_ms:.2} ms, collider {build_ms:.2} ms ok={}",
        tris.len(),
        c.is_ok()
    );
}

mod lamps_world {
    use crate::color::Color;
    use crate::lamps::{Lamp, LampShape};
    use crate::particles::ParticleEmitter;
    use crate::world::World;
    use glam::Vec3;

    #[test]
    fn lamps_can_be_added_moved_changed_and_removed() {
        let mut world = World::default();
        let fire = world.add_lamp(Lamp::fire((1.0, 0.5, 2.0))).unwrap();
        let spot = world
            .add_lamp(Lamp::spot(
                Vec3::Y * 8.0,
                -Vec3::Y,
                30.0,
                Color::WHITE,
                50.0,
                30.0,
            ))
            .unwrap();
        assert_ne!(fire, spot);
        assert_eq!(world.lamps().count(), 2);

        world.set_lamp_position(fire, (3.0, 0.5, 2.0)).unwrap();
        assert_eq!(world.lamp(fire).unwrap().position, Vec3::new(3.0, 0.5, 2.0));
        let dimmer = world.lamp(spot).unwrap().intensity(5.0);
        world.set_lamp(spot, dimmer).unwrap();
        assert_eq!(world.lamp(spot).unwrap().intensity, 5.0);
        assert!(matches!(
            world.lamp(spot).unwrap().shape,
            LampShape::Spot { .. }
        ));

        // Bad values are refused and leave the lamp as it was.
        assert!(world.set_lamp(spot, dimmer.range(-1.0)).is_err());
        assert!(world.set_lamp_position(fire, (f32::NAN, 0.0, 0.0)).is_err());
        assert!(world.add_lamp(Lamp::fire(Vec3::ZERO).flicker(2.0)).is_err());
        assert_eq!(world.lamp(spot).unwrap().range, 30.0);

        world.remove_lamp(fire);
        assert!(world.lamp(fire).is_none());
        assert!(world.set_lamp_position(fire, Vec3::ZERO).is_err());
        assert_eq!(world.lamps().count(), 1);

        world.set_lamp_shadow_budget(100);
        assert_eq!(world.lamp_shadow_budget(), crate::lamps::MAX_SHADOW_LAMPS);
    }

    #[test]
    fn particles_run_by_themselves_unless_the_game_drives_them() {
        let mut world = World::default();
        world
            .particles_mut()
            .start(ParticleEmitter::new(Vec3::ZERO))
            .unwrap();
        world.tick_effects(0.1);
        let (_, dt, time) = world.particles_frame();
        assert!((dt - 0.1).abs() < 1e-6 && (time - 0.1).abs() < 1e-6);

        // A game in slow motion advances them itself; the engine stays out.
        world.particles_mut().advance(0.025).unwrap();
        world.tick_effects(0.1);
        let (_, dt, _) = world.particles_frame();
        assert!((dt - 0.025).abs() < 1e-6, "{dt}");

        // And the next frame without a manual call runs by itself again.
        world.tick_effects(0.1);
        let (_, dt, _) = world.particles_frame();
        assert!((dt - 0.1).abs() < 1e-6, "{dt}");
    }
}

mod hierarchy_world {
    use crate::anim::AnimatedModel;
    use crate::color::{rgb, Color};
    use crate::lamps::{Lamp, LampShape};
    use crate::mesh::Mesh;
    use crate::physics::{Body, PhysicsGround, PhysicsSettings};
    use crate::place::Place;
    use crate::prefab::Prefab;
    use crate::world::{EntityId, World};
    use glam::Vec3;
    use std::sync::Arc;

    fn cube() -> Mesh {
        Mesh::box_at(Vec3::ZERO, Vec3::splat(0.5), rgb(120, 120, 120)).unwrap()
    }

    fn pos(world: &World, id: EntityId) -> Vec3 {
        world.world_transform(id).unwrap().w_axis.truncate()
    }

    fn close(a: Vec3, b: Vec3) -> bool {
        a.distance(b) < 1e-4
    }

    #[test]
    fn children_follow_parents_and_places_are_relative() {
        let mut world = World::default();
        let cart = world.spawn(cube());
        let wheel = world.spawn(cube());
        let hub = world.spawn(cube());
        world
            .attach(wheel, cart, Place::new(1.0, 0.0, 0.0))
            .unwrap();
        world.attach(hub, wheel, Place::new(0.0, 0.5, 0.0)).unwrap();
        assert!(close(pos(&world, hub), Vec3::new(1.0, 0.5, 0.0)));

        // Moving and turning the parent carries the whole chain along.
        world
            .set_place(cart, Place::new(10.0, 0.0, 0.0).with_yaw_deg(90.0))
            .unwrap();
        assert!(
            close(pos(&world, wheel), Vec3::new(10.0, 0.0, -1.0)),
            "{}",
            pos(&world, wheel)
        );
        assert!(close(pos(&world, hub), Vec3::new(10.0, 0.5, -1.0)));

        // A child's own place is relative to its parent.
        world.set_place(wheel, Place::new(2.0, 0.0, 0.0)).unwrap();
        assert!(close(pos(&world, wheel), Vec3::new(10.0, 0.0, -2.0)));
        assert_eq!(world.parent(hub), Some(wheel));
        assert_eq!(world.children(cart), &[wheel]);

        // No loops.
        assert!(world.attach(cart, hub, Place::default()).is_err());
        assert!(world.attach(cart, cart, Place::default()).is_err());

        // Letting go keeps the place on screen.
        world.detach(wheel).unwrap();
        assert!(close(pos(&world, wheel), Vec3::new(10.0, 0.0, -2.0)));
        world.set_place(cart, Place::new(0.0, 0.0, 0.0)).unwrap();
        assert!(close(pos(&world, wheel), Vec3::new(10.0, 0.0, -2.0)));

        // ... and a new parent keeps it too.
        world.set_parent(wheel, Some(cart)).unwrap();
        assert!(close(pos(&world, wheel), Vec3::new(10.0, 0.0, -2.0)));

        // Despawning a parent removes its children.
        world.despawn(cart);
        assert!(world.world_transform(wheel).is_err());
        assert!(world.world_transform(hub).is_err());
    }

    #[test]
    fn pivots_group_things_and_lamps_ride_along() {
        let mut world = World::default();
        let car = world.spawn_pivot(Place::new(0.0, 0.0, 0.0));
        let body = world.spawn(cube());
        world.attach(body, car, Place::new(0.0, 0.5, 0.0)).unwrap();
        let light = world
            .add_lamp(Lamp::spot(
                Vec3::ZERO,
                Vec3::Z,
                40.0,
                Color::WHITE,
                20.0,
                30.0,
            ))
            .unwrap();
        world.attach_lamp(light, car, (0.0, 0.8, 2.0)).unwrap();
        assert!(close(
            world.lamp(light).unwrap().position,
            Vec3::new(0.0, 0.8, 2.0)
        ));

        // Turn the car to face +X: the headlight turns with it.
        world
            .set_place(car, Place::new(5.0, 0.0, 5.0).with_yaw_deg(90.0))
            .unwrap();
        world.tick_hierarchy();
        let lamp = world.lamp(light).unwrap();
        assert!(
            close(lamp.position, Vec3::new(7.0, 0.8, 5.0)),
            "{}",
            lamp.position
        );
        let LampShape::Spot { direction, .. } = lamp.shape else {
            panic!("spot")
        };
        assert!(close(direction, Vec3::X), "{direction}");
        assert!(close(pos(&world, body), Vec3::new(5.0, 0.5, 5.0)));

        world.despawn(car);
        assert!(world.lamp(light).is_none());
        assert!(world.world_transform(body).is_err());
    }

    fn cart() -> Prefab {
        let mut cart = Prefab::new("cart");
        let body = cart.mesh("body", cube(), Place::new(0.0, 0.6, 0.0));
        cart.mesh_on(body, "wheel_l", cube(), Place::new(-0.7, -0.3, 0.0));
        cart.mesh_on(body, "wheel_r", cube(), Place::new(0.7, -0.3, 0.0));
        cart.lamp_on(body, Lamp::point((0.0, 0.5, 1.0), Color::WHITE, 3.0, 8.0));
        cart
    }

    #[test]
    fn prefabs_place_parts_and_despawn_as_one() {
        let mut world = World::default();
        let a = world
            .spawn_prefab(&cart(), Place::new(10.0, 0.0, 0.0))
            .unwrap();
        let b = world
            .spawn_prefab(&cart(), Place::new(-10.0, 0.0, 0.0))
            .unwrap();
        assert!(close(
            pos(&world, a.part("wheel_r").unwrap()),
            Vec3::new(10.7, 0.3, 0.0)
        ));
        assert!(close(
            pos(&world, b.part("wheel_l").unwrap()),
            Vec3::new(-10.7, 0.3, 0.0)
        ));
        assert!(close(
            world.lamp(a.lamps[0]).unwrap().position,
            Vec3::new(10.0, 1.1, 1.0)
        ));
        assert_eq!(a.parts().count(), 3);
        assert_eq!(world.prefab_of(a.root), Some("cart"));

        world.set_place(a.root, Place::new(20.0, 0.0, 0.0)).unwrap();
        assert!(close(
            pos(&world, a.part("body").unwrap()),
            Vec3::new(20.0, 0.6, 0.0)
        ));

        world.despawn(a.root);
        for (_, id) in a.parts() {
            assert!(world.world_transform(id).is_err());
        }
        assert!(world.lamp(a.lamps[0]).is_none());
        assert!(world.world_transform(b.root).is_ok());
        assert_eq!(world.lamps().count(), 1);

        // By name, once registered.
        assert!(world.spawn_named("cart", Place::default()).is_err());
        world.register_prefab(cart()).unwrap();
        let c = world
            .spawn_named("cart", Place::new(0.0, 0.0, 5.0))
            .unwrap();
        assert!(close(
            pos(&world, c.part("body").unwrap()),
            Vec3::new(0.0, 0.6, 5.0)
        ));

        // Broken prefabs are refused up front.
        let mut bad = Prefab::new("bad");
        let pivot = bad.pivot("hinge", Place::default());
        bad.body(pivot, Body::dynamic());
        assert!(world.spawn_prefab(&bad, Place::default()).is_err());
        assert!(world
            .spawn_prefab(&Prefab::new("empty"), Place::default())
            .is_err());
    }

    #[test]
    fn a_dynamic_part_falls_with_its_children_and_still_despawns_with_the_root() {
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(0.0),
                ..Default::default()
            })
            .unwrap();
        let mut falling = cart();
        let body = falling.find("body").unwrap();
        falling.body(body, Body::dynamic());
        let s = world
            .spawn_prefab(&falling, Place::new(0.0, 3.0, 0.0))
            .unwrap();
        let (body, wheel) = (s.part("body").unwrap(), s.part("wheel_l").unwrap());
        assert_eq!(world.parent(body), None, "physics owns the body now");
        for _ in 0..120 {
            world.tick_physics(1.0 / 60.0);
            world.tick_hierarchy();
        }
        let b = pos(&world, body);
        assert!(b.y < 1.0, "fell: {b}");
        // The wheel stays where it hangs on the body.
        let expected = world
            .world_transform(body)
            .unwrap()
            .transform_point3(Vec3::new(-0.7, -0.3, 0.0));
        assert!(close(pos(&world, wheel), expected));
        world.despawn(s.root);
        assert!(world.world_transform(body).is_err());
        assert!(world.world_transform(wheel).is_err());
        assert_eq!(world.body_count().0, 0);
    }

    #[test]
    #[ignore = "full"]
    fn things_can_be_held_in_a_hand() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        let limits = crate::limits::EngineLimits::default();
        let model = match AnimatedModel::load_with(path, examples, &limits) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("skipped: no character at {path}: {e}");
                return;
            }
        };
        let mut world = World::default();
        let walker = world
            .spawn_animated_shared(Arc::new(model), Place::new(3.0, 0.0, 0.0))
            .unwrap();
        world.play_animation(walker, "walk").unwrap();
        let sword = world.spawn(cube());
        world
            .attach_to_bone(sword, walker, "Hand_R", Place::default())
            .unwrap();
        assert!(world
            .attach_to_bone(sword, walker, "tail", Place::default())
            .is_err());
        let lantern = world
            .add_lamp(Lamp::point(Vec3::ZERO, Color::WHITE, 2.0, 8.0))
            .unwrap();
        world
            .attach_lamp_to_bone(lantern, walker, "hand_l", Vec3::ZERO)
            .unwrap();
        // Its carrier's body does not block it (the renderer reads this).
        assert_eq!(world.lamp_carrier(lantern), Some(walker));

        let hand = world
            .bone_transform(walker, "hand_r")
            .unwrap()
            .w_axis
            .truncate();
        assert!(close(pos(&world, sword), hand));
        assert!(
            hand.y > 0.4 && hand.y < 1.6,
            "a hand is at hand height: {hand}"
        );

        // The hand swings as the walk plays, and the sword goes with it.
        let before = pos(&world, sword);
        world.tick_animations(0.4);
        world.tick_hierarchy();
        let after = pos(&world, sword);
        assert!(before.distance(after) > 0.02, "{before} {after}");
        let hand = world
            .bone_transform(walker, "hand_r")
            .unwrap()
            .w_axis
            .truncate();
        assert!(close(after, hand));
        let left = world
            .bone_transform(walker, "hand_l")
            .unwrap()
            .w_axis
            .truncate();
        assert!(close(world.lamp(lantern).unwrap().position, left));
    }
}

mod shapes_and_roll {
    use crate::color::rgb;
    use crate::mesh::Mesh;
    use crate::place::Place;
    use glam::Vec3;

    #[test]
    fn cylinders_are_closed_and_face_outwards() {
        let m = Mesh::cylinder(Vec3::ZERO, Vec3::X, 0.5, 2.0, 16, rgb(1, 2, 3))
            .unwrap()
            .build();
        let (lo, hi) = m
            .positions
            .iter()
            .fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        assert!((hi.x - lo.x - 2.0).abs() < 1e-4 && (hi.y - 0.5).abs() < 1e-3);
        // Every triangle's winding agrees with its outward direction.
        for t in m.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| m.positions[t[k] as usize]);
            let n = (b - a).cross(c - a);
            let mid = (a + b + c) / 3.0;
            let out = if (mid.x.abs() - 1.0).abs() < 1e-4 {
                Vec3::X * mid.x
            } else {
                Vec3::new(0.0, mid.y, mid.z)
            };
            assert!(n.dot(out) > 0.0, "inward triangle at {mid}");
        }
        assert!(Mesh::cylinder(Vec3::ZERO, Vec3::ZERO, 1.0, 1.0, 8, rgb(0, 0, 0)).is_err());
        assert!(Mesh::cylinder(Vec3::ZERO, Vec3::Y, 1.0, 1.0, 2, rgb(0, 0, 0)).is_err());
    }

    #[test]
    fn roll_turns_around_forward() {
        let m = Place::new(0.0, 0.0, 0.0).with_roll_deg(90.0).to_matrix();
        assert!(m.transform_vector3(Vec3::X).abs_diff_eq(Vec3::Y, 1e-5));
        assert!(m.transform_vector3(Vec3::Z).abs_diff_eq(Vec3::Z, 1e-5));
        assert!(Place::new(0.0, 0.0, 0.0).roll_deg(f32::NAN).is_err());
    }
}

mod save_load {
    use crate::color::{rgb, Color};
    use crate::lamps::Lamp;
    use crate::mesh::Mesh;
    use crate::physics::{Body, PhysicsGround, PhysicsSettings};
    use crate::place::Place;
    use crate::prefab::Prefab;
    use crate::world::{EntityId, World};
    use glam::Vec3;
    use serde::{Deserialize, Serialize};

    fn cart(falls: bool) -> Prefab {
        let mut p = Prefab::new(if falls { "falling cart" } else { "cart" });
        let body = p.mesh(
            "body",
            Mesh::box_at(Vec3::ZERO, Vec3::new(1.0, 0.4, 2.0), rgb(150, 100, 60)).unwrap(),
            Place::new(0.0, 0.6, 0.0),
        );
        p.mesh_on(
            body,
            "wheel",
            Mesh::cylinder(Vec3::ZERO, Vec3::X, 0.3, 0.1, 10, rgb(60, 40, 30)).unwrap(),
            Place::new(0.6, -0.3, 0.7),
        );
        p.lamp_on(body, Lamp::point((0.0, 1.0, 0.0), Color::WHITE, 3.0, 8.0));
        if falls {
            p.body(body, Body::dynamic());
        }
        p
    }

    fn fresh() -> World {
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(0.0),
                ..Default::default()
            })
            .unwrap();
        world.register_prefab(cart(false)).unwrap();
        world.register_prefab(cart(true)).unwrap();
        world
    }

    fn voxel_ground() -> crate::voxel_terrain::VoxelTerrain {
        let mut volume = crate::volume::Volume::new(0.5);
        volume.ensure_bounds(Vec3::new(-8.0, -4.0, -8.0), Vec3::new(8.0, 8.0, 8.0));
        let keys: Vec<_> = volume.chunk_keys().collect();
        volume.generate_chunks(&keys, |p| 2.0 - p.y);
        crate::voxel_terrain::VoxelTerrain::new(volume)
    }

    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    struct Game {
        gold: u32,
        hero_cart: EntityId,
        name: String,
    }

    fn pos(world: &World, id: EntityId) -> Vec3 {
        world.world_transform(id).unwrap().w_axis.truncate()
    }

    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    struct Health(i32);
    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    struct Cargo {
        items: Vec<String>,
    }
    struct NotSaved;

    #[test]
    fn registered_components_on_saved_things_come_back_on_the_new_ids() {
        let mut world = fresh();
        world.save_component::<Health>("health");
        world.save_component::<Cargo>("cargo");
        let a = world
            .spawn_named("cart", Place::new(1.0, 0.0, 0.0))
            .unwrap();
        let wheel = a.part("wheel").unwrap();
        world.insert(a.root, Health(70)).unwrap();
        world
            .insert(
                a.root,
                Cargo {
                    items: vec!["apples".into(), "rope".into()],
                },
            )
            .unwrap();
        world.insert(wheel, Health(5)).unwrap();
        world.insert(a.root, NotSaved).unwrap();
        // Scenery is not saved, so neither is what it carries.
        let rock = world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(90, 90, 90)).unwrap());
        world.insert(rock, Health(1)).unwrap();
        let bytes = world.save_to_bytes(&()).unwrap();

        let mut back = fresh();
        back.save_component::<Health>("health");
        back.save_component::<Cargo>("cargo");
        let loaded = back.load_from_bytes(&bytes).unwrap();
        let root = loaded.entity(a.root).unwrap();
        let new_wheel = loaded.entity(wheel).unwrap();
        assert_eq!(back.get::<Health>(root), Some(&Health(70)));
        assert_eq!(back.get::<Health>(new_wheel), Some(&Health(5)));
        assert_eq!(back.get::<Cargo>(root).unwrap().items, ["apples", "rope"]);
        assert!(!back.has::<NotSaved>(root));
        assert_eq!(back.query::<Health>().count(), 2);

        // A save with components nobody registered says what to do.
        let mut unready = fresh();
        let err = unready.load_from_bytes(&bytes).unwrap_err().to_string();
        assert!(err.contains("save_component"), "{err}");
    }

    // Over budget: 10 to 14 ms; a save that does not come back breaks every game that saves, and this is the one test of the whole round trip.
    #[test]
    fn a_world_comes_back_as_it_was_saved() {
        let mut world = fresh();
        world.set_voxel_terrain(Some(voxel_ground()));
        world.set_physical_sky(Some(crate::sky::PhysicalSky::at_hour(17.25)));
        let a = world
            .spawn_named("cart", Place::new(3.0, 0.0, 1.0).with_yaw_deg(30.0))
            .unwrap();
        let wheel = a.part("wheel").unwrap();
        world
            .set_place(wheel, Place::new(0.6, -0.3, 0.7).with_pitch_deg(77.0))
            .unwrap();
        let flying = world
            .spawn_named("falling cart", Place::new(-4.0, 9.0, 0.0))
            .unwrap();
        let fbody = flying.part("body").unwrap();
        world.set_body_velocity(fbody, (2.0, 1.0, 0.0)).unwrap();
        for _ in 0..10 {
            world.tick_physics(1.0 / 60.0);
            world.tick_hierarchy();
        }
        let free = world
            .add_lamp(Lamp::fire((1.0, 0.5, -2.0)).intensity(4.5))
            .unwrap();
        let riding = world
            .add_lamp(Lamp::point(Vec3::ZERO, rgb(10, 200, 30), 2.0, 6.0))
            .unwrap();
        world
            .attach_lamp(riding, a.part("body").unwrap(), (0.0, 2.0, 0.0))
            .unwrap();
        world.lamp(a.lamps[0]).unwrap();
        let mut look = *world.lamp(a.lamps[0]).unwrap();
        look.intensity = 9.0;
        world.set_lamp(a.lamps[0], look).unwrap();
        world
            .voxel_terrain_mut()
            .unwrap()
            .dig_sphere(Vec3::new(0.0, 2.0, 0.0), 1.5);
        assert!(!world
            .voxel_terrain()
            .unwrap()
            .is_solid(Vec3::new(0.0, 1.2, 0.0)));
        assert!(world
            .voxel_terrain()
            .unwrap()
            .is_solid(Vec3::new(5.0, 1.2, 5.0)));

        let game = Game {
            gold: 42,
            hero_cart: a.root,
            name: "Ærnd".into(),
        };
        let bytes = world.save_to_bytes(&game).unwrap();

        // A new session: build the world as at startup, then load.
        let mut world2 = fresh();
        world2.set_voxel_terrain(Some(voxel_ground()));
        let stray = world2
            .spawn_named("cart", Place::new(50.0, 0.0, 0.0))
            .unwrap();
        world2.add_lamp(Lamp::fire(Vec3::ZERO)).unwrap();
        let loaded = world2.load_from_bytes(&bytes).unwrap();
        assert!(
            world2.world_transform(stray.root).is_err(),
            "load replaces what was there"
        );

        let got: Game = loaded.game().unwrap();
        assert_eq!(got.gold, 42);
        assert_eq!(got.name, "Ærnd");
        let a2 = loaded.entity(got.hero_cart).unwrap();
        assert_eq!(world2.prefab_of(a2), Some("cart"));
        assert!(world2
            .world_transform(a2)
            .unwrap()
            .abs_diff_eq(world.world_transform(a.root).unwrap(), 1e-5));
        let wheel2 = loaded.entity(wheel).unwrap();
        assert!(world2
            .world_transform(wheel2)
            .unwrap()
            .abs_diff_eq(world.world_transform(wheel).unwrap(), 1e-5));
        assert_eq!(
            world2.parent(wheel2),
            loaded.entity(a.part("body").unwrap())
        );

        // The flying cart is where it was, still flying the same way.
        let fbody2 = loaded.entity(fbody).unwrap();
        assert!(pos(&world2, fbody2).distance(pos(&world, fbody)) < 1e-4);
        let (v1, v2) = (
            world.body_velocity(fbody).unwrap(),
            world2.body_velocity(fbody2).unwrap(),
        );
        assert!(v1.distance(v2) < 1e-3, "{v1} {v2}");

        // Lamps: the free fire, the one riding on the cart, the prefab's own
        // (with its changed brightness).
        assert_eq!(world2.lamps().count(), 4);
        let free2 = loaded.lamp(free).unwrap();
        assert_eq!(world2.lamp(free2).unwrap().intensity, 4.5);
        assert!(world2.lamp(free2).unwrap().flicker > 0.0);
        let riding2 = loaded.lamp(riding).unwrap();
        world2.set_place(a2, Place::new(10.0, 0.0, 0.0)).unwrap();
        world2.tick_hierarchy();
        assert!(
            world2
                .lamp(riding2)
                .unwrap()
                .position
                .distance(Vec3::new(10.0, 2.6, 0.0))
                < 1e-4
        );
        let prefab_lamp = world2.lamps().find(|(id, _, _)| {
            *id != free2 && *id != riding2 && world2.lamp(*id).unwrap().intensity == 9.0
        });
        assert!(prefab_lamp.is_some());

        // Dug terrain and time of day.
        assert!(!world2
            .voxel_terrain()
            .unwrap()
            .is_solid(Vec3::new(0.0, 1.2, 0.0)));
        assert!(world2
            .voxel_terrain()
            .unwrap()
            .is_solid(Vec3::new(5.0, 1.2, 5.0)));
        assert_eq!(world2.physical_sky().unwrap().hour, 17.25);

        // Saving the loaded world again gives the same world once more.
        let again = world2.save_to_bytes(&got).unwrap();
        let mut world3 = fresh();
        world3.set_voxel_terrain(Some(voxel_ground()));
        world3.load_from_bytes(&again).unwrap();
        assert_eq!(world3.lamps().count(), 4);
        assert!(!world3
            .voxel_terrain()
            .unwrap()
            .is_solid(Vec3::new(0.0, 1.2, 0.0)));
    }

    #[test]
    #[ignore = "full"]
    fn a_save_whose_character_lost_a_clip_or_a_bone_is_refused() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        let model = crate::AnimatedModel::load_with(
            path,
            examples,
            &crate::limits::EngineLimits::default(),
        )
        .unwrap();
        let with = |model: &crate::AnimatedModel| {
            let mut world = World::default();
            let mut p = Prefab::new("hero");
            p.model(
                "body",
                std::sync::Arc::new(model.clone()),
                Place::default(),
                None,
            );
            world.register_prefab(p).unwrap();
            world
        };
        let mut world = with(&model);
        let hero = world.spawn_named("hero", Place::default()).unwrap();
        let bone = model.skeleton.joint_names[1].clone();
        let lamp = world
            .add_lamp(Lamp::point(Vec3::ZERO, Color::WHITE, 1.0, 2.0))
            .unwrap();
        world
            .attach_lamp_to_bone(lamp, hero.part("body").unwrap(), &bone, Vec3::ZERO)
            .unwrap();
        let bytes = world.save_to_bytes(&0).unwrap();
        with(&model).load_from_bytes(&bytes).unwrap();

        let mut other = model.clone();
        other.skeleton.joint_names[1] = "another".into();
        let e = with(&other).load_from_bytes(&bytes).unwrap_err();
        assert!(e.to_string().contains(&bone), "{e}");
        let mut other = model.clone();
        for clip in &mut other.clips {
            clip.name = format!("{} 2", clip.name);
        }
        let e = with(&other).load_from_bytes(&bytes).unwrap_err();
        assert!(e.to_string().contains("clip"), "{e}");
    }

    #[test]
    fn parts_destroyed_before_saving_stay_destroyed() {
        let mut world = fresh();
        let a = world
            .spawn_named("cart", Place::new(1.0, 0.0, 0.0))
            .unwrap();
        world.despawn(a.part("wheel").unwrap());
        let bytes = world.save_to_bytes(&a.part("body").unwrap()).unwrap();
        let mut world2 = fresh();
        let loaded = world2.load_from_bytes(&bytes).unwrap();
        let body = loaded.entity(loaded.game().unwrap()).unwrap();
        assert!(world2.children(body).is_empty(), "the wheel stays gone");
        assert!(world2.world_transform(body).is_ok());
    }

    #[test]
    fn bad_saves_are_refused_without_touching_the_world() {
        let mut world = fresh();
        let keep = world.spawn_named("cart", Place::default()).unwrap();
        assert!(world.load_from_bytes(b"hello").is_err());
        let mut damaged = world.save_to_bytes(&()).unwrap();
        let mid = damaged.len() / 2;
        damaged.truncate(mid);
        assert!(world.load_from_bytes(&damaged).is_err());

        // A save needing a prefab this world doesn't know.
        let mut other = World::default();
        let mut boat = Prefab::new("boat");
        boat.mesh(
            "hull",
            Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(1, 1, 1)).unwrap(),
            Place::default(),
        );
        other.spawn_prefab(&boat, Place::default()).unwrap();
        let bytes = other.save_to_bytes(&()).unwrap();
        let err = world.load_from_bytes(&bytes).unwrap_err().to_string();
        assert!(err.contains("boat"), "{err}");
        assert!(world.world_transform(keep.root).is_ok());

        // Files on disk, written safely.
        let dir = std::env::temp_dir().join(format!("engine-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("slot.save");
        world.save(&path, &7u32).unwrap();
        let loaded = fresh().load(&path).unwrap();
        assert_eq!(loaded.game::<u32>().unwrap(), 7);
        assert!(loaded.game::<String>().is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}

mod animation_blending {
    use crate::anim::{AnimatedModel, AnimationProfile, FootIk, Locomotion};
    use crate::color::rgb;
    use crate::mesh::Mesh;
    use crate::physics::Character;
    use crate::physics::{Body, PhysicsGround, PhysicsSettings};
    use crate::place::Place;
    use crate::world::{EntityId, World};
    use glam::Vec3;
    use std::sync::Arc;

    fn character() -> Option<Arc<AnimatedModel>> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        match AnimatedModel::load_with(path, examples, &crate::limits::EngineLimits::default()) {
            Ok(m) => Some(Arc::new(m)),
            Err(e) => {
                eprintln!("skipped: {e}");
                None
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn ground_speed_is_measured_from_the_planted_foot() {
        let Some(model) = character() else { return };
        // The example's walk carries the body at a stroll, its jog faster.
        let walk = model.ground_speed("walk").expect("a walk carries the body");
        assert!((0.8..1.4).contains(&walk), "walk ground speed {walk}");
        let jog = model.ground_speed("jog").expect("a jog carries the body");
        assert!(jog > walk * 1.5, "jog {jog} against walk {walk}");
        assert!(model.ground_speed("no such clip").is_none());
    }

    #[test]
    #[ignore = "full"]
    fn footfalls_come_once_per_foot_where_it_plants() {
        let Some(model) = character() else { return };
        for clip in ["walk", "jog"] {
            let d = model.find_clip(clip).unwrap().duration;
            let falls = model.footfalls(clip);
            eprintln!("{clip}: {d:.3} s, footfalls {falls:?}");
            assert_eq!(falls.len(), 2, "{clip}: {falls:?}");
            // Left and right half a loop apart.
            let gap = (falls[1] - falls[0]) / d;
            assert!((0.4..0.6).contains(&gap), "{clip}: gap {gap}");
        }
        assert!(model.footfalls("no such clip").is_empty());
    }

    fn joint(world: &World, id: EntityId, bone: &str) -> Vec3 {
        world.bone_transform(id, bone).unwrap().w_axis.truncate()
    }

    #[test]
    #[ignore = "full"]
    fn switching_clips_fades_instead_of_jumping() {
        let Some(model) = character() else { return };
        let mut world = World::default();
        let id = world
            .spawn_animated_shared(model.clone(), Place::default())
            .unwrap();
        world.play_animation(id, "walk").unwrap();
        world.tick_animations(0.37);
        let before = joint(&world, id, "hand_r");
        world.play_animation(id, "idle").unwrap();
        let right_after = joint(&world, id, "hand_r");
        assert!(
            before.distance(right_after) < 1e-4,
            "no pop: {before} {right_after}"
        );

        // From a stride to a stand takes a body somewhat longer than the 0.2 s
        // asked for; then nothing of the walk is left.
        let mut idle_only = World::default();
        let solo = idle_only
            .spawn_animated_shared(model.clone(), Place::default())
            .unwrap();
        idle_only.set_animation_blend(solo, 0.0).unwrap();
        idle_only.play_animation(solo, "idle").unwrap();
        world.tick_animations(0.5);
        idle_only.tick_animations(0.5);
        let done = joint(&world, id, "hand_r");
        assert!(
            done.distance(joint(&idle_only, solo, "hand_r")) < 1e-4,
            "fade finished"
        );

        // Blend 0 switches at once.
        let mut snap = World::default();
        let s = snap.spawn_animated_shared(model, Place::default()).unwrap();
        snap.set_animation_blend(s, 0.0).unwrap();
        snap.play_animation(s, "walk").unwrap();
        snap.tick_animations(0.37);
        let a = joint(&snap, s, "hand_r");
        snap.play_animation(s, "idle").unwrap();
        assert!(a.distance(joint(&snap, s, "hand_r")) > 1e-3);
        assert!(snap.set_animation_blend(s, -1.0).is_err());
    }

    #[test]
    #[ignore = "full"]
    fn walk_and_run_follow_the_real_speed() {
        let Some(model) = character() else { return };
        let mut world = World::default();
        let id = world
            .spawn_animated_shared(model, Place::default())
            .unwrap();
        world
            .configure_animation(
                id,
                AnimationProfile::new()
                    .idle("idle")
                    .walk("walk")
                    .run("jog")
                    .walk_speed(1.4)
                    .run_speed(3.0),
            )
            .unwrap();
        world
            .set_locomotion(id, Locomotion::Moving { speed_mps: 0.7 })
            .unwrap();
        let t0 = world.animated_entity(id).unwrap().animator.time();
        world.tick_animations(0.2);
        let walked = world.animated_entity(id).unwrap().animator.time() - t0;
        assert!(
            (walked - 0.1).abs() < 1e-4,
            "half speed walk plays at half rate: {walked}"
        );

        // Switching to the run keeps the step phase.
        world.tick_animations(0.3);
        let a = &world.animated_entity(id).unwrap().animator;
        let phase = a.time() / a.clip_duration().unwrap();
        world
            .set_locomotion(id, Locomotion::Moving { speed_mps: 3.0 })
            .unwrap();
        let a = &world.animated_entity(id).unwrap().animator;
        assert_eq!(a.clip_name(), "jog");
        assert!((a.time() / a.clip_duration().unwrap() - phase).abs() < 1e-4);
    }

    #[test]
    #[ignore = "full"]
    fn feet_stand_on_steps_and_the_hips_drop_for_a_lower_foot() {
        let Some(model) = character() else { return };
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(0.0),
                ..Default::default()
            })
            .unwrap();
        let id = world
            .spawn_animated_shared(model.clone(), Place::default())
            .unwrap();
        world.play_animation(id, "idle").unwrap();
        // On flat ground first (the soles on it: this model's idle has
        // them a few centimetres under its origin).
        world.set_foot_ik(id, Some(FootIk::default())).unwrap();
        for _ in 0..60 {
            world.tick_animations(1.0 / 60.0);
        }
        let flat_l = joint(&world, id, "foot_l");
        let flat_r = joint(&world, id, "foot_r");
        let flat_hips = joint(&world, id, "pelvis");

        // A 20 cm step under the left foot only.
        let step = world.spawn(
            Mesh::box_at(
                Vec3::new(flat_l.x, 0.1, flat_l.z),
                Vec3::new(0.18, 0.2, 0.5),
                rgb(90, 90, 90),
            )
            .unwrap(),
        );
        world.add_body(step, Body::fixed()).unwrap();
        assert!(world.set_foot_ik(id, Some(FootIk::default())).is_ok());
        for _ in 0..60 {
            world.tick_physics(1.0 / 60.0);
            world.tick_animations(1.0 / 60.0);
        }
        let (l, r) = (joint(&world, id, "foot_l"), joint(&world, id, "foot_r"));
        assert!(
            (l.y - flat_l.y - 0.2).abs() < 0.02,
            "left foot up the step: {} -> {}",
            flat_l.y,
            l.y
        );
        assert!(
            (r.y - flat_r.y).abs() < 0.02,
            "right foot stays: {} -> {}",
            flat_r.y,
            r.y
        );
        assert!((joint(&world, id, "pelvis").y - flat_hips.y).abs() < 0.02);

        // Now stand on a block with the right foot hanging over an edge 15 cm lower.
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(-0.15),
                ..Default::default()
            })
            .unwrap();
        let id = world
            .spawn_animated_shared(model, Place::default())
            .unwrap();
        world.play_animation(id, "idle").unwrap();
        let block = world.spawn(
            Mesh::box_at(
                Vec3::new(flat_l.x * 0.5 + 0.3 * flat_l.x.signum(), -0.075, 0.0),
                Vec3::new(0.6 + flat_l.x.abs(), 0.15, 1.0),
                rgb(90, 90, 90),
            )
            .unwrap(),
        );
        world.add_body(block, Body::fixed()).unwrap();
        world.set_foot_ik(id, Some(FootIk::default())).unwrap();
        for _ in 0..60 {
            world.tick_physics(1.0 / 60.0);
            world.tick_animations(1.0 / 60.0);
        }
        let (l, r) = (joint(&world, id, "foot_l"), joint(&world, id, "foot_r"));
        assert!(
            (r.y - flat_r.y + 0.15).abs() < 0.02,
            "right foot down: {} -> {}",
            flat_r.y,
            r.y
        );
        assert!(
            (l.y - flat_l.y).abs() < 0.02,
            "left foot stays: {} -> {}",
            flat_l.y,
            l.y
        );
        assert!(
            (joint(&world, id, "pelvis").y - flat_hips.y + 0.15).abs() < 0.02,
            "hips drop"
        );

        world.set_foot_ik(id, None).unwrap();
    }

    /// The lowest sole of the two feet, and the highest, above `ground`.
    fn soles_above(world: &World, id: EntityId, ground: f32) -> (f32, f32) {
        let [l, r] = world.sole_points(id).unwrap();
        let (a, b) = (l.y - ground, r.y - ground);
        (a.min(b), a.max(b))
    }

    #[test]
    #[ignore = "full"]
    fn a_walked_character_does_not_stand_on_its_own_capsule() {
        // The player: a character controller (a capsule around the legs)
        // with foot IK. The probe under each foot must pass through the
        // character's own capsule, or a foot inside it climbs onto it.
        let Some(model) = character() else { return };
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(0.0),
                ..Default::default()
            })
            .unwrap();
        let id = world
            .spawn_animated_shared(model, Place::default())
            .unwrap();
        world.play_animation(id, "idle").unwrap();
        world.add_character(id, Character::default()).unwrap();
        world.set_foot_ik(id, Some(FootIk::default())).unwrap();
        for _ in 0..90 {
            world.tick_physics(1.0 / 60.0);
            world.tick_animations(1.0 / 60.0);
        }
        let (low, high) = soles_above(&world, id, 0.0);
        assert!(
            low.abs() < 0.03 && high < 0.06,
            "both soles on the ground: {low} and {high} m above it"
        );
    }

    #[test]
    #[ignore = "full"]
    fn feet_stand_on_drawn_meshes_even_when_the_origin_is_off() {
        let Some(model) = character() else { return };
        // No physics at all: a drawn slab is the only thing under the feet,
        // its top at 0.3 m.
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::None,
                ..Default::default()
            })
            .unwrap();
        world.spawn(
            Mesh::box_at(
                Vec3::new(0.0, 0.15, 0.0),
                Vec3::new(4.0, 0.3, 4.0),
                rgb(90, 90, 90),
            )
            .unwrap(),
        );
        let top = world.ground_below(Vec3::new(0.5, 1.0, 0.5), 2.0);
        assert!(top.is_some_and(|y| (y - 0.3).abs() < 1e-4), "{top:?}");
        assert_eq!(world.ground_below(Vec3::new(0.5, 0.2, 0.5), 2.0), None);
        // The character's origin 6 cm into the slab, and then 4 cm above it.
        for origin in [0.24, 0.34] {
            let id = world
                .spawn_animated_shared(model.clone(), Place::new(0.0, origin, 0.0))
                .unwrap();
            world.play_animation(id, "idle").unwrap();
            world.set_foot_ik(id, Some(FootIk::default())).unwrap();
            for _ in 0..90 {
                world.tick_animations(1.0 / 60.0);
            }
            let (low, high) = soles_above(&world, id, 0.3);
            assert!(
                low.abs() < 0.01 && high < 0.03,
                "standing at {origin}: soles {low} and {high} above the slab"
            );
            world.despawn(id);
        }
        // Walking, no sole goes into the slab.
        let id = world
            .spawn_animated_shared(model, Place::new(0.0, 0.25, 0.0))
            .unwrap();
        world.play_animation(id, "walk").unwrap();
        world.set_foot_ik(id, Some(FootIk::default())).unwrap();
        for _ in 0..30 {
            world.tick_animations(1.0 / 60.0);
        }
        for _ in 0..120 {
            world.tick_animations(1.0 / 60.0);
            let (low, _) = soles_above(&world, id, 0.3);
            assert!(low > -0.01, "a sole {low} m into the slab");
        }
    }

    /// The head's forward (model +Z at bind) as it is now, in world space.
    fn head_forward(world: &World, id: EntityId, model: &AnimatedModel) -> (Vec3, Vec3) {
        let sk = &model.skeleton;
        let head = sk.joint_index("head").unwrap();
        let mut bind = Vec::new();
        crate::anim::globals_from_locals(sk, &model.bind_local, &mut bind);
        let local = bind[head].to_scale_rotation_translation().1.inverse() * Vec3::Z;
        let g = world.bone_transform(id, "head").unwrap();
        let (_, r, t) = g.to_scale_rotation_translation();
        (t, (r * local).normalize())
    }

    fn settle(world: &mut World) {
        for _ in 0..90 {
            world.tick_animations(1.0 / 60.0);
        }
    }

    #[test]
    #[ignore = "full"]
    fn the_head_turns_toward_a_point_within_its_limits() {
        use crate::anim_ik::LookAt;
        let Some(model) = character() else { return };
        let mut world = World::default();
        let id = world
            .spawn_animated_shared(model.clone(), Place::default())
            .unwrap();
        world.play_animation(id, "idle").unwrap();
        settle(&mut world);
        let (eye, before) = head_forward(&world, id, &model);
        // Off to one side and a little up: well within the limits.
        let target = eye + Vec3::new(2.0, 0.6, 2.0);
        let want = (target - eye).normalize();
        world.set_look_at(id, Some(LookAt::at(target))).unwrap();
        settle(&mut world);
        let (_, after) = head_forward(&world, id, &model);
        let angle = |a: Vec3, b: Vec3| a.dot(b).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(angle(before, want) > 35.0, "test target is to the side");
        assert!(
            angle(after, want) < 8.0,
            "looks at it: {}",
            angle(after, want)
        );

        // Straight behind: the head stays near the clip's.
        world
            .set_look_at(id, Some(LookAt::at(eye - Vec3::Z * 3.0)))
            .unwrap();
        settle(&mut world);
        let (_, behind) = head_forward(&world, id, &model);
        assert!(
            angle(behind, before) < 10.0,
            "no owl neck: {}",
            angle(behind, before)
        );

        // Off again: eases back to the clip and lets go (against a twin
        // that never looked, at the same clip time).
        world.set_look_at(id, None).unwrap();
        settle(&mut world);
        settle(&mut world);
        let mut twin = World::default();
        let t = twin
            .spawn_animated_shared(model.clone(), Place::default())
            .unwrap();
        twin.play_animation(t, "idle").unwrap();
        for _ in 0..5 {
            settle(&mut twin);
        }
        let (_, back) = head_forward(&world, id, &model);
        let (_, clip) = head_forward(&twin, t, &model);
        assert!(
            angle(back, clip) < 0.5,
            "back to the clip: {}",
            angle(back, clip)
        );
        assert!(
            world.animated_entity(id).unwrap().animator.upper.is_none(),
            "state dropped"
        );
    }

    #[test]
    #[ignore = "full"]
    fn a_hand_reaches_a_point_and_a_place_on_the_other_hand() {
        use crate::anim_ik::{Hand, HandIk};
        let Some(model) = character() else { return };
        let mut world = World::default();
        let id = world
            .spawn_animated_shared(
                model.clone(),
                Place::new(1.0, 0.0, -2.0).yaw_deg(30.0).unwrap(),
            )
            .unwrap();
        world.play_animation(id, "idle").unwrap();
        settle(&mut world);
        let hand = joint(&world, id, "hand_r");
        let target = hand + Vec3::new(0.1, 0.35, 0.2);
        world
            .set_hand_ik(id, Hand::Right, Some(HandIk::to_point(target)))
            .unwrap();
        settle(&mut world);
        let reached = joint(&world, id, "hand_r");
        assert!(
            reached.distance(target) < 0.02,
            "hand at {reached}, wanted {target}"
        );

        // The right hand in front of the chest, the left hand onto a place
        // 8 cm along it (a two-handed grip).
        let forward = Vec3::new(30f32.to_radians().sin(), 0.0, 30f32.to_radians().cos());
        let front = Vec3::new(1.0, 1.1, -2.0) + forward * 0.35;
        world
            .set_hand_ik(id, Hand::Right, Some(HandIk::to_point(front)))
            .unwrap();
        world
            .set_hand_ik(
                id,
                Hand::Left,
                Some(HandIk::to_joint("hand_r", Vec3::new(0.0, 0.08, 0.0))),
            )
            .unwrap();
        settle(&mut world);
        let grip = world
            .bone_transform(id, "hand_r")
            .unwrap()
            .transform_point3(Vec3::new(0.0, 0.08, 0.0));
        let left = joint(&world, id, "hand_l");
        assert!(left.distance(grip) < 0.03, "left hand {left}, grip {grip}");

        // Errors name what is wrong.
        assert!(world
            .set_hand_ik(
                id,
                Hand::Left,
                Some(HandIk::to_joint("no_such_bone", Vec3::ZERO))
            )
            .is_err());
        assert!(world
            .set_hand_ik(
                id,
                Hand::Left,
                Some(HandIk::to_point(Vec3::ZERO).weight(2.0))
            )
            .is_err());
    }

    #[test]
    #[ignore = "full"]
    fn the_chest_aims_at_a_target() {
        use crate::anim_ik::Aim;
        let Some(model) = character() else { return };
        let mut world = World::default();
        let id = world
            .spawn_animated_shared(model.clone(), Place::default())
            .unwrap();
        world.play_animation(id, "idle").unwrap();
        settle(&mut world);
        let chest = |w: &World| {
            let sk = &model.skeleton;
            let j = sk.joint_index("spine_03").unwrap();
            let mut bind = Vec::new();
            crate::anim::globals_from_locals(sk, &model.bind_local, &mut bind);
            let local = bind[j].to_scale_rotation_translation().1.inverse() * Vec3::Z;
            let (_, r, t) = w
                .bone_transform(id, "spine_03")
                .unwrap()
                .to_scale_rotation_translation();
            (t, (r * local).normalize())
        };
        let (at, _) = chest(&world);
        let target = at + Vec3::new(-3.0, 1.5, 3.0);
        world.set_aim(id, Some(Aim::at(target))).unwrap();
        settle(&mut world);
        let (at, dir) = chest(&world);
        let err = dir
            .dot((target - at).normalize())
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        assert!(err < 5.0, "chest aims: {err} degrees off");
    }
}

mod navigation {
    use crate::color::rgb;
    use crate::mesh::Mesh;
    use crate::physics::{Body, PhysicsGround, PhysicsSettings};
    use crate::place::Place;
    use crate::world::{NavAgent, NavSettings, NavStatus, World};
    use glam::Vec3;

    fn flat() -> World {
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(0.0),
                ..Default::default()
            })
            .unwrap();
        world
    }

    fn block(world: &mut World, center: Vec3, size: Vec3) {
        let id = world.spawn(Mesh::box_at(center, size, rgb(120, 120, 120)).unwrap());
        world.add_body(id, Body::fixed()).unwrap();
    }

    fn build(world: &mut World) {
        world
            .build_nav(
                Vec3::new(-10.0, -1.0, -10.0),
                Vec3::new(10.0, 6.0, 10.0),
                NavSettings::default(),
            )
            .unwrap();
    }

    fn length(path: &[Vec3]) -> f32 {
        path.windows(2).map(|w| (w[1] - w[0]).length()).sum()
    }

    #[test]
    fn paths_go_around_walls_and_keep_their_distance() {
        let mut world = flat();
        // A wall across x = 0 from z = -6 to z = 4: the way round is at z > 4.
        block(
            &mut world,
            Vec3::new(0.0, 1.0, -1.0),
            Vec3::new(0.4, 2.0, 10.0),
        );
        build(&mut world);
        let stats = world.nav_stats();
        assert!(stats.walkable > 3000, "{stats:?}");

        assert!(world.is_walkable(Vec3::new(-3.0, 0.0, 0.0)));
        assert!(
            !world.is_walkable(Vec3::new(0.0, 0.0, 0.0)),
            "inside the wall"
        );
        assert!(
            !world.is_walkable(Vec3::new(0.3, 0.0, 0.0)),
            "too close to the wall"
        );

        let from = Vec3::new(-3.0, 0.0, 0.0);
        let to = Vec3::new(3.0, 0.0, 0.0);
        let path = world.find_path(from, to).expect("a way round");
        assert!((path[0] - from).length() < 0.01);
        assert!((*path.last().unwrap() - to).length() < 0.01);
        assert!(
            path.iter().any(|p| p.z > 4.0),
            "goes round the end: {path:?}"
        );
        // Straightened: a few corners, not a staircase of cells.
        assert!(path.len() <= 6, "{path:?}");
        assert!(length(&path) < 6.0 + 2.0 * 4.6 + 1.5, "{}", length(&path));
        // Every point along it is walkable.
        for w in path.windows(2) {
            for k in 0..=20 {
                let p = w[0].lerp(w[1], k as f32 / 20.0);
                assert!(world.is_walkable(p), "{p} off the walkable area");
            }
        }
    }

    #[test]
    fn steps_are_climbed_but_high_ledges_are_not() {
        let mut world = flat();
        // Four 0.2 m steps up to a platform at 0.8 m.
        for i in 0..4 {
            let h = 0.2 * (i + 1) as f32;
            block(
                &mut world,
                Vec3::new(1.0 + 0.4 * i as f32, h * 0.5, 0.0),
                Vec3::new(0.4, h, 3.0),
            );
        }
        block(
            &mut world,
            Vec3::new(3.6, 0.4, 0.0),
            Vec3::new(2.4, 0.8, 3.0),
        );
        // A 0.8 m block with no steps.
        block(
            &mut world,
            Vec3::new(-5.0, 0.4, -6.0),
            Vec3::new(2.0, 0.8, 2.0),
        );
        build(&mut world);

        let path = world
            .find_path(Vec3::new(-2.0, 0.0, 0.0), Vec3::new(4.5, 0.8, 0.0))
            .expect("up the steps");
        assert!((path.last().unwrap().y - 0.8).abs() < 0.01, "{path:?}");
        assert!(
            world.is_walkable(Vec3::new(-5.0, 0.8, -6.0)),
            "its top is walkable"
        );
        assert!(
            world
                .find_path(Vec3::new(-2.0, 0.0, 0.0), Vec3::new(-5.0, 0.8, -6.0))
                .is_none(),
            "but nobody can get up there"
        );
    }

    #[test]
    fn floors_above_each_other_both_work() {
        let mut world = flat();
        // A 4 x 4 m slab at 3 m: walk on it and under it.
        block(
            &mut world,
            Vec3::new(0.0, 3.0, 0.0),
            Vec3::new(4.0, 0.2, 4.0),
        );
        // A low table: nobody fits under it.
        block(
            &mut world,
            Vec3::new(6.0, 0.9, 6.0),
            Vec3::new(2.0, 0.1, 2.0),
        );
        build(&mut world);
        let column = world.nav_column(Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(column.len(), 2, "slab top and ground: {column:?}");
        assert!(
            world.is_walkable(Vec3::new(0.0, 0.0, 0.0)),
            "under the slab"
        );
        assert!(world.is_walkable(Vec3::new(0.0, 3.1, 0.0)), "on the slab");
        assert!(
            !world.is_walkable(Vec3::new(6.0, 0.0, 6.0)),
            "under the table"
        );
        let up = world.nearest_walkable(Vec3::new(0.0, 3.5, 0.0)).unwrap();
        assert!((up.y - 3.1).abs() < 0.01, "{up}");
    }

    #[test]
    #[ignore = "full"]
    fn an_agent_on_a_horse_rides_along_and_walks_on_when_let_go() {
        let mut world = flat();
        build(&mut world);
        let thing = || Mesh::box_at(Vec3::ZERO, Vec3::splat(0.4), rgb(200, 50, 50)).unwrap();
        let (horse, rider) = (world.spawn(thing()), world.spawn(thing()));
        world.set_place(horse, Place::new(-3.0, 0.0, 2.0)).unwrap();
        world.set_place(rider, Place::new(-3.0, 0.0, 0.0)).unwrap();
        world.add_nav_agent(rider, NavAgent::new(2.0)).unwrap();
        let goal = Vec3::new(3.0, 0.0, 0.5);
        world.set_nav_goal(rider, Some(goal)).unwrap();
        world
            .attach(rider, horse, Place::new(0.0, 0.1, 0.0))
            .unwrap();
        for _ in 0..60 {
            world.tick_nav(1.0 / 60.0);
        }
        let at = |w: &World| w.world_transform(rider).unwrap().w_axis.truncate();
        assert_eq!(at(&world), Vec3::new(-3.0, 0.1, 2.0));
        world.detach(rider).unwrap();
        for _ in 0..60 * 10 {
            world.tick_nav(1.0 / 60.0);
        }
        assert!((at(&world) - goal).length() < 0.6, "{}", at(&world));
    }

    #[test]
    #[ignore = "full"]
    fn agents_walk_to_their_goal_around_walls_and_each_other() {
        let mut world = flat();
        block(
            &mut world,
            Vec3::new(0.0, 1.0, -1.0),
            Vec3::new(0.4, 2.0, 10.0),
        );
        build(&mut world);
        let a = world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::splat(0.4), rgb(200, 50, 50)).unwrap());
        let b = world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::splat(0.4), rgb(50, 50, 200)).unwrap());
        world.set_place(a, Place::new(-3.0, 0.0, 0.0)).unwrap();
        world.set_place(b, Place::new(-3.0, 0.0, 1.0)).unwrap();
        world.add_nav_agent(a, NavAgent::new(2.0)).unwrap();
        world.add_nav_agent(b, NavAgent::new(2.0)).unwrap();
        let goal = Vec3::new(3.0, 0.0, 0.5);
        world.set_nav_goal(a, Some(goal)).unwrap();
        world.set_nav_goal(b, Some(goal)).unwrap();
        assert_eq!(world.nav_status(a), Some(NavStatus::Moving));

        let pos = |w: &World, id| w.world_transform(id).unwrap().w_axis.truncate();
        let mut closest = f32::INFINITY;
        for _ in 0..(60 * 20) {
            world.tick_nav(1.0 / 60.0);
            let (pa, pb) = (pos(&world, a), pos(&world, b));
            for p in [pa, pb] {
                assert!(
                    !(p.x.abs() < 0.2 && p.z < 4.0 && p.z > -6.0),
                    "walked through the wall at {p}"
                );
            }
            if world.nav_status(a) == Some(NavStatus::Moving)
                && world.nav_status(b) == Some(NavStatus::Moving)
            {
                closest = closest.min(Vec3::new(pa.x - pb.x, 0.0, pa.z - pb.z).length());
            }
        }
        assert_eq!(world.nav_status(a), Some(NavStatus::Arrived));
        assert!((pos(&world, a) - goal).length() < 0.8, "{}", pos(&world, a));
        assert!((pos(&world, b) - goal).length() < 1.2, "{}", pos(&world, b));
        assert!(closest > 0.4, "agents overlapped: {closest}");
        // Facing where it went (+X on the last leg).
        let fwd = world.world_transform(a).unwrap().z_axis.truncate();
        assert!(fwd.x > 0.0, "{fwd}");

        // Unreachable goals say so.
        block(
            &mut world,
            Vec3::new(-8.0, 2.0, 8.0),
            Vec3::new(2.0, 4.0, 2.0),
        );
        world.rebuild_nav_area(Vec3::new(-10.0, -1.0, 6.0), Vec3::new(-6.0, 6.0, 10.0));
        world
            .set_nav_goal(a, Some(Vec3::new(-8.0, 4.0, 8.0)))
            .unwrap();
        assert_eq!(world.nav_status(a), Some(NavStatus::Unreachable));
        world.despawn(b);
        world.tick_nav(1.0 / 60.0);
        assert_eq!(world.nav_agents(), vec![a]);
    }

    #[test]
    #[ignore = "full"]
    fn digging_into_voxel_ground_updates_the_walkable_area() {
        let mut world = World::default();
        let mut volume = crate::volume::Volume::new(0.5);
        volume.ensure_bounds(Vec3::new(-8.0, -4.0, -8.0), Vec3::new(8.0, 8.0, 8.0));
        let keys: Vec<_> = volume.chunk_keys().collect();
        volume.generate_chunks(&keys, |p| 2.0 - p.y);
        world.set_voxel_terrain(Some(crate::voxel_terrain::VoxelTerrain::new(volume)));
        world
            .build_nav(
                Vec3::new(-6.0, -3.0, -6.0),
                Vec3::new(6.0, 6.0, 6.0),
                NavSettings::default(),
            )
            .unwrap();
        assert!(world.is_walkable(Vec3::new(0.0, 2.0, 0.0)));
        // A deep, steep pit: the surface there is gone.
        world
            .voxel_terrain_mut()
            .unwrap()
            .dig_sphere(Vec3::new(0.0, 2.0, 0.0), 2.0);
        world.tick_nav(1.0 / 60.0);
        assert!(!world.is_walkable(Vec3::new(0.0, 2.0, 0.0)));
        assert!(
            world.is_walkable(Vec3::new(4.5, 2.0, 0.0)),
            "far away still fine"
        );
    }

    #[test]
    fn bad_settings_are_refused() {
        let mut world = flat();
        let bad = NavSettings {
            cell_m: 0.0,
            ..Default::default()
        };
        assert!(world
            .build_nav(Vec3::splat(-1.0), Vec3::splat(1.0), bad)
            .is_err());
        assert!(world
            .build_nav(Vec3::splat(1.0), Vec3::splat(-1.0), NavSettings::default())
            .is_err());
        assert!(
            world.find_path(Vec3::ZERO, Vec3::X).is_none(),
            "nothing built"
        );
    }
}

#[test]
fn glow_channels_ride_in_the_vertex_and_switch_without_rebuilding() {
    use crate::mesh::{SurfaceMaterial, GLOW_CHANNELS};
    let mut mesh = Mesh::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), Color::WHITE).unwrap();
    mesh.set_surface_material(
        SurfaceMaterial {
            emission: 1.0,
            ..SurfaceMaterial::DEFAULT
        }
        .on_glow_channel(3),
    );
    let mut built = mesh.build();
    built.elements = vec![5; built.positions.len()];
    let verts = built.to_interleaved();
    assert!(
        verts.iter().all(|v| v.element >> 28 == 3),
        "channel in the top bits"
    );
    assert!(
        verts.iter().all(|v| v.element & 0x0FFF_FFFF == 5),
        "element kept"
    );

    let mut world = crate::world::World::new();
    assert_eq!(world.glow_channel(3), Some((1.0, None)), "on as authored");
    world
        .set_glow_channel(3, 0.0, Some(Color::rgb(255, 200, 120)))
        .unwrap();
    let (strength, color) = world.glow_channel(3).unwrap();
    assert_eq!(strength, 0.0);
    assert!(color.is_some());
    assert!(
        world.set_glow_channel(0, 1.0, None).is_err(),
        "channel 0 is fixed"
    );
    assert!(world
        .set_glow_channel(GLOW_CHANNELS as u8, 1.0, None)
        .is_err());
    assert!(world.set_glow_channel(2, -1.0, None).is_err());
    assert!(world.set_glow_channel(2, f32::NAN, None).is_err());
}

#[test]
fn simplified_meshes_keep_their_look_with_fewer_triangles() {
    let mut ball = Mesh::ball((0.0, 0.0, 0.0), 1.0, Color::rgb(200, 40, 40)).unwrap();
    ball.set_albedo_rgba(1, 1, vec![255, 255, 255, 255])
        .unwrap();
    let full = ball.build().triangle_count();
    let far = ball.simplified(0.25);
    let n = far.build().triangle_count();
    assert!(n < full / 2 && n >= 32, "{full} -> {n}");
    assert!(far.albedo().is_some(), "the texture rides along");
    assert!(far.has_normals(), "smooth normals kept");
    assert_eq!(ball.simplified(1.0).build().triangle_count(), full);
}

#[test]
fn many_copies_hang_on_one_parent_and_keep_their_tints() {
    use crate::lod::LodLevel;
    let mut world = crate::world::World::new();
    let part = Mesh::ball((0.0, 0.0, 0.0), 0.5, Color::WHITE).unwrap();
    let crates = world.spawn_lod(vec![LodLevel::new(part, 400.0)]).unwrap();
    let ship = world.spawn_pivot(Place::new(0.0, 4.0, 0.0));
    let red = crate::color::rgb(200, 30, 30);
    let places = [
        Place::new(1.0, 0.0, 0.0),
        Place::new(0.0, 0.0, 2.0).with_tint(red),
    ];
    world.attach_lod_places(crates, ship, &places).unwrap();
    let drawn = |w: &crate::world::World| {
        let level = w.lod_levels(crates).unwrap()[0];
        w.entity(level).unwrap().instances.clone()
    };
    world.tick_lods();
    let before = drawn(&world);
    world
        .set_place(ship, Place::new(10.0, 4.0, 0.0).with_yaw_deg(90.0))
        .unwrap();
    world.tick_hierarchy();
    world.tick_lods();
    let after = drawn(&world);
    assert_eq!((before.len(), after.len()), (2, 2));
    for (now, own) in after.iter().zip(&before) {
        let p = own.transform.w_axis.truncate() - Vec3::Y * 4.0;
        let turned =
            glam::Quat::from_rotation_y(90f32.to_radians()) * p + Vec3::new(10.0, 4.0, 0.0);
        assert!(now.transform.w_axis.truncate().distance(turned) < 1e-4);
        assert_eq!(now.tint, own.tint);
    }
    assert_ne!(after[0].tint, after[1].tint);
}

#[test]
fn an_attached_lod_set_follows_its_parent_and_goes_with_it() {
    use crate::lod::LodLevel;
    let mut world = crate::world::World::new();
    let part = Mesh::ball((0.0, 0.0, 0.0), 0.5, Color::WHITE).unwrap();
    let model = world
        .spawn_lod(vec![
            LodLevel::new(part.clone(), 30.0),
            LodLevel::new(part.simplified(0.2), 400.0),
        ])
        .unwrap();
    let hip = world.spawn_pivot(Place::new(0.0, 4.0, 0.0));
    let leg = world.spawn_lod_like(model, &[]).unwrap();
    world
        .attach_lod(leg, hip, Place::new(0.0, -1.0, 0.0))
        .unwrap();
    assert_eq!(world.lod_parent(leg), Some(hip));
    // Like-sets draw the model's meshes.
    let levels = world.lod_levels(leg).unwrap();
    let protos = world.lod_levels(model).unwrap();
    for (l, p) in levels.iter().zip(&protos) {
        assert_eq!(world.entity(*l).unwrap().instance_of(), Some(*p));
    }
    world.tick_lods();
    let drawn = |w: &crate::world::World| -> Vec<Vec3> {
        w.lod_levels(leg)
            .unwrap()
            .iter()
            .flat_map(|e| w.entity(*e).unwrap().instances.clone())
            .map(|i| i.transform.w_axis.truncate())
            .collect()
    };
    let at = drawn(&world);
    assert_eq!(at.len(), 1, "one copy, on one level");
    assert!((at[0] - Vec3::new(0.0, 3.0, 0.0)).length() < 1e-4);
    world.set_place(hip, Place::new(10.0, 4.0, 0.0)).unwrap();
    world.tick_hierarchy();
    world.tick_lods();
    let at = drawn(&world);
    assert!(
        (at[0] - Vec3::new(10.0, 3.0, 0.0)).length() < 1e-4,
        "{at:?}"
    );
    world.despawn(hip);
    world.tick_lods();
    assert!(
        world.lod_levels(leg).is_err(),
        "the set went with its parent"
    );
    assert!(world.lod_levels(model).is_ok(), "the model stays");
}

mod components {
    use crate::color::rgb;
    use crate::error::EngineError;
    use crate::mesh::Mesh;
    use crate::place::Place;
    use crate::world::World;
    use glam::Vec3;

    #[derive(Debug, PartialEq)]
    struct Health(i32);
    #[derive(Debug, PartialEq)]
    struct Burning;
    struct Name(&'static str);

    fn thing(world: &mut World) -> crate::world::EntityId {
        world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(150, 100, 50)).unwrap())
    }

    #[test]
    fn insert_get_change_and_remove() {
        let mut world = World::new();
        let orc = thing(&mut world);
        assert_eq!(world.get::<Health>(orc), None);
        world.insert(orc, Health(100)).unwrap();
        world.get_mut::<Health>(orc).unwrap().0 -= 30;
        assert_eq!(world.get::<Health>(orc), Some(&Health(70)));
        world.insert(orc, Health(5)).unwrap(); // replaces
        assert_eq!(world.get::<Health>(orc), Some(&Health(5)));
        assert!(world.has::<Health>(orc));
        assert!(!world.has::<Burning>(orc));
        assert_eq!(world.remove::<Health>(orc), Some(Health(5)));
        assert!(!world.has::<Health>(orc));
        assert!(
            world.entity(orc).is_ok(),
            "removing a component keeps the entity"
        );
    }

    #[test]
    fn despawn_takes_the_components_along_and_stale_ids_are_refused() {
        let mut world = World::new();
        let orc = thing(&mut world);
        world.insert(orc, Health(1)).unwrap();
        world.insert(orc, Burning).unwrap();
        world.despawn(orc);
        assert!(!world.has::<Health>(orc));
        assert_eq!(world.query::<Burning>().count(), 0);
        assert!(matches!(
            world.insert(orc, Health(3)),
            Err(EngineError::UnknownEntity)
        ));
    }

    #[test]
    fn queries_list_entities_oldest_first_and_join_two_types() {
        let mut world = World::new();
        let ids: Vec<_> = (0..5).map(|_| thing(&mut world)).collect();
        for (i, id) in ids.iter().enumerate() {
            world.insert(*id, Health(10 * i as i32)).unwrap();
            if i % 2 == 0 {
                world.insert(*id, Burning).unwrap();
            }
        }
        let order: Vec<_> = world.query::<Health>().map(|(id, _)| id).collect();
        assert_eq!(order, ids);
        for (_, health, _) in world.query2_mut::<Health, Burning>() {
            health.0 -= 1;
        }
        let healths: Vec<i32> = world.query::<Health>().map(|(_, h)| h.0).collect();
        assert_eq!(healths, [-1, 10, 19, 30, 39]);
        assert_eq!(world.query2::<Burning, Health>().count(), 3);
        for (_, h) in world.query_mut::<Health>() {
            h.0 += 1;
        }
        // ids_with: change the world while walking the list.
        for id in world.ids_with::<Burning>() {
            if world.get::<Health>(id).is_some_and(|h| h.0 < 15) {
                world.despawn(id);
            }
        }
        assert_eq!(world.query::<Health>().count(), 4);
        assert_eq!(world.query2::<Health, Burning>().count(), 2);
    }

    #[test]
    fn pivots_carry_components_and_names_show_what_an_entity_has() {
        let mut world = World::new();
        let pivot = world.spawn_pivot(Place::default());
        world.insert(pivot, Name("door hinge")).unwrap();
        world.insert(pivot, Burning).unwrap();
        assert_eq!(world.get::<Name>(pivot).unwrap().0, "door hinge");
        assert_eq!(world.component_names(pivot), ["Burning", "Name"]);
        assert_eq!(world.component_counts().get("Name"), Some(&1));
    }
}

mod gameplay_physics {
    use crate::color::rgb;
    use crate::mesh::Mesh;
    use crate::physics::{Body, BodyShape, Trigger};
    use crate::place::Place;
    use crate::world::{EntityId, World};
    use glam::Vec3;

    fn ball(world: &mut World, at: Vec3, body: Body) -> EntityId {
        let id = world.spawn(Mesh::ball(Vec3::ZERO, 0.5, rgb(200, 80, 60)).unwrap());
        world.set_place(id, Place::new(at.x, at.y, at.z)).unwrap();
        world
            .add_body(id, body.shape(BodyShape::Ball(0.5)))
            .unwrap();
        id
    }

    fn run(world: &mut World, frames: usize) {
        for _ in 0..frames {
            world.tick_physics(1.0 / 60.0);
        }
    }

    #[test]
    fn a_falling_ball_enters_and_leaves_a_trigger_once() {
        let mut world = World::new();
        let zone = world
            .spawn_trigger(Place::new(0.0, 3.0, 0.0), Trigger::cuboid((1.0, 0.5, 1.0)))
            .unwrap();
        let b = ball(&mut world, Vec3::new(0.0, 6.0, 0.0), Body::dynamic());
        let mut events = Vec::new();
        let mut was_inside = false;
        for _ in 0..120 {
            world.tick_physics(1.0 / 60.0);
            events.extend(world.take_trigger_events());
            was_inside |= world.in_trigger(zone) == vec![b];
        }
        assert!(was_inside);
        let summary: Vec<(EntityId, EntityId, bool)> = events
            .iter()
            .map(|e| (e.trigger, e.other, e.entered))
            .collect();
        assert_eq!(summary, vec![(zone, b, true), (zone, b, false)]);
        assert!(world.in_trigger(zone).is_empty());
        // It fell through the zone: triggers never stop anything.
        assert!(world.entity(b).unwrap().transform().w_axis.y < 1.0);
    }

    #[test]
    fn a_refused_body_leaves_the_one_before_it() {
        let mut world = World::new();
        let b = ball(&mut world, Vec3::new(0.0, 5.0, 0.0), Body::dynamic());
        let bad = Body::dynamic().shape(BodyShape::Ball(-1.0));
        assert!(world.add_body(b, bad).is_err());
        assert_eq!(world.body_count().0, 1);
    }

    #[test]
    fn a_despawned_body_leaves_and_a_moved_trigger_finds_bodies() {
        let mut world = World::new();
        let b = ball(&mut world, Vec3::new(5.0, 0.5, 0.0), Body::fixed());
        let zone = world
            .spawn_trigger(Place::new(0.0, 0.5, 0.0), Trigger::ball(1.0))
            .unwrap();
        run(&mut world, 3);
        assert!(world.take_trigger_events().is_empty());
        // Move the trigger over the (fixed) ball.
        world.set_place(zone, Place::new(5.0, 0.5, 0.0)).unwrap();
        run(&mut world, 3);
        let ev = world.take_trigger_events();
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert!(ev[0].entered && ev[0].other == b);
        world.despawn(b);
        run(&mut world, 3);
        let ev = world.take_trigger_events();
        assert_eq!(ev.len(), 1, "{ev:?}");
        assert!(!ev[0].entered && ev[0].other == b);
        // Despawning the trigger's own entity removes the trigger.
        world.despawn(zone);
        run(&mut world, 1);
        assert_eq!(world.trigger_count(), 0);
    }

    #[test]
    fn a_trigger_on_a_mesh_entity_follows_it_and_filters_layers() {
        let mut world = World::new();
        let coin =
            world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::splat(0.3), rgb(240, 200, 40)).unwrap());
        world.set_place(coin, Place::new(0.0, 0.5, 0.0)).unwrap();
        world
            .add_trigger(coin, Trigger::ball(0.8).layers(&[1]))
            .unwrap();
        // Layer 0 rests next to it: not noticed. Layer 1 is.
        let rock = ball(&mut world, Vec3::new(0.5, 0.5, 0.0), Body::fixed());
        let player = ball(
            &mut world,
            Vec3::new(-0.5, 0.5, 0.0),
            Body::kinematic().layer(1),
        );
        run(&mut world, 3);
        assert_eq!(world.in_trigger(coin), vec![player]);
        let _ = rock;
        assert!(world.add_trigger(coin, Trigger::ball(-1.0)).is_err());
        assert!(world.add_body(rock, Body::fixed().layer(40)).is_err());
    }

    #[test]
    fn layers_let_bodies_pass_through_each_other_but_not_the_ground() {
        let mut world = World::new();
        // A ball dropped onto a fixed one: same layer, it stays on top.
        let floor_a = ball(&mut world, Vec3::new(0.0, 0.5, 0.0), Body::fixed());
        let top_a = ball(&mut world, Vec3::new(0.0, 2.0, 0.0), Body::dynamic());
        // Same, but the falling ball ignores layer 0: it falls to the ground.
        let floor_b = ball(&mut world, Vec3::new(4.0, 0.5, 0.0), Body::fixed());
        let top_b = ball(
            &mut world,
            Vec3::new(4.0, 2.0, 0.0),
            Body::dynamic().layer(3).ignores(&[0]),
        );
        run(&mut world, 180);
        let y = |w: &World, id| w.entity(id).unwrap().transform().w_axis.y;
        assert!(y(&world, top_a) > 1.2, "top_a at {}", y(&world, top_a));
        let yb = y(&world, top_b);
        assert!(
            (0.4..0.7).contains(&yb),
            "top_b should rest on the ground, at {yb}"
        );
        let _ = (floor_a, floor_b);
    }

    #[test]
    fn overlap_and_sphere_cast_find_bodies_and_ground() {
        let mut world = World::new();
        let a = ball(&mut world, Vec3::new(0.0, 0.5, 0.0), Body::fixed());
        let b = ball(&mut world, Vec3::new(3.0, 0.5, 0.0), Body::fixed());
        let zone = world
            .spawn_trigger(Place::new(1.5, 0.5, 0.0), Trigger::ball(1.0))
            .unwrap();
        run(&mut world, 1);
        assert_eq!(world.overlap_sphere((0.0, 0.5, 0.0), 0.2), vec![a]);
        assert_eq!(world.overlap_sphere((1.5, 0.5, 0.0), 1.2), vec![a, b]);
        assert_eq!(world.overlap_box((3.0, 0.5, 0.0), (0.6, 0.6, 0.6)), vec![b]);
        // The trigger is not a thing.
        assert!(world.overlap_sphere((1.5, 0.5, 0.0), 0.5).is_empty());
        let _ = zone;
        // A ball of radius 0.25 swept along x towards `b` stops 0.75 m short of its centre.
        let hit = world
            .cast_sphere((1.5, 0.5, 0.0), (1.0, 0.0, 0.0), 0.25, 10.0)
            .unwrap();
        assert_eq!(hit.entity, Some(b));
        assert!((hit.distance - 0.75).abs() < 0.02, "{hit:?}");
        assert!((hit.point.x - 2.5).abs() < 0.02, "{hit:?}");
        assert!(hit.normal.x < -0.9, "{hit:?}");
        // Straight down onto the flat ground at y = 0.
        let hit = world
            .cast_sphere((10.0, 5.0, 0.0), (0.0, -1.0, 0.0), 0.5, 10.0)
            .unwrap();
        assert_eq!(hit.entity, None);
        assert!((hit.distance - 4.5).abs() < 0.02, "{hit:?}");
        assert!(hit.point.y.abs() < 0.02, "{hit:?}");
        // Rays pass through triggers.
        let ray = world
            .cast_ray((1.5, 3.0, 0.0), (0.0, -1.0, 0.0), 10.0)
            .unwrap();
        assert_eq!(ray.entity, None);
    }
}

mod characters_and_joints {
    use crate::color::rgb;
    use crate::mesh::Mesh;
    use crate::physics::{Body, BodyShape, Character, Joint, Trigger};
    use crate::place::Place;
    use crate::solids::Solid;
    use crate::world::{EntityId, World};
    use glam::{Quat, Vec3};

    fn run(world: &mut World, frames: usize) {
        for _ in 0..frames {
            world.tick_physics(1.0 / 60.0);
        }
    }

    fn feet(world: &World, id: EntityId) -> Vec3 {
        world.world_transform(id).unwrap().w_axis.truncate()
    }

    fn wall(world: &mut World, center: Vec3, size: Vec3) -> EntityId {
        let id = world.spawn(Mesh::box_at(Vec3::ZERO, size, rgb(150, 150, 150)).unwrap());
        world
            .set_place(id, Place::new(center.x, center.y, center.z))
            .unwrap();
        world
            .add_body(id, Body::fixed().shape(BodyShape::Box(size * 0.5)))
            .unwrap();
        id
    }

    fn person(world: &mut World, at: Vec3) -> EntityId {
        let id = world.spawn_pivot(Place::new(at.x, at.y, at.z).yaw_deg(30.0).unwrap());
        world.add_character(id, Character::default()).unwrap();
        id
    }

    /// A collider box is a thing in the world: a ray finds a roof made of
    /// one overhead, and a camera's sweep stops at a wall made of one. (They
    /// were tagged as ground, which rays pass through: a camera went through
    /// a town's house walls, and nothing could tell indoors from outdoors.)
    #[test]
    fn a_ray_for_what_stays_put_goes_far_and_passes_through_what_moves() {
        let mut world = World::new();
        let wall =
            crate::prelude::Shape::box_at(Vec3::ZERO, (1.0, 40.0, 40.0), rgb(90, 90, 90)).unwrap();
        let (near, far) = (world.spawn(wall.clone()), world.spawn(wall));
        world.set_place(near, Place::new(50.0, 0.0, 0.0)).unwrap();
        world.add_body(near, Body::kinematic()).unwrap();
        world
            .set_place(far, Place::new(20_000.0, 0.0, 0.0))
            .unwrap();
        world.add_body(far, Body::fixed()).unwrap();
        world.tick_physics(1.0 / 60.0);
        let met = world.cast_ray_still(Vec3::ZERO, Vec3::X, 30_000.0);
        assert!(met.is_some_and(|d| (d - 19_999.5).abs() < 0.1), "{met:?}");
        assert_eq!(world.cast_ray_still(Vec3::ZERO, Vec3::X, 10_000.0), None);
    }

    #[test]
    fn rays_and_sweeps_hit_collider_boxes() {
        let mut world = World::new();
        // (Someone off to the side: a world with no body in it takes no physics step.)
        person(&mut world, Vec3::new(20.0, 0.0, 0.0));
        let roof = world
            .add_collider_box(Place::new(0.0, 4.0, 0.0), Vec3::new(3.0, 0.2, 3.0))
            .unwrap();
        world
            .add_collider_box(Place::new(0.0, 1.5, -3.0), Vec3::new(3.0, 1.5, 0.1))
            .unwrap();
        run(&mut world, 1);
        let head = Vec3::new(0.0, 1.6, 0.0);
        let up = world.cast_ray(head, Vec3::Y, 9.0).expect("the roof");
        assert!((up.distance - 2.2).abs() < 0.01, "{up:?}");
        assert_eq!(up.entity, None);
        let back = world
            .cast_sphere(head, Vec3::NEG_Z, 0.25, 6.0)
            .expect("the wall");
        assert!((back.distance - 2.65).abs() < 0.02, "{back:?}");
        assert_eq!(back.entity, None);
        // Taken away, the sky is overhead again.
        world.remove_collider_box(roof);
        run(&mut world, 1);
        assert!(world.cast_ray(head, Vec3::Y, 9.0).is_none());
    }

    /// Trees are drawn as LOD instances, which carry no bodies: the player
    /// walked through every trunk, fence and rock of the land (Arnd,
    /// 2026-12-07). A solid is a shape only; a walker stops at it, a ray
    /// finds it, and taken away it is gone for both.
    #[test]
    fn a_character_stops_at_a_solid_trunk_and_walks_on_when_it_is_gone() {
        let mut world = World::new();
        let p = person(&mut world, Vec3::ZERO);
        let trunk = world
            .add_solids(vec![Solid::post((0.0, 0.0, 3.0), 0.5, 6.0)])
            .unwrap();
        for _ in 0..180 {
            world.walk(p, Vec3::Z * 3.0).unwrap();
            world.tick_physics(1.0 / 60.0);
        }
        // Capsule radius 0.3 against a trunk of 0.5 m at z = 3.
        let z = feet(&world, p).z;
        assert!(z > 2.0 && z < 2.25, "stopped before the trunk: z {z}");
        assert_eq!(world.solid_count(), (1, 1));
        let head = feet(&world, p) + Vec3::Y * 1.6;
        let hit = world
            .cast_ray_ignoring(head, Vec3::Z, 5.0, p)
            .expect("the trunk");
        assert_eq!(hit.entity, None);
        assert!((hit.point.z - 2.5).abs() < 0.02, "{hit:?}");

        world.remove_solids(trunk);
        assert_eq!(world.solid_count(), (0, 0));
        for _ in 0..120 {
            world.walk(p, Vec3::Z * 3.0).unwrap();
            world.tick_physics(1.0 / 60.0);
        }
        assert!(feet(&world, p).z > 6.0, "walks on: {}", feet(&world, p));
        assert!(world.cast_ray_ignoring(head, Vec3::Z, 5.0, p).is_none());
    }

    /// A forest costs physics nothing: only the trunks near a body or a
    /// character get a collider, and they lose it when it has walked on.
    #[test]
    fn only_solids_near_bodies_get_colliders() {
        let mut world = World::new();
        let p = person(&mut world, Vec3::ZERO);
        // 2500 trunks, 10 m apart, over 500 m.
        let trunks: Vec<Solid> = (0..2500)
            .map(|i| {
                let (x, z) = (
                    (i % 50) as f32 * 10.0 - 245.0,
                    (i / 50) as f32 * 10.0 - 245.0,
                );
                Solid::post((x, 0.0, z), 0.4, 5.0)
            })
            .collect();
        world.add_solids(trunks).unwrap();
        run(&mut world, 2);
        let (all, made) = world.solid_count();
        assert_eq!(all, 2500);
        // Within 12 m of a capsule: at most a 3 x 3 patch of the 10 m grid.
        assert!((1..=9).contains(&made), "colliders made: {made}");
        // Far away, 4 s later (colliders are kept 3 s): the old ones are gone.
        world.set_place(p, Place::new(200.0, 0.0, 200.0)).unwrap();
        run(&mut world, 240);
        let (_, later) = world.solid_count();
        assert!((1..=9).contains(&later), "colliders later: {later}");
        // Something the game moves itself slides round a trunk without physics.
        let at = world.slide(Vec3::new(5.0, 0.0, 3.0), Vec3::new(5.0, 0.0, 4.8), 0.4);
        assert!(at.z < 4.25, "held by the trunk at (5, 5): {at}");
        assert!(world.solid_blocks(Vec3::new(5.0, 0.0, 5.0), 0.4));
        assert_eq!(world.solids_near(Vec3::new(5.0, 0.0, 5.0), 1.0).len(), 1);
    }

    /// A collider box is in the index too, so a mob slides along a house wall
    /// as it does round a tree; a tilted one (a stair) is walked on.
    #[test]
    fn collider_boxes_are_solids_for_sliding() {
        let mut world = World::new();
        let wall = world
            .add_collider_box(Place::new(0.0, 1.5, 3.0), Vec3::new(3.0, 1.5, 0.1))
            .unwrap();
        world
            .add_collider_box(
                Place::new(10.0, 0.5, 3.0).with_pitch_deg(30.0),
                Vec3::new(1.0, 0.1, 2.0),
            )
            .unwrap();
        let to = Vec3::new(0.0, 0.0, 5.0);
        assert!(world.slide(Vec3::ZERO, to, 0.4).z < 2.51);
        assert_eq!(world.solid_count(), (1, 0));
        let stair = world.slide(Vec3::new(10.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 5.0), 0.4);
        assert_eq!(stair.z, 5.0);
        world.remove_collider_box(wall);
        assert_eq!(world.slide(Vec3::ZERO, to, 0.4), to);
    }

    #[test]
    fn a_follow_camera_ignores_the_player_but_not_walls() {
        let mut world = World::new();
        let p = person(&mut world, Vec3::new(0.0, 0.0, 0.0));
        run(&mut world, 30);
        let head = feet(&world, p) + Vec3::Y * 1.6;
        // From inside the player, a plain cast hits the player at once.
        let hit = world.cast_sphere(head, Vec3::NEG_Z, 0.3, 6.0).unwrap();
        assert!(hit.distance < 0.1, "{hit:?}");
        // A ray from outside names the player it hits, as a sphere does.
        let hit = world
            .cast_ray(head + Vec3::Z * 3.0, Vec3::NEG_Z, 6.0)
            .unwrap();
        assert_eq!(hit.entity, Some(p));
        assert!(world
            .cast_sphere_ignoring(head, Vec3::NEG_Z, 0.3, 6.0, p)
            .is_none());
        assert!(world.cast_ray_ignoring(head, Vec3::NEG_Z, 6.0, p).is_none());

        // Open space behind: the camera sits at the full distance.
        world.look_follow_entity(p, 0.0, 6.0, 3.0).unwrap();
        let eye = world.camera().eye();
        assert!((eye.z + 6.0).abs() < 0.05, "{eye}");
        // A wall 3 m behind: it is pulled in front of the wall.
        let wall_id = wall(
            &mut world,
            Vec3::new(0.0, 1.5, -3.0),
            Vec3::new(6.0, 3.0, 0.2),
        );
        run(&mut world, 1);
        let hit = world
            .cast_sphere_ignoring(head, Vec3::NEG_Z, 0.3, 6.0, p)
            .unwrap();
        assert_eq!(hit.entity, Some(wall_id));
        world.look_follow_entity(p, 0.0, 6.0, 3.0).unwrap();
        let eye = world.camera().eye();
        assert!(eye.z > -2.9 && eye.z < -1.0, "{eye}");
        assert!(world
            .look_follow_entity(EntityId::from_raw(999), 0.0, 6.0, 3.0)
            .is_err());
    }

    #[test]
    fn a_character_on_a_wall_gets_a_camera_with_its_up() {
        let mut world = World::new();
        world
            .set_physics_settings(crate::physics::PhysicsSettings {
                ground: crate::physics::PhysicsGround::None,
                ..Default::default()
            })
            .unwrap();
        // A wall with its face at x = 3, and down pointing into it.
        wall(
            &mut world,
            Vec3::new(4.0, 5.0, 0.0),
            Vec3::new(2.0, 20.0, 20.0),
        );
        world.set_gravity_field(Some(std::sync::Arc::new(
            |_: &crate::physics::FieldProbe| Vec3::X * 9.81,
        )));
        let id = world.spawn_pivot(Place::new(0.0, 5.0, 0.0));
        world
            .add_character(
                id,
                Character::default().up(crate::physics::CharacterUp::field()),
            )
            .unwrap();
        run(&mut world, 180);
        let s = world.character(id).unwrap();
        assert!(s.grounded && (s.up - Vec3::NEG_X).length() < 0.05, "{s:?}");
        assert!((feet(&world, id).x - 3.0).abs() < 0.1);
        world
            .look_follow_entity_up(id, s.up, Vec3::Y, 6.0, 3.0)
            .unwrap();
        let cam = world.camera();
        assert!((cam.up() - Vec3::NEG_X).length() < 1e-4);
        // Behind (-y) and above the player in its own frame, away from the wall.
        assert!(cam.eye().x < 0.5 && cam.eye().y < 5.0, "{}", cam.eye());
        assert!((cam.target() - (feet(&world, id) + s.up * 1.4)).length() < 1e-3);
    }

    #[test]
    fn a_pull_away_from_the_ground_lifts_a_standing_character() {
        // A game's magnet overhead: the field turns to pull up, and the
        // character standing on the floor must leave it, not stay glued.
        let mut world = World::new();
        world
            .set_physics_settings(crate::physics::PhysicsSettings {
                ground: crate::physics::PhysicsGround::None,
                ..Default::default()
            })
            .unwrap();
        wall(
            &mut world,
            Vec3::new(0.0, -0.5, 0.0),
            Vec3::new(20.0, 1.0, 20.0),
        );
        world.set_gravity_field(Some(std::sync::Arc::new(
            |_: &crate::physics::FieldProbe| Vec3::NEG_Y * 9.81,
        )));
        let id = world.spawn_pivot(Place::new(0.0, 0.2, 0.0));
        world
            .add_character(
                id,
                Character::default().up(crate::physics::CharacterUp::Field {
                    // Slow to turn, so standing up the other way round
                    // cannot be what frees it.
                    turn_deg_per_s: 5.0,
                    drift_below: 0.3,
                }),
            )
            .unwrap();
        run(&mut world, 30);
        assert!(world.character(id).unwrap().grounded);
        // Up and a little sideways, as a stone above and ahead pulls.
        world.set_gravity_field(Some(std::sync::Arc::new(
            |_: &crate::physics::FieldProbe| Vec3::new(0.0, 0.7, 1.7),
        )));
        run(&mut world, 60);
        let s = world.character(id).unwrap();
        assert!(!s.grounded, "{s:?}");
        assert!(feet(&world, id).y > 0.3, "{}", feet(&world, id));
    }

    #[test]
    fn a_character_stands_on_the_ridge_of_a_mesh() {
        // The top edge of a many-sided cylinder (a mesh collider): landing
        // exactly on the ridge between two faces still counts as standing.
        for (field, x) in [(false, 0.0), (true, 0.0), (false, 1.7), (true, 1.7)] {
            let mut world = World::new();
            world
                .set_physics_settings(crate::physics::PhysicsSettings {
                    ground: crate::physics::PhysicsGround::None,
                    ..Default::default()
                })
                .unwrap();
            let rock = world.spawn(
                Mesh::cylinder(Vec3::ZERO, Vec3::Z, 50.0, 100.0, 64, rgb(90, 90, 90)).unwrap(),
            );
            world
                .add_body(rock, Body::fixed().shape(BodyShape::Mesh))
                .unwrap();
            let y = (50.0f32 * 50.0 - x * x).sqrt();
            let id = world.spawn_pivot(Place::new(x, y + 0.1, 0.0));
            let mut spec = Character::default();
            if field {
                world.set_gravity_field(Some(std::sync::Arc::new(
                    |p: &crate::physics::FieldProbe| {
                        -Vec3::new(p.position.x, p.position.y, 0.0).normalize_or_zero() * 9.81
                    },
                )));
                spec = spec.up(crate::physics::CharacterUp::field());
            }
            world.add_character(id, spec).unwrap();
            run(&mut world, 60);
            let s = world.character(id).unwrap();
            assert!(s.grounded, "field {field}, x {x}: {s:?}");
            world.walk(id, (0.0, 0.0, 2.0)).unwrap();
            run(&mut world, 60);
            let f = feet(&world, id);
            assert!(
                (f.z - 2.0).abs() < 0.2,
                "field {field}, x {x}: walked to {f}"
            );
        }
    }

    /// Solvane's Ada's room (Arnd, 2026-12-30: "completely stuck, cant move
    /// an inch. jumping tells me i am in the air, but not falling").
    #[test]
    fn a_character_held_between_two_things_stands_and_gets_out() {
        let mut world = World::new();
        for x in [-0.75, 0.75] {
            wall(&mut world, Vec3::new(x, 0.5, 0.0), Vec3::new(1.0, 1.0, 1.0));
        }
        let id = person(&mut world, Vec3::new(0.0, 2.0, 0.0));
        run(&mut world, 120);
        let s = world.character(id).unwrap();
        assert!(
            s.feet.y > 0.5 && s.grounded && s.fall == Vec3::ZERO,
            "{s:?}"
        );
        assert_eq!(world.character_spec(id), Some(Character::default()));
        world.walk(id, (0.0, 0.0, 3.0)).unwrap();
        world.jump(id, 5.0).unwrap();
        run(&mut world, 90);
        let s = world.character(id).unwrap();
        assert!(s.grounded && s.feet.y < 0.1 && s.feet.z > 1.0, "{s:?}");
    }

    /// One put onto a wall stands on it at once, not in it.
    #[test]
    fn a_new_character_starts_with_the_fields_up() {
        let mut world = World::new();
        world.set_gravity_field(Some(std::sync::Arc::new(
            |_: &crate::physics::FieldProbe| Vec3::X * 9.81,
        )));
        let id = world.spawn_pivot(Place::new(0.0, 5.0, 0.0));
        let up = crate::physics::CharacterUp::field();
        world
            .add_character(id, Character::default().up(up))
            .unwrap();
        assert_eq!(world.character(id).unwrap().up, Vec3::NEG_X);
    }

    #[test]
    fn a_character_lands_walks_and_keeps_its_turn() {
        let mut world = World::new();
        let p = person(&mut world, Vec3::new(0.0, 1.0, 0.0));
        run(&mut world, 60);
        let s = world.character(p).unwrap();
        assert!(s.grounded, "{s:?}");
        assert!(feet(&world, p).y.abs() < 0.05, "{:?}", feet(&world, p));
        world.walk(p, (2.0, 0.0, 0.0)).unwrap();
        run(&mut world, 120);
        let f = feet(&world, p);
        assert!((f.x - 4.0).abs() < 0.15, "walked to {f}");
        assert!(f.y.abs() < 0.05 && f.z.abs() < 0.01, "{f}");
        // Its yaw is the game's: physics only moved it.
        let (_, r, _) = world
            .world_transform(p)
            .unwrap()
            .to_scale_rotation_translation();
        assert!(r.angle_between(Quat::from_rotation_y(30f32.to_radians())) < 1e-3);
        // Teleport with set_place.
        world.set_place(p, Place::new(-5.0, 0.0, 0.0)).unwrap();
        run(&mut world, 1);
        assert!(feet(&world, p).x < -4.9);
        assert!(world.add_body(p, Body::dynamic()).is_err());
        assert!(world.walk(EntityId::from_raw(999), Vec3::X).is_err());
    }

    // Over budget: 9 to 11 ms; walking into walls, up steps and off ledges is what every game's player does, and this walks a real character through all three.
    #[test]
    fn a_character_stops_at_walls_climbs_steps_but_not_ledges() {
        let mut world = World::new();
        // A wall across +x at x = 3.
        wall(
            &mut world,
            Vec3::new(3.5, 1.5, 0.0),
            Vec3::new(1.0, 3.0, 6.0),
        );
        let a = person(&mut world, Vec3::new(0.0, 0.0, 0.0));
        // A 0.25 m step at x = 2, z = 10, and a 0.6 m ledge at z = 20.
        wall(
            &mut world,
            Vec3::new(4.0, 0.125, 10.0),
            Vec3::new(4.0, 0.25, 4.0),
        );
        wall(
            &mut world,
            Vec3::new(4.0, 0.3, 20.0),
            Vec3::new(4.0, 0.6, 4.0),
        );
        let b = person(&mut world, Vec3::new(0.0, 0.0, 10.0));
        let c = person(&mut world, Vec3::new(0.0, 0.0, 20.0));
        for id in [a, b, c] {
            world.walk(id, (3.0, 0.0, 0.0)).unwrap();
        }
        run(&mut world, 120);
        let (fa, fb, fc) = (feet(&world, a), feet(&world, b), feet(&world, c));
        assert!(fa.x > 2.4 && fa.x < 2.66, "stopped at the wall: {fa}");
        assert!(
            fb.x > 4.0 && (fb.y - 0.25).abs() < 0.06,
            "on the step: {fb}"
        );
        assert!(
            fc.x < 1.7 && fc.y.abs() < 0.06,
            "stopped at the ledge: {fc}"
        );
    }

    #[test]
    #[ignore = "full"]
    fn a_character_climbs_a_steep_ramp_only_after_its_max_slope_is_raised() {
        // Two 55 degree ramps rising along +x, one per character.
        let ramp = |world: &mut World, z: f32| {
            let size = Vec3::new(10.0, 0.2, 3.0);
            let id = world.spawn(Mesh::box_at(Vec3::ZERO, size, rgb(150, 150, 150)).unwrap());
            let (s, c) = 55f32.to_radians().sin_cos();
            let place = Place::new(1.0 + 5.0 * c, 5.0 * s - 0.1, z).with_roll_deg(55.0);
            world.set_place(id, place).unwrap();
            world
                .add_body(id, Body::fixed().shape(BodyShape::Box(size * 0.5)))
                .unwrap();
        };
        let mut world = World::new();
        ramp(&mut world, 0.0);
        ramp(&mut world, 10.0);
        let held = person(&mut world, Vec3::new(0.0, 0.0, 0.0));
        let free = person(&mut world, Vec3::new(0.0, 0.0, 10.0));
        assert!(world.set_character_max_slope(free, 65.0).is_ok());
        assert!(world.set_character_max_slope(free, 95.0).is_err());
        for id in [held, free] {
            world.walk(id, (2.0, 0.0, 0.0)).unwrap();
        }
        run(&mut world, 180);
        let (fh, ff) = (feet(&world, held), feet(&world, free));
        assert!(fh.y < 0.6, "45 degrees stops at the ramp: {fh}");
        assert!(ff.y > 2.0, "65 degrees walks up it: {ff}");
    }

    #[test]
    fn a_character_jumps_only_from_the_ground() {
        let mut world = World::new();
        let p = person(&mut world, Vec3::ZERO);
        run(&mut world, 10);
        assert!(world.jump(p, 5.0).unwrap());
        let mut top = 0.0f32;
        let mut airborne_jump = None;
        for i in 0..90 {
            run(&mut world, 1);
            top = top.max(feet(&world, p).y);
            if i == 10 {
                airborne_jump = Some(world.jump(p, 5.0).unwrap());
            }
        }
        assert_eq!(airborne_jump, Some(false));
        // v² / 2g = 1.27 m.
        assert!((top - 1.27).abs() < 0.1, "jumped {top} m");
        assert!(world.character(p).unwrap().grounded);
        assert!(feet(&world, p).y.abs() < 0.05);
        // Hitting a ceiling ends the rise.
        wall(
            &mut world,
            Vec3::new(0.0, 2.6, 0.0),
            Vec3::new(4.0, 0.2, 4.0),
        );
        run(&mut world, 2);
        assert!(world.jump(p, 5.0).unwrap());
        let mut top = 0.0f32;
        for _ in 0..60 {
            run(&mut world, 1);
            top = top.max(feet(&world, p).y);
        }
        assert!(
            top < 0.75,
            "head hit the ceiling at 2.5 m, feet reached {top}"
        );
    }

    /// Swimming: a swimmer falls into deep water with a splash and floats
    /// head out; it dives when asked and floats back up; where the water is
    /// shallow it stands. A character that does not swim walks the bottom.
    #[test]
    fn a_swimmer_floats_dives_and_stands_in_the_shallows() {
        let mut world = World::new();
        let level = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(3f32.to_bits()));
        let l = level.clone();
        world.set_water_level(Some(crate::world::WaterLevel::new(move |_, _| {
            Some(f32::from_bits(l.load(std::sync::atomic::Ordering::Relaxed)))
        })));
        let swimmer = world.spawn_pivot(Place::new(0.0, 4.0, 0.0));
        world
            .add_character(swimmer, Character::default().swims())
            .unwrap();
        let walker = person(&mut world, Vec3::new(5.0, 0.0, 0.0));
        run(&mut world, 150);
        let s = world.character(swimmer).unwrap();
        let float_y = 3.0 - Character::default().swims().swim.unwrap().float_depth;
        assert!(s.swimming && !s.grounded && !s.head_under, "{s:?}");
        assert!(
            (feet(&world, swimmer).y - float_y).abs() < 0.1,
            "{}",
            feet(&world, swimmer)
        );
        assert!((s.water_depth - (3.0 - float_y)).abs() < 0.1, "{s:?}");
        let w = world.character(walker).unwrap();
        assert!(
            w.grounded && !w.swimming && feet(&world, walker).y.abs() < 0.05,
            "{w:?}"
        );
        // Swims along and dives to the bottom.
        world.walk(swimmer, (1.5, -1.0, 0.0)).unwrap();
        run(&mut world, 120);
        let (s, f) = (world.character(swimmer).unwrap(), feet(&world, swimmer));
        assert!(s.head_under && f.y < 0.3 && f.x > 2.0, "{s:?} at {f}");
        // Lets go: floats back up, and never above the float line.
        world.walk(swimmer, (0.0, 3.0, 0.0)).unwrap();
        run(&mut world, 110);
        let f = feet(&world, swimmer);
        assert!((f.y - float_y).abs() < 0.1, "back up to {f}");
        // The water drops to the waist: it stands on the bottom.
        level.store(1.0f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
        world.walk(swimmer, Vec3::ZERO).unwrap();
        run(&mut world, 70);
        let s = world.character(swimmer).unwrap();
        assert!(
            s.grounded && !s.swimming && feet(&world, swimmer).y.abs() < 0.05,
            "{s:?}"
        );
    }

    /// Waves carry a swimmer up and down with the surface: one that came
    /// after it stood 11 cm out of a swell of the open sea as it fell. The
    /// level moves once a frame of two steps, as a game at 30 frames has it.
    #[test]
    fn a_swimmer_rides_the_waves_without_leaving_the_float_line() {
        let mut world = World::new();
        let level = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(6f32.to_bits()));
        let l = level.clone();
        world.set_water_level(Some(crate::world::WaterLevel::new(move |_, _| {
            Some(f32::from_bits(l.load(std::sync::atomic::Ordering::Relaxed)))
        })));
        let swimmer = world.spawn_pivot(Place::new(0.0, 4.6, 0.0));
        world
            .add_character(swimmer, Character::default().swims())
            .unwrap();
        let depth = Character::default().swims().swim.unwrap().float_depth;
        let mut worst = 0f32;
        for frame in 0..420 {
            let y = 6.0 + 0.25 * (frame as f32 / 30.0 * std::f32::consts::TAU / 7.0).sin();
            level.store(y.to_bits(), std::sync::atomic::Ordering::Relaxed);
            run(&mut world, 2);
            if frame > 60 {
                worst = worst.max((feet(&world, swimmer).y + depth - y).abs());
            }
        }
        assert!(worst < 0.04, "{worst} m off the float line");
    }

    /// A channel along +X, 3 m deep, that falls 4 mm a metre, in a world.
    fn by_a_river(perennial: bool) -> World {
        use crate::water::{HeightMapTerrain, Water, WaterRegion};
        let bed = |x: f32, _: f32| 3.0 - 0.004 * x;
        let region = WaterRegion::new(
            glam::Vec2::ZERO,
            glam::Vec2::new(24.0, 4.0),
            1.0,
            -4.0,
            15.0,
        );
        let mut water = Water::new(region, &HeightMapTerrain(bed));
        water.fill_channels(|x, z| Some(bed(x, z) + 3.0), |_, _, _| perennial);
        let mut world = World::new();
        world.set_water(Some(water));
        world
    }

    /// A river carries a swimmer the way it runs, no faster than told, at the
    /// surface and below; against it one still gets on. What it adds is told
    /// apart from the swimming, and a rock in the way holds the swimmer.
    #[test]
    fn a_river_carries_a_swimmer_who_can_still_swim_up_it() {
        let mut world = by_a_river(true);
        let shown = world.water_current_at(4.0, 4.6, 2.0);
        assert!(shown.x > 1.5 && shown.z.abs() < 0.01, "{shown}");
        let me = world.spawn_pivot(Place::new(4.0, 4.6, 2.0));
        world
            .add_character(me, Character::default().swims())
            .unwrap();
        run(&mut world, 60);
        let from = feet(&world, me);
        run(&mut world, 60);
        let (s, f) = (world.character(me).unwrap(), feet(&world, me));
        assert!(s.swimming && (s.carried.x - 1.0).abs() < 0.02, "{s:?}");
        assert!((0.9..1.01).contains(&(f.x - from.x)), "{from} to {f}");
        let own = s.velocity - s.carried;
        assert!(own.length() < 0.05, "it does not swim itself: {own}");
        // Upstream and down to the bed: no less current there.
        world.walk(me, (-2.0, -1.0, 0.0)).unwrap();
        run(&mut world, 90);
        let (s, g) = (world.character(me).unwrap(), feet(&world, me));
        assert!(s.head_under && s.carried.x > 0.95, "{s:?}");
        assert!((1.2..1.7).contains(&(f.x - g.x)), "{f} to {g}");
        // A rock across the river downstream.
        world.walk(me, Vec3::ZERO).unwrap();
        wall(
            &mut world,
            Vec3::new(g.x + 1.5, 4.0, 2.0),
            Vec3::new(1.0, 6.0, 6.0),
        );
        run(&mut world, 120);
        let s = world.character(me).unwrap();
        assert!(s.carried.length() < 0.1, "held by the rock: {s:?}");
        assert!((s.velocity - s.carried).length() < 0.1, "{s:?}");
    }

    /// A lake that sloshes carries nobody away, nor does a river whoever
    /// feels no current.
    #[test]
    #[ignore = "full"]
    fn no_current_carries_a_swimmer_in_a_lake() {
        for (perennial, carried_mps) in [(false, 1.0), (true, 0.0)] {
            let mut world = by_a_river(perennial);
            let me = world.spawn_pivot(Place::new(4.0, 4.6, 2.0));
            let spec = Character::default();
            let swim = crate::physics::Swim {
                carried_mps,
                ..crate::physics::Swim::for_height(spec.height)
            };
            world.add_character(me, spec.swim(swim)).unwrap();
            run(&mut world, 60);
            assert!((feet(&world, me).x - 4.0).abs() < 1e-3);
        }
    }

    /// A pull-up rises first, then moves over the edge, and ends at both.
    #[test]
    #[ignore = "full"]
    fn a_pull_up_rises_before_it_moves_over() {
        assert_eq!(crate::physics::Climb::mantle_shares(0.0), (0.0, 0.0));
        assert_eq!(crate::physics::Climb::mantle_shares(1.0), (1.0, 1.0));
        let (rise, over) = crate::physics::Climb::mantle_shares(0.6);
        assert!((rise - 1.0).abs() < 1e-6 && over.abs() < 1e-6);
        let (rise, over) = crate::physics::Climb::mantle_shares(0.3);
        assert!(rise > 0.3 && rise < 1.0 && over == 0.0);
    }

    /// Climbing: walked into a wall, a climber takes hold, climbs it and
    /// pulls itself up onto the top; a box lower than its head it pulls
    /// itself straight onto; on a tall wall it climbs back down and stands.
    /// A post is no wall, and a character that does not climb stays below.
    #[test]
    #[ignore = "full"]
    fn a_climber_scales_walls_pulls_onto_ledges_and_climbs_down() {
        let mut world = World::new();
        // A 4 m wall (x from 3), a 1 m box (z = 10), a post (z = 20), an 8 m wall (z = 30).
        wall(
            &mut world,
            Vec3::new(9.0, 2.0, 0.0),
            Vec3::new(12.0, 4.0, 4.0),
        );
        wall(
            &mut world,
            Vec3::new(9.0, 0.5, 10.0),
            Vec3::new(12.0, 1.0, 4.0),
        );
        wall(
            &mut world,
            Vec3::new(3.15, 2.0, 20.0),
            Vec3::new(0.3, 4.0, 0.3),
        );
        wall(
            &mut world,
            Vec3::new(4.0, 4.0, 30.0),
            Vec3::new(2.0, 8.0, 4.0),
        );
        let climber = |world: &mut World, z: f32| {
            let id = world.spawn_pivot(Place::new(0.0, 0.0, z));
            world
                .add_character(id, Character::default().climbs())
                .unwrap();
            id
        };
        let (a, b, c, d) = (
            climber(&mut world, 0.0),
            climber(&mut world, 10.0),
            climber(&mut world, 20.0),
            climber(&mut world, 30.0),
        );
        let e = person(&mut world, Vec3::new(0.0, 0.0, -10.0));
        wall(
            &mut world,
            Vec3::new(4.0, 2.0, -10.0),
            Vec3::new(2.0, 4.0, 4.0),
        );
        run(&mut world, 10);
        for id in [a, b, c, d, e] {
            world.walk(id, (2.0, 0.0, 0.0)).unwrap();
        }
        let mut climbed = false;
        let mut mantled = false;
        for i in 0..300 {
            run(&mut world, 1);
            if i == 150 {
                // Up the tall wall: now back down to the ground.
                let (sd, fd) = (world.character(d).unwrap(), feet(&world, d));
                assert!(
                    sd.climbing && fd.y > 1.5 && fd.y < 7.0,
                    "climbing: {fd} {sd:?}"
                );
                world.walk(d, (-1.5, 0.0, 0.0)).unwrap();
            }
            let s = world.character(a).unwrap();
            climbed |= s.climbing && (s.wall_normal - Vec3::NEG_X).length() < 0.05;
            mantled |= s.mantling;
        }
        let fa = feet(&world, a);
        assert!(climbed && mantled, "took hold and pulled up");
        assert!(
            (fa.y - 4.0).abs() < 0.06 && fa.x > 3.2,
            "on top of the wall: {fa}"
        );
        assert!(world.character(a).unwrap().grounded);
        let fb = feet(&world, b);
        assert!((fb.y - 1.0).abs() < 0.06 && fb.x > 3.2, "on the box: {fb}");
        let fc = feet(&world, c);
        assert!(fc.y.abs() < 0.06, "a post is no wall: {fc}");
        let fe = feet(&world, e);
        assert!(
            fe.y.abs() < 0.06 && fe.x < 2.7,
            "a walker stays below: {fe}"
        );
        run(&mut world, 240);
        let (sd, fd) = (world.character(d).unwrap(), feet(&world, d));
        assert!(
            !sd.climbing && sd.grounded && fd.y.abs() < 0.06,
            "down again: {fd} {sd:?}"
        );
    }

    /// A climber that keeps walking into a railing (chest high, thin, a drop
    /// or level floor behind it) stands there: it took hold, slid off the top
    /// and took hold again, bobbing (Solvane's palace, 2026-12-29).
    #[test]
    #[ignore = "full"]
    fn a_climber_stands_still_at_a_railing() {
        for (what, deck) in [("a drop", 3.0), ("a floor", 12.0)] {
            let mut world = World::new();
            // A deck 5 m up from x = -3 to 3 (or on to 12), a rail 1.28 m high at 2.9.
            let from = Vec3::new(-3.0, 4.5, -3.0);
            let to = Vec3::new(deck, 5.0, 3.0);
            wall(&mut world, (from + to) * 0.5, to - from);
            wall(
                &mut world,
                Vec3::new(2.9, 5.64, 0.0),
                Vec3::new(0.12, 1.28, 6.0),
            );
            let id = world.spawn_pivot(Place::new(0.0, 5.0, 0.0));
            world
                .add_character(id, Character::default().climbs())
                .unwrap();
            run(&mut world, 10);
            world.walk(id, (5.0, 0.0, 0.0)).unwrap();
            run(&mut world, 60);
            for _ in 0..180 {
                run(&mut world, 1);
                let (s, f) = (world.character(id).unwrap(), feet(&world, id));
                assert!(
                    s.grounded && !s.climbing && (f.y - 5.0).abs() < 0.06 && f.x < 2.6,
                    "{what} behind: {f} {s:?}"
                );
            }
        }
    }

    /// A climber that lets go of a wall, or jumps off it, falls to the
    /// ground even while it keeps walking into the wall: the hands take no
    /// new hold on the way down (Solvane, 2026-12-16: a slip caught itself
    /// again a little lower). Down on the ground it can climb again.
    // Over budget: 8 to 11 ms; a climber who can never fall off a wall breaks every game with climbing, and this climbs, lets go and lands for real.
    #[test]
    fn a_climber_that_lets_go_falls_all_the_way_down() {
        for jump_off in [false, true] {
            let mut world = World::new();
            wall(
                &mut world,
                Vec3::new(4.0, 6.0, 0.0),
                Vec3::new(2.0, 12.0, 4.0),
            );
            let d = world.spawn_pivot(Place::new(0.0, 0.0, 0.0));
            world
                .add_character(d, Character::default().climbs())
                .unwrap();
            run(&mut world, 10);
            world.walk(d, (2.0, 0.0, 0.0)).unwrap();
            run(&mut world, 200);
            let s = world.character(d).unwrap();
            assert!(s.climbing && feet(&world, d).y > 2.0, "{s:?}");
            if jump_off {
                world.jump(d, 5.0).unwrap();
            } else {
                world.let_go(d).unwrap();
            }
            // Down to the ground without taking hold again.
            let mut landed = None;
            for _ in 0..90 {
                run(&mut world, 1);
                let s = world.character(d).unwrap();
                assert!(
                    !s.climbing,
                    "jump_off {jump_off}: took hold again on the way down"
                );
                if s.grounded {
                    landed = Some(s);
                    break;
                }
            }
            let s = landed.expect("reaches the ground");
            assert!(!s.off_wall && feet(&world, d).y < 0.2, "{s:?}");
            // Down: walking into the wall climbs it again.
            run(&mut world, 60);
            assert!(world.character(d).unwrap().climbing, "jump_off {jump_off}");
        }
    }

    /// Climbing and swimming ask the place for up: on the side of a moon and
    /// under it a climber scales a 3 m wall and stands on top, and a swimmer
    /// floats in the moon's sea and dives.
    #[test]
    #[ignore = "full"]
    fn climbing_and_swimming_work_all_round_a_moon() {
        let moon = crate::round::Round::moon(Vec3::new(5.0, -20.0, 3.0), 60.0);
        for up in [Vec3::Y, Vec3::X, Vec3::NEG_Y, Vec3::new(1.0, -2.0, 0.5)] {
            let up = up.normalize();
            let mut world = World::new();
            world
                .set_physics_settings(crate::physics::PhysicsSettings {
                    ground: crate::physics::PhysicsGround::None,
                    ..Default::default()
                })
                .unwrap();
            world.set_gravity_field(Some(moon.gravity(9.81)));
            world.set_water_depth(Some(crate::world::WaterDepth::new(move |p| {
                ((p - moon.centre).normalize().dot(up) < 0.5).then(|| 4.0 - moon.altitude(p))
            })));
            let turn = Quat::from_rotation_arc(Vec3::Y, up);
            let ball = world.spawn(Mesh::ball(Vec3::ZERO, 60.0, rgb(90, 90, 90)).unwrap());
            world.set_place(ball, Place::new(5.0, -20.0, 3.0)).unwrap();
            world
                .add_body(ball, Body::fixed().shape(BodyShape::Ball(60.0)))
                .unwrap();
            let block = world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::ONE, rgb(90, 90, 90)).unwrap());
            let at = moon.centre + turn * Vec3::new(5.0, 61.0, 0.0);
            world
                .set_place(block, Place::new(at.x, at.y, at.z).with_rotation(turn))
                .unwrap();
            world
                .add_body(
                    block,
                    Body::fixed().shape(BodyShape::Box(Vec3::new(3.0, 2.0, 3.0))),
                )
                .unwrap();
            let who = |world: &mut World, dir: Vec3, lift: f32| {
                let at = moon.centre + dir * (60.0 + lift);
                let id = world.spawn_pivot(Place::new(at.x, at.y, at.z));
                let body = Character::default()
                    .up(crate::physics::CharacterUp::field())
                    .climbs()
                    .swims();
                world.add_character(id, body).unwrap();
                id
            };
            let climber = who(&mut world, up, 0.1);
            let swimmer = who(&mut world, -up, 6.0);
            run(&mut world, 60);
            world.walk(climber, turn * Vec3::X * 2.0).unwrap();
            let mut climbed = false;
            for _ in 0..240 {
                run(&mut world, 1);
                climbed |= world.character(climber).unwrap().climbing;
            }
            let s = world.character(climber).unwrap();
            let high = (feet(&world, climber) - moon.centre).dot(up);
            assert!(climbed && s.grounded, "up {up}: {s:?}");
            assert!((high - 63.0).abs() < 0.1, "up {up}: stands at {high}");
            let s = world.character(swimmer).unwrap();
            assert!(s.swimming && !s.head_under, "up {up}: {s:?}");
            assert!((s.up + up).length() < 0.05, "up {up}: {s:?}");
            world.walk(swimmer, up * 1.5).unwrap();
            run(&mut world, 120);
            assert!(world.character(swimmer).unwrap().head_under, "up {up}");
        }
    }

    #[test]
    fn a_character_shoves_crates_and_trips_triggers() {
        let mut world = World::new();
        let p = person(&mut world, Vec3::ZERO);
        let crate_ =
            world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::splat(0.6), rgb(150, 100, 50)).unwrap());
        world.set_place(crate_, Place::new(1.5, 0.3, 0.0)).unwrap();
        world
            .add_body(
                crate_,
                Body::dynamic()
                    .density(0.3)
                    .shape(BodyShape::Box(Vec3::splat(0.3))),
            )
            .unwrap();
        let zone = world
            .spawn_trigger(Place::new(-3.0, 1.0, 0.0), Trigger::ball(0.5))
            .unwrap();
        run(&mut world, 30);
        world.walk(p, (2.0, 0.0, 0.0)).unwrap();
        run(&mut world, 90);
        let cx = world.entity(crate_).unwrap().transform().w_axis.x;
        assert!(cx > 2.0, "crate pushed to {cx}");
        world.walk(p, (-3.0, 0.0, 0.0)).unwrap();
        let mut entered = false;
        for _ in 0..120 {
            run(&mut world, 1);
            entered |= world
                .take_trigger_events()
                .iter()
                .any(|e| e.trigger == zone && e.other == p && e.entered);
        }
        assert!(entered);
        world.despawn(p);
        run(&mut world, 1);
        assert_eq!(world.character_count(), 0);
    }

    #[test]
    fn a_character_walks_through_layers_it_does_not_meet() {
        let past = |collides_with: u32| {
            let mut world = World::new();
            let p =
                world.spawn(Mesh::box_at(Vec3::ZERO, Vec3::splat(0.3), rgb(90, 90, 90)).unwrap());
            let spec = Character {
                collides_with,
                ..Character::default()
            };
            world.add_character(p, spec).unwrap();
            let half = Vec3::new(0.2, 1.0, 2.0);
            let wall = world.spawn(Mesh::box_at(Vec3::ZERO, half * 2.0, rgb(90, 90, 90)).unwrap());
            world.set_place(wall, Place::new(1.5, 1.0, 0.0)).unwrap();
            world
                .add_body(wall, Body::fixed().shape(BodyShape::Box(half)).layer(3))
                .unwrap();
            world.walk(p, (2.0, 0.0, 0.0)).unwrap();
            run(&mut world, 90);
            world.character(p).unwrap().feet.x
        };
        assert!(past(u32::MAX) < 1.3);
        assert!(past(1) > 2.5);
    }

    fn ball(world: &mut World, at: Vec3) -> EntityId {
        let id = world.spawn(Mesh::ball(Vec3::ZERO, 0.25, rgb(200, 80, 60)).unwrap());
        world.set_place(id, Place::new(at.x, at.y, at.z)).unwrap();
        world
            .add_body(id, Body::dynamic().shape(BodyShape::Ball(0.25)))
            .unwrap();
        id
    }

    #[test]
    fn a_pinned_pendulum_keeps_its_length_and_a_rope_holds() {
        let mut world = World::new();
        let bob = ball(&mut world, Vec3::new(2.0, 5.0, 0.0));
        let j = world.pin(bob, Joint::ball().at((0.0, 5.0, 0.0))).unwrap();
        let hanging = ball(&mut world, Vec3::new(5.0, 4.0, 0.0));
        world
            .pin(hanging, Joint::rope(2.0).at((5.0, 6.0, 0.0)))
            .unwrap();
        let mut lowest = f32::MAX;
        for _ in 0..240 {
            run(&mut world, 1);
            let p = world.entity(bob).unwrap().transform().w_axis.truncate();
            let d = p.distance(Vec3::new(0.0, 5.0, 0.0));
            assert!((d - 2.0).abs() < 0.05, "pendulum length {d}");
            lowest = lowest.min(p.y);
        }
        assert!(lowest < 3.1, "it swung down to {lowest}");
        let h = world.entity(hanging).unwrap().transform().w_axis;
        assert!(
            (h.y - 4.0).abs() < 0.1 && h.x.abs() - 5.0 < 0.1,
            "rope: {h}"
        );
        assert_eq!(world.joint_count(), 2);
        world.remove_joint(j);
        assert!(!world.has_joint(j));
        world.despawn(hanging);
        run(&mut world, 1);
        assert_eq!(world.joint_count(), 0);
    }

    #[test]
    fn a_hinged_door_stays_within_its_limits_and_a_motor_slides() {
        let mut world = World::new();
        let door = world
            .spawn(Mesh::box_at(Vec3::ZERO, Vec3::new(1.0, 2.0, 0.1), rgb(120, 80, 40)).unwrap());
        world.set_place(door, Place::new(0.5, 1.1, 0.0)).unwrap();
        world
            .add_body(
                door,
                Body::dynamic().shape(BodyShape::Box(Vec3::new(0.5, 1.0, 0.05))),
            )
            .unwrap();
        world
            .pin(
                door,
                Joint::hinge(Vec3::Y)
                    .at((0.0, 1.1, 0.0))
                    .limits(-10.0, 60.0),
            )
            .unwrap();
        // Shove its free edge hard.
        world
            .push_at(door, (0.0, 0.0, -200.0), (1.0, 1.1, 0.0))
            .unwrap();
        let mut widest = 0.0f32;
        for _ in 0..180 {
            run(&mut world, 1);
            let m = world.entity(door).unwrap().transform();
            let hinge_to_edge = m.transform_point3(Vec3::X * 0.5);
            assert!(
                hinge_to_edge
                    .truncate()
                    .distance(Vec3::new(0.0, 1.1, 0.0).truncate())
                    < 1.2
            );
            let angle = (-hinge_to_edge.z).atan2(hinge_to_edge.x).to_degrees().abs();
            widest = widest.max(angle);
        }
        assert!(
            widest > 30.0 && widest < 66.0,
            "door opened {widest} degrees"
        );

        let piston = ball(&mut world, Vec3::new(10.0, 3.0, 0.0));
        world
            .pin(
                piston,
                Joint::slider(Vec3::Y).limits(-1.0, 1.0).motor(1.0, 1.0e4),
            )
            .unwrap();
        run(&mut world, 120);
        let y = world.entity(piston).unwrap().transform().w_axis.y;
        assert!((y - 4.0).abs() < 0.05, "slider pushed up to its limit: {y}");
        assert!(world.pin(piston, Joint::hinge(Vec3::ZERO)).is_err());
        assert!(world.add_joint(piston, piston, Joint::weld()).is_err());
    }
}

#[cfg(test)]
mod hud_and_labels {
    use crate::color::{rgb, Color};
    use crate::hud::Anchor;
    use crate::labels::Label;
    use crate::mesh::Mesh;
    use crate::place::Place;
    use crate::ui::UiFrame;
    use crate::world::World;
    use glam::Vec3;

    /// Run one headless egui frame of 800 x 600 points.
    fn egui_frame(build: impl FnOnce(&egui::Context)) {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            ..Default::default()
        };
        let mut build = Some(build);
        let _ = ctx.run(input, |ctx| {
            if let Some(build) = build.take() {
                build(ctx)
            }
        });
    }

    #[test]
    fn colours_go_back_to_the_bytes_they_came_from() {
        for (r, g, b) in [(0, 0, 0), (255, 255, 255), (220, 160, 100), (3, 128, 250)] {
            assert_eq!(rgb(r, g, b).to_srgba8(), [r, g, b, 255]);
        }
        assert_eq!(Color::rgba(10, 20, 30, 128).to_srgba8()[3], 128);
    }

    #[test]
    fn screen_point_puts_what_the_camera_looks_at_in_the_middle() {
        let mut world = World::new();
        world.look_first_person((0.0, 1.0, 0.0), 0.0, 0.0);
        let mid = world.screen_point((0.0, 1.0, 10.0), 800.0, 600.0).unwrap();
        assert!(
            (mid.x - 400.0).abs() < 0.5 && (mid.y - 300.0).abs() < 0.5,
            "{mid}"
        );
        let up = world.screen_point((0.0, 3.0, 10.0), 800.0, 600.0).unwrap();
        assert!(up.y < 300.0);
        assert!(world
            .screen_point((0.0, 1.0, -10.0), 800.0, 600.0)
            .is_none());
    }

    /// Names of a crowd never cover each other: one behind another steps
    /// up above it; names side by side keep their places.
    #[test]
    #[ignore = "full"]
    fn labels_in_a_crowd_stack_instead_of_covering_each_other() {
        use crate::world::world_labels::place_labels;
        use glam::Vec2;
        let size = Vec2::new(120.0, 16.0);
        // Two behind the nearest, almost the same spot on screen; one apart.
        let boxes = [
            (Vec2::new(400.0, 300.0), size),
            (Vec2::new(405.0, 302.0), size),
            (Vec2::new(398.0, 298.0), size),
            (Vec2::new(700.0, 300.0), size),
        ];
        let p = place_labels(&boxes);
        assert_eq!(p[0], boxes[0].0, "the nearest keeps its place");
        assert_eq!(p[3], boxes[3].0, "one apart keeps its place");
        for i in 0..3 {
            for j in i + 1..3 {
                let apart =
                    (p[i].y - p[j].y).abs() >= size.y - 0.01 || (p[i].x - p[j].x).abs() >= size.x;
                assert!(apart, "labels {i} and {j} overlap: {:?} {:?}", p[i], p[j]);
            }
        }
        assert!(
            p[1].y < p[0].y && p[2].y < p[1].y,
            "farther ones step up: {p:?}"
        );
    }

    /// A marked name (a selected target's chevron) takes the room of its
    /// chevron: a name behind it steps up past the chevron, not into it.
    #[test]
    #[ignore = "full"]
    fn a_marked_label_keeps_room_for_its_chevron() {
        use crate::world::world_labels::{label_box, place_labels};
        use glam::Vec2;
        let plain = label_box("Redjaw scout", 14.0, None);
        let marked = label_box("Redjaw scout", 14.0, Some(15.0));
        assert_eq!(plain.x, marked.x);
        assert!(marked.y > plain.y + 10.0, "{plain:?} {marked:?}");
        let p = place_labels(&[
            (Vec2::new(400.0, 300.0), marked),
            (Vec2::new(402.0, 301.0), plain),
        ]);
        assert!(p[1].y <= p[0].y - marked.y + 0.01, "{p:?}");
        let l = Label::new("x").mark(Some(rgb(230, 70, 40)));
        assert!(l.validate().is_ok() && l.mark.is_some());
        assert!(Label::new("x").mark_size(0.0).validate().is_err());
    }

    /// A name look (a mob's rank) is checked like the rest of a label, and
    /// its edge reaches past the letters so crowds keep room for it.
    #[test]
    #[ignore = "full"]
    fn a_name_look_is_validated_and_its_edge_takes_room() {
        use crate::labels::NameLook;
        let gold = NameLook::PLAIN
            .bold(true)
            .edge(rgb(230, 190, 90), 2.0)
            .glow(1.5);
        assert!(Label::new("x").look(gold).validate().is_ok());
        assert!((gold.reach() - 4.5).abs() < 1e-5);
        assert!(NameLook::PLAIN.is_plain() && !gold.is_plain());
        assert!(!NameLook::PLAIN.italic(true).is_plain());
        assert!(Label::new("x")
            .look(NameLook::PLAIN.scale(0.0))
            .validate()
            .is_err());
        let bad = NameLook::PLAIN.edge(rgb(1, 1, 1), f32::NAN);
        assert!(Label::new("x").look(bad).validate().is_err());
        // A glow without an edge is nothing.
        assert!(NameLook::PLAIN.glow(3.0).edge.is_none());
    }

    #[test]
    fn labels_ride_on_entities_and_go_with_them() {
        let mut world = World::new();
        let shop =
            world.spawn(Mesh::box_at(Vec3::ZERO, (1.0, 1.0, 1.0), rgb(200, 200, 200)).unwrap());
        world.set_place(shop, Place::new(0.0, 0.0, 8.0)).unwrap();
        world
            .set_label(shop, Label::new("Shop").color(rgb(255, 220, 120)))
            .unwrap();
        assert_eq!(world.label(shop).map(|l| l.text.as_str()), Some("Shop"));
        assert!(world.set_label(shop, Label::new("x").size(-1.0)).is_err());

        world.look_first_person((0.0, 2.0, 0.0), 0.0, 0.0);
        egui_frame(|ctx| world.draw_labels(ctx, 1.0 / 60.0));
        assert_eq!(world.labels_on_screen(), 1);

        // Turned away: not drawn.
        world.look_first_person((0.0, 2.0, 0.0), 180.0, 0.0);
        egui_frame(|ctx| world.draw_labels(ctx, 1.0 / 60.0));
        assert_eq!(world.labels_on_screen(), 0);

        // Too far: not drawn.
        world
            .set_label(shop, Label::new("Shop").max_distance(5.0))
            .unwrap();
        world.look_first_person((0.0, 2.0, 0.0), 0.0, 0.0);
        egui_frame(|ctx| world.draw_labels(ctx, 1.0 / 60.0));
        assert_eq!(world.labels_on_screen(), 0);

        world.despawn(shop);
        assert!(world.label(shop).is_none());
    }

    #[test]
    fn a_wall_hides_labels_that_ask_for_it() {
        use crate::physics::{Body, BodyShape};
        let mut world = World::new();
        let npc = world.spawn(Mesh::box_at(Vec3::ZERO, (0.5, 1.8, 0.5), rgb(90, 90, 200)).unwrap());
        world.set_place(npc, Place::new(0.0, 0.0, 10.0)).unwrap();
        world
            .set_label(npc, Label::new("Guard").hidden_by_walls(true))
            .unwrap();
        let wall =
            world.spawn(Mesh::box_at(Vec3::ZERO, (6.0, 6.0, 0.3), rgb(150, 150, 150)).unwrap());
        world.set_place(wall, Place::new(0.0, 3.0, 5.0)).unwrap();
        world
            .add_body(
                wall,
                Body::fixed().shape(BodyShape::Box(Vec3::new(3.0, 3.0, 0.15))),
            )
            .unwrap();
        world.tick_physics(1.0 / 60.0);
        world.look_first_person((0.0, 2.0, 0.0), 0.0, 0.0);
        egui_frame(|ctx| world.draw_labels(ctx, 1.0 / 60.0));
        assert_eq!(world.labels_on_screen(), 0);
        world.despawn(wall);
        world.tick_physics(1.0 / 60.0);
        egui_frame(|ctx| world.draw_labels(ctx, 1.0 / 60.0));
        assert_eq!(world.labels_on_screen(), 1);
    }

    #[test]
    fn floating_text_rises_fades_and_ends() {
        let mut world = World::new();
        world.float_text((0.0, 1.0, 5.0), "+10", rgb(255, 220, 60));
        world.float_text((f32::NAN, 0.0, 0.0), "bad", Color::WHITE);
        assert_eq!(world.float_text_count(), 1);
        world.age_float_texts(0.6);
        assert_eq!(world.float_text_count(), 1);
        world.age_float_texts(0.7);
        assert_eq!(world.float_text_count(), 0);
        for i in 0..300 {
            world.float_text((0.0, 0.0, 0.0), format!("{i}"), Color::WHITE);
        }
        assert_eq!(world.float_text_count(), 256);
    }

    #[test]
    fn hud_items_on_one_corner_stack() {
        egui_frame(|ctx| {
            let ui = UiFrame::new(ctx.clone(), Default::default());
            let size = egui::vec2(100.0, 20.0);
            let a = ui.hud_slot(Anchor::TopLeft, size);
            let b = ui.hud_slot(Anchor::TopLeft, size);
            assert_eq!(a.min, egui::pos2(16.0, 16.0));
            assert!(b.min.y >= a.max.y, "{a:?} {b:?}");
            let c = ui.hud_slot(Anchor::BottomRight, size);
            let d = ui.hud_slot(Anchor::BottomRight, size);
            assert_eq!(c.max, egui::pos2(784.0, 584.0));
            assert!(d.max.y <= c.min.y, "{c:?} {d:?}");
            // Drawing them does not panic either.
            ui.text(Anchor::Top, "Coins: 3");
            ui.bar(Anchor::BottomLeft, "Health", 73.0, 100.0, rgb(200, 60, 60));
            ui.bar(Anchor::BottomLeft, "Bad", f32::NAN, 0.0, rgb(200, 60, 60));
            ui.crosshair();
            assert_eq!(ui.menu("Paused", &["Resume", "Quit"]), None);
        });
    }
}

#[cfg(test)]
mod anim_graphs {
    use crate::anim::AnimatedModel;
    use crate::anim_graph::{AnimGraph, AnimState, When};
    use crate::place::Place;
    use crate::world::{EntityId, World};
    use std::sync::Arc;

    fn character() -> Option<Arc<AnimatedModel>> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        match AnimatedModel::load_with(path, examples, &crate::limits::EngineLimits::default()) {
            Ok(m) => Some(Arc::new(m)),
            Err(e) => {
                eprintln!("skipped: {e}");
                None
            }
        }
    }

    fn graph() -> AnimGraph {
        AnimGraph::new("idle")
            .state(AnimState::looped("idle", "idle"))
            .state(AnimState::looped("walk", "walk").match_speed("speed", 1.4))
            .state(AnimState::once("attack", "sword attack").then("idle"))
            .transition("idle", "walk", When::above("speed", 0.2))
            .transition("walk", "idle", When::below("speed", 0.1))
            .transition_any("attack", When::trigger("attack"))
            .blend(0.1)
            .event("walk", 0.1, "footstep")
    }

    fn setup() -> Option<(World, EntityId)> {
        let model = character()?;
        let mut world = World::default();
        let id = world
            .spawn_animated_shared(model, Place::default())
            .unwrap();
        world.set_anim_graph(id, graph()).unwrap();
        Some((world, id))
    }

    fn run(world: &mut World, seconds: f32) {
        for _ in 0..(seconds * 60.0).round() as usize {
            world.tick_animations(1.0 / 60.0);
        }
    }

    #[test]
    #[ignore = "full"]
    fn values_move_the_graph_between_states() {
        let Some((mut world, id)) = setup() else {
            return;
        };
        assert_eq!(world.anim_state(id), Some("idle"));
        world.set_anim_value(id, "speed", 1.4).unwrap();
        run(&mut world, 0.1);
        assert_eq!(world.anim_state(id), Some("walk"));
        assert_eq!(
            world.animated_entity(id).unwrap().animator().clip_name(),
            "walk"
        );
        world.set_anim_value(id, "speed", 0.0).unwrap();
        run(&mut world, 0.1);
        assert_eq!(world.anim_state(id), Some("idle"));
    }

    #[test]
    #[ignore = "full"]
    fn a_trigger_plays_a_clip_once_and_goes_on() {
        let Some((mut world, id)) = setup() else {
            return;
        };
        world.anim_trigger(id, "attack").unwrap();
        run(&mut world, 0.05);
        assert_eq!(world.anim_state(id), Some("attack"));
        let length = world
            .animated_entity(id)
            .unwrap()
            .animator()
            .clip_duration()
            .unwrap();
        run(&mut world, length * 0.5);
        assert_eq!(world.anim_state(id), Some("attack"), "still swinging");
        run(&mut world, length * 0.5 + 0.1);
        assert_eq!(world.anim_state(id), Some("idle"), "then back to idle");
        // The trigger was used up: it does not fire again.
        run(&mut world, 0.5);
        assert_eq!(world.anim_state(id), Some("idle"));
    }

    #[test]
    #[ignore = "full"]
    fn clip_events_fire_once_per_loop() {
        let Some((mut world, id)) = setup() else {
            return;
        };
        world.set_anim_value(id, "speed", 1.4).unwrap();
        run(&mut world, 0.02);
        world.take_anim_events();
        let length = world
            .animated_entity(id)
            .unwrap()
            .animator()
            .clip_duration()
            .unwrap();
        run(&mut world, length * 3.0);
        let steps = world.take_anim_events();
        assert_eq!(steps.len(), 3, "{steps:?}");
        assert!(steps
            .iter()
            .all(|e| e.entity == id && e.name == "footstep" && e.state == "walk"));
    }

    /// A rider who dives into a river loses the horse at once; a hoof it
    /// struck in its last step must not name it any more.
    #[test]
    #[ignore = "full"]
    fn a_despawned_entity_leaves_no_events_behind() {
        let Some((mut world, id)) = setup() else {
            return;
        };
        let other = world
            .spawn_animated_shared(character().unwrap(), Place::default())
            .unwrap();
        world.set_anim_graph(other, graph()).unwrap();
        world.set_anim_value(id, "speed", 1.4).unwrap();
        world.set_anim_value(other, "speed", 1.4).unwrap();
        run(&mut world, 1.5);
        world.despawn(id);
        let left = world.take_anim_events();
        assert!(!left.is_empty(), "the other walker still steps");
        assert!(left.iter().all(|e| e.entity == other), "{left:?}");
    }

    #[test]
    #[ignore = "full"]
    fn match_speed_plays_faster_when_moving_faster() {
        let Some((mut world, id)) = setup() else {
            return;
        };
        world.set_anim_value(id, "speed", 1.4).unwrap();
        run(&mut world, 0.5);
        let a = world.animated_entity(id).unwrap().animator().time();
        world.set_anim_value(id, "speed", 2.8).unwrap();
        run(&mut world, 0.25);
        let b = world.animated_entity(id).unwrap().animator().time();
        let d = world
            .animated_entity(id)
            .unwrap()
            .animator()
            .clip_duration()
            .unwrap();
        let moved = (b - a).rem_euclid(d);
        assert!((moved - 0.5).abs() < 0.03, "twice the speed: {moved}");
    }

    #[test]
    #[ignore = "full"]
    fn mistakes_are_named() {
        let Some((mut world, id)) = setup() else {
            return;
        };
        let e = world
            .set_anim_value(id, "sped", 1.0)
            .unwrap_err()
            .to_string();
        assert!(e.contains("sped") && e.contains("speed"), "{e}");
        assert!(world.anim_trigger(id, "jump").is_err());
        assert!(world.set_anim_flag(id, "grounded", true).is_err());
        let bad_clip = AnimGraph::new("idle").state(AnimState::looped("idle", "Idle"));
        let e = world.set_anim_graph(id, bad_clip).unwrap_err().to_string();
        assert!(e.contains("\"Idle\"") && e.contains("idle"), "{e}");
        let bad_state = graph().transition("walk", "run", When::above("speed", 3.0));
        assert!(world
            .set_anim_graph(id, bad_state)
            .unwrap_err()
            .to_string()
            .contains("run"));
        assert!(world.set_anim_graph(id, AnimGraph::new("x")).is_err());
        let plain = world.spawn(crate::mesh::Mesh::default());
        assert!(world.set_anim_graph(plain, graph()).is_err());
        // The good graph still runs.
        assert_eq!(world.anim_state(id), Some("idle"));
    }
}

#[cfg(test)]
mod transparency_order {
    use crate::render::{back_to_front, TransparentDraw};
    use crate::world::EntityId;
    use glam::Vec3;

    #[test]
    fn see_through_draws_go_far_to_near() {
        let id = |n| EntityId::from_raw(n);
        let mut draws = vec![
            (Vec3::new(0.0, 0.0, 2.0), TransparentDraw::Mesh(id(1))),
            (Vec3::new(0.0, 0.0, 9.0), TransparentDraw::Batch(id(2))),
            (Vec3::new(0.0, 0.0, 5.0), TransparentDraw::Strands(id(3))),
            (Vec3::new(0.0, 5.0, 0.0), TransparentDraw::Mesh(id(4))),
        ];
        back_to_front(Vec3::ZERO, &mut draws);
        let order: Vec<_> = draws.iter().map(|d| d.1).collect();
        assert_eq!(
            order,
            vec![
                TransparentDraw::Batch(id(2)),
                TransparentDraw::Strands(id(3)),
                TransparentDraw::Mesh(id(4)),
                TransparentDraw::Mesh(id(1)),
            ],
            "equal distances keep entity order"
        );
        // From the other side, the order turns around.
        back_to_front(Vec3::new(0.0, 0.0, 12.0), &mut draws);
        let order: Vec<_> = draws.iter().map(|d| d.1).collect();
        assert_eq!(
            order,
            vec![
                TransparentDraw::Mesh(id(4)),
                TransparentDraw::Mesh(id(1)),
                TransparentDraw::Strands(id(3)),
                TransparentDraw::Batch(id(2)),
            ]
        );
    }
}

#[cfg(test)]
mod custom_materials {
    use crate::color::rgb;
    use crate::custom_material::CustomMaterial;
    use crate::mesh::Mesh;
    use crate::world::{SurfaceMaterialRef, World};
    use glam::Vec3;

    const LAVA: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let fine = 1.0 - smoothstep(0.1, 0.4, length(fwidth(m.seen_pos)));
    let flow = sin(m.world_pos.x * 2.0 + m.time) * 0.5 * fine + 0.5;
    o.color = vec4<f32>(0.1, 0.02, 0.0, 1.0);
    o.emission = mix(vec3<f32>(1.0, 0.2, 0.0), vec3<f32>(1.0, 0.8, 0.1), flow) * m.params[0].x;
    return o;
}
"#;

    #[test]
    #[ignore = "full"]
    fn only_successful_exact_source_is_shared_and_limits_still_apply() {
        let mut world = World::new();
        let owner = world.add_material(CustomMaterial::new("a", LAVA)).unwrap();
        for name in ["bad", "bad again"] {
            let err = world
                .add_material(CustomMaterial::new(name, "fn invalid() {}"))
                .unwrap_err();
            assert!(err.to_string().contains(name));
        }
        assert!(world
            .add_material(CustomMaterial::new("b", LAVA).param(1, [f32::NAN; 4]))
            .is_err());
        assert_eq!(world.custom_material_count(), 1);
        let alias = world
            .add_material(CustomMaterial::new("b", LAVA).see_through())
            .unwrap();
        let distinct = world
            .add_material(CustomMaterial::new("a", format!("{LAVA} ")))
            .unwrap();
        world.set_material_param(alias, 0, [3.; 4]).unwrap();
        assert_eq!(world.custom_material(owner).unwrap().params[0], [0.; 4]);
        assert_eq!(world.custom_material(alias).unwrap().params[0], [3.; 4]);
        let programs: Vec<_> = world
            .registered_materials()
            .map(|(_, p, _, r)| (p, r))
            .collect();
        assert_eq!(programs, [(owner, 0), (owner, 1), (distinct, 0)]);
        for _ in 3..512 {
            world
                .add_material(CustomMaterial::new("alias", LAVA))
                .unwrap();
        }
        let full = world
            .add_material(CustomMaterial::new("overflow", LAVA))
            .unwrap_err();
        assert!(full.to_string().contains("overflow"));

        // Different code is held to fewer: each is a shader to compile.
        let mut world = World::new();
        for i in 0..64 {
            let code = format!("{LAVA}// {i}");
            world
                .add_material(CustomMaterial::new("own", code))
                .unwrap();
        }
        world
            .add_material(CustomMaterial::new("alias", format!("{LAVA}// 7")))
            .unwrap();
        assert!(world
            .add_material(CustomMaterial::new("one more", LAVA))
            .is_err());
    }

    #[test]
    #[ignore = "full"]
    fn the_engine_shader_compiles_with_and_without_a_material() {
        let plain = crate::render::lit_shader_source(None);
        let module = naga::front::wgsl::parse_str(&plain).expect("plain lit shader parses");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("plain lit shader validates");
        CustomMaterial::new("lava", LAVA).check().unwrap();
    }

    #[test]
    #[ignore = "full"]
    fn mistakes_name_the_line_in_the_game_code() {
        let typo = "fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {\n    var o = base;\n    o.colour = vec4<f32>(1.0);\n    return o;\n}\n";
        let e = CustomMaterial::new("typo", typo)
            .check()
            .unwrap_err()
            .to_string();
        assert!(e.contains("\"typo\" line 3"), "{e}");
        assert!(e.contains("o.colour"), "shows the line: {e}");

        let missing = CustomMaterial::new("none", "fn shade() {}")
            .check()
            .unwrap_err()
            .to_string();
        assert!(e.contains("fn material(m: MaterialIn"), "{e}");
        assert!(missing.contains("no `fn material`"), "{missing}");

        let wrong_type = "fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {\n    var o = base;\n    o.roughness = vec3<f32>(1.0);\n    return o;\n}\n";
        let e = CustomMaterial::new("types", wrong_type)
            .check()
            .unwrap_err()
            .to_string();
        assert!(e.contains("line 3"), "{e}");
    }

    #[test]
    #[ignore = "full"]
    fn materials_go_on_entities_and_take_params() {
        let mut world = World::new();
        let rock = world.spawn(Mesh::box_at(Vec3::ZERO, (1.0, 1.0, 1.0), rgb(90, 90, 90)).unwrap());
        let lava = world
            .add_material(CustomMaterial::new("lava", LAVA).param(0, [2.0, 0.0, 0.0, 0.0]))
            .unwrap();
        world.set_custom_material(rock, lava).unwrap();
        assert_eq!(
            world.entity(rock).unwrap().material(),
            Some(SurfaceMaterialRef::Custom(lava))
        );
        world
            .set_material_param(lava, 0, [3.0, 0.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(world.custom_material(lava).unwrap().params[0][0], 3.0);
        assert!(world.set_material_param(lava, 4, [0.0; 4]).is_err());
        assert!(world
            .set_material_param(lava, 0, [f32::NAN, 0.0, 0.0, 0.0])
            .is_err());
        assert!(world
            .add_material(CustomMaterial::new("bad", "fn material() {}"))
            .is_err());
        world.clear_custom_material(rock).unwrap();
        assert_eq!(world.entity(rock).unwrap().material(), None);

        // A material from another world is refused.
        let mut other = World::new();
        let ghost = other.add_material(CustomMaterial::new("a", LAVA)).unwrap();
        let ghost2 = other.add_material(CustomMaterial::new("b", LAVA)).unwrap();
        assert_eq!(world.custom_material_count(), 1);
        assert!(world.set_custom_material(rock, ghost2).is_err());
        let _ = ghost;
    }
}

/// Textures made from mesh albedo maps go away with the last entity that
/// draws with them, so a streamed world does not pile them up (FPS fell
/// over a long play session as the texture table and video memory filled).
mod texture_lifetime {
    use super::*;
    use crate::prelude::{EntityId, Shape, World};

    fn textured(seed: u8, size: u32) -> Mesh {
        let mut m = Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(200, 200, 200)).unwrap();
        let mut rgba = vec![seed; (size * size * 4) as usize];
        rgba[0] = seed.wrapping_add(1);
        m.set_albedo_rgba(size, size, rgba).unwrap();
        m
    }

    #[test]
    fn prepared_albedo_reaches_the_renderer_without_copying_or_rescanning() {
        let mut world = World::new();
        let m = textured(255, 4);
        let mut bytes = m.albedo().unwrap().rgba.clone();
        let prepared = m.prepare();
        assert!(bytes.alpha_ready());
        let id = world.spawn_prepared(prepared);
        let tid = world.entity(id).unwrap().albedo.unwrap();
        let stored = &world.textures()[&tid].rgba;
        assert!(stored.shares_with(&bytes));
        assert!(!stored.texel_alpha().non_opaque);
        bytes[3] = 127;
        assert!(bytes.texel_alpha().cutout);
        assert!(!stored.texel_alpha().cutout);
        bytes[3] = 128;
        assert!(!bytes.texel_alpha().cutout);
        assert!(bytes.texel_alpha().non_opaque);
    }

    #[test]
    #[ignore = "full"]
    fn streamed_meshes_do_not_pile_up_textures() {
        let mut world = World::new();
        let own = world.create_texture_rgba(1, 1, vec![255; 4]).unwrap();
        let base = world.texture_count();
        // Stream cells in and out: small maps (one texture per mesh) and a
        // large shared one (by content).
        let mut live: Vec<EntityId> = Vec::new();
        for round in 0..50u32 {
            for id in live.drain(..) {
                world.despawn(id);
            }
            for k in 0..8u8 {
                live.push(world.spawn(textured(round as u8 ^ k, 16)));
            }
            live.push(world.spawn(textured(7, 512)));
            live.push(world.spawn(textured(7, 512)));
            world.tick_textures();
            assert!(
                world.texture_count() <= base + 9,
                "round {round}: {} textures",
                world.texture_count()
            );
        }
        for id in live.drain(..) {
            world.despawn(id);
        }
        world.tick_textures();
        assert_eq!(world.texture_count(), base);
        // The game's own texture stays.
        assert!(world.textures().contains_key(&own));
    }

    #[test]
    fn a_shattered_mesh_keeps_its_texture_for_its_pieces() {
        let mut world = World::new();
        let id = world.spawn(textured(3, 16));
        world.set_place(id, Place::new(0.0, 0.5, 0.0)).unwrap();
        let tid = world.entity(id).unwrap().albedo.unwrap();
        let pieces = world
            .shatter(
                id,
                Vec3::new(0.0, 0.8, 0.4),
                crate::debris::Shatter::default(),
            )
            .unwrap();
        world.tick_textures();
        assert!(world.textures().contains_key(&tid));
        assert_eq!(world.entity(pieces[0]).unwrap().albedo, Some(tid));
        for p in pieces {
            world.despawn(p);
        }
        world.tick_textures();
        assert!(!world.textures().contains_key(&tid));
    }

    #[test]
    fn a_shared_large_map_lives_while_any_entity_uses_it() {
        let mut world = World::new();
        let a = world.spawn(textured(9, 512));
        let b = world.spawn(textured(9, 512));
        let tid = world.entity(a).unwrap().albedo.unwrap();
        assert_eq!(world.entity(b).unwrap().albedo, Some(tid));
        world.despawn(a);
        world.tick_textures();
        assert!(world.textures().contains_key(&tid));
        // A new mesh with the same map still finds it.
        let c = world.spawn(textured(9, 512));
        assert_eq!(world.entity(c).unwrap().albedo, Some(tid));
        world.despawn(b);
        world.despawn(c);
        world.tick_textures();
        assert!(!world.textures().contains_key(&tid));
        let d = world.spawn(textured(9, 512));
        assert!(world.entity(d).unwrap().albedo.is_some());
    }
}

#[test]
fn moves_and_same_size_instance_lists_are_touches_not_render_changes() {
    use crate::world::World;

    let mut world = World::new();
    let single = world.spawn(unit_quad());
    let many = world.spawn_instanced(unit_quad());
    world
        .set_instances(many, &[Place::new(1.0, 0.0, 0.0)])
        .expect("first places");
    world.take_touched();
    let epoch = world.render_epoch();

    // Moving a mesh, or giving an instanced one other places, only touches it.
    world
        .set_place(single, Place::new(3.0, 0.0, 0.0))
        .expect("move");
    world
        .set_instances(
            many,
            &[Place::new(2.0, 0.0, 0.0), Place::new(4.0, 0.0, 0.0)],
        )
        .expect("new places");
    assert_eq!(world.render_epoch(), epoch);
    let mut touched = world.take_touched();
    touched.sort_unstable();
    assert_eq!(touched, vec![single, many]);
    assert!(world.take_touched().is_empty());

    // Emptying a list is only a touch too: the renderer brings the batches
    // up to date.
    world.set_instances(many, &[]).expect("no places");
    assert_eq!(world.render_epoch(), epoch);
    assert_eq!(world.take_touched(), vec![many]);
}

#[test]
fn plain_spawns_and_despawns_are_listed_not_render_changes() {
    use crate::world::World;

    let mut world = World::new();
    let old = world.spawn(unit_quad());
    let many = world.spawn_instanced(unit_quad());
    world.take_members();
    let epoch = world.render_epoch();

    // A plain mesh comes: listed, and what is set on it before the
    // renderer sees it (shadow, material) is no render change.
    let new = world.spawn(unit_quad());
    world.set_casts_shadow(new, false).expect("no shadow");
    assert_eq!(world.render_epoch(), epoch);
    world.despawn(old);
    assert_eq!(world.render_epoch(), epoch);
    assert_eq!(
        world.take_members(),
        (
            vec![new],
            vec![crate::world::Departure {
                id: old,
                prototype: None
            }]
        )
    );
    assert_eq!(world.take_members(), (vec![], vec![]));

    // Once seen, the same change is one.
    world.set_casts_shadow(new, true).expect("shadow");
    assert!(world.render_epoch() > epoch);

    let epoch = world.render_epoch();
    world.despawn(many);
    assert_eq!(world.render_epoch(), epoch);
    assert_eq!(world.take_members().1[0].id, many);

    // A render change covers what was listed before.
    let seen = world.spawn(unit_quad());
    world.take_members();
    let gone = world.spawn(unit_quad());
    world.despawn(new);
    assert_eq!(world.render_epoch(), epoch);
    world.set_casts_shadow(seen, false).expect("no shadow");
    assert!(world.render_epoch() > epoch);
    assert_eq!(world.take_members(), (vec![], vec![]));
    assert!(world.entity(gone).is_ok());
}

#[test]
#[ignore = "full"]
fn wildflowers_grow_in_fields_of_the_palette() {
    use crate::voxel_terrain::{flower_field, FLOWER_COLORS};
    let (mut thick, mut none, n) = (0, 0, 200 * 200);
    let mut seen = [false; 5];
    for i in 0..200 {
        for j in 0..200 {
            let (x, z) = (i as f32 * 13.0 - 1300.0, j as f32 * 13.0 - 1300.0);
            let (amount, color) = flower_field(x, z);
            assert_eq!((amount, color), flower_field(x, z));
            assert!((0.0..=1.0).contains(&amount));
            assert!(color.iter().all(|c| (0.0..=1.0).contains(c)));
            thick += (amount > 0.9) as u32;
            none += (amount == 0.0) as u32;
            for (k, c) in FLOWER_COLORS.iter().enumerate() {
                seen[k] |= amount > 0.9 && *c == color;
            }
        }
    }
    // Fields, not a carpet: flowers here and there, open grass on most of
    // the land, and every colour of the palette somewhere.
    assert!(
        thick * 20 > n && none * 2 > n,
        "{thick} thick, {none} none of {n}"
    );
    assert!(seen.iter().all(|s| *s), "{seen:?}");
    // The field is smooth: a metre on, the amount has hardly changed.
    for i in 0..500 {
        let x = i as f32 * 7.3;
        let (a, b) = (flower_field(x, 40.0).0, flower_field(x + 1.0, 40.0).0);
        assert!((a - b).abs() < 0.25, "{a} {b}");
    }
}

#[test]
#[ignore = "full"]
fn weather_rain_falls_with_the_weather_and_stops_with_it() {
    use crate::sky::{PhysicalSky, SkyWeather};
    let mut world = crate::world::World::new();
    world.set_physical_sky(Some(PhysicalSky::at_hour(12.0)));
    world.tick_rain().unwrap();
    assert_eq!(
        world.particles_mut().running(),
        0,
        "no rain under a clear sky"
    );

    world.set_physical_sky(Some(
        PhysicalSky::at_hour(12.0).with_weather(SkyWeather::STORM),
    ));
    world.tick_rain().unwrap();
    world.tick_rain().unwrap();
    assert_eq!(
        world.particles_mut().running(),
        1,
        "one rain emitter, kept from frame to frame"
    );

    world.particles_mut().clear();
    world.tick_rain().unwrap();
    assert_eq!(
        world.particles_mut().running(),
        1,
        "rain comes back after the game clears particles"
    );

    // Over water and under it, the drops end at the surface.
    assert_eq!(world.particles_mut().water_level(), None, "dry land");
    world.set_water_level(Some(crate::world::WaterLevel::new(|_, _| Some(-2.0))));
    world.tick_rain().unwrap();
    assert_eq!(world.particles_mut().water_level(), Some(-2.0));
    world.set_water_level(None);

    // Over land that lies under snow it falls as snow, and wets nothing.
    world.set_snow_cover(Some(crate::snow_cover::SnowCover::even(0.9).unwrap()));
    assert_eq!(world.snowing(), 1.0);
    world.tick_rain().unwrap();
    assert_eq!(world.particles_mut().running(), 1, "flakes instead of rain");
    world.tick_wetness(1.0);
    assert_eq!(world.wetness(), 0.0);
    world.set_snow_cover(None);
    world.tick_rain().unwrap();
    assert_eq!(world.snowing(), 0.0);

    world.set_rain_particles(false);
    world.tick_rain().unwrap();
    assert_eq!(world.particles_mut().running(), 0, "turned off, it stops");

    world.set_rain_particles(true);
    world.set_physical_sky(Some(PhysicalSky::at_hour(12.0)));
    world.tick_rain().unwrap();
    assert_eq!(
        world.particles_mut().running(),
        0,
        "it stops when the rain does"
    );
}

#[test]
#[ignore = "full"]
fn surfaces_get_wet_in_the_rain_and_dry_after() {
    use crate::sky::{PhysicalSky, SkyWeather};
    let mut world = crate::world::World::new();
    world.tick_wetness(1.0 / 60.0);
    assert_eq!(world.wetness(), 0.0, "no sky, no rain");

    // A scene that opens in rain opens wet, puddles too.
    world.set_physical_sky(Some(
        PhysicalSky::at_hour(12.0).with_weather(SkyWeather::STORM),
    ));
    world.tick_wetness(1.0 / 60.0);
    let soaked = world.wetness();
    assert!(
        soaked > 0.8,
        "storm soaks at once on the first frame: {soaked}"
    );
    assert_eq!(world.puddles(), soaked);

    // The rain stops: surfaces dry over minutes, puddles more slowly.
    world.set_physical_sky(Some(PhysicalSky::at_hour(12.0)));
    for _ in 0..60 * 60 {
        world.tick_wetness(1.0 / 60.0);
    }
    assert!(
        world.wetness() < soaked && world.wetness() > 0.0,
        "drying, not dry after a minute"
    );
    assert!(world.puddles() > world.wetness(), "puddles dry more slowly");

    // A fixed wetness wins over the weather until it is released.
    world.set_wetness(Some(0.25)).unwrap();
    world.tick_wetness(1.0 / 60.0);
    assert_eq!((world.wetness(), world.puddles()), (0.25, 0.25));
    assert!(world.set_wetness(Some(1.5)).is_err());
    assert!(world.set_wetness(Some(f32::NAN)).is_err());
    world.set_wetness(None).unwrap();
    for _ in 0..600 {
        world.tick_wetness(1.0);
    }
    assert_eq!(world.wetness(), 0.0, "dry again under a clear sky");
}

#[test]
#[ignore = "full"]
fn a_glowing_floor_is_checked_and_can_be_taken_away() {
    use crate::lamps::FloorGlow;
    let mut world = crate::world::World::new();
    assert_eq!(world.floor_glow(), None, "off by default");
    let lava = FloorGlow {
        center: Vec3::new(10.0, 4.0, -3.0),
        radius_m: 300.0,
        color: Color::rgb(255, 150, 60),
        strength: 1.5,
        rise_m: 30.0,
        air_per_m: 0.001,
    };
    world.set_floor_glow(Some(lava)).unwrap();
    let bad = |f: fn(&mut FloorGlow)| {
        let mut l = lava;
        f(&mut l);
        l
    };
    for refused in [
        bad(|l| l.strength = -1.0),
        bad(|l| l.rise_m = 0.0),
        bad(|l| l.air_per_m = f32::NAN),
        bad(|l| l.center.y = f32::INFINITY),
    ] {
        assert!(world.set_floor_glow(Some(refused)).is_err());
    }
    assert_eq!(
        world.floor_glow(),
        Some(lava),
        "a refused one changes nothing"
    );
    world.set_floor_glow(None).unwrap();
    assert_eq!(world.floor_glow(), None);
}

#[test]
#[ignore = "full"]
fn the_light_under_the_land_is_checked_and_can_be_taken_away() {
    use crate::lamps::UnderLandLight;
    let mut world = crate::world::World::new();
    assert_eq!(world.under_land_light(), None, "off by default");
    let gloom = UnderLandLight {
        fill: Color::rgb(120, 150, 200),
        strength: 0.03,
        mist: Color::rgb(60, 80, 120),
        mist_strength: 0.02,
        mist_per_m: 0.02,
    };
    world.set_under_land_light(Some(gloom)).unwrap();
    assert_eq!(world.under_land_light(), Some(gloom));
    for bad in [
        UnderLandLight {
            strength: -1.0,
            ..gloom
        },
        UnderLandLight {
            mist_per_m: 1.5,
            ..gloom
        },
        UnderLandLight {
            mist_strength: f32::NAN,
            ..gloom
        },
    ] {
        assert!(world.set_under_land_light(Some(bad)).is_err());
    }
    assert_eq!(
        world.under_land_light(),
        Some(gloom),
        "a refused one changes nothing"
    );
    world.set_under_land_light(None).unwrap();
    assert_eq!(world.under_land_light(), None);
}

#[test]
#[ignore = "full"]
fn lamps_light_the_air_in_murk_as_strongly_as_asked() {
    use crate::sky::{PhysicalSky, SkyWeather};
    let mut world = crate::world::World::new();
    assert_eq!(world.air_scatter(), 0.0, "no haze, no rain: clear air");
    world
        .add_lamp(crate::lamps::Lamp::fire((0.0, 1.0, 0.0)))
        .unwrap();
    assert!(!world.lamps_light_the_air());

    world.set_physical_sky(Some(
        PhysicalSky::at_hour(22.0).with_weather(SkyWeather::STORM),
    ));
    let storm = world.air_scatter();
    assert!(
        storm > 0.0 && world.lamps_light_the_air(),
        "rain and murk scatter"
    );

    world.set_air_glow(2.0).unwrap();
    assert!((world.air_scatter() - storm * 2.0).abs() < 1e-6);
    world.set_air_glow(0.0).unwrap();
    assert!(!world.lamps_light_the_air(), "0 turns it off");
    assert!(world.set_air_glow(-1.0).is_err());
    assert!(world.set_air_glow(f32::INFINITY).is_err());
}

#[test]
#[ignore = "full"]
fn weathering_is_off_until_asked_and_refuses_out_of_range_values() {
    use crate::world::Weathering;
    let mut world = crate::world::World::new();
    assert_eq!(world.weathering(), Weathering::NONE, "clean by default");
    let worn = Weathering::new(0.8, 0.5).unwrap().edge_width(0.05).unwrap();
    world.set_weathering(worn);
    assert_eq!(world.weathering().edge_wear(), 0.8);
    assert_eq!(world.weathering().cavity_dirt(), 0.5);
    assert_eq!(world.weathering().edge_width_m(), 0.05);
    assert!(Weathering::new(1.5, 0.0).is_err());
    assert!(Weathering::new(0.0, -0.1).is_err());
    assert!(Weathering::new(0.0, f32::NAN).is_err());
    assert!(Weathering::NONE.edge_width(0.0).is_err());
    assert!(Weathering::NONE.edge_width(2.0).is_err());
}

#[test]
#[ignore = "full"]
fn eye_adaptation_is_off_until_asked_and_follows_the_light_within_its_range() {
    use crate::world::EyeAdaptation;
    let mut world = crate::world::World::new();
    assert_eq!(world.eye_adaptation(), None, "off by default");
    assert_eq!(world.eye_adaptation_stops(), 0.0);
    let eye = EyeAdaptation::default();
    world.set_eye_adaptation(Some(eye));
    assert_eq!(world.eye_adaptation(), Some(eye));
    // A dark view (8 stops under the key) opens up, but only to the range.
    let (darker, brighter) = eye.range_stops();
    let dark = eye.target_stops(-11.0, -3.0);
    assert_eq!(dark, brighter);
    let glare = eye.target_stops(5.0, -3.0);
    assert_eq!(glare, darker);
    // An evenly lit view needs nothing.
    assert_eq!(eye.target_stops(-3.0, -3.0), 0.0);
    // The eye gets used to glare faster than to the dark.
    let into_dark = eye.step(0.0, 2.0, 0.5);
    let into_glare = eye.step(2.0, 0.0, 0.5);
    assert!(into_dark > 0.0 && into_dark < 2.0);
    assert!(2.0 - into_glare > into_dark, "darkening is faster");
    // It settles: many small steps reach the target.
    let mut s = 0.0;
    for _ in 0..600 {
        s = eye.step(s, 2.0, 1.0 / 60.0);
    }
    assert!((s - 2.0).abs() < 0.01);
    // Bad values are refused.
    assert!(eye.range(-1.0, 2.0).is_err());
    assert!(eye.range(1.0, 9.0).is_err());
    assert!(eye.speeds(0.0, 1.0).is_err());
    assert!(eye.strength(1.5).is_err());
    assert!(eye.strength(f32::NAN).is_err());
    assert!(eye.compensation(5.0).is_err());
    let custom = eye.range(2.0, 4.0).unwrap().strength(0.8).unwrap();
    assert_eq!(custom.range_stops(), (-2.0, 4.0));
    assert_eq!(custom.strength_share(), 0.8);
}

#[test]
#[ignore = "full"]
fn light_shafts_are_off_until_asked_and_follow_the_murk_of_the_air() {
    let mut world = crate::world::World::new();
    assert_eq!(world.light_shafts(), 0.0, "off by default");
    assert_eq!(world.shaft_scatter(), 0.0);
    world.set_light_shafts(4.0).unwrap();
    assert_eq!(world.light_shafts(), 4.0);
    // Clear air scatters nothing, whatever the strength.
    assert_eq!(world.shaft_scatter(), 0.0);
    world.set_haze(Some(crate::world::Haze::new(
        crate::color::rgb(180, 180, 190),
        200.0,
    )));
    let murky = world.shaft_scatter();
    assert!(murky > 0.0, "haze scatters the sun");
    world.set_light_shafts(8.0).unwrap();
    assert!(
        (world.shaft_scatter() - murky * 2.0).abs() < 1e-6,
        "strength scales it"
    );
    assert!(world.set_light_shafts(-1.0).is_err());
    assert!(world.set_light_shafts(60.0).is_err());
    assert!(world.set_light_shafts(f32::NAN).is_err());
}

#[test]
fn ground_map_samples_the_generator_and_stays_on_its_grid() {
    use crate::ground_map::GroundMap;
    let height = |x: f32, z: f32| 0.5 * x + 2.0 * z;
    let green = |x: f32, _z: f32| if x < 0.0 { 0.0 } else { 3.0 };
    let grain = |_x: f32, z: f32| if z > -4.0 { 0.5 } else { f32::NAN };
    let wild = |x: f32, _z: f32| x * 0.01;
    let map = GroundMap::build(
        glam::Vec2::new(10.3, -4.7),
        8.0,
        0.5,
        &height,
        &green,
        &grain,
        &wild,
    );
    // Snapped: the origin is a whole number of cells, so blades don't swim.
    assert_eq!((map.origin / map.cell).fract(), glam::Vec2::ZERO);
    assert!(map.origin.x <= 2.3 && map.end().x >= 18.3);
    // Bilinear on a plane is exact; green is clamped to 0..1.
    let [h, g, grain] = map.sample(12.25, -3.1).unwrap();
    assert!((h - height(12.25, -3.1)).abs() < 1e-3, "{h}");
    assert_eq!(g, 1.0);
    assert_eq!(grain, 0.5);
    // A generator's NaN becomes nothing, not a hole in the map.
    assert_eq!(map.sample(12.0, -10.0).unwrap()[2], 0.0);
    assert_eq!(map.sample(map.end().x + 0.1, -4.0), None);
    // Wild ground rides in the fourth channel, clamped like green.
    let i = map.data.len() - 1;
    let x = map.end().x;
    assert!((map.data[i][3] - (x * 0.01).clamp(0.0, 1.0)).abs() < 1e-5);
}

#[test]
fn paint_maps_sample_the_generator_and_refuse_bad_sets() {
    use crate::ground_paint::{GroundLayers, PaintMap, MAX_GROUND_LAYERS, MAX_GROUND_SETS};
    // A road along x = 0, two metres wide, on turf; a NaN far off.
    let paint = |x: f32, z: f32| {
        let mut w = [0.0; MAX_GROUND_LAYERS];
        if z > 40.0 {
            w[0] = f32::NAN;
        } else if x.abs() < 1.0 {
            w[1] = 1.0;
        } else {
            w[0] = 0.75;
            w[2] = 0.75;
        }
        w
    };
    let map = PaintMap::build(glam::Vec2::new(3.3, 1.1), 16.0, 0.5, &paint);
    assert_eq!((map.origin / map.cell).fract(), glam::Vec2::ZERO);
    assert_eq!(map.sample(0.0, 0.0).unwrap()[1], 1.0);
    // More than 1 together is scaled down to 1.
    let w = map.sample(5.0, 0.0).unwrap();
    assert!(
        (w[0] - 0.5).abs() < 0.01 && (w[2] - 0.5).abs() < 0.01,
        "{w:?}"
    );
    assert_eq!(
        PaintMap::quantize([f32::NAN; MAX_GROUND_LAYERS]),
        crate::ground_paint::PaintCell::default()
    );
    assert_eq!(map.sample(map.end().x + 1.0, 0.0), None);
    // Sets must exist, be few enough and match in size.
    let set = |size: u32| crate::texgen::TextureLayer {
        size,
        tile_metres: 2.0,
        albedo: vec![255; (size * size * 4) as usize].into(),
        normal: vec![128; (size * size * 4) as usize].into(),
        orm: vec![200; (size * size * 4) as usize].into(),
        normal_scale: 1.0,
    };
    assert!(GroundLayers::new(vec![]).is_err());
    assert!(GroundLayers::new(vec![set(4), set(8)]).is_err());
    assert!(GroundLayers::new((0..MAX_GROUND_SETS + 1).map(|_| set(4)).collect()).is_err());
    assert_eq!(
        GroundLayers::new((0..16).map(|_| set(4)).collect())
            .unwrap()
            .len(),
        16
    );
    assert_eq!(GroundLayers::new(vec![set(4), set(4)]).unwrap().len(), 2);
}

#[test]
fn a_coarse_paint_map_blurs_what_is_thinner_than_its_cells() {
    use crate::ground_paint::{PaintMap, MAX_GROUND_LAYERS};
    // A path 1 m wide across cells of 4 m, wherever it lies in them.
    for at in [0.0f32, 0.7, 1.6, 2.4, 3.3] {
        let paint = |x: f32, z: f32| {
            let mut w = [0.0; MAX_GROUND_LAYERS];
            let along = x * 0.6 + z * 0.8 - at;
            w[usize::from(along.abs() < 0.5)] = 1.0;
            w
        };
        let map = PaintMap::build(glam::Vec2::ZERO, 60.0, 4.0, &paint);
        let path = |c: &crate::ground_paint::PaintCell| {
            let slot = c.ids.iter().zip(c.weights).find(|(id, _)| **id == 1);
            slot.map_or(0.0, |(_, w)| f32::from(w) / 255.0)
        };
        let shares: Vec<f32> = map.cells.iter().map(path).collect();
        let mean = shares.iter().sum::<f32>() / shares.len() as f32;
        // (150 m of path, 1 m wide, on 120 m x 120 m: 0.0104.)
        assert!((0.0075..0.0135).contains(&mean), "{mean} at {at}");
        assert!(shares.iter().all(|s| *s < 0.8), "no cell turns over");
    }
}

#[test]
#[ignore = "full"]
fn ground_layer_joints_are_checked() {
    use crate::ground_paint::GroundLayers;
    let set = || crate::texgen::TextureLayer {
        size: 4,
        tile_metres: 2.0,
        albedo: vec![255; 64].into(),
        normal: vec![128; 64].into(),
        orm: vec![200; 64].into(),
        normal_scale: 1.0,
    };
    let l = GroundLayers::new(vec![set(), set()]).unwrap();
    assert!(l.clone().with_joints(2, 0.5).is_err());
    assert!(l.clone().with_joints(0, 1.5).is_err());
    let l = l.with_joints(1, 0.6).unwrap();
    assert_eq!(l.joints()[1], 0.6);
    assert_eq!(l.joints()[0], 0.0);
}

#[test]
#[ignore = "full"]
fn ground_layer_glows_are_checked_and_shared() {
    use crate::ground_paint::{Glow, GroundLayers, MAX_GLOWS};
    let set = || crate::texgen::TextureLayer {
        size: 4,
        tile_metres: 2.0,
        albedo: vec![255; 64].into(),
        normal: vec![128; 64].into(),
        orm: vec![200; 64].into(),
        normal_scale: 1.0,
    };
    let l = GroundLayers::new((0..6).map(|_| set()).collect()).unwrap();
    assert!(l.clone().with_glow(6, Glow::lava()).is_err());
    let bad = Glow {
        cover: 1.5,
        ..Glow::lava()
    };
    assert!(l.clone().with_glow(0, bad).is_err());
    // Layers may share a glow; only so many different ones.
    let mut l = l
        .with_glow(0, Glow::lava())
        .unwrap()
        .with_glow(1, Glow::lava())
        .unwrap();
    for k in 1..MAX_GLOWS {
        l = l
            .with_glow(
                k + 1,
                Glow {
                    strength: k as f32 + 0.5,
                    ..Glow::lava()
                },
            )
            .unwrap();
    }
    assert!(l
        .clone()
        .with_glow(
            5,
            Glow {
                strength: 9.0,
                ..Glow::lava()
            }
        )
        .is_err());
    assert_eq!(l.glows()[1], Some(Glow::lava()));
    assert_eq!(l.glows()[5], None);
}

#[test]
fn growth_ages_a_mesh_and_refuses_nonsense() {
    use crate::mesh::Growth;
    let mut mesh = Mesh::new();
    // Growth alone is enough to give a plain mesh material maps.
    mesh.set_growth(Growth::old_stone()).unwrap();
    assert_eq!(mesh.material_maps().unwrap().growth, Growth::old_stone());
    // Taking it off again leaves the mesh plain.
    mesh.set_growth(Growth::default()).unwrap();
    assert!(mesh.material_maps().is_none());
    let too_much = Growth {
        moss: 1.5,
        ..Growth::default()
    };
    assert!(mesh.set_growth(too_much).is_err());
    let nan = Growth {
        lichen: f32::NAN,
        ..Growth::default()
    };
    assert!(mesh.set_growth(nan).is_err());
}

#[test]
fn an_open_portal_near_the_camera_lends_its_far_side_as_a_far_view() {
    let mut world = crate::World::default();
    // Near opening faces +Z; the far one, 2 km away, faces -Z.
    let near = world
        .place(Mesh::opening(2.0, 3.0).unwrap(), Place::new(0.0, 1.5, 0.0))
        .unwrap();
    let far = world
        .place(
            Mesh::opening(2.0, 3.0).unwrap(),
            Place::new(2000.0, 1.5, 0.0).with_yaw_deg(180.0),
        )
        .unwrap();
    world
        .create_portal(near, far, crate::PortalSettings::TELEPORTING)
        .unwrap();
    // 10 m in front of the near opening: the eye it lends stands 10 m
    // behind the far one (the link turns half round).
    world.look_first_person((0.0, 1.6, 10.0), 180.0, 0.0);
    let views = world.far_views();
    assert_eq!(views.len(), 1, "{views:?}");
    assert!(
        views[0].0.distance(Vec3::new(2000.0, 1.6, 10.0)) < 0.01,
        "{views:?}"
    );
    // Behind the opening, or far from it, the camera lends nothing.
    world.look_first_person((0.0, 1.6, -10.0), 0.0, 0.0);
    assert!(world.far_views().is_empty());
    world.look_first_person((0.0, 1.6, 400.0), 180.0, 0.0);
    assert!(world.far_views().is_empty());
    // Far views the game sets come first and are checked.
    world.look_first_person((0.0, 1.6, 10.0), 180.0, 0.0);
    world.set_far_views(&[Vec3::new(5.0, 0.0, 5.0)]).unwrap();
    assert_eq!(world.far_views().len(), 2);
    assert!(world.set_far_views(&[Vec3::NAN]).is_err());
}

#[test]
#[ignore = "full"]
fn portal_views_are_drawn_and_loaded_only_near_with_a_view_distance() {
    use crate::portal::{portal_view_share, PortalPlane, FAR_VIEW_LEAD_M, PORTAL_VIEW_FADE_M};
    // Distance to the opening is to its nearest point, scale included.
    let at = glam::Mat4::from_scale_rotation_translation(
        Vec3::splat(2.0),
        glam::Quat::IDENTITY,
        Vec3::new(0.0, 1.5, 0.0),
    );
    let plane = PortalPlane::from_transform(at, 1.0, 1.5);
    assert!((plane.distance_to(Vec3::new(0.0, 1.5, 10.0)) - 10.0).abs() < 1e-4);
    // 2 m wide halves after the scale: 5 m to the side is 3 m off the edge.
    assert!((plane.distance_to(Vec3::new(5.0, 1.5, 0.0)) - 3.0).abs() < 1e-4);
    // All of the far side up to the fade, none from the distance on.
    assert_eq!(portal_view_share(500.0, None), 1.0);
    assert_eq!(
        portal_view_share(10.0 - PORTAL_VIEW_FADE_M, Some(10.0)),
        1.0
    );
    let mid = portal_view_share(10.0 - PORTAL_VIEW_FADE_M * 0.5, Some(10.0));
    assert!((mid - 0.5).abs() < 1e-4, "{mid}");
    assert_eq!(portal_view_share(10.0, Some(10.0)), 0.0);
    assert_eq!(portal_view_share(30.0, Some(10.0)), 0.0);

    let mut world = crate::World::default();
    assert!(world.set_portal_view_distance(Some(0.0)).is_err());
    assert!(world.set_portal_view_distance(Some(f32::NAN)).is_err());
    assert!(world.set_portal_view_from(Some(Vec3::NAN)).is_err());
    assert_eq!(world.far_view_pull_m(), crate::FAR_VIEW_PULL_M);
    let near = world
        .place(Mesh::opening(2.0, 3.0).unwrap(), Place::new(0.0, 1.5, 0.0))
        .unwrap();
    let far = world
        .place(
            Mesh::opening(2.0, 3.0).unwrap(),
            Place::new(2000.0, 1.5, 0.0).with_yaw_deg(180.0),
        )
        .unwrap();
    world
        .create_portal(near, far, crate::PortalSettings::TELEPORTING)
        .unwrap();
    world.look_first_person((0.0, 1.6, 100.0), 180.0, 0.0);
    assert_eq!(world.far_views().len(), 1, "300 m pull without a distance");
    world.set_portal_view_distance(Some(10.0)).unwrap();
    assert_eq!(world.far_view_pull_m(), 10.0 + FAR_VIEW_LEAD_M);
    assert!(
        world.far_views().is_empty(),
        "100 m is past 10 m + the lead"
    );
    world.look_first_person((0.0, 1.6, 60.0), 180.0, 0.0);
    assert_eq!(world.far_views().len(), 1, "loaded ahead of being drawn");
    // Measured from the game's point (the player), not the camera.
    world
        .set_portal_view_from(Some(Vec3::new(0.0, 1.6, 200.0)))
        .unwrap();
    assert!(world.far_views().is_empty());
    world.reset();
    assert_eq!(world.portal_view_distance(), None);
    assert_eq!(world.portal_view_from(), None);
}

#[test]
fn a_body_not_on_the_card_yet_is_pending_for_those_near_it() {
    // A loading screen that opens too early shows a staff in nobody's hand.
    let mut world = crate::world::World::new();
    let id = world
        .spawn_animated_shared(
            std::sync::Arc::new(crate::anim::tests::morph_model(vec![], &[])),
            Place::new(30.0, 0.0, 0.0),
        )
        .unwrap();
    assert!(!world.bodies_pending(Vec3::ZERO, 100.0));
    world.bodies_behind = vec![id];
    assert!(world.bodies_pending(Vec3::ZERO, 31.0));
    assert!(!world.bodies_pending(Vec3::ZERO, 29.0));
    world.despawn(id);
    assert!(!world.bodies_pending(Vec3::ZERO, 100.0));
}

#[test]
fn a_loading_screen_is_up_from_show_until_hide() {
    // A game that never sees its world because the screen stayed up (or a
    // hide that the engine never hears of) is stuck behind it.
    let mut world = crate::world::World::new();
    assert!(!world.loading_shown());
    world.hide_loading(0.5);
    assert!(
        world.take_loading_request().is_none(),
        "hiding nothing asks for nothing"
    );
    world.show_loading(crate::loading_screen::LoadingScreen::new(|_, _| {}));
    assert!(world.loading_shown());
    assert!(matches!(
        world.take_loading_request(),
        Some(crate::loading_screen::LoadingRequest::Show(_))
    ));
    world.set_loading_progress(f32::NAN);
    assert_eq!(world.loading.progress, 0.0);
    world.set_loading_progress(2.0);
    assert_eq!(world.loading.progress, 1.0);
    world.set_loading_upload_budget(Some(crate::platform::time::Duration::ZERO));
    world.finish_loading_uploads(false);
    assert!(world.loading_uploads_pending());
    world.hide_loading(f32::INFINITY);
    assert!(!world.loading_uploads_pending());
    assert!(world.loading.upload_budget.is_none());
    assert!(!world.loading_shown());
    assert!(matches!(
        world.take_loading_request(),
        Some(crate::loading_screen::LoadingRequest::Hide { fade_s }) if fade_s == 0.0
    ));
}

#[test]
#[ignore = "full"]
fn a_roof_is_overhead_only_under_what_stays_put() {
    use crate::prelude::{Body, Shape, World};
    let mut world = World::new();
    world
        .add_collider_box(Place::new(0.0, 3.0, 0.0), Vec3::new(4.0, 0.1, 4.0))
        .unwrap();
    // A crate hanging in the air beside it: it moves, so it is no roof.
    let crate_box =
        world.spawn(Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(150, 110, 70)).unwrap());
    world
        .set_place(crate_box, Place::new(20.0, 3.0, 0.0))
        .unwrap();
    world.add_body(crate_box, Body::kinematic()).unwrap();
    // A fixed beam further on.
    let beam =
        world.spawn(Shape::box_at((0.0, 0.0, 0.0), (2.0, 0.3, 2.0), rgb(90, 90, 90)).unwrap());
    world.set_place(beam, Place::new(40.0, 3.0, 0.0)).unwrap();
    world.add_body(beam, Body::fixed()).unwrap();
    world.tick_physics(1.0 / 60.0);
    assert!(world.roof_over((0.0, 1.0, 0.0), 10.0), "under the slab");
    assert!(world.roof_over((0.0, 3.0, 0.0), 10.0), "inside the slab");
    assert!(
        !world.roof_over((0.0, 1.0, 0.0), 1.5),
        "the slab is out of reach"
    );
    assert!(!world.roof_over((0.0, 3.5, 0.0), 10.0), "over the slab");
    assert!(!world.roof_over((8.0, 1.0, 0.0), 10.0), "beside the slab");
    assert!(
        !world.roof_over((20.0, 1.0, 0.0), 10.0),
        "under a moving crate"
    );
    assert!(
        world.roof_over((40.0, 1.0, 0.0), 10.0),
        "under a fixed beam"
    );
    assert!(!world.roof_over((0.0, f32::NAN, 0.0), 10.0));
}

#[test]
#[ignore = "full"]
fn ground_stones_are_checked_and_found() {
    use crate::ground_paint::{GroundLayers, Stones};
    use crate::texgen::NaturalLayer;
    let set = NaturalLayer::Sand.generate(16);
    let layers = GroundLayers::new(vec![set.clone(), set]).expect("two sets");
    assert!(!layers.has_stones());
    let red = crate::color::rgb(184, 112, 74);
    let stony = layers
        .clone()
        .with_stones(1, Stones::new(0.5, 0.3, red))
        .expect("stones");
    assert!(stony.has_stones() && stony.stones()[0].is_none());
    assert!(layers
        .clone()
        .with_stones(2, Stones::new(0.5, 0.3, red))
        .is_err());
    assert!(layers
        .clone()
        .with_stones(0, Stones::new(1.5, 0.3, red))
        .is_err());
    assert!(layers
        .with_stones(0, Stones::new(0.5, f32::NAN, red))
        .is_err());
}

#[test]
fn lightning_tick_sky_attenuates_with_distance_and_restores_after_expiry() {
    use crate::sky::{Lightning, PhysicalSky, SkyWeather};
    let mut world = crate::world::World::new();
    world.set_physical_sky(Some(
        PhysicalSky::at_hour(0.0).with_weather(SkyWeather::STORM),
    ));
    world.tick_sky();
    let base_color = world.light().color;
    let base_ambient = world.light().ambient;
    let base_exposure = world.bloom().exposure();

    // Distant flash beyond light_range_m: sky sees it, local walls do not.
    world
        .trigger_lightning(
            Lightning::at((0.0, 320.0, 900.0))
                .intensity(1.5)
                .light_range(420.0),
        )
        .unwrap();
    world.tick_lightning(0.022);
    world.tick_sky();
    assert!(world.lightning_level() > 0.8);
    assert!(
        (world.light().color - base_color).length() < 1e-4,
        "distant flash must not light local walls"
    );
    assert!((world.bloom().exposure() - base_exposure).abs() < 1e-5);

    // Expire distant flash and trigger a close flash directly overhead with a forked bolt.
    world.tick_lightning(1.0);
    world.tick_sky();
    assert_eq!(world.lightning_level(), 0.0);

    world
        .trigger_lightning(
            Lightning::at((0.0, 280.0, 10.0))
                .intensity(1.4)
                .light_range(420.0)
                .with_bolt(42),
        )
        .unwrap();
    assert!(
        world.fx_lines().len() >= 3,
        "forked bolt should spawn trunk + branches"
    );
    world.tick_lightning(0.022);
    world.tick_sky();
    assert!(
        world.light().color.length() > base_color.length() + 0.3,
        "close flash must pulse directional light: base={base_color:?} now={:?}",
        world.light().color
    );
    assert!(world.light().ambient > base_ambient + 0.05);
    assert!(
        (world.bloom().exposure() - base_exposure).abs() < 1e-5,
        "flash must not destabilise bloom exposure"
    );

    // Past bolt_life (~0.55 * 0.36 = 0.198 s), bolt lines are cleaned up while flash still fades.
    world.tick_lightning(0.20);
    assert_eq!(
        world.fx_lines().len(),
        0,
        "bolt fx lines must be cleaned up once bolt fades"
    );
    assert!(world.lightning_level() > 0.0);

    // Past full duration, baseline lighting restores cleanly.
    world.tick_lightning(0.5);
    world.tick_sky();
    assert_eq!(world.lightning_level(), 0.0);
    assert!((world.light().color - base_color).length() < 1e-4);
    assert!((world.light().ambient - base_ambient).abs() < 1e-4);
}

#[test]
fn rain_breaches_keep_emitting_indoors_and_stop_when_removed_or_dry() {
    use crate::sky::{PhysicalSky, SkyWeather};
    use crate::world::RainBreach;
    let mut world = crate::world::World::new();
    world.set_physical_sky(Some(
        PhysicalSky::at_hour(0.0).with_weather(SkyWeather::STORM),
    ));
    let id = world
        .add_rain_breach(RainBreach::new(
            (2.0, 3.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.4, 2.2),
        ))
        .unwrap();
    assert!(world
        .add_rain_breach(RainBreach::new(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (1.0, 1.0)
        ))
        .is_err());

    // Outdoors: global rain + breach = 2 emitters.
    world.tick_rain().unwrap();
    assert_eq!(world.particles_mut().running(), 2);

    // Indoors: turn off global rain particles; breach keeps blowing storm rain!
    world.set_rain_particles(false);
    world.tick_rain().unwrap();
    assert_eq!(
        world.particles_mut().running(),
        1,
        "breach emitter must stay active when global rain particles are off"
    );

    // Explicit indoor override: even with sky.weather.rain == 0, set_rain_breaches_rain drives breaches.
    world.set_physical_sky(Some(PhysicalSky::at_hour(0.0)));
    world.set_rain_breaches_rain(0.85);
    world.tick_rain().unwrap();
    assert_eq!(world.particles_mut().running(), 1);

    // Rain stops -> breach stops cleanly.
    world.set_rain_breaches_rain(0.0);
    world.tick_rain().unwrap();
    assert_eq!(world.particles_mut().running(), 0);

    // Turn rain back on, then remove the breach -> emitter stops immediately.
    world.set_rain_breaches_rain(1.0);
    world.tick_rain().unwrap();
    assert_eq!(world.particles_mut().running(), 1);
    assert!(world.remove_rain_breach(id));
    assert!(!world.remove_rain_breach(id));
    assert_eq!(world.particles_mut().running(), 0);
}

#[test]
#[ignore = "full"]
fn stock_thunder_variants_are_audible_and_finite() {
    use crate::audio::{Sound, Stock};
    for v in 0..3 {
        let s = Sound::stock(Stock::Thunder, v);
        assert_eq!(s.sample_rate(), 48_000);
        assert!(s.duration() >= 4.0);
    }
}

/// The look calls move the camera and keep the game's lens: a field of view
/// and near plane set once with `set_camera_lens` held for one frame only
/// (a doorway went black with the default 0.1 m near plane).
#[test]
fn look_calls_keep_the_game_lens() {
    let mut world = crate::world::World::new();
    world.set_camera_lens(70.0, 0.05);
    world.look_first_person(Vec3::new(0.0, 1.6, 0.0), 30.0, 5.0);
    let lens = |w: &crate::world::World| (w.camera().fov_y_degrees(), w.camera().near());
    assert_eq!(lens(&world), (70.0, 0.05), "first person");
    world.look_follow(Vec3::ZERO, 0.0, 5.0, 2.0);
    assert_eq!(lens(&world), (70.0, 0.05), "follow");
    world.look_orbit(Vec3::ZERO, 5.0, 0.0, 20.0);
    assert_eq!(lens(&world), (70.0, 0.05), "orbit");
}

/// Video frames: a texture's pixels replaced in place reach the renderer
/// once per frame, a wrong size is refused, and freeing a texture leaves
/// no entity pointing at it (the renderer would find no GPU copy).
#[test]
fn game_textures_update_in_place_and_free_cleanly() {
    let mut world = crate::world::World::new();
    let tex = world.create_texture_rgba(2, 1, vec![0; 8]).unwrap();
    let screen = world.spawn(
        crate::mesh::Mesh::box_at(
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 0.1),
            crate::color::rgb(255, 255, 255),
        )
        .unwrap(),
    );
    world.set_entity_texture(screen, tex).unwrap();
    assert_eq!(world.entity(screen).unwrap().albedo, Some(tex));
    let _ = world.take_members();
    let epochs = (world.render_epoch(), world.resource_epoch());
    world.set_entity_texture(screen, tex).unwrap();
    assert_eq!((world.render_epoch(), world.resource_epoch()), epochs);
    assert!(
        world.update_texture_rgba(tex, vec![0; 4]).is_err(),
        "wrong size"
    );
    assert!(!world.texture_is_live(tex));
    let epoch = world.resource_epoch();
    world.update_texture_rgba(tex, vec![9; 8]).unwrap();
    // Rewritten once: kept uncompressed from now on (BC7 garbled video on
    // Arnd's card), and the renderer told to store it again.
    assert!(world.texture_is_live(tex));
    assert_ne!(world.resource_epoch(), epoch);
    let epoch = world.resource_epoch();
    world.update_texture_rgba(tex, vec![7; 8]).unwrap();
    assert_eq!(
        world.resource_epoch(),
        epoch,
        "only the first rewrite resyncs"
    );
    assert_eq!(
        world.take_texture_updates(),
        vec![(tex, [u32::MAX; 8])],
        "one rewrite a frame"
    );
    assert!(world.take_texture_updates().is_empty());
    world.update_texture_rgba(tex, vec![5; 8]).unwrap();
    world.remove_texture(tex).unwrap();
    assert_eq!(world.entity(screen).unwrap().albedo, None);
    assert!(world.take_texture_updates().is_empty());
    assert!(world.update_texture_rgba(tex, vec![0; 8]).is_err());
    assert!(!world.texture_is_live(tex));
}

/// A game that leaves a session for its menu resets the world: the scene
/// goes, the program's settings stay, and an id from before names nothing.
#[test]
fn reset_clears_the_scene_keeps_settings_and_never_reuses_ids() {
    use crate::prelude::*;
    struct Loot(#[allow(dead_code)] u32);
    let mut world = World::new();
    world.set_quality(Quality::Low);
    world.set_escape_quits(false);
    world.set_handle_close(true);
    world.audio_mut().set_master_volume(0.3);
    world.audio_mut().set_muted(true);
    world.set_physical_sky(Some(PhysicalSky::at_hour(15.0)));
    let crate_box =
        world.spawn(Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(150, 110, 70)).unwrap());
    world
        .set_place(crate_box, Place::new(0.0, 3.0, 0.0))
        .unwrap();
    world.add_body(crate_box, Body::dynamic()).unwrap();
    world.insert(crate_box, Loot(5)).unwrap();
    let lamp = world
        .add_lamp(Lamp::point((0.0, 2.0, 0.0), rgb(255, 150, 70), 6.0, 12.0))
        .unwrap();
    world.report("before", 1);
    let generation = world.generation();

    world.reset();

    assert_eq!(world.generation(), generation + 1);
    assert_eq!(world.entity_count(), 0);
    assert_eq!(world.body_count().0, 0);
    assert_eq!(world.lamps().count(), 0);
    assert!(world.physical_sky().is_none());
    assert!(
        world.world_transform(crate_box).is_err(),
        "an old id names nothing"
    );
    assert!(world.get::<Loot>(crate_box).is_none());
    assert!(world.lamps().all(|(id, ..)| id != lamp));
    // The program's settings stay.
    assert_eq!(world.quality(), Quality::Low);
    assert!(!world.escape_quits());
    assert!(world.audio().muted());
    assert!((world.audio().master_volume() - 0.3).abs() < 1e-6);
    // New things get new ids.
    let next =
        world.spawn(Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(90, 120, 70)).unwrap());
    assert_ne!(next, crate_box);
    assert_eq!(world.entity_count(), 1);
}

/// The change meter counts what a frame changed and nothing else: a moved
/// entity is one part, a new list of places is counted with its bytes, and
/// the entities nobody touched cost nothing, however many there are.
#[test]
#[ignore = "full"]
fn change_meter_counts_only_what_changed() {
    use crate::place::MeshInstance;
    use crate::scene_changes::SceneChanges;
    use crate::world::World;

    let mut world = World::new();
    let singles: Vec<_> = (0..300).map(|_| world.spawn(unit_quad())).collect();
    let many = world.spawn_instanced(unit_quad());
    world
        .set_instances(many, &[Place::new(1.0, 0.0, 0.0)])
        .expect("first places");
    let drain = |world: &mut World| {
        let mut touched = world.take_touched();
        touched.sort_unstable();
        touched.dedup();
        let (spawned, despawned) = world.take_members();
        let remeshed = world.take_remeshed().len();
        SceneChanges::count(world, &touched, &spawned, &despawned, remeshed)
    };
    let first = drain(&mut world);
    assert_eq!(first.spawned, 301);

    // A quiet frame changes nothing.
    assert_eq!(drain(&mut world), SceneChanges::default());

    // 30 of the 300 move (one of them twice), and the list gets five places.
    for (i, id) in singles.iter().take(30).enumerate() {
        world
            .set_place(*id, Place::new(i as f32, 0.0, 0.0))
            .expect("move");
    }
    world
        .set_place(singles[0], Place::new(0.0, 1.0, 0.0))
        .expect("move again");
    let places: Vec<Place> = (0..5).map(|i| Place::new(i as f32, 0.0, 2.0)).collect();
    world.set_instances(many, &places).expect("five places");
    let frame = drain(&mut world);
    let list_bytes = 5 * std::mem::size_of::<MeshInstance>() as u64;
    assert_eq!(
        (frame.touched, frame.spawned, frame.lists, frame.list_bytes),
        (31, 0, 1, list_bytes)
    );
    assert_eq!(frame.parts(), 32);
    assert_eq!(frame.bytes(), 31 * SceneChanges::PART_BYTES + list_bytes);

    // Moved and removed in the same frame: counted as touched, never read.
    world
        .set_place(singles[1], Place::new(9.0, 0.0, 0.0))
        .expect("move");
    world.despawn(singles[1]);
    let frame = drain(&mut world);
    assert_eq!((frame.despawned, frame.lists), (1, 0));
}

/// Lumps modelled in flat faces shade as one skin where they bend a little,
/// and keep their edges where they fold.
#[test]
fn smooth_normals_join_gentle_bends_and_keep_sharp_edges() {
    let top = |mesh: &Mesh| mesh.build().normals[0];
    let mut roof = Mesh::new();
    // Two slopes that meet along the z axis, `rise` high at the ridge.
    let build = |mesh: &mut Mesh, rise: f32| {
        for side in [-1.0f32, 1.0] {
            let at = [
                (0.0, rise, 0.0),
                (0.0, rise, 1.0),
                (side, 0.0, 1.0),
                (side, 0.0, 0.0),
            ]
            .map(|p| mesh.add_point(p).unwrap());
            let [a, b, c, d] = at;
            if side > 0.0 {
                mesh.add_quad(a, b, c, d).unwrap();
            } else {
                mesh.add_quad(a, d, c, b).unwrap();
            }
        }
    };
    build(&mut roof, 0.2);
    roof.smooth_normals(50.0);
    assert!((top(&roof) - Vec3::Y).length() < 1e-3, "{:?}", top(&roof));
    let mut gable = Mesh::new();
    build(&mut gable, 2.0);
    gable.smooth_normals(50.0);
    assert!(top(&gable).y < 0.6, "{:?}", top(&gable));
}

/// Nobody's sunbeams change until a game asks for other ones.
#[test]
fn every_stock_water_shows_its_beams_as_they_come() {
    use crate::water::WaterLook;
    for look in [
        WaterLook::lake(),
        WaterLook::ocean(),
        WaterLook::tropical(),
        WaterLook::river(),
        WaterLook::swamp(),
    ] {
        assert_eq!(look.beams, 1.0);
    }
}

/// The reach is kept per point, and the shader is told which points swing.
#[test]
fn what_sways_in_the_current_keeps_its_foot() {
    let mut kelp = crate::Shape::box_at((0.0, 1.0, 0.0), (0.1, 2.0, 0.1), rgb(60, 90, 40)).unwrap();
    kelp.sway_in_current(|p| p.y * 0.2);
    for (i, p) in kelp.point_places().iter().enumerate() {
        let surface = kelp.surface_overrides().at_or(i, kelp.surface_material());
        assert_eq!(surface.profile, crate::mesh::PROFILE_IN_CURRENT);
        assert!((surface.strata_strength - p.y * 0.2).abs() < 1e-6);
    }
}
