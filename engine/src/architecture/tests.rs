use super::*;
use crate::prelude::*;

fn ivory() -> Color {
    rgb(234, 224, 201)
}

#[test]
#[ignore = "full"]
fn bends_keep_width_and_reject_inside_out_spans() {
    let a = (Vec3::NEG_Z * 6., 2.);
    let b = (Vec3::ZERO, 2.);
    let c = (Vec3::X * 5., 2.);
    let deck = Walkway::new(&[a, b, c]).unwrap();
    let [l, r] = deck.edges().nth(1).unwrap();
    assert!(r.abs_diff_eq(Vec3::new(1., 0., -1.), 1e-5));
    assert!(l.abs_diff_eq(-r, 1e-5));
    assert!(Walkway::new(&[a, b, (Vec3::X * 0.5, 2.)]).is_err());
    assert!(Walkway::new(&[a, b, a]).is_err());
    assert!(Walkway::new(&[a, (a.0 + Vec3::Y, 2.)]).is_err());
    assert!(Walkway::new(&[a, (Vec3::ZERO, f32::NAN)]).is_err());
    assert!(deck.mesh(0., ivory()).is_err());
}

#[test]
#[ignore = "full"]
fn through_vertical_and_tapered_with_outward_caps() -> EngineResult<()> {
    let profile = [Vec2::X, Vec2::Y, Vec2::NEG_X, Vec2::NEG_Y];
    let section = |center, radius| Section {
        center,
        scale: Vec2::splat(radius),
    };
    let path = [
        section(Vec3::ZERO, 0.4),
        section(Vec3::Y * 3., 0.25),
        section(Vec3::new(1., 5., 0.), 0.1),
    ];
    let built = sweep(&profile, &path, Vec3::Y, ivory())?.build();
    assert_eq!(built.triangle_count(), 20);
    assert!(built.normals.iter().all(|n| n.is_normalized()));
    assert!(built.normals.iter().any(|n| n.dot(Vec3::NEG_Y) > 0.999));
    let end = (path[2].center - path[1].center).normalize();
    assert!(built.normals.iter().any(|n| n.dot(end) > 0.999));
    assert!(sweep(&[Vec2::X, Vec2::NEG_Y, Vec2::Y], &path, Vec3::Z, ivory()).is_err());
    assert!(sweep(&profile, &[path[0], path[0]], Vec3::Z, ivory()).is_err());
    Ok(())
}

#[test]
#[ignore = "full"]
fn two_decks_share_a_column_without_a_shortcut() -> EngineResult<()> {
    let path = [
        (Vec3::new(0., 4., -6.), 2.8),
        (Vec3::new(0.7, 4.4, 0.), 3.4),
        (Vec3::new(0., 4.8, 6.), 2.8),
    ];
    let mut mesh = Walkway::new(&path)?.mesh(0.28, ivory())?;
    let lower = Walkway::new(&[(Vec3::NEG_X * 6., 3.), (Vec3::X * 6., 3.)])?;
    mesh.append_translated(&lower.mesh(0.3, ivory())?, Vec3::ZERO)?;
    let prepared = mesh.prepare();
    let index = FloorIndex::new(&prepared).unwrap();
    assert_eq!(index.height_at(0., 0., -1., 1.), Some(0.));
    assert!(index.height_at(0., 0., 1., 4.).is_none());
    assert!(index.height_at(3., 3., -1., 7.).is_none());
    let mut world = World::default();
    world.set_physics_settings(PhysicsSettings {
        ground: PhysicsGround::None,
        ..Default::default()
    })?;
    let id = world.spawn_prepared(prepared);
    world.add_body(id, Body::fixed())?;
    world.build_nav(
        Vec3::new(-7., -1., -7.),
        Vec3::new(7., 8., 7.),
        NavSettings::default(),
    )?;
    for z in [-3., -0.01, 0., 0.01, 3.] {
        let y = index.height_at(0.45, z, 3., 6.).unwrap();
        let hit = world
            .cast_ray(Vec3::new(0.45, 7., z), Vec3::NEG_Y, 5.)
            .unwrap();
        assert!((hit.point.y - y).abs() < 1e-4);
    }
    let top = Vec3::new(0., 4.1, -4.);
    let bottom = Vec3::new(-4., 0., 0.);
    assert!(world.find_path(top, Vec3::new(0., 4.7, 4.)).is_some());
    assert!(world.find_path(bottom, Vec3::new(4., 0., 0.)).is_some());
    assert!(world.find_path(bottom, top).is_none());
    Ok(())
}
