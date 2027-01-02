use super::*;

fn fall() -> Waterfall {
    Waterfall {
        lip: Vec3::new(1., 60., 2.),
        direction: Vec2::new(-3., 4.),
        width: 24.,
        drop_m: 60.,
        speed: 4.,
        seed: 71,
        ends: Ends::POOLS,
    }
}

#[test]
#[ignore = "full"]
fn landing_follows_gravity_and_rotated_flow() {
    let f = fall();
    let t = (120. / 9.81f32).sqrt();
    let goal = Vec3::new(1. - 2.4 * t, 0., 2. + 3.2 * t);
    assert!(f.impact().unwrap().distance(goal) < 0.0001);
    let pose = f.prepare().unwrap().place.to_matrix();
    let local = Vec3::new(0., -f.drop_m, f.speed * t);
    assert!(pose.transform_point3(local).distance(goal) < 0.0001);
    for v in [
        Waterfall {
            direction: Vec2::ZERO,
            ..f
        },
        Waterfall { speed: -1., ..f },
        Waterfall {
            width: f32::NAN,
            ..f
        },
        Waterfall {
            drop_m: f32::INFINITY,
            ..f
        },
    ] {
        assert!(v.prepare().is_err());
    }
}

#[test]
#[ignore = "full"]
fn material_and_unload() {
    let mut world = World::new();
    let mat = WaterfallMaterial::register(&mut world).unwrap();
    let mut handles = vec![];
    for seed in 0..3 {
        let data = Waterfall { seed, ..fall() }.prepare().unwrap();
        let near = data.levels[0].0.triangle_count();
        assert!(near < 90000);
        assert!(data.levels[1].0.triangle_count() * 10 < near);
        handles.push(mat.install(&mut world, data).unwrap());
    }
    assert_eq!(world.custom_material_count(), 1);
    assert_eq!(world.particles_mut().running(), 6);
    assert_eq!(world.fx_volumes().len(), 6);
    let lip = Vec3::new(-40., 90., 7.);
    handles[0].stand(&mut world, lip, Vec2::X).unwrap();
    assert_eq!(world.particles_mut().running(), 6);
    assert_eq!(world.fx_volumes().len(), 6);
    assert_eq!(handles[0].fall.lip, lip);
    let mist = world.fx_volumes_mut().get_mut(handles[0].mist[0]).unwrap();
    assert!(mist.center.distance(handles[0].fall.impact().unwrap()) < 10.);
    let bare = fall().prepare().unwrap().without_clouds();
    handles.push(mat.install(&mut world, bare).unwrap());
    assert_eq!(world.particles_mut().running(), 8);
    assert_eq!(world.fx_volumes().len(), 6);
    for handle in handles {
        handle.remove(&mut world);
    }
    assert_eq!(world.particles_mut().running(), 0);
    assert!(world.fx_volumes().is_empty());
}

#[test]
#[ignore = "full"]
fn check_vertex_contract() {
    let mut bad = shader();
    bad.see_through = false;
    assert!(bad.check().is_err());
    let mut world = World::new();
    world.add_material(shader()).unwrap();
    assert!(world.add_material(bad).is_err());
    let missing = CustomMaterial::moving_sheet(
        "missing",
        "fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {return base;}",
    );
    assert!(missing.check().is_err());
}

#[test]
#[ignore = "full"]
fn rollback_if_only_one_mist_slot_is_free() {
    let mut world = World::new();
    let mat = WaterfallMaterial::register(&mut world).unwrap();
    let capacity = engine::fx_volumes::MAX_FX_VOLUMES;
    for _ in 1..capacity {
        world
            .fx_volumes_mut()
            .spawn(FxVolume::smoke(Vec3::ZERO, 1., Color::WHITE))
            .unwrap();
    }
    assert!(mat.install(&mut world, fall().prepare().unwrap()).is_err());
    assert_eq!(world.particles_mut().running(), 0);
    assert_eq!(world.fx_volumes().len(), capacity - 1);
}

#[test]
#[ignore = "full"]
fn plunge_needs_a_wet_landing_at_the_right_elevation() {
    let f = fall();
    let pool = |level, extent: f32| {
        StillWater::fill(
            level,
            Vec2::splat(-extent),
            Vec2::splat(extent),
            1.,
            |_, _| Some(-10.),
        )
        .unwrap()
    };
    assert!(f.plunge_pool(pool(0., 1.)).is_err());
    assert!(f.plunge_pool(pool(2., 20.)).is_err());
    let dry = Waterfall {
        ends: Ends {
            pool_below: false,
            pool_above: false,
        },
        ..f
    };
    assert!(dry.plunge_pool(pool(0., 20.)).is_err());
    assert!(Waterfall::join_pool(pool(60., 20.), &[], &[dry], |_| (Vec2::ZERO, 0.)).is_err());
    let wet = f.plunge_pool(pool(0., 20.)).unwrap();
    let at = f.impact().unwrap();
    assert_eq!(wet.surface_at(at.x, at.z), Some(at.y));
}

#[test]
#[ignore = "full"]
fn low_spills_leave_the_lip_visible() {
    for drop_m in [1., 1.67, 2.5] {
        let s = Waterfall {
            drop_m,
            width: 1.4,
            ..fall()
        };
        let at = s.impact().unwrap();
        let pool = StillWater::fill(at.y, Vec2::splat(-10.), Vec2::splat(10.), 0.5, |_, _| {
            Some(at.y - 1.)
        })
        .unwrap();
        let wake = s.plunge_flow(&pool).unwrap();
        let hit = Vec2::new(at.x, at.z);
        assert!(wake(hit).1 > 0.9);
        assert_eq!(wake(hit + s.direction.normalize() * drop_m).1, 0.);
        let (_, mist) = spray::impact(s, at);
        for volume in mist {
            let top = volume.center.y - at.y + volume.radius;
            assert!(
                top <= drop_m * 0.67,
                "spray reaches {top} m on a {drop_m} m drop"
            );
        }
    }
    let s = fall();
    let (_, [foot, _]) = spray::impact(s, s.impact().unwrap());
    assert_eq!(foot.radius, s.duration() * GRAVITY * 0.17);
}
