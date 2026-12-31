//! Fog that sits in places (`LocalFog`): mist lying in a hollow at dawn
//! with the low sun shining through a spruce wood into it, dust hanging in
//! a ruined hall with beams through its windows, a fog bank on the far
//! side, at night lamps lighting the fog around them, and sea fog that
//! drifts over a heath in banks with clear lanes between them.
//!
//! `LOCAL_FOG_VIEW=mist` (default), `hall`, `night` or `banks` picks the view;
//! `ENGINE_LOCAL_FOG=0` hides every local fog to compare. Space toggles
//! the fog, Up/Down make it thicker or thinner.
use engine::flat;
use engine::prelude::*;

/// The middle of the hollow the mist lies in; the camera stands at its
/// near edge looking toward the low sun.
const HOLLOW: Vec3 = Vec3::new(0.0, 0.0, 0.0);

#[derive(Clone, Copy, PartialEq)]
enum View {
    Mist,
    Hall,
    Night,
    Banks,
}

/// The sun's compass direction as a yaw (0 faces +Z, 90 faces +X).
fn sun_yaw(sky: &PhysicalSky) -> f32 {
    let sun = sky.sun();
    flat::yaw_of(sun)
}

/// A point `ahead` metres toward `yaw` and `side` metres to its right, at
/// height `y`.
fn towards(yaw: f32, ahead: f32, side: f32, y: f32) -> Vec3 {
    let r = yaw.to_radians();
    let forward = Vec3::new(r.sin(), 0.0, r.cos());
    let right = Vec3::new(r.cos(), 0.0, -r.sin());
    HOLLOW + forward * ahead + right * side + Vec3::Y * y
}

struct Scene {
    fogs: Vec<(LocalFogId, LocalFog)>,
    /// Inside the hall: where the eye stands and the yaw it looks along.
    hall_eye: Vec3,
    hall_look: f32,
}

/// A heath with a hill, and sea fog on it 520 m wide.
fn heath(world: &mut World) -> EngineResult<Scene> {
    let ground = world.spawn(Shape::box_at(
        (0.0, 0.0, 0.0),
        (1600.0, 0.2, 1600.0),
        rgb(84, 104, 56),
    )?);
    world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;
    let hill = world.spawn(Shape::ball((0.0, 0.0, 0.0), 1.0, rgb(86, 108, 60))?);
    world.set_place(
        hill,
        Place::new(-110.0, -6.0, 170.0).with_stretch(Vec3::new(120.0, 44.0, 70.0)),
    )?;
    let pine = tree_model(TreeSpecies::Pine, 0)?;
    let gorse = shrub_model(0)?;
    let spots = |n: u32, salt: f32| {
        (0..n).map(move |i| {
            let (a, r) = (
                i as f32 * 2.399 + salt,
                9.0 + 250.0 * ((i as f32 + 0.5) / n as f32).sqrt(),
            );
            Place::new(a.sin() * r, 0.0, a.cos() * r).with_yaw_deg(i as f32 * 77.0)
        })
    };
    world.spawn_lod_at(pine.lod_levels(), &spots(70, 0.4).collect::<Vec<_>>())?;
    world.spawn_lod_at(gorse.lod_levels(), &spots(500, 1.7).collect::<Vec<_>>())?;
    let fog = LocalFog::new((0.0, 25.0, 0.0), (520.0, 60.0, 520.0))
        .visibility(38.0)
        .edge(60.0)
        .patchiness(0.7)
        .patch_size(16.0)
        .wind((1.1, 0.0, 0.5))
        .forward(0.35)
        .seed(29)
        .banks(FogBanks {
            size_m: 100.0,
            clear: 0.6,
            lane: 0.06,
            high_m: 18.0,
            foot_m: 5.0,
        });
    let id = world.local_fog_mut().spawn(fog)?;
    Ok(Scene {
        fogs: vec![(id, fog)],
        hall_eye: Vec3::ZERO,
        hall_look: 0.0,
    })
}

fn setup(world: &mut World, view: View, yaw: f32) -> EngineResult<Scene> {
    // The ground and two long grassy banks either side of the hollow.
    let grass = rgb(78, 96, 58);
    let ground = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (400.0, 0.2, 400.0), grass)?);
    world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;
    for side in [-1.0f32, 1.0] {
        let bank = world.spawn(Shape::ball((0.0, 0.0, 0.0), 1.0, rgb(86, 104, 62))?);
        let at = towards(yaw, 30.0, side * 26.0, -1.5);
        world.set_place(
            bank,
            Place::new(at.x, at.y, at.z)
                .with_yaw_deg(yaw)
                .with_stretch(Vec3::new(14.0, 5.5, 46.0)),
        )?;
    }

    // A spruce wood between the hollow and the sun: its shadows stripe the
    // mist and the sun's beams come through the gaps.
    let kinds = [
        (TreeSpecies::Spruce, 0u32),
        (TreeSpecies::Fir, 0),
        (TreeSpecies::Spruce, 1),
    ];
    let trees = build_all(&kinds, |&(species, k)| tree_model(species, k))?;
    for (k, tree) in trees.iter().enumerate() {
        let places: Vec<Place> = (0..16)
            .map(|i| {
                let j = i * 3 + k;
                let ahead = 46.0 + (j / 8) as f32 * 6.0 + ((j * 7) % 3) as f32 * 1.8;
                let side = -22.0 + (j % 8) as f32 * 5.5 + ((j * 13) % 5) as f32 * 0.9;
                let at = towards(yaw, ahead, side, 0.0);
                Place::new(at.x, 0.0, at.z)
                    .with_yaw_deg(j as f32 * 41.0)
                    .with_scale(0.65 + 0.05 * (j % 4) as f32)
            })
            .collect();
        world.spawn_lod_at(tree.lod_levels(), &places)?;
    }

    // A roofless hall beyond the left bank, its long wall pierced by three tall
    // windows facing the sun (the hall's +Z faces the sun).
    let stone = rgb(150, 140, 125);
    let hall_yaw = yaw;
    let hall = towards(yaw, 18.0, -54.0, 0.0);
    let local = |x: f32, z: f32| {
        let r = hall_yaw.to_radians();
        hall + Vec3::new(x * r.cos() + z * r.sin(), 0.0, -x * r.sin() + z * r.cos())
    };
    // The sunward wall (piers between windows, a lintel and a sill wall).
    for (x, width) in [(-8.0, 3.0), (-3.25, 2.5), (1.25, 2.5), (6.25, 3.5)] {
        let pier = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (width, 9.0, 1.2), stone)?);
        let at = local(x, 6.0);
        world.set_place(pier, Place::new(at.x, 4.5, at.z).with_yaw_deg(hall_yaw))?;
    }
    for (y, height) in [(8.0, 2.0), (0.75, 1.5)] {
        let beam = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (19.0, height, 1.2), stone)?);
        let at = local(-1.0, 6.0);
        world.set_place(beam, Place::new(at.x, y, at.z).with_yaw_deg(hall_yaw))?;
    }
    // The back wall and the two ends, one end broken down.
    for (x, z, w, d, h) in [
        (-1.0, -6.0, 19.0, 1.2, 9.0),
        (-10.0, 0.0, 1.2, 13.2, 9.0),
        (8.0, 2.5, 1.2, 8.2, 4.0),
    ] {
        let wall = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (w, h, d), stone)?);
        let at = local(x, z);
        world.set_place(wall, Place::new(at.x, h * 0.5, at.z).with_yaw_deg(hall_yaw))?;
    }

    // The fog itself.
    let mut fogs = Vec::new();
    let mut add = |world: &mut World, fog: LocalFog| -> EngineResult<()> {
        let id = world.local_fog_mut().spawn(fog)?;
        fogs.push((id, fog));
        Ok(())
    };
    // Mist lying in the hollow and running up into the wood.
    let mist_at = towards(yaw, 32.0, 0.0, 3.2);
    add(
        world,
        LocalFog::ground_mist(mist_at, (46.0, 7.0, 80.0))
            .yaw(yaw)
            .density(0.14)
            .falloff(1.2)
            .patchiness(0.8)
            .seed(3),
    )?;
    // Dust hanging in the hall.
    let hall_mid = local(-1.0, 0.0) + Vec3::Y * 4.5;
    add(
        world,
        LocalFog::haze(hall_mid, (17.5, 9.0, 11.0))
            .yaw(hall_yaw)
            .density(0.09)
            .seed(7),
    )?;
    // A fog bank on the far side of the wood.
    add(
        world,
        LocalFog::bank(towards(yaw, 110.0, 30.0, 6.0), (90.0, 22.0, 50.0))
            .yaw(yaw + 20.0)
            .seed(11),
    )?;

    if view == View::Night {
        // Torches in the hall and a lantern on a post by the hollow.
        for (x, z) in [(-6.0, -4.5), (4.0, -4.5)] {
            let at = local(x, z) + Vec3::Y * 2.6;
            world.add_lamp(Lamp::fire(at))?;
        }
        let post_at = towards(yaw, 14.0, 4.0, 0.0);
        let arm_at = towards(yaw, 14.0, 4.35, 2.75);
        let post = world.spawn(Shape::cylinder(
            (0.0, 1.4, 0.0),
            Vec3::Y,
            0.08,
            2.8,
            8,
            rgb(60, 48, 36),
        )?);
        world.set_place(post, Place::new(post_at.x, 0.0, post_at.z))?;
        // The lantern hangs off an arm, so the post's top does not shade
        // the ground under it.
        let arm = world.spawn(Shape::box_at(
            (0.0, 0.0, 0.0),
            (0.05, 0.05, 0.45),
            rgb(60, 48, 36),
        )?);
        let arm_mid = towards(yaw, 14.0, 4.18, 2.82);
        world.set_place(
            arm,
            Place::new(arm_mid.x, arm_mid.y, arm_mid.z).with_yaw_deg(yaw + 90.0),
        )?;
        world.add_lamp(Lamp::street_lamp(arm_at))?;
        let far = towards(yaw, 36.0, -6.0, 0.0);
        world.add_lamp(Lamp::fire(far + Vec3::Y * 1.2))?;
    }
    Ok(Scene {
        fogs,
        hall_eye: local(6.0, -2.5) + Vec3::Y * 1.7,
        hall_look: hall_yaw - 48.0,
    })
}

fn main() -> EngineResult<()> {
    let view = match std::env::var("LOCAL_FOG_VIEW").as_deref() {
        Ok("hall") => View::Hall,
        Ok("night") => View::Night,
        Ok("banks") => View::Banks,
        _ => View::Mist,
    };
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    // Dawn: the sun just up behind the wood. Night: a half moon.
    // The hall: a little later, so the beams slant down to the floor.
    let hour = match view {
        View::Night => 22.5,
        View::Hall => 8.6,
        View::Banks => 11.0,
        View::Mist => 7.2,
    };
    let sky = PhysicalSky::at_hour(hour);
    // Lay the scene out by where the sun rises, so the dawn views look
    // into it whatever the date.
    let yaw = sun_yaw(&PhysicalSky::at_hour(7.2));
    let mut scene: Option<Scene> = None;
    let mut on = true;
    let mut thickness = 1.0f32;
    Engine::run_with_settings("local fog", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(sky));
            scene = Some(if view == View::Banks {
                heath(world)?
            } else {
                setup(world, view, yaw)?
            });
        }
        let Some(scene) = scene.as_ref() else {
            return Ok(());
        };
        if frame.input.pressed(Key::Space) {
            on = !on;
        }
        if frame.input.pressed(Key::Up) {
            thickness = (thickness * 1.4).min(6.0);
        }
        if frame.input.pressed(Key::Down) {
            thickness = (thickness / 1.4).max(0.1);
        }
        for (id, base) in &scene.fogs {
            if let Some(f) = world.local_fog_mut().get_mut(*id) {
                f.density = base.density * thickness;
                f.opacity = if on { 1.0 } else { 0.0 };
            }
        }

        // Cameras: a slow look round from where each view is best.
        let swing = (frame.time * 0.12).sin();
        match view {
            View::Mist | View::Night => {
                let eye = towards(yaw, -4.0, 2.0, 2.2);
                world.look_first_person(eye, yaw + 14.0 + 10.0 * swing, 4.0);
            }
            View::Hall => {
                world.look_first_person(scene.hall_eye, scene.hall_look + 6.0 * swing, 6.0);
            }
            // Four ways round, a second each in a verify run.
            View::Banks => {
                let turn = if engine::env::verify_run() {
                    (frame.time / 0.5).floor() * 90.0
                } else {
                    frame.time * 6.0
                };
                world.look_first_person((-25.0, 2.2, -70.0), turn - 30.0, -2.0);
            }
        }

        frame.ui.text(
            Anchor::TopLeft,
            if on {
                format!("Local fog x{thickness:.2}")
            } else {
                "Local fog off".to_string()
            },
        );
        frame.ui.text(
            Anchor::Bottom,
            "Space: fog on/off   Up/Down: thicker/thinner",
        );
        world.check(
            "every fog is in the world",
            world.local_fog().len() == if view == View::Banks { 1 } else { 3 },
        );
        world.check(
            "the hall's eye stands inside its dust",
            view == View::Banks || scene.fogs[1].1.contains(scene.hall_eye),
        );
        world.report("local_fogs", world.local_fog().len());
        Ok(())
    })
}
