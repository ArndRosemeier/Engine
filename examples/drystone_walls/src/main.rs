//! Dry-stone walls built stone by stone: courses, coping, three details.
//!
//! A field wall runs across a meadow in 2.5 m sections, three seeds and
//! two heights, placed with `set_lod_places`; a second run steps down a
//! slope. The near sections are every stone rounded, farther ones boxes,
//! far away a block. Lichen and moss come from `Growth`.
//!
//! `ENGINE_WALL_VIEW=far` looks along the wall from 60 m; `ENGINE_WALL_BARE=1`
//! leaves the stones clean.

use engine::flat;
use engine::prelude::*;

#[derive(Default)]
struct Scene {
    t: f32,
}

fn main() -> EngineResult<()> {
    let far = std::env::var("ENGINE_WALL_VIEW").is_ok_and(|v| v == "far");
    let bare = std::env::var_os("ENGINE_WALL_BARE").is_some();
    let mut scene = Scene::default();
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("drystone walls", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(10.5)));
            let ground = world.spawn(Shape::box_at(
                (0.0, 0.0, 0.0),
                (400.0, 0.2, 400.0),
                rgb(92, 112, 60),
            )?);
            world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;
            world.add_body(
                ground,
                Body::fixed().shape(BodyShape::Box(Vec3::new(200.0, 0.1, 200.0))),
            )?;

            // Three seeds at two heights; build them on every core.
            let specs: Vec<(WallSpec, u32)> = [1.15f32, 1.6]
                .iter()
                .flat_map(|&h| (0..3u32).map(move |s| (WallSpec::default().height(h), s)))
                .collect();
            let models = build_all(&specs, |(spec, seed)| drystone_wall(spec, *seed))?;
            let mut ids = vec![];
            let mut stones = 0;
            for mut m in models {
                stones += m.stones;
                if !bare {
                    for level in m.levels_mut() {
                        level.set_growth(Growth {
                            moss: 0.3,
                            lichen: 0.7,
                            stains: 0.3,
                        })?;
                    }
                }
                ids.push(world.spawn_lod(m.lod_levels())?);
            }
            world.report("stones in six sections", stones);

            // A straight run along x, low sections; a stepped run of tall ones.
            let mut places: Vec<Vec<Place>> = vec![vec![]; ids.len()];
            for i in 0..60 {
                let x = -75.0 + i as f32 * 2.5;
                places[i % 3].push(Place::new(x, 0.0, 0.0));
            }
            for i in 0..16 {
                let z = 4.0 + i as f32 * 2.45;
                let p = Place::new(-6.0, -0.4 + (i % 4) as f32 * 0.12, z).with_yaw_deg(90.0);
                places[3 + i % 3].push(p);
            }
            for (id, p) in ids.iter().zip(&places) {
                world.set_lod_places(*id, p)?;
            }
        }
        scene.t += frame.dt;
        let (eye, at) = if far {
            (Vec3::new(-60.0, 3.0, 8.0), Vec3::new(10.0, 0.5, 0.0))
        } else {
            (
                Vec3::new(-1.6 + 0.2 * (scene.t * 0.2).sin(), 1.55, 3.4),
                Vec3::new(-4.0, 0.7, 0.0),
            )
        };
        let d = (at - eye).normalize();
        let yaw = flat::yaw_of(d);
        let pitch = d.y.asin().to_degrees();
        world.look_first_person(eye, yaw, pitch);
        world.check("camera above the ground", eye.y > 0.5);
        Ok(())
    })
}
