//! Explore a crystal city in fourteen great trees. WASD to move, right mouse to look.
//! F to walk or fly, 0–9 for viewpoints. GREAT_TREE_VIEW=tour for verification.
mod city;
mod crossing;
mod gardens;
mod gate;
mod grove;
mod life;
mod light;
mod pavilion;
mod resident;
mod river;
mod spire;
mod terrace;
mod valley;

use engine::{architecture::FloorIndex, parallel::Job, prelude::*};

const VIEWS: [(&str, Key); 10] = [
    ("grove", Key::Digit1),
    ("balcony", Key::Digit2),
    ("court", Key::Digit3),
    ("walk", Key::Digit4),
    ("market", Key::Digit5),
    ("high", Key::Digit6),
    ("arcade", Key::Digit7),
    ("falls", Key::Digit8),
    ("cascade", Key::Digit9),
    ("overlook", Key::Digit0),
];

fn camera(view: &str, bridge: crossing::Crossing) -> FlyCamera {
    let (eye, target) = match view {
        "falls" => (Vec3::new(-4., -38., -11.), Vec3::new(12., -30., 65.)),
        "cascade" => (Vec3::new(-8., 5., 120.), Vec3::new(-11., -4., 176.)),
        "overlook" => (bridge.overlook, Vec3::new(-8., -3., 168.)),
        "gorge" => (Vec3::new(-7., 13., -93.), Vec3::new(8., 15., 65.)),
        "grove" => (Vec3::new(-79., 131., -255.), Vec3::new(15., 78., 125.)),
        "court" => (Vec3::new(48., 79., 29.), Vec3::new(-14., 95., 136.)),
        "high" => (Vec3::new(7., 192., 25.), Vec3::new(-22., 63., 149.)),
        "arcade" => (Vec3::new(-20., 73., 206.), Vec3::new(6., 76., 98.)),
        "walk" => (bridge.middle, Vec3::new(43., 53., -1.)),
        "roots" => (Vec3::new(38., 6., -35.), Vec3::new(67., 18., 0.)),
        "market" => (Vec3::new(43., 51., -5.), Vec3::new(57., 53., -24.)),
        _ => (Vec3::new(-15., 65., -59.), Vec3::new(21., 68., 72.)),
    };
    let d = (target - eye).normalize();
    FlyCamera::new(eye, d.x.atan2(d.z).to_degrees(), d.y.asin().to_degrees()).with_speed(18.)
}

fn walk(world: &mut World, cam: &mut FlyCamera, frame: &Frame, floor: &FloorIndex) {
    let eye = Vec3::Y * 1.72;
    let from = cam.position - eye;
    cam.update(world, frame);
    let next = world.slide(from, cam.position.with_y(from.y), 0.30);
    let feet = floor
        .height_at(next.x, next.z, from.y - 1., from.y + 1.)
        .map_or(from, |h| next.with_y(h));
    cam.position = feet + eye;
    world.look_first_person(cam.position, cam.yaw_deg, cam.pitch_deg);
}

fn main() -> EngineResult<()> {
    let view = engine::env::text("GREAT_TREE_VIEW").unwrap_or_default();
    let hold = engine::env::number::<usize>("GREAT_TREE_HOLD")
        .unwrap_or(3)
        .max(1);
    let on_foot = |name: &str| matches!(name, "walk" | "market" | "overlook");
    let mut build = Some(Job::start("grove", grove::prepare)?);
    let mut loaded = None;
    let mut walking = on_foot(&view);
    let mut shown = 0usize;
    let settings = Settings::default()
        .window(1440, 900)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("Great trees", settings, move |world, frame| {
        if frame.first {
            light::install(world)?;
            world.set_camera_lens(55., 0.09);
            world.set_wind(0.35)?;
        }
        if let Some(worker) = &build {
            if let Some(result) = worker.poll() {
                let grove = result.map_err(std::io::Error::other)??;
                let bridge = grove.crossing();
                loaded = Some((grove.install(world)?, bridge, camera(&view, bridge)));
                build = None;
            } else {
                if frame.first {
                    world.show_loading(LoadingScreen::new(|_, _| {}));
                }
                return Ok(());
            }
        }
        if !world.materials_ready() {
            if !world.loading_shown() {
                world.show_loading(LoadingScreen::new(|_, _| {}));
            }
            return Ok(());
        }
        if world.loading_shown() {
            world.hide_loading(0.);
        }
        let (floor, bridge, cam) = loaded.as_mut().expect("grove installed");
        let shot = match view.as_str() {
            "river" => {
                let scenes = ["gorge", "falls", "cascade", "overlook", "balcony", "grove"];
                Some(scenes[(shown / hold).min(scenes.len() - 1)])
            }
            "tour" => Some(VIEWS[(shown / hold).min(VIEWS.len() - 1)].0),
            _ => VIEWS
                .iter()
                .find(|(_, key)| frame.input.pressed(*key))
                .map(|v| v.0),
        };
        if let Some(name) = shot {
            *cam = camera(name, *bridge);
            walking = on_foot(name);
            shown += 1;
        }
        if frame.input.pressed(Key::F) {
            walking = !walking;
            if walking {
                *cam = camera("walk", *bridge);
            }
        }
        if walking {
            cam.speed = 3.6;
            cam.fast = 2.;
            walk(world, cam, frame, floor);
        } else {
            cam.speed = 18.;
            cam.fast = 5.;
            cam.update(world, frame);
        }
        Ok(())
    })
}
