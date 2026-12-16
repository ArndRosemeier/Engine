//! Explore a crystal city in fourteen great trees. WASD to move, right mouse to look.
//! F to walk or fly, 1–7 for viewpoints. GREAT_TREE_VIEW=tour for verification.
mod city;
mod crossing;
mod gardens;
mod gate;
mod grove;
mod life;
mod pavilion;
mod resident;
mod spire;
mod terrace;
mod valley;

use engine::{architecture::FloorIndex, parallel::Job, prelude::*};

const VIEWS: [(&str, Key); 7] = [
    ("grove", Key::Digit1),
    ("balcony", Key::Digit2),
    ("court", Key::Digit3),
    ("walk", Key::Digit4),
    ("market", Key::Digit5),
    ("high", Key::Digit6),
    ("arcade", Key::Digit7),
];

fn camera(view: &str) -> FlyCamera {
    let (eye, target) = match view {
        "grove" => (Vec3::new(-79., 131., -255.), Vec3::new(15., 78., 125.)),
        "court" => (Vec3::new(48., 79., 29.), Vec3::new(-14., 95., 136.)),
        "high" => (Vec3::new(7., 192., 25.), Vec3::new(-22., 63., 149.)),
        "arcade" => (Vec3::new(-20., 73., 206.), Vec3::new(6., 76., 98.)),
        "walk" => (Vec3::new(0., 53.8, -3.3), Vec3::new(43., 53., -1.)),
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
    let mut cam = camera(&view);
    let mut build = Some(Job::start("grove", grove::prepare)?);
    let mut floor = None;
    let mut walking = matches!(view.as_str(), "walk" | "market");
    let mut shown = 0usize;
    let settings = Settings::default()
        .window(1440, 900)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("Great trees", settings, move |world, frame| {
        if frame.first {
            world.set_tone_map(ToneMap::Aces);
            world.set_sky(Some(Sky::daylight()));
            world.set_sun((-0.2, 0.35, -0.96), 0.39);
            world.set_sun_color(Vec3::new(1.95, 1.61, 1.08));
            world.set_haze(Some(
                Haze::new(rgb(164, 196, 228), 713.).thinning_above(0., 150.),
            ));
            world.set_camera_lens(55., 0.09);
            world.set_wind(0.35)?;
        }
        if let Some(worker) = &build {
            if let Some(result) = worker.poll() {
                floor = Some(result.map_err(std::io::Error::other)??.install(world)?);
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
        if view == "tour" {
            cam = camera(VIEWS[(shown / 3).min(VIEWS.len() - 1)].0);
            shown += 1;
        } else if let Some(&(name, _)) = VIEWS.iter().find(|(_, key)| frame.input.pressed(*key)) {
            cam = camera(name);
            walking = matches!(name, "walk" | "market");
        }
        if frame.input.pressed(Key::F) {
            walking = !walking;
            if walking {
                cam = camera("walk");
            }
        }
        if let Some(deck) = floor.as_ref().filter(|_| walking) {
            cam.speed = 3.6;
            cam.fast = 2.;
            walk(world, &mut cam, frame, deck);
        } else {
            cam.speed = 18.;
            cam.fast = 5.;
            cam.update(world, frame);
        }
        Ok(())
    })
}
