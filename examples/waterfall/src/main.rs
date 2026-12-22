//! Waterfall studies. Keys 1–5 change view. WASD to fly, right mouse to look.
mod gorge;
use engine::flat;
use gorge::DISTANCE;

use engine::{parallel::Job, prelude::*};
use engine_waterfalls::WaterfallMaterial;

const VIEWS: [(&str, Key, Vec3, Vec3); 5] = [
    (
        "plunge",
        Key::Digit1,
        Vec3::new(7., 13., 69.),
        Vec3::new(0., 26., 6.),
    ),
    (
        "cascade",
        Key::Digit2,
        Vec3::new(-DISTANCE + 11., 22., 60.),
        Vec3::new(-DISTANCE, 10., 17.),
    ),
    (
        "wide",
        Key::Digit3,
        Vec3::new(DISTANCE + 8., 4., 47.),
        Vec3::new(DISTANCE + 1., 9., 7.),
    ),
    (
        "impact",
        Key::Digit4,
        Vec3::new(-16., 3., 34.),
        Vec3::new(0., 4., 14.),
    ),
    (
        "crest",
        Key::Digit5,
        Vec3::new(-14., 68., 22.),
        Vec3::new(0., 53., 5.),
    ),
];
fn camera(i: usize) -> FlyCamera {
    let (_, _, p, target) = VIEWS[i];
    let d = (target - p).normalize();
    FlyCamera::new(p, flat::yaw_of(d), d.y.asin().to_degrees()).with_speed(12.)
}

fn main() -> EngineResult<()> {
    let name = engine::env::text("WATERFALL_VIEW").unwrap_or_default();
    let hold = engine::env::number::<usize>("WATERFALL_HOLD")
        .unwrap_or(3)
        .max(1);
    let mut cam = camera(VIEWS.iter().position(|v| v.0 == name).unwrap_or(0));
    let mut job = Some(Job::start("waterfall gorge", gorge::build)?);
    let mut material = None;
    let mut shown = 0usize;
    let settings = Settings::default()
        .window(1440, 900)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("Waterfalls", settings, move |world, frame| {
        if frame.first {
            world.set_sky(Some(Sky::daylight()));
            world.set_sun((-0.74, 0.83, 0.52), 0.27);
            world.set_sun_color(Vec3::new(1.65, 1.52, 1.29));
            world.set_tone_map(ToneMap::Aces);
            world.set_haze(Some(
                Haze::new(rgb(165, 200, 215), 390.).thinning_above(0., 108.),
            ));
            world.set_camera_lens(60., 0.09);
            world.set_wind(0.58)?;
            material = Some(WaterfallMaterial::register(world)?);
            world.show_loading(LoadingScreen::new(|_, _| {}));
        }
        if let Some(worker) = &job {
            if let Some(data) = worker.poll() {
                data.map_err(std::io::Error::other)??
                    .install(world, material.as_ref().unwrap())?;
                job = None;
            }
        }
        if job.is_some() || !world.materials_ready() {
            return Ok(());
        }
        if world.loading_shown() {
            world.hide_loading(0.);
        }
        if name == "tour" {
            cam = camera((shown / hold).min(VIEWS.len() - 1));
            shown += 1;
        } else if let Some(i) = VIEWS.iter().position(|v| frame.input.pressed(v.1)) {
            cam = camera(i);
        }
        cam.update(world, frame);
        Ok(())
    })
}
