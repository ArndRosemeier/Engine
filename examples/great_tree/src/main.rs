//! Living supports at city scale. WASD to fly, right mouse to look.
//! GREAT_TREE_VIEW=grove|walk|roots|tour. The tour changes every three frames.
mod crossing;
mod gate;
mod grove;
mod valley;

use engine::{parallel::Job, prelude::*};

fn camera(view: &str) -> FlyCamera {
    let (eye, target) = match view {
        "grove" => (Vec3::new(-39., 78., -203.), Vec3::new(0., 80., 0.)),
        "walk" => (Vec3::new(-25., 51., 0.3), Vec3::new(26., 54., -3.)),
        "roots" => (Vec3::new(38., 6., -35.), Vec3::new(67., 18., 0.)),
        _ => (Vec3::new(-22., 53., -26.), Vec3::new(34., 56., -2.)),
    };
    let d = (target - eye).normalize();
    FlyCamera::new(eye, d.x.atan2(d.z).to_degrees(), d.y.asin().to_degrees()).with_speed(18.)
}

fn main() -> EngineResult<()> {
    let view = engine::env::text("GREAT_TREE_VIEW").unwrap_or_default();
    let mut cam = camera(&view);
    let mut build = Some(Job::start("grove", grove::prepare)?);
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
                result.map_err(std::io::Error::other)??.install(world)?;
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
            cam = camera(["grove", "balcony", "walk", "roots"][(shown / 3).min(3)]);
            shown += 1;
        }
        cam.update(world, frame);
        Ok(())
    })
}
