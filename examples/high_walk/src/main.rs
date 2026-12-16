//! Two paths above one another. Fly with WASD and the right mouse button.
//! HIGH_WALK_VIEW=deck starts at the top. The default shows the crossing.
mod span;

use engine::{parallel::Job, prelude::*};

fn install(world: &mut World, span: span::Bridge) -> EngineResult<()> {
    let span::Bridge {
        deck,
        frame,
        floors,
    } = span;
    let high = floors.height_at(0., 3., 6., 8.);
    let low = floors.height_at(0., 3., -1., 1.);
    world.check("upper deck", high.is_some_and(|y| (y - 7.).abs() < 0.001));
    world.check("lower road", low.is_some_and(|y| y.abs() < 0.001));
    for part in [deck, frame] {
        let id = world.spawn_prepared(part);
        world.add_body(id, Body::fixed())?;
    }
    world.spawn(Shape::box_at(
        (0., -0.65, 0.),
        (200., 1., 200.),
        rgb(84, 105, 93),
    )?);
    Ok(())
}

fn main() -> EngineResult<()> {
    let mut camera = match engine::env::text("HIGH_WALK_VIEW").as_deref() {
        Some("deck") => FlyCamera::new((-15., 7., 0.35), 72., -4.),
        _ => FlyCamera::new((-12., 6.5, -21.), 26., -5.),
    };
    let mut job = Some(Job::start("bridge", span::build)?);
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("High walk", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(15.5)));
        }
        if let Some(worker) = &job {
            if let Some(result) = worker.poll() {
                install(world, result.map_err(std::io::Error::other)??)?;
                job = None;
                if world.loading_shown() {
                    world.hide_loading(0.);
                }
            } else if frame.first {
                world.show_loading(LoadingScreen::new(|_, _| {}));
            }
        }
        camera.update(world, frame);
        Ok(())
    })
}
