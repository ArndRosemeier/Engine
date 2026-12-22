//! Light shafts: a low evening sun through a misty spruce wood and the
//! windows of a ruined wall. The air is murky with fog, so the sun lights
//! it, and the trunks, crowns and the wall cast their shadows through it:
//! beams between the trees and out of each window, brightest looking
//! towards the sun. The camera turns slowly from the sun to the side.
//!
//! Controls: Space turns the shafts on and off, Up/Down make them stronger
//! or weaker. `ENGINE_SHAFTS=<strength>` starts with another strength
//! (0 off).
use engine::flat;
use engine::prelude::*;

/// The middle of the court the beams fall into; the camera stands off to
/// one side of it, so the beams cross the view.
const COURT: Vec3 = Vec3::new(0.0, 0.0, 0.0);

/// The sun's compass direction as a yaw (0 faces +Z, 90 faces +X).
fn sun_yaw(sky: &PhysicalSky) -> f32 {
    let sun = sky.sun();
    flat::yaw_of(sun)
}

/// A point `ahead` metres towards `yaw` and `side` metres to its right.
fn towards(yaw: f32, ahead: f32, side: f32) -> Vec3 {
    let r = yaw.to_radians();
    let forward = Vec3::new(r.sin(), 0.0, r.cos());
    let right = Vec3::new(r.cos(), 0.0, -r.sin());
    COURT + forward * ahead + right * side
}

fn setup(world: &mut World, sky: PhysicalSky, strength: f32) -> EngineResult<()> {
    world.set_physical_sky(Some(sky));
    world.set_light_shafts(strength)?;
    let ground = world.spawn(Shape::box_at(
        (0.0, 0.0, 0.0),
        (300.0, 0.2, 300.0),
        rgb(84, 100, 62),
    )?);
    world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;
    // A wall with three tall windows between the camera and the low sun.
    let yaw = sun_yaw(&sky);
    let stone = rgb(150, 140, 125);
    let ahead = 14.0;
    let yaw_wall = yaw - 70.0;
    for (side, width) in [(-9.0, 4.0), (-3.5, 3.0), (2.0, 3.0), (7.5, 4.0)] {
        let pier = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (width, 8.0, 1.2), stone)?);
        let at = towards(yaw_wall, ahead, side);
        world.set_place(pier, Place::new(at.x, 4.0, at.z).with_yaw_deg(yaw_wall))?;
    }
    for (y, height) in [(9.0, 2.0), (1.25, 2.5)] {
        let beam = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (22.0, height, 1.2), stone)?);
        let at = towards(yaw_wall, ahead, -0.75);
        world.set_place(beam, Place::new(at.x, y, at.z).with_yaw_deg(yaw_wall))?;
    }
    // A spruce and fir wood off to the right of the sun, which the sun
    // shines through when the camera turns that way.
    let kinds = [
        (TreeSpecies::Spruce, 0u32),
        (TreeSpecies::Fir, 0),
        (TreeSpecies::Spruce, 1),
    ];
    let trees = build_all(&kinds, |&(species, k)| tree_model(species, k))?;
    for (k, tree) in trees.iter().enumerate() {
        let places: Vec<Place> = (0..14)
            .map(|i| {
                let j = i * 3 + k;
                let ahead = 20.0 + (j / 7) as f32 * 7.0 + ((j * 7) % 3) as f32 * 1.5;
                let side = -16.0 + (j % 7) as f32 * 5.0 + ((j * 13) % 5) as f32 * 0.8;
                let at = towards(yaw, ahead, side);
                Place::new(at.x, 0.0, at.z)
                    .with_yaw_deg(j as f32 * 41.0)
                    .with_scale(0.6 + 0.05 * (j % 4) as f32)
            })
            .collect();
        world.spawn_lod_at(tree.lod_levels(), &places)?;
    }
    Ok(())
}

fn main() -> EngineResult<()> {
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    let mut strength: f32 = std::env::var("ENGINE_SHAFTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10.0);
    let mut on = strength > 0.0;
    // Late afternoon with some fog: the sun stands low.
    let weather = SkyWeather {
        fog: 0.6,
        ..SkyWeather::CLEAR
    };
    let sky = PhysicalSky::at_hour(17.4).with_weather(weather);
    Engine::run_with_settings("light shafts", settings, move |world, frame| {
        if frame.first {
            setup(world, sky, strength)?;
        }
        if frame.input.pressed(Key::Space) {
            on = !on;
        }
        if frame.input.pressed(Key::Up) {
            strength = (strength * 1.5).clamp(0.5, 50.0);
        }
        if frame.input.pressed(Key::Down) {
            strength = (strength / 1.5).max(0.5);
        }
        world.set_light_shafts(if on { strength } else { 0.0 })?;

        // Look towards the low sun through the windows, then swing to the
        // wood with the sun to the left, and back.
        let sun = sun_yaw(&sky);
        let eye = COURT + Vec3::Y * 1.7;
        let swing = 0.5 - 0.5 * (frame.time * 0.6).cos();
        let yaw = sun + 10.0 - 70.0 * swing;
        world.look_first_person(eye, yaw, 10.0);

        let label = if on {
            format!("Light shafts {strength:.1}")
        } else {
            "Light shafts off".to_string()
        };
        frame.ui.text(Anchor::TopLeft, label);
        frame.ui.text(
            Anchor::Bottom,
            "Space: shafts on/off   Up/Down: stronger/weaker",
        );
        world.check(
            "the shafts setting is what the example asked for",
            world.light_shafts() == if on { strength } else { 0.0 },
        );
        world.report("shaft_scatter", world.shaft_scatter());
        Ok(())
    })
}
