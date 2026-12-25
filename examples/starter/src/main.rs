//! Starter template: copy this folder to begin a new project.
//!
//! A track along a wooded hillside over a lake, at the level Engine draws:
//! real air and clouds, painted ground with stones and leaves on it, long
//! grass, a crag of broken rock, old trees to the horizon. Two files, using
//! only `engine`: the light, the camera and the start are here, the land and
//! what stands on it are in `land.rs`.
//!
//! Controls: right mouse + move to look, WASD to fly, Space/E up, Ctrl/Q
//! down, Shift fast, Esc quits.
//!
//! `STARTER_VIEW=track|crag|lake|wood` starts at one of the views the scene
//! was checked from (docs/starter has their reference pictures), `all` shows
//! each for half a second,
//! `ENGINE_QUALITY=low|medium|high|ultra` picks a preset,
//! `ENGINE_TARGET_FPS=60` lets the engine trade detail for frame rate,
//! `ENGINE_SKY_HOUR=8.5` sets the time of day, `ENGINE_GRASS=0` hides the
//! grass (`0.5` halves its reach).
mod land;

use engine::prelude::*;
use engine::stream::{StreamSettings, WorldGenerator, WorldStream};
use land::{track_x, Land, Models, GRASS_M};

fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn number(name: &str) -> Option<f32> {
    setting(name).and_then(|v| v.parse().ok())
}

/// The light and the air. Most of the look is decided here: change it with a
/// reference picture beside you, not by feel.
fn light(world: &mut World, hour: f32) -> EngineResult<()> {
    let weather = SkyWeather {
        cover: 0.42,
        density: 0.55,
        ..SkyWeather::CLEAR
    };
    world.set_physical_sky(Some(PhysicalSky::at_hour(hour).with_weather(weather)));
    world.set_atmosphere(Some(Atmosphere::earth().haze(9.0).distance_scale(8.0)))?;
    world.set_volumetric_clouds(Some(VolumetricClouds::cumulus()))?;
    world.set_eye_adaptation(Some(EyeAdaptation::default()));
    world.set_light_shafts(1.0)?;
    world.set_ambient_occlusion(Some(AmbientOcclusion::new(1.5, 1.6)?));
    world.set_weathering(Weathering::new(0.6, 0.7)?.edge_width(0.05)?);
    world.set_color_grade(ColorGrade {
        exposure: 1.0,
        contrast: 1.15,
        temperature: 0.1,
        vignette: 0.15,
        ..ColorGrade::NEUTRAL
    })
}

const VIEWS: [&str; 4] = ["track", "crag", "lake", "wood"];

/// Where a view stands (y: metres above the ground), its yaw and its pitch.
fn view(name: &str) -> (Vec3, f32, f32) {
    let on_track = |z: f32, up: f32| Vec3::new(track_x(z), up, z);
    match name {
        "crag" => (on_track(30.0, 1.8), 35.0, 4.0),
        "lake" => (on_track(90.0, 3.0) - Vec3::X * 30.0, -50.0, -10.0),
        "wood" => (on_track(110.0, 1.8) + Vec3::X * 32.0, 20.0, -4.0),
        _ => (on_track(0.0, 2.6), 0.0, -6.0),
    }
}

fn main() -> EngineResult<()> {
    let quality = setting("ENGINE_QUALITY")
        .and_then(|q| Quality::from_name(&q))
        .unwrap_or(Quality::High);
    let target_fps = number("ENGINE_TARGET_FPS");
    let hour = number("ENGINE_SKY_HOUR").unwrap_or(16.5);
    let grass = number("ENGINE_GRASS");
    let shown = setting("STARTER_VIEW").unwrap_or_default();
    let (mut start, yaw, pitch) = view(&shown);
    let mut camera: Option<FlyCamera> = None;

    // Uncapped so the title bar shows the real frame rate.
    let settings = Settings::default().vsync(false).quality(quality);
    Engine::run_with_settings("starter", settings, move |world, frame| {
        if frame.first {
            if let Some(grass) = grass {
                world.set_grass_scale(grass)?;
            }
            world.set_target_fps(target_fps)?;
            world.set_view_distance(6000.0)?;
            light(world, hour)?;
            let land = Land {
                noise: Noise::new(4),
                models: Models::build(world)?,
            };
            start.y += land.height(start.x, start.z);
            let layers = land::layers()?;
            world.set_stream(Some(
                WorldStream::new(land, StreamSettings::default()).with_terrain(move |t| {
                    t.with_ground_layers(Some(layers.clone()))
                        .with_dry_ground(rgb(150, 134, 84))
                        .with_flowers(0.12)
                        .with_grass(Some(Grass {
                            height: 0.32,
                            density: 4.0,
                            distance: GRASS_M,
                        }))
                }),
            ))?;
            // The ground under the camera first, so nothing starts in the void.
            world.look_first_person(start, yaw, pitch);
            world.prepare_stream(60.0);
        }
        let camera =
            camera.get_or_insert_with(|| FlyCamera::new(start, yaw, pitch).with_speed(8.0));
        let floor = |x: f32, z: f32| world.stream().map_or(0.0, |s| s.height_at(x, z));
        let floor = floor(camera.position.x, camera.position.z);
        camera.update_above(world, frame, |_, _| floor);
        if shown == "all" {
            let (at, yaw, pitch) = view(VIEWS[(frame.time * 2.0) as usize % VIEWS.len()]);
            let ground = world.stream().map_or(0.0, |s| s.height_at(at.x, at.z));
            world.look_first_person(at + Vec3::Y * ground, yaw, pitch);
        }

        let (solids, _) = world.solid_count();
        world.report("solids", solids);
        world.check("the wood stands", frame.time < 3.0 || solids > 100);
        Ok(())
    })
}
