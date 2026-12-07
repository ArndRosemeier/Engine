//! Clouds that cover the sun: fair-weather cumulus drift over rolling
//! downs, their shadows sliding over the hills, the sun's light and the
//! shadows of towers going faint and soft under thin cloud, and rays fanning
//! from the gaps through the hazy air.
//!
//! The clouds are `VolumetricClouds` on the physical sky and the atmosphere;
//! their shadows come with them (`VolumetricClouds::shadows`, 1 by default).
//! `CLOUDS_VIEW` picks the camera: `sun` (default) looks into the low sun
//! over the hills, `land` looks away from it across the downs, `air` looks
//! down on the land from 900 m. `CLOUDS_HOUR` sets the time (16.4),
//! `CLOUDS_COVER` the cover (0.55) and `CLOUDS_SPEED` how fast they drift
//! (1 = a 6 m/s wind). Compare with `ENGINE_CLOUD_SHADOWS=0`.
use engine::prelude::*;

fn setting<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn rules() -> TerrainRules {
    TerrainRules {
        base_height: 0.0,
        hill_height: 28.0,
        hill_scale: 0.0035,
        lake_threshold: 2.0,
        water_level: -50.0,
        ..demo_terrain_rules()
    }
}

/// A small deterministic random sequence.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32) / (1u64 << 31) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

fn main() -> EngineResult<()> {
    let ground = HeightField::new(rules());
    let hour: f32 = setting("CLOUDS_HOUR", 16.4);
    let cover: f32 = setting("CLOUDS_COVER", 0.55);
    let speed: f32 = setting("CLOUDS_SPEED", 1.0);
    let view: String = setting("CLOUDS_VIEW", "sun".to_string());
    // Eye height above the ground, yaw (0 faces +Z, the sun sets towards
    // -X) and pitch for each view.
    let (lift, yaw, pitch) = match view.as_str() {
        "land" => (30.0, 90.0, -6.0),
        "air" => (250.0, 60.0, -22.0),
        _ => (6.0, -90.0, 6.0),
    };
    let eye = Vec3::new(0.0, ground.height_at(0.0, 0.0) + lift, 0.0);
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("cloud shadows", settings, move |world, frame| {
        if frame.first {
            let weather = SkyWeather {
                cover,
                density: 0.55,
                ..SkyWeather::CLEAR
            };
            let mut sky = PhysicalSky::at_hour(hour).with_weather(weather);
            sky.cloud_speed = speed;
            world.set_physical_sky(Some(sky));
            world.set_atmosphere(Some(
                Atmosphere::earth()
                    .haze(10.0)
                    .haze_height(2500.0)
                    .distance_scale(4.0),
            ))?;
            world.set_volumetric_clouds(Some(VolumetricClouds::cumulus().bottom(1400.0)))?;
            world.set_proc_terrain(ProcTerrain::gpu_clipmap(rules(), ClipmapConfig::default()));
            // Watchtowers and standing stones on the downs: their shadows
            // show what a cloud does to the sun's.
            let stone = rgb(176, 168, 150);
            let mut rng = Rng(7);
            for i in 0..40 {
                let a = i as f32 * 2.4;
                let r = 40.0 + i as f32 * 28.0;
                let (x, z) = (a.cos() * r, a.sin() * r);
                let y = ground.height_at(x, z);
                let tall = rng.range(6.0, 22.0);
                world.spawn(Shape::box_at(
                    (x, y + tall * 0.5 - 0.5, z),
                    (4.0, tall, 4.0),
                    stone,
                )?);
            }
            for _ in 0..300 {
                let (x, z) = (rng.range(-900.0, 900.0), rng.range(-900.0, 900.0));
                let s = rng.range(0.8, 2.4);
                world.spawn(Shape::ball(
                    Vec3::new(x, ground.height_at(x, z) + s * 0.4, z),
                    s,
                    rgb(70, 96, 52),
                )?);
            }
        }
        world.look_first_person(eye, yaw, pitch);
        world.set_proc_focus(eye);
        world.check(
            "the clouds cast shadows",
            world.volumetric_clouds().is_some_and(|c| c.shadows > 0.0),
        );
        world.report("hour", hour);
        world.report("cover", cover);
        Ok(())
    })
}
