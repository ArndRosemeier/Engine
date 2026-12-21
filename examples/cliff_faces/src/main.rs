//! Gorge walls in beds and jointed blocks: rock on steep streamed ground.
//!
//! A generator that returns a [`CliffFace`] from `cliff_face` gets its
//! steep ground pushed out in rock courses near the camera, instead of a
//! smooth heightmap wall. `CLIFF_FACES=0` shows the plain walls to compare;
//! `CLIFF_VIEW=up` looks up a wall, `far` from further back. `CLIFF_GLOW=1`
//! paints the walls with basalt whose cracks glow with lava
//! ([`Glow`], `GroundLayers::with_glow`); `CLIFF_HOUR=19.5` sets the hour.
use engine::prelude::*;
use engine::rng::smoothstep;
use engine::stream::{StreamSettings, WorldGenerator, WorldStream};

/// A winding gorge 16 m wide cut 30 m into a plateau.
struct Gorge {
    noise: Noise,
    faces: bool,
    painted: bool,
}

impl Gorge {
    fn centre(&self, z: f32) -> f32 {
        (z * 0.02).sin() * 14.0 + self.noise.sample2(z * 0.01, 3.0) * 6.0
    }
}

impl WorldGenerator for Gorge {
    fn height(&self, x: f32, z: f32) -> f32 {
        let d = (x - self.centre(z)).abs();
        let wall = ((d - 8.0) / 12.0).clamp(0.0, 1.0);
        let wall = wall * wall * (3.0 - 2.0 * wall);
        30.0 * wall + self.noise.fbm2(x * 0.01, z * 0.01, 4, 2.0, 0.5) * 3.0
    }

    /// With `CLIFF_GLOW`: basalt on the walls (layer 0), scree on the floor
    /// and the plateau (layer 1).
    fn paint(&self, x: f32, z: f32) -> [f32; engine::ground_paint::MAX_GROUND_LAYERS] {
        let mut w = [0.0; engine::ground_paint::MAX_GROUND_LAYERS];
        if self.painted {
            let d = (x - self.centre(z)).abs();
            let wall = smoothstep(7.0, 10.0, d) * (1.0 - smoothstep(19.0, 22.0, d));
            w[0] = wall;
            w[1] = 1.0 - wall;
        }
        w
    }

    fn cliff_face(&self, _x: f32, _z: f32) -> Option<CliffFace> {
        self.faces.then(|| CliffFace::new(1.0).seed(7))
    }
}

fn main() -> EngineResult<()> {
    let faces = std::env::var("CLIFF_FACES").map_or(true, |v| v != "0");
    let view = std::env::var("CLIFF_VIEW").unwrap_or_default();
    let glow = std::env::var("CLIFF_GLOW").is_ok_and(|v| v != "0");
    let hour: f32 = std::env::var("CLIFF_HOUR")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15.5);
    let gorge = Gorge {
        noise: Noise::new(11),
        faces,
        painted: glow,
    };
    let settings = Settings::default()
        .window(1280, 720)
        .vsync(false)
        .quality(Quality::High);
    let mut eye = Vec3::ZERO;
    let mut back = Vec3::ZERO;
    Engine::run_with_settings("cliff faces", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(hour)));
            let generator = Gorge {
                noise: gorge.noise.clone(),
                faces: gorge.faces,
                painted: gorge.painted,
            };
            let x = generator.centre(0.0);
            eye = Vec3::new(x, generator.height(x, 0.0) + 1.7, 0.0);
            let bx = generator.centre(-50.0);
            back = Vec3::new(bx, generator.height(bx, -50.0) + 2.0, -50.0);
            let detail: f32 = std::env::var("CLIFF_DETAIL")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1.0);
            let layers = if glow {
                let basalt = (*texture_layer(NaturalLayer::Basalt)).clone();
                let scree = (*texture_layer(NaturalLayer::Scree)).clone();
                Some(GroundLayers::new(vec![basalt, scree])?.with_glow(0, Glow::lava())?)
            } else {
                None
            };
            world.set_stream(Some(
                WorldStream::new(generator, StreamSettings::default()).with_terrain(move |t| {
                    t.with_detail_distance(detail)
                        .expect("detail")
                        .with_ground_layers(layers.clone())
                }),
            ))?;
            world.prepare_stream(60.0);
        }
        let (at, yaw, pitch) = match view.as_str() {
            "up" => (eye + Vec3::new(-3.0, 0.0, 0.0), 75.0, 25.0),
            "far" => (back, 5.0, 6.0),
            _ => (eye, 8.0, 8.0),
        };
        world.look_first_person(at, yaw, pitch);
        world.report("cliff_faces", u32::from(faces));
        world.report("glow", u32::from(glow));
        Ok(())
    })
}
