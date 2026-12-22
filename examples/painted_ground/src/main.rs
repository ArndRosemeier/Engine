//! Ground painted with texture sets: a cobbled market, a gravel road, wild
//! grass, earth and a banded cutting, on streamed land with no grass blades
//! on it, so the paint itself is seen.
//!
//! The paint round the camera is kept in video memory instead of being
//! worked out for every pixel of every frame (`World::set_ground_store`):
//! `PAINTED_STORE=0` works it out, to compare. `PAINTED_VIEW` picks a view:
//! `player` (default, behind a walker), `eye`, `ahead` (flat over the
//! fields), `high`, `cutting`; `PAINTED_WALK=6` moves on along the road at that many
//! metres a second.
use engine::ground_paint::{Strata, Tiling, MAX_GROUND_LAYERS};
use engine::prelude::*;
use engine::rng::smoothstep;
use engine::stream::{StreamSettings, WorldGenerator, WorldStream};

const GRASS: usize = 0;
const EARTH: usize = 1;
const GRAVEL: usize = 2;
const COBBLES: usize = 3;
const ROCK: usize = 4;

/// Rolling land with a road through a market and into a cutting.
#[derive(Clone)]
struct Land {
    noise: Noise,
}

impl Land {
    fn road(&self, z: f32) -> f32 {
        (z * 0.021).sin() * 11.0
    }
}

impl WorldGenerator for Land {
    fn height(&self, x: f32, z: f32) -> f32 {
        let hills = self.noise.fbm2(x * 0.006, z * 0.006, 4, 2.0, 0.5) * 14.0 + 30.0;
        // Level round the market and along the road.
        let market = Vec2::new(x, z).length();
        let from_road = (x - self.road(z)).abs();
        let level = (1.0 - smoothstep(26.0, 70.0, market))
            .max(1.0 - smoothstep(6.0, 30.0, from_road));
        let base = self.noise.fbm2(0.0, z * 0.006, 4, 2.0, 0.5) * 6.0 + 30.0;
        // The cutting: a bank beside the road beyond the market.
        let bank = smoothstep(60.0, 90.0, z) * (1.0 - smoothstep(150.0, 180.0, z));
        let cut = smoothstep(7.0, 10.0, x - self.road(z)) * bank * 8.0;
        hills + (base - hills) * level + cut
    }

    fn paint(&self, x: f32, z: f32) -> [f32; MAX_GROUND_LAYERS] {
        let mut w = [0.0; MAX_GROUND_LAYERS];
        let patches = smoothstep(-0.1, 0.35, self.noise.fbm2(x * 0.05, z * 0.05, 3, 2.0, 0.5));
        let market = 1.0 - smoothstep(15.0, 19.0, Vec2::new(x, z).length());
        let road = 1.0 - smoothstep(2.2, 3.4, (x - self.road(z)).abs());
        let slope = (self.height(x + 0.5, z) - self.height(x - 0.5, z)).abs();
        let rock = smoothstep(0.5, 0.9, slope);
        w[COBBLES] = market;
        w[GRAVEL] = (1.0 - market) * road;
        let rest = (1.0 - market) * (1.0 - road);
        w[ROCK] = rest * rock;
        w[EARTH] = rest * (1.0 - rock) * patches * 0.8;
        w[GRASS] = rest * (1.0 - rock) * (1.0 - patches * 0.8);
        w
    }
}

fn layers() -> EngineResult<GroundLayers> {
    let beds = Strata::new(
        [
            rgb(168, 150, 122),
            rgb(136, 116, 92),
            rgb(186, 170, 140),
            rgb(112, 98, 84),
        ],
        0.9,
    );
    GroundLayers::new(vec![
        (*texture_layer(NaturalLayer::WildGrass)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
        (*texture_layer(GroundLayer::GravelPath)).clone(),
        (*texture_layer(MedievalLayer::Flagstone)).clone(),
        (*texture_layer(NaturalLayer::Scree)).clone(),
    ])?
    .with_tiling(COBBLES, Tiling::Plain)?
    .with_joints(COBBLES, 0.6)?
    .with_strata(ROCK, beds)
}

fn main() -> EngineResult<()> {
    let text = |name: &str| std::env::var(name).unwrap_or_default();
    let view = text("PAINTED_VIEW");
    let store = text("PAINTED_STORE") != "0";
    let speed: f32 = text("PAINTED_WALK").parse().unwrap_or(0.0);
    let land = Land {
        noise: Noise::new(5),
    };
    let settings = Settings::default()
        .window(1280, 720)
        .vsync(false)
        .quality(Quality::High)
        .ground_store(store);
    Engine::run_with_settings("painted ground", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(10.5)));
            let layers = layers()?;
            world.set_stream(Some(
                WorldStream::new(land.clone(), StreamSettings::default())
                    .with_terrain(move |t| t.with_ground_layers(Some(layers.clone()))),
            ))?;
            world.prepare_stream(60.0);
            // Something with a shadow and a known size on the market.
            let post = world.spawn(Shape::box_at(
                (0.0, 0.9, 0.0),
                (0.5, 1.8, 0.4),
                rgb(150, 70, 50),
            )?);
            world.set_place(post, Place::new(1.5, land.height(1.5, 3.0), 3.0))?;
        }
        let (z, up, yaw, pitch) = match view.as_str() {
            "eye" => (-14.0, 1.7, 0.0, -12.0),
            "ahead" => (24.0, 1.7, 40.0, -4.0),
            "high" => (-40.0, 22.0, 5.0, -24.0),
            "cutting" => (74.0, 1.7, 55.0, 0.0),
            _ => (-8.0, 3.4, 6.0, -20.0),
        };
        let z = z + speed * frame.time;
        let x = land.road(z);
        world.look_first_person(Vec3::new(x, land.height(x, z) + up, z), yaw, pitch);
        world.report("ground_store", world.ground_store());
        world.report("stream_ready", world.stream().is_some_and(|s| s.is_ready()));
        Ok(())
    })
}
