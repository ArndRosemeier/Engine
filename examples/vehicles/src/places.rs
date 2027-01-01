//! Where one drives: hills, a whole moon without air, and a tiny moon that turns.
use engine::glam::DVec3;
use engine::globe::{AirlessGlobe, Chart, Globe, GlobeGenerator, GlobeGround};
use engine::ground_paint::MAX_GROUND_LAYERS;
use engine::prelude::*;
use engine::rng::{smoothstep, SplitMix64};
use engine::stream::{StreamSettings, Tile, WorldGenerator, WorldStream};

/// Rough open hills with a stony track through them.
struct Hills {
    noise: Noise,
    trees: Vec<(LodId, f32)>,
    rocks: Vec<LodId>,
}

/// The track's middle at `z`.
pub fn track(z: f32) -> f32 {
    (z / 47.0).sin() * 16.0 + (z / 19.0).sin() * 3.0
}

impl Hills {
    fn n(&self, x: f32, z: f32, size_m: f32) -> f32 {
        self.noise.fbm2(x / size_m, z / size_m, 4, 2.0, 0.5)
    }
    fn worn(&self, x: f32, z: f32) -> f32 {
        let way = (x - track(z)).abs() + self.n(x, z, 6.0) * 3.0;
        (1.0 - smoothstep(2.2, 4.5, way)).max(smoothstep(0.1, 0.35, self.n(x + 500.0, z, 16.0)))
    }
    fn wood(&self, x: f32, z: f32) -> f32 {
        smoothstep(0.05, 0.25, self.n(x, z, 120.0)) * smoothstep(12.0, 30.0, (x - track(z)).abs())
    }
}

impl WorldGenerator for Hills {
    fn height(&self, x: f32, z: f32) -> f32 {
        let far = smoothstep(200.0, 900.0, x.hypot(z)) * 150.0;
        // Across the track the ground is level, as feet and wheels wear it.
        let off = x - track(z);
        let level = track(z) + off * smoothstep(3.0, 22.0, off.abs());
        let hills = self.n(level, z, 110.0) * 10.0 + (self.n(x, z, 700.0) + 0.3) * far;
        // Ruts and lumps a wheel feels.
        hills + self.n(x, z, 4.0) * 0.35 * (0.4 + 0.6 * self.worn(x, z))
    }
    fn paint(&self, x: f32, z: f32) -> [f32; MAX_GROUND_LAYERS] {
        let mut w = [0.0; MAX_GROUND_LAYERS];
        let (wood, worn) = (self.wood(x, z), self.worn(x, z));
        w[2] = wood * (1.0 - worn);
        w[1] = worn;
        w[0] = (1.0 - wood) * (1.0 - worn);
        w
    }
    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        let green = 0.85 * (1.0 - self.worn(x, z));
        Some(GroundCover {
            green,
            snow_line: 1.0e4,
            soil: 0.6,
        })
    }
    fn wild(&self, x: f32, z: f32) -> f32 {
        smoothstep(-0.2, 0.3, self.n(x, z - 500.0, 30.0)) * (1.0 - self.worn(x, z)) * 0.7
    }
    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        let (min, max) = (tile.min(), tile.max());
        let scatter = |salt: u32| {
            Scatter::new(tile.seed() ^ salt)
                .rect(min.x, min.y, max.x, max.y)
                .scale_range(0.35, 1.1)
                .on_ground(|x, z| self.height(x, z) - 0.2)
        };
        let trees = scatter(1)
            .spacing(8.0)
            .only_where(|x, z| self.wood(x, z) > 0.4)
            .places()?;
        // Beside the track, so that one can drive along it.
        let stony = |x: f32, z: f32| self.worn(x, z) > 0.4 && (x - track(z)).abs() > 4.5;
        let rocks = scatter(2).spacing(5.0).only_where(stony).places()?;
        for (i, place) in trees.into_iter().enumerate() {
            let (tree, trunk) = self.trees[i % self.trees.len()];
            tile.place(tree, place);
            tile.add_solid(Solid::trunk(&place, trunk, 5.0));
        }
        for (i, place) in rocks.into_iter().enumerate() {
            tile.place(self.rocks[i % self.rocks.len()], place);
            tile.add_solid(engine::rocks::rock_solid(0.9, 1.2, &place));
        }
        Ok(())
    }
}

pub fn hills(world: &mut World) -> EngineResult<()> {
    world.set_physical_sky(Some(PhysicalSky::at_hour(16.5)));
    world.set_atmosphere(Some(Atmosphere::earth().haze(8.0).distance_scale(6.0)))?;
    world.set_volumetric_clouds(Some(VolumetricClouds::cumulus()))?;
    world.set_eye_adaptation(Some(EyeAdaptation::default()));
    let kinds = [TreeSpecies::Oak, TreeSpecies::Birch];
    let trees = build_all(&[0usize, 1], |&k| tree_model(kinds[k], k as u32))?;
    let rocks = build_all(&[0u32, 1, 2], |&k| rock_model(RockShape::Block, k))?;
    let trees: EngineResult<_> = trees
        .iter()
        .map(|t| Ok((world.spawn_lod(t.lod_levels())?, t.trunk_radius)))
        .collect();
    let rocks: EngineResult<_> = rocks
        .iter()
        .map(|r| world.spawn_lod(r.lod_levels()))
        .collect();
    let land = Hills {
        noise: Noise::new(7),
        trees: trees?,
        rocks: rocks?,
    };
    let layers = GroundLayers::new(vec![
        (*texture_layer(NaturalLayer::WildGrass)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
        (*texture_layer(NaturalLayer::ForestFloor)).clone(),
    ])?
    .with_stones(1, Stones::new(0.6, 0.18, rgb(146, 134, 116)))?;
    world.set_stream(Some(
        WorldStream::new(land, StreamSettings::default()).with_terrain(move |t| {
            t.with_ground_layers(Some(layers.clone()))
                .with_flowers(0.1)
                .with_grass(Some(Grass {
                    height: 0.3,
                    density: 3.5,
                    distance: 60.0,
                }))
        }),
    ))
}

fn black_sky(world: &mut World, sun: Vec3) -> EngineResult<()> {
    let ringed = Planet::new((-3.0e7, 3.4e7, 1.0e8), 1.3e7, PlanetFace::gas(4));
    let sky = SpaceSky::new(scattered_stars(3, 30_000, None))
        .sun(SkySun::new(sun, 5800.0).light(1.5))
        .planet(ringed);
    world.set_space_sky(Some(sky))?;
    world.set_sky(None);
    world.set_haze(None);
    world.set_ambient_occlusion(Some(AmbientOcclusion::default()));
    world.set_shadows(Some(ShadowSettings::default()));
    Ok(())
}

/// A moon of full size, walked and driven on where its map is laid.
pub struct Moon {
    land: AirlessGlobe,
    ground: GlobeGround,
    /// How high the ground is where one starts, on its map.
    pub floor: f32,
}

impl Moon {
    pub fn new(world: &mut World) -> EngineResult<Self> {
        let land = AirlessGlobe::moon(7);
        world.set_globe(Some(Globe::new(land.clone())))?;
        let ground = land.ground(world)?;
        black_sky(world, Vec3::new(0.85, 0.3, 0.1))?;
        world.set_gravity_field(Some(std::sync::Arc::new(|_: &FieldProbe| {
            Vec3::NEG_Y * 1.62
        })));
        let mut moon = Self {
            land,
            ground,
            floor: 0.0,
        };
        let start = Chart::new(moon.land.radius_m(), DVec3::new(-0.2, 0.5, 0.9), 40.0);
        let down = start.direction(0.0, 0.0);
        let over = moon.land.radius_m() + moon.land.height(down, 0.0) + 3.0;
        let eye = moon.ground.follow(world, down * over)?.eye;
        moon.floor = eye.y - 3.0;
        world.look_first_person(eye, 0.0, 0.0);
        Ok(moon)
    }
    /// The land goes with the camera.
    pub fn follow(&mut self, world: &mut World) -> EngineResult<()> {
        let eye = world.camera().eye().as_dvec3();
        let chart = *self.ground.chart().expect("laid when it was made");
        self.ground.follow(world, chart.to_planet(eye))?;
        Ok(())
    }
}

/// A moon one drives round in two minutes.
struct Small(Round, Noise);

impl RoundGenerator for Small {
    fn round(&self) -> Round {
        self.0
    }
    fn height(&self, at: Vec3) -> f32 {
        self.1.fbm3(at / 30.0, 4, 2.0, 0.5) * 6.0 + self.1.fbm3(at / 5.0, 3, 2.0, 0.5) * 0.8
    }
    fn relief_m(&self) -> f32 {
        8.0
    }
    fn paint(&self, at: Vec3) -> [f32; MAX_GROUND_LAYERS] {
        let mut w = [0.0; MAX_GROUND_LAYERS];
        w[1] = smoothstep(-0.1, 0.2, self.1.fbm3(at / 12.0, 3, 2.0, 0.5));
        w[0] = 1.0 - w[1];
        w
    }
}

pub fn small(world: &mut World) -> EngineResult<LandId> {
    black_sky(world, Vec3::new(0.7, 0.55, -0.2))?;
    let round = Round::moon(Vec3::ZERO, 70.0);
    let land = Small(round, Noise::new(5));
    let rocks = build_all(&[0u32, 1, 2], |&k| rock_model(RockShape::Block, k))?;
    let mut rng = SplitMix64::new(9);
    let mut places = vec![Vec::new(); rocks.len()];
    for i in 0..260 {
        let mut one = || rng.range(-1.0, 1.0);
        let dir = Vec3::new(one(), one(), one());
        // None lie along the way it drives by itself.
        if dir.length() < 1.0 && (dir.x.abs() > 0.12) {
            let on = round.ground_under(dir);
            let size = 0.15 + 0.5 * (i % 7) as f32 / 6.0;
            let at = round.stand(on, land.height(on) - 0.2 * size, i as f32 * 53.0);
            places[i % rocks.len()].push(at.with_scale(size));
        }
    }
    let layers = GroundLayers::new(vec![
        (*texture_layer(NaturalLayer::RockFace)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
    ])?
    .with_stones(1, Stones::new(0.7, 0.2, rgb(140, 138, 134)))?;
    let stream = WorldStream::round(land, StreamSettings::default())
        .with_terrain(move |t| t.with_ground_layers(Some(layers.clone())));
    let id = world.add_land(stream, Place::default())?;
    for (rock, places) in rocks.iter().zip(&places) {
        world.spawn_lod_on_land(id, rock.lod_levels(), places)?;
        let half = |p: &Place| Vec3::new(0.8, 0.6, 0.8) * p.scale;
        let boxes: Vec<_> = places
            .iter()
            .map(|p| (p.with_scale(1.0), half(p)))
            .collect();
        world.add_land_boxes(id, &boxes)?;
    }
    world.set_gravity_field(Some(world.land_gravity(0.9)));
    Ok(id)
}
