//! What the ground looks like from close by: its texture sets, and the trees,
//! bushes and stones that stand on it, by the planet's own climate.
use engine::city::{find_sites, CityPaint, CitySpec, PlantKind, SettledGlobe};
use engine::globe::{ChartLand, GlobeGenerator, GlobeGround, GroundAt, LivingGlobe};
use engine::prelude::*;
use engine::stream::{FarFoliage, StreamSettings, Tile};
use engine::water::{Sea, Surf};
use std::sync::Arc;

/// The sets of the cities' ground, after the planet's own.
const PAINT: CityPaint = CityPaint {
    street: LivingGlobe::SETS,
    lane: LivingGlobe::SETS + 1,
    path: LivingGlobe::SETS + 2,
    bed: LivingGlobe::EARTH,
    green: LivingGlobe::MEADOW,
};

/// The planet with `many` cities and towns on it, large and small.
pub fn settled(land: &Arc<LivingGlobe>, many: usize) -> Arc<SettledGlobe> {
    let climate = land.clone();
    let suits = move |at: &GroundAt| {
        let c = climate.climate(at.direction, at.height, 400.0);
        (2.0..29.0).contains(&c.warmth) && c.rain > 0.2
    };
    let sites = find_sites(&**land, 5, many, suits, |good, seed| {
        // A few great cities, and many towns.
        let size = good.powi(6);
        CitySpec {
            seed,
            radius_m: 700.0 + 2500.0 * size,
            core_m: 120.0 + 630.0 * size,
            skyline_m: 40.0 + 290.0 * size,
            old_m: if seed % 3 == 0 {
                0.0
            } else {
                160.0 + 240.0 * size
            },
            river_m: if size > 0.2 { 60.0 + 50.0 * size } else { 0.0 },
            ..CitySpec::default()
        }
    });
    Arc::new(SettledGlobe::new(land.clone(), sites, PAINT).country_lights(1.0))
}

/// One texture set for each of [`LivingGlobe::SETS`], in its order, and the
/// cities' after them.
pub fn layers() -> EngineResult<GroundLayers> {
    let grey = rgb(140, 134, 124);
    let mut lane = (*texture_layer(GroundLayer::Promenade)).clone();
    let mut texels = lane.albedo.clone().into_vec();
    for t in texels.chunks_exact_mut(4) {
        t[..3]
            .iter_mut()
            .for_each(|c| *c = (f32::from(*c) * 0.6) as u8);
    }
    lane.albedo = texels.into();
    GroundLayers::new(vec![
        (*texture_layer(NaturalLayer::WildGrass)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
        (*texture_layer(NaturalLayer::ForestFloor)).clone(),
        (*texture_layer(NaturalLayer::Sand)).clone(),
        (*texture_layer(NaturalLayer::RockFace)).clone(),
        (*texture_layer(NaturalLayer::Snow)).clone(),
        (*texture_layer(NaturalLayer::Heather)).clone(),
        (*texture_layer(NaturalLayer::Clay)).clone(),
        (*texture_layer(GroundLayer::Promenade)).clone(),
        lane,
        (*texture_layer(GroundLayer::GravelPath)).clone(),
    ])?
    .with_stones(
        LivingGlobe::EARTH,
        Stones::new(0.4, 0.16, grey).like_ground(0.5),
    )?
    .with_stones(
        LivingGlobe::RED_EARTH,
        Stones::new(0.5, 0.2, grey).like_ground(0.7),
    )?
    .with_stones(
        LivingGlobe::ROCK,
        Stones::new(0.6, 0.3, grey).like_ground(0.6),
    )?
    .with_scatter_rules([
        ScatterRule::new(ScatterKind::Leaf).on_layer(LivingGlobe::WOOD_FLOOR),
        ScatterRule::new(ScatterKind::Twig)
            .on_layer(LivingGlobe::WOOD_FLOOR)
            .density(0.6),
        ScatterRule::new(ScatterKind::Fern)
            .on_layer(LivingGlobe::WOOD_FLOOR)
            .density(0.6)
            .clump(8.0, 0.6),
    ])
}

/// The planet, in the colours its ground has from close by.
pub fn planet(seed: u32, layers: &GroundLayers) -> LivingGlobe {
    let sets = std::array::from_fn(|i| layers.mean_color(i).unwrap_or(Vec3::splat(0.2)));

    let planet = LivingGlobe::new(seed).colors(sets);
    match tree_model(TreeSpecies::Oak, 0)
        .ok()
        .as_ref()
        .and_then(crowns)
    {
        Some(crowns) => planet.wood_of(&crowns),
        None => planet,
    }
}

/// A closed wood from afar. Half of each crown lies in the shade of another.
fn crowns(tree: &TreeModel) -> Option<FarFoliage> {
    let mut far = tree.far_foliage()?;
    for part in [&mut far.color.r, &mut far.color.g, &mut far.color.b] {
        *part *= 0.7;
    }
    Some(far)
}

/// Trees with the radius of their trunks.
type Trees = Vec<(LodId, f32)>;

struct Models {
    mild: Trees,
    cold: Trees,
    warm: Trees,
    shrubs: Vec<LodId>,
    rocks: Vec<LodId>,
}

/// The ground that is laid wherever the eye comes down.
pub fn ground(
    world: &mut World,
    land: &Arc<LivingGlobe>,
    cities: Option<Arc<SettledGlobe>>,
    layers: GroundLayers,
) -> EngineResult<GlobeGround> {
    use TreeSpecies::{Birch, Linden, Oak, Olive, Pine, StonePine};
    let kinds = [
        (Oak, 0),
        (Linden, 1),
        (Birch, 2),
        (Oak, 3),
        (Pine, 4),
        (Pine, 5),
        (Birch, 6),
        (StonePine, 7),
        (Olive, 8),
    ];
    let old = Decay {
        lichen: 0.5,
        sparse: 0.1,
        ..Decay::default()
    };
    let trees = build_all(&kinds, |&(kind, k)| tree_model_decayed(kind, k, &old))?;
    let shrubs = build_all(&[0, 1, 2], |&v| shrub_model(v))?;
    let rocks = build_all(&[0u32, 1, 2], |&k| rock_model(RockShape::Block, k))?;
    let far = crowns(&trees[0]);
    let placed: Trees = trees
        .iter()
        .map(|t| Ok((world.spawn_lod(t.lod_levels())?, t.trunk_radius)))
        .collect::<EngineResult<_>>()?;
    let models = Models {
        mild: placed[..4].to_vec(),
        cold: placed[4..7].to_vec(),
        warm: placed[7..].to_vec(),
        shrubs: shrubs
            .iter()
            .map(|t| world.spawn_lod(t.lod_levels()))
            .collect::<EngineResult<_>>()?,
        rocks: rocks
            .iter()
            .map(|r| world.spawn_lod(r.lod_levels_scaled(1.5)))
            .collect::<EngineResult<_>>()?,
    };
    let climate = land.clone();
    let mut ground = GlobeGround::new(StreamSettings::default())
        .terrain(move |t| {
            t.with_ground_layers(Some(layers.clone()))
                .with_dry_ground(rgb(150, 134, 84))
                .with_flowers(0.08)
                .with_grass(Some(Grass {
                    height: 0.3,
                    density: 3.5,
                    distance: 60.0,
                }))
        })
        .sea(Sea::calm(0.0).with_surf(Surf::default()))
        .dress(move |here, tile| dress(&climate, cities.as_deref(), &models, here, tile));
    if let Some(far) = far {
        ground = ground.foliage(far);
    }
    Ok(ground)
}

fn dress(
    land: &LivingGlobe,
    cities: Option<&SettledGlobe>,
    models: &Models,
    here: &ChartLand,
    tile: &mut Tile,
) -> EngineResult<()> {
    use engine::stream::WorldGenerator;
    let (min, max, seed) = (tile.min(), tile.max(), tile.seed());
    if let Some(cities) = cities {
        for p in cities.plants_in(here.chart(), min, max) {
            let pick = (p.yaw_deg * 7.0) as usize;
            let place = Place::new(p.at.x, p.at.y, p.at.z)
                .with_yaw_deg(p.yaw_deg)
                .with_scale(p.scale);
            if matches!(p.kind, PlantKind::StreetTree | PlantKind::ParkTree) {
                let (model, trunk) = models.mild[pick % models.mild.len()];
                tile.place(model, place);
                tile.add_solid(Solid::trunk(&place, trunk, 4.0));
            } else {
                tile.place(models.shrubs[pick % models.shrubs.len()], place);
            }
        }
    }
    let wild = |x: f32, z: f32| {
        let there = here.chart().direction(f64::from(x), f64::from(z));
        cities.is_none_or(|c| !c.is_city(there))
    };
    let scatter = |salt: u32, sunk: f32| {
        Scatter::new(seed ^ salt)
            .rect(min.x, min.y, max.x, max.y)
            .on_ground(move |x, z| here.height(x, z) - sunk)
    };
    let die = |salt: u32, x: f32, z: f32| {
        let roll = engine::rng::hash2i(seed ^ salt, (x * 10.0) as i32, (z * 10.0) as i32);
        (roll >> 8) as f32 / (1 << 24) as f32
    };
    let middle = tile.centre();
    let at = here.at(middle.x, middle.y);
    let climate = land.climate(at.direction, at.height, 0.0);
    let wood = match climate {
        c if c.warmth < 6.0 => &models.cold,
        c if c.warmth > 16.0 && c.rain < 0.55 => &models.warm,
        _ => &models.mild,
    };
    let trees = scatter(1, 0.15)
        .spacing(7.0)
        .scale_range(0.75, 1.25)
        .only_where(|x, z| {
            die(1, x, z) < here.canopy(x, z) * 0.9 + 0.004 * climate.rain && wild(x, z)
        })
        .places()?;
    for (i, p) in trees.into_iter().enumerate() {
        if p.position.y < 1.5 {
            continue;
        }
        let (model, trunk) = wood[i % wood.len()];
        tile.place(model, p);
        tile.add_solid(Solid::trunk(&p, trunk, 5.0));
    }
    let shrubs = scatter(2, 0.1)
        .spacing(6.0)
        .scale_range(0.5, 1.2)
        .only_where(|x, z| {
            die(2, x, z) < 0.35
                && die(3, x, z) < land.green(&here.at(x, z)) * climate.rain
                && wild(x, z)
        })
        .places()?;
    for (i, p) in shrubs.into_iter().enumerate() {
        if p.position.y > 1.5 {
            tile.place(models.shrubs[i % models.shrubs.len()], p);
        }
    }
    let rocks = scatter(4, 0.3)
        .spacing(7.0)
        .scale_range(0.3, 1.6)
        .only_where(|x, z| {
            let d = die(4, x, z);
            d < 0.5 && d < 0.012 + land.paint(&here.at(x, z))[LivingGlobe::ROCK] * 0.5 && wild(x, z)
        })
        .places()?;
    for (i, p) in rocks.into_iter().enumerate() {
        tile.place(models.rocks[i % models.rocks.len()], p);
        tile.add_solid(engine::rocks::rock_solid(0.9, 1.2, &p));
    }
    Ok(())
}
