//! A small stand to judge one or two kinds up close (`ENGINE_VEG_STAND=Oak,Birch`): two
//! trees near, more at growing distances so that every level of detail shows in one
//! picture, a stump and a log of each, bushes and ferns, on grass. Seconds to start where the whole
//! example takes minutes without a graphics card. `Giants` is a wood of 75 m trees, `Wild:Heather,Gorse`
//! those wild plants side by side, near, in the middle and far.
use engine::prelude::*;
use engine::vegetation::great_tree::{self, GreatTree};

/// The kinds `ENGINE_VEG_STAND` names (`Shrub` for bushes alone).
pub fn asked() -> Option<Vec<TreeSpecies>> {
    let text = std::env::var("ENGINE_VEG_STAND").ok()?;
    Some(
        text.split(',')
            .filter_map(|n| TreeSpecies::ALL.into_iter().find(|s| format!("{s:?}") == n))
            .collect(),
    )
}

/// `ENGINE_VEG_STAND=Giants`: a wood of giants 75 m high instead.
pub fn giants() -> bool {
    std::env::var("ENGINE_VEG_STAND").is_ok_and(|v| v == "Giants")
}

/// `ENGINE_VEG_STAND=Wild:Heather,Gorse`: those wild plants, a row for each level of detail. `Jungle` is
/// short for the jungle's eight.
fn wild() -> Option<Vec<WildPlant>> {
    let text = std::env::var("ENGINE_VEG_STAND").ok()?;
    if text == "Jungle" {
        return Some(WildPlant::ALL[..8].to_vec());
    }
    let names: Vec<&str> = text.strip_prefix("Wild:")?.split(',').collect();
    let named = |k: &WildPlant| names.contains(&format!("{k:?}").as_str());
    Some(WildPlant::ALL.into_iter().filter(named).collect())
}

/// So many wild plants stand side by side, the next so many this far to the right.
const GROUP: usize = 6;
const GROUP_M: f32 = 70.0;
/// How long the camera looks at a group before it goes on to the next.
const GROUP_S: f32 = 0.25;

fn spawn_wild(
    world: &mut World,
    kinds: &[WildPlant],
    at: impl Fn(f32, f32) -> EngineResult<Place>,
) -> EngineResult<()> {
    let models = build_all(kinds, |&kind| {
        Ok([wild_plant_model(kind, 0)?, wild_plant_model(kind, 1)?])
    })?;
    let room = |m: &[TreeModel; 2]| m[0].crown_radius * 2.0 + 0.2;
    for (g, group) in models.chunks(GROUP).enumerate() {
        let wide = group.iter().map(room).sum::<f32>();
        // Far enough off to see them all, side by side.
        let far = wide * 0.55 + 0.6;
        let mut x = -wide * 0.5;
        for (k, pair) in group.iter().enumerate() {
            let mid = x + room(pair) * 0.5;
            x += room(pair);
            for (v, model) in pair.iter().enumerate() {
                let place = |z: f32| {
                    let across = mid * (1.0 + 0.03 * (z - far)) + g as f32 * GROUP_M;
                    at(across, z)?.yaw_deg(k as f32 * 77.0)
                };
                // Near and far off one variant, in the middle the other.
                let places = match v {
                    0 => vec![place(far)?, place(far + 45.0)?],
                    _ => vec![place(far + 20.0)?],
                };
                let id = world.spawn_lod(model.lod_levels_at(26.0, 48.0, 110.0))?;
                world.set_lod_places(id, &places)?;
            }
        }
    }
    Ok(())
}

/// Giants 60 m apart as far as one sees, with a few young maples between.
fn spawn_giants(
    world: &mut World,
    at: impl Fn(f32, f32) -> EngineResult<Place>,
) -> EngineResult<()> {
    let gold = |k: usize| {
        Bloom::new(
            [rgb(226, 164, 48), rgb(212, 140, 40), rgb(232, 186, 74)][k],
            1.0,
        )
    };
    let trees = build_all(&[0usize, 1, 2], |&k| {
        let tree = GreatTree {
            seed: 0x601D + k as u64,
            height: 75.0,
            heading_deg: k as f32 * 97.0,
        };
        let plan = tree
            .plan_in_forest(1.3)
            .map_err(|why| EngineError::InvalidValue(why.into()))?;
        great_tree::forest_model(&plan, Some(gold(k)))
    })?;
    let mut places = vec![vec![]; trees.len()];
    let mut small = vec![];
    for j in 0..18i32 {
        for i in -9..9i32 {
            let n = (i * 7 + j * 13).rem_euclid(97) as f32;
            let shift = if j % 2 == 0 { 0.0 } else { 0.5 };
            let x = (i as f32 + 0.62 + shift) * 60.0 + (n * 1.7).sin() * 9.0;
            let z = j as f32 * 60.0 + 24.0 + (n * 2.3).cos() * 9.0;
            let mut place = at(x, z)?.yaw_deg(n * 41.0)?.scale(0.9 + 0.003 * n)?;
            place.position.y -= 1.0;
            places[(n as usize) % trees.len()].push(place);
            small.push(at(x + 24.0, z + 17.0)?.yaw_deg(n * 29.0)?);
        }
    }
    for (tree, places) in trees.iter().zip(&places) {
        let id = world.spawn_lod(tree.lod_levels_at(75.0, 210.0, 1150.0))?;
        world.set_lod_places(id, places)?;
    }
    let maple = tree_model_in_bloom(TreeSpecies::Maple, 2, gold(1))?;
    let id = world.spawn_lod(maple.lod_levels())?;
    world.set_lod_places(id, &small)
}

pub fn spawn(world: &mut World, kinds: &[TreeSpecies]) -> EngineResult<()> {
    let rules = TerrainRules {
        base_height: 8.0,
        hill_height: 1.5,
        lake_threshold: 2.0,
        ..demo_terrain_rules()
    };
    let ground = HeightField::new(rules.clone());
    let at = |x: f32, z: f32| Place::at(x, ground.height_at(x, z) - 0.1, z);
    world.set_proc_terrain(
        ProcTerrain::gpu_clipmap(rules, ClipmapConfig::default()).with_grass(Some(Grass {
            // Short, for what stands a hand high.
            height: if wild().is_some() { 0.06 } else { 0.4 },
            density: 2.0,
            distance: 60.0,
        })),
    );
    if giants() {
        spawn_giants(world, at)?;
    }
    if let Some(kinds) = wild() {
        return spawn_wild(world, &kinds, at);
    }
    for (k, species) in kinds.iter().enumerate() {
        for v in 0..2u32 {
            let side = if (k as u32 + v).is_multiple_of(2) {
                -1.0
            } else {
                1.0
            };
            let mut places = Vec::new();
            for (i, z) in [13.0f32, 34.0, 62.0, 95.0, 135.0, 170.0, 215.0, 260.0]
                .into_iter()
                .enumerate()
            {
                let z = z + v as f32 * 9.0 + k as f32 * 14.0;
                let x = side * (5.5 + z * 0.16 + (i * 7 % 5) as f32 * z * 0.05);
                places.push(at(x, z)?.yaw_deg(i as f32 * 71.0 + v as f32 * 40.0)?);
            }
            let id = world.spawn_lod(tree_model(*species, v)?.lod_levels())?;
            world.set_lod_places(id, &places)?;
        }
        // A stump and a log of each kind, near enough to see their cuts.
        let (x, z) = (k as f32 * 2.2 - 3.4, 4.2 + (k % 2) as f32 * 1.6);
        let stump = world.spawn_lod(stump_model(*species, k as u32)?.lod_levels())?;
        world.set_lod_places(stump, &[at(x, z)?])?;
        let log = world.spawn_lod(log_model(*species, k as u32)?.lod_levels())?;
        world.set_lod_places(
            log,
            &[at(x + 0.6, z + 5.0)?.yaw_deg(k as f32 * 40.0 + 20.0)?],
        )?;
    }
    for v in 0..2u32 {
        let bushes: Vec<Place> = (0..7)
            .map(|i| {
                let z = 6.5 + i as f32 * (5.0 + i as f32 * 4.0) + v as f32 * 2.0;
                at((i as f32 * 2.4 + v as f32).sin() * (2.5 + z * 0.35), z)?
                    .yaw_deg(i as f32 * 53.0)
            })
            .collect::<EngineResult<_>>()?;
        let id = world.spawn_lod(shrub_model(v)?.lod_levels())?;
        world.set_lod_places(id, &bushes)?;
        let ferns: Vec<Place> = (0..6)
            .map(|i| {
                let a = (i * 2 + v as usize) as f32 * 2.4;
                at(2.6 + a.cos() * 1.3, 5.0 + a.sin() * 1.1)?.yaw_deg(i as f32 * 71.0)
            })
            .collect::<EngineResult<_>>()?;
        let id = world.spawn_lod(fern_model(v)?.lod_levels())?;
        world.set_lod_places(id, &ferns)?;
    }
    Ok(())
}

/// The stand's camera at `time`: standing height at the near end, looking down a little more on small plants.
pub fn eye(time: f32) -> [f32; 5] {
    let (x, pitch) = match wild() {
        Some(kinds) => {
            let last = kinds.len().saturating_sub(1) / GROUP;
            let group = ((time / GROUP_S) as usize).min(last);
            (group as f32 * GROUP_M, -17.0)
        }
        None => (0.0, 6.0),
    };
    let h = HeightField::new(TerrainRules {
        base_height: 8.0,
        hill_height: 1.5,
        lake_threshold: 2.0,
        ..demo_terrain_rules()
    })
    .height_at(x, 0.0);
    [x, h + 1.8, 0.0, 0.0, pitch]
}
