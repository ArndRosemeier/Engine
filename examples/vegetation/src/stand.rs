//! A small stand to judge one or two kinds up close (`ENGINE_VEG_STAND=Oak,Birch`): two
//! trees near, more at growing distances so that every level of detail shows in one
//! picture, a stump and a log of each, bushes and ferns, on grass. Seconds to start where the whole
//! example takes minutes without a graphics card.
use engine::prelude::*;

/// The kinds `ENGINE_VEG_STAND` names (`Shrub` for bushes alone).
pub fn asked() -> Option<Vec<TreeSpecies>> {
    let text = std::env::var("ENGINE_VEG_STAND").ok()?;
    Some(
        text.split(',')
            .filter_map(|n| TreeSpecies::ALL.into_iter().find(|s| format!("{s:?}") == n))
            .collect(),
    )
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
            height: 0.4,
            density: 2.0,
            distance: 60.0,
        })),
    );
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

/// The stand's camera: standing height at the near end.
pub fn eye() -> [f32; 5] {
    let h = HeightField::new(TerrainRules {
        base_height: 8.0,
        hill_height: 1.5,
        lake_threshold: 2.0,
        ..demo_terrain_rules()
    })
    .height_at(0.0, 0.0);
    [0.0, h + 1.8, 0.0, 0.0, 6.0]
}
