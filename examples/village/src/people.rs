//! The town's people (`VILLAGE_PEOPLE=1`): `TownLife` plans who lives
//! where and their day, `Townsfolk` draws them, here all in the one
//! stand-in figure of `examples/model_viewer` (idle and walk; every work
//! pose plays idle). The clock runs a day in 24 minutes from `VILLAGE_HOUR`.

use engine::prelude::*;
use engine::settlement::life::TownLife;
use engine::settlement::town::TownPlan;
use std::sync::Arc;

/// Real seconds per hour of the town's clock.
pub const HOUR_S: f64 = 60.0;

/// Puts the town's people down; `share` of each household walks about.
/// `interiors`: the town is drawn with its open buildings' insides, so the
/// people who go into one are seen at their places in it.
pub fn plant(
    world: &mut World,
    plan: &TownPlan,
    share: f64,
    interiors: bool,
) -> EngineResult<(Townsfolk, LifeTownId)> {
    let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = here.join("../model_viewer/assets");
    let model = Arc::new(AnimatedModel::load_with(
        dir.join("character.glb"),
        &dir,
        &EngineLimits::default(),
    )?);
    let mut folk = Townsfolk::new(HOUR_S);
    let look = folk.add_look(
        world,
        PersonLook::new(model, "idle", "walk")
            .walk_speed(1.3)
            .near(30.0, 24),
    )?;
    let mut life = TownLife::new(plan, plan.seed, share);
    if interiors {
        life.open_rooms(plan);
    }
    let looks = vec![look; life.residents.len()];
    let town = folk.add_town(world, life, looks)?;
    Ok((folk, town))
}
