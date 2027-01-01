//! What the people in the streets look like: one kind of figure, in many
//! sizes. A game brings its own.
use engine::prelude::*;
use std::sync::Arc;

pub fn crowds(world: &mut World) -> EngineResult<Vec<CrowdId>> {
    // The model lives in another example's folder: allow loads from `examples/`.
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../model_viewer/assets/character.glb"
    );
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let model = Arc::new(AnimatedModel::load_with(
        file,
        root,
        &EngineLimits::default(),
    )?);
    let look = CrowdProfile::new("idle", "walk")
        .walk_speed(1.2)
        .near(30.0, 24);
    Ok(vec![world.add_crowd(model, look)?])
}
