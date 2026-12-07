//! The town's cats: `VILLAGE_CATS=<file>` loads a cat model with
//! AssetGenerator's house-cat clips (`creature_house_cat.glb`) and lets one
//! cat per eight houses loose in the town; they climb barrels, well rims,
//! benches and fence posts (`settlement::perches`). View `cats` looks at the
//! spot nearest the market from a couple of metres off.

use engine::prelude::*;
use engine::settlement::perches::{cat_ground, cat_spots};
use engine::settlement::town::TownPlan;
use std::sync::Arc;

/// The cats, and where a cat may walk.
pub struct TownCats {
    pub cats: Cats,
    pub free: Arc<dyn Fn(f32, f32) -> bool>,
}

/// Plants the cats; with the `cats` view, a camera (eye, at) on a spot.
pub fn plant(
    world: &mut World,
    plan: &TownPlan,
    file: &str,
    ground: &dyn Fn(f32, f32) -> f32,
    height: &dyn Fn(f64, f64) -> f64,
) -> EngineResult<(TownCats, Option<(Vec3, Vec3)>)> {
    let path = std::path::Path::new(file);
    let dir = path.parent().unwrap_or(std::path::Path::new("."));
    let model = Arc::new(AnimatedModel::load_with(
        path,
        dir,
        &EngineLimits::default(),
    )?);
    let mut cats = Cats::new();
    // Measured from the clips' foot slide (AssetGenerator's catalogue).
    let kind = cats.add_kind(
        Cat::new("house cat", model)
            .speeds(0.354, 0.68, 2.0)
            .stalk_speed(0.1),
    )?;
    let spots = cat_spots(plan, height);
    let owned = Arc::new(plan.clone());
    let free: Arc<dyn Fn(f32, f32) -> bool> =
        Arc::new(move |x, z| cat_ground(&owned, x as f64, z as f64));
    let [cx, cz] = plan.centre;
    let home =
        CatHome::new(Vec2::new(cx as f32, cz as f32), plan.radius as f32).spots(spots.clone());
    let count = (plan.buildings.len() / 8).clamp(2, 10);
    cats.add_town(world, kind, home, count, plan.seed, ground, &*free)?;
    world.report("cats", count);
    world.report("cat spots", spots.len());
    let view = spots
        .iter()
        .min_by(|a, b| {
            let d = |s: &CatSpot| Vec2::new(s.at.x - cx as f32, s.at.z - cz as f32).length();
            d(a).total_cmp(&d(b))
        })
        .map(|s| {
            let e = Vec2::new(s.at.x, s.at.z) + Vec2::new(1.6, 2.0);
            (Vec3::new(e.x, ground(e.x, e.y) + 1.4, e.y), s.at)
        });
    Ok((TownCats { cats, free }, view))
}

/// Moves the cats on and reports what they do.
pub fn tick(
    world: &mut World,
    c: &mut TownCats,
    dt: f32,
    ground: &dyn Fn(f32, f32) -> f32,
    hour: f32,
) -> EngineResult<()> {
    let daylight = ((hour - 6.0) / 2.0).clamp(0.0, 1.0) * ((20.0 - hour) / 2.0).clamp(0.0, 1.0);
    let scene = CatScene {
        ground,
        free: &*c.free,
        people: &[],
        daylight,
    };
    c.cats.tick(world, dt, &scene)?;
    let mut perched = 0;
    let mut asleep = 0;
    for v in c.cats.cats() {
        perched += v.perched.is_some() as usize;
        asleep += (v.activity == CatActivity::Sleeping) as usize;
        world.check(
            "cats keep out of houses and fixtures",
            v.perched.is_some() || v.activity == CatActivity::Jumping || (c.free)(v.at.x, v.at.z),
        );
    }
    world.report("cats perched", perched);
    world.report("cats asleep", asleep);
    Ok(())
}
