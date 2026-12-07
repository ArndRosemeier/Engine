//! The town's cats: `VILLAGE_CATS=<file>` loads a cat model with
//! AssetGenerator's house-cat clips (`creature_house_cat.glb`) and lets one
//! cat per eight houses loose in the town; they climb barrels, well rims,
//! benches and fence posts (`settlement::perches`). View `cats` follows one
//! of them (`VILLAGE_CAT=<n>`, the first by default; `perched`: the first that
//! starts up on a spot) from a couple of metres off.

use engine::prelude::*;
use engine::settlement::perches::{cat_ground, cat_spots};
use engine::settlement::town::TownPlan;
use std::sync::Arc;

/// The cats, and where a cat may walk.
pub struct TownCats {
    pub cats: Cats,
    pub free: Arc<dyn Fn(f32, f32) -> bool>,
    /// The cat the `cats` view follows.
    pub follow: Option<usize>,
}

/// Plants the cats (`follow`: the view follows one).
pub fn plant(
    world: &mut World,
    plan: &TownPlan,
    file: &str,
    ground: &dyn Fn(f32, f32) -> f32,
    height: &dyn Fn(f64, f64) -> f64,
    follow: bool,
) -> EngineResult<TownCats> {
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
    let up: Vec<usize> = cats
        .cats()
        .filter(|c| c.perched.is_some())
        .map(|c| c.index)
        .collect();
    world.report("cats start perched", up.len());
    let lids = spots.iter().filter(|s| !s.narrow).count();
    world.check(
        "cats start up on lids, rims and benches where a town has some",
        lids < 2 || count < 5 || !up.is_empty(),
    );
    let follow = follow.then(|| match std::env::var("VILLAGE_CAT").as_deref() {
        // The first cat that starts up on a spot (the first cat, if none does).
        Ok("perched") => up.first().copied().unwrap_or(0),
        Ok(n) => n.parse().unwrap_or(0usize) % count,
        Err(_) => 0,
    });
    Ok(TownCats { cats, free, follow })
}

/// Moves the cats on and reports what they do; returns a camera (eye, at)
/// on the followed cat.
pub fn tick(
    world: &mut World,
    c: &mut TownCats,
    dt: f32,
    ground: &dyn Fn(f32, f32) -> f32,
    hour: f32,
) -> EngineResult<Option<(Vec3, Vec3)>> {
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
    let Some(v) = c.follow.and_then(|n| c.cats.cats().nth(n)) else {
        return Ok(None);
    };
    world.report("followed cat", format!("{:?}", v.activity));
    // From its right side and a little ahead, 1.8 m off.
    let yaw = (v.yaw + 120.0).to_radians();
    let e = Vec2::new(v.at.x, v.at.z) + Vec2::new(yaw.sin(), yaw.cos()) * 1.8;
    let eye = Vec3::new(e.x, ground(e.x, e.y).max(v.at.y) + 0.8, e.y);
    Ok(Some((eye, v.at + Vec3::Y * 0.2)))
}
