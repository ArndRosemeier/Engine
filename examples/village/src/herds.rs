//! The town's animals: `plan_livestock` says which herds live where, and
//! `Herds` walks them.
//!
//! `VILLAGE_ANIMALS=<folder>` takes the WildMesh3D farm animals converted
//! for Engine from that folder (Solvane ships them in `assets/wildmesh3d`),
//! set up as `assets/animals.json` says under `wildmesh`. Without it the
//! farm views plant the Quaternius deer of `examples/animated_animal` for
//! every four-legged stock (`deer` in the same file) and leave the poultry
//! and the dog out, so the herds can be seen and checked without those
//! files.

use engine::fast_map::HashMap;
use engine::prelude::*;
use engine::settlement::livestock::{plan_livestock, HerdPlace, Stock};
use engine::settlement::town::TownPlan;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The herds, and where each one lives.
pub type Planted = (Herds, Vec<(HerdPlace, HerdId)>);

/// Plants the town's herds; `None` when the town has none to plant.
pub fn plant(
    world: &mut World,
    plan: &TownPlan,
    ground: &dyn Fn(f32, f32) -> f32,
) -> EngineResult<Option<Planted>> {
    let plans = plan_livestock(plan);
    if plans.is_empty() {
        return Ok(None);
    }
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(here.join("assets/animals.json"))?;
    let mut all: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&text).map_err(|e| EngineError::InvalidValue(e.to_string()))?;
    let (set, dir) = match std::env::var("VILLAGE_ANIMALS") {
        Ok(dir) => ("wildmesh", PathBuf::from(dir)),
        Err(_) => ("deer", here.join("../animated_animal/assets")),
    };
    let specs: BTreeMap<String, AnimalSpec> =
        serde_json::from_value(all.remove(set).unwrap_or_default())
            .map_err(|e| EngineError::InvalidValue(format!("animals.json {set}: {e}")))?;
    let mut herds = Herds::new();
    let mut kinds: HashMap<Stock, Option<AnimalKind>> = HashMap::default();
    let mut models: HashMap<String, Arc<AnimatedModel>> = HashMap::default();
    let mut kind_of = |herds: &mut Herds, stock: Stock| -> EngineResult<Option<AnimalKind>> {
        if let Some(k) = kinds.get(&stock) {
            return Ok(*k);
        }
        let kind = match specs.get(stock.key()) {
            None => None,
            Some(spec) => {
                let model = match models.get(&spec.file) {
                    Some(m) => m.clone(),
                    None => {
                        let path = dir.join(&spec.file);
                        let m = AnimatedModel::load_with(&path, &dir, &EngineLimits::default())?;
                        let m = Arc::new(m);
                        models.insert(spec.file.clone(), m.clone());
                        m
                    }
                };
                Some(herds.add_animal(spec.animal(stock.key(), model))?)
            }
        };
        kinds.insert(stock, kind);
        Ok(kind)
    };
    let mut placed = Vec::new();
    for p in &plans {
        let pen: Vec<Vec2> = (p.pen.chunks(2))
            .map(|c| Vec2::new(c[0] as f32, c[1] as f32))
            .collect();
        let mut herd = Herd::new(pen).seed(p.seed);
        for &(stock, n) in &p.stock {
            if let Some(k) = kind_of(&mut herds, stock)? {
                herd = herd.animals(k, n);
            }
        }
        for d in &p.draws {
            herd = herd.draw_to(Vec2::new(d[0] as f32, d[1] as f32));
        }
        if herd.animals.is_empty() {
            continue;
        }
        placed.push((p.place, herds.add_herd(world, herd, ground)?));
    }
    let paddocks = plans
        .iter()
        .filter(|p| matches!(p.place, HerdPlace::Paddock(_)))
        .count();
    let (n_herds, n_animals) = herds.counts();
    world.report("herds", n_herds);
    world.report("animals", n_animals);
    world.report("paddock herds", paddocks);
    world.check("the farms keep animals", n_animals > 0);
    Ok(Some((herds, placed)))
}
