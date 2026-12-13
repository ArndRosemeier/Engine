//! Which animals a town keeps, and where: the herds of a planned town.
//!
//! [`plan_livestock`] reads a [`TownPlan`]'s farmland and yards and says,
//! for each place animals belong, which stock and how many: a farm's
//! paddock holds the few (cows and a calf, the plough horses, a donkey and
//! goats, swine), its yard the poultry round the hen house (and a dog), the
//! outfield's pastures a herd of cattle or a flock of sheep, fallow strips
//! now and then sheep or goats; a cottage's hen house its hens. The culture
//! weighs the choice (halflings keep geese, swine and ponies, the frontier
//! cattle and horses, the coast goats and donkeys).
//!
//! It plans only; a game turns each [`HerdPlan`] into a
//! [`crate::herd::Herd`] with its own animal models (see
//! `examples/village`, `VILLAGE_ANIMALS`). Pure and seeded: the same town
//! keeps the same animals in the same places.

use super::farmland::CropKind;
use super::geom2::{point_in_poly, poly_area, poly_centroid, Poly};
use super::rng::{derive_seed, Rng};
use super::town::{FixtureKind, TownPlan};

/// A kind of farm animal (a game maps each to its models).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stock {
    /// Cows.
    Cattle,
    /// Calves with the cows.
    Calves,
    Horses,
    Donkeys,
    Goats,
    Sheep,
    Swine,
    Hens,
    /// A rooster with the hens.
    Rooster,
    Geese,
    Ducks,
    /// A farm dog.
    Dog,
}

impl Stock {
    /// Every kind, in a fixed order.
    pub const ALL: [Stock; 12] = [
        Stock::Cattle,
        Stock::Calves,
        Stock::Horses,
        Stock::Donkeys,
        Stock::Goats,
        Stock::Sheep,
        Stock::Swine,
        Stock::Hens,
        Stock::Rooster,
        Stock::Geese,
        Stock::Ducks,
        Stock::Dog,
    ];

    /// Its key ("cattle", "hens", ...), for data files.
    pub fn key(self) -> &'static str {
        match self {
            Stock::Cattle => "cattle",
            Stock::Calves => "calves",
            Stock::Horses => "horses",
            Stock::Donkeys => "donkeys",
            Stock::Goats => "goats",
            Stock::Sheep => "sheep",
            Stock::Swine => "swine",
            Stock::Hens => "hens",
            Stock::Rooster => "rooster",
            Stock::Geese => "geese",
            Stock::Ducks => "ducks",
            Stock::Dog => "dog",
        }
    }
}

/// Where a herd lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HerdPlace {
    /// A farm's fenced paddock (its index in `farmland.paddocks`).
    Paddock(usize),
    /// A farm's yard (its index in `farmland.farms`).
    Yard(usize),
    /// An outfield strip (its index in `farmland.fields`).
    Field(usize),
    /// Round a hen house (its index in `plan.fixtures`).
    HenHouse(usize),
}

/// One herd: where, who and what draws them.
#[derive(Clone, Debug, PartialEq)]
pub struct HerdPlan {
    pub place: HerdPlace,
    /// The pen's outline (x, z pairs, counter-clockwise).
    pub pen: Poly,
    /// Kinds and how many of each.
    pub stock: Vec<(Stock, usize)>,
    /// Spots that draw them now and then (a trough, a gate, a hen house).
    pub draws: Vec<[f64; 2]>,
    /// For the herd's own dice.
    pub seed: u32,
}

impl HerdPlan {
    /// How many animals in all.
    pub fn count(&self) -> usize {
        self.stock.iter().map(|(_, n)| n).sum()
    }
}

/// Which stock a culture keeps in its paddocks, and how often.
fn paddock_mix(culture: &str) -> &'static [(f64, &'static [(Stock, f64)])] {
    // (weight, [(stock, share of the paddock's head count)])
    const CATTLE: &[(Stock, f64)] = &[(Stock::Cattle, 0.75), (Stock::Calves, 0.25)];
    const HORSES: &[(Stock, f64)] = &[(Stock::Horses, 1.0)];
    const DONKEY_GOATS: &[(Stock, f64)] = &[(Stock::Donkeys, 0.3), (Stock::Goats, 0.7)];
    const GOATS: &[(Stock, f64)] = &[(Stock::Goats, 1.0)];
    const SWINE: &[(Stock, f64)] = &[(Stock::Swine, 1.0)];
    const SHEEP: &[(Stock, f64)] = &[(Stock::Sheep, 1.0)];
    const DONKEYS: &[(Stock, f64)] = &[(Stock::Donkeys, 1.0)];
    match culture {
        "halfling" => &[
            (3.0, SWINE),
            (2.0, GOATS),
            (2.0, DONKEYS),
            (2.0, CATTLE),
            (1.0, SHEEP),
        ],
        "frontier" => &[(4.0, CATTLE), (3.0, HORSES), (2.0, SWINE), (1.0, GOATS)],
        "coastal" | "valenport" => &[
            (3.0, DONKEY_GOATS),
            (2.0, GOATS),
            (2.0, CATTLE),
            (1.0, HORSES),
            (1.0, SWINE),
        ],
        _ => &[
            (4.0, CATTLE),
            (2.5, HORSES),
            (1.5, SWINE),
            (1.0, DONKEY_GOATS),
            (1.0, SHEEP),
        ],
    }
}

/// Splits `n` head over shares, at least one of the first.
fn split(n: usize, mix: &[(Stock, f64)], r: &mut Rng) -> Vec<(Stock, usize)> {
    let mut out: Vec<(Stock, usize)> = Vec::new();
    let mut left = n;
    for (i, &(s, share)) in mix.iter().enumerate() {
        let k = if i + 1 == mix.len() {
            left
        } else {
            let want = n as f64 * share + r.range(-0.4, 0.4);
            (want.round().max(if i == 0 { 1.0 } else { 0.0 }) as usize).min(left)
        };
        left -= k;
        if k > 0 {
            out.push((s, k));
        }
    }
    out
}

/// A circle as a pen (counter-clockwise).
fn circle(cx: f64, cz: f64, r: f64) -> Poly {
    (0..12)
        .flat_map(|i| {
            let a = i as f64 / 12.0 * std::f64::consts::TAU;
            [cx + r * a.cos(), cz + r * a.sin()]
        })
        .collect()
}

/// The herds of a planned town (none without farmland or hen houses).
pub fn plan_livestock(plan: &TownPlan) -> Vec<HerdPlan> {
    let culture = plan.culture.name.as_str();
    let land = &plan.farmland;
    let mut out = Vec::new();
    let rng = |parts: &[super::rng::Part]| Rng::new(derive_seed(plan.seed, parts));
    let weights: Vec<f64> = paddock_mix(culture).iter().map(|m| m.0).collect();
    // Paddocks: the few kept by the farm.
    for p in &land.paddocks {
        let mut r = rng(&["livestock".into(), "paddock".into(), p.id.into()]);
        let mix = paddock_mix(culture)[r.weighted_index(&weights)].1;
        let mut n = p.animals.max(1) as usize;
        // Goats and swine come in more heads than cows and horses.
        if mix
            .iter()
            .any(|(s, _)| matches!(s, Stock::Goats | Stock::Swine | Stock::Sheep))
        {
            n += r.int(1, 3) as usize;
        }
        let [gx, gz, into] = p.gate;
        // The trough and the gate draw them: they stand along the trough's
        // far side (inside the paddock), or a step inside the gate.
        let (ix, iz) = (into.cos(), into.sin());
        let inside = [gx + ix * 2.0, gz + iz * 2.0];
        let trough = (plan.fixtures.iter())
            .filter(|x| x.kind == FixtureKind::Trough && point_in_poly(&p.poly, x.x, x.z))
            .min_by(|a, b| {
                let d = |x: &&super::town::Fixture| (x.x - gx).powi(2) + (x.z - gz).powi(2);
                d(a).total_cmp(&d(b))
            });
        let mut draws = vec![inside];
        if let Some(t) = trough {
            draws.insert(0, [t.x + ix * 1.1, t.z + iz * 1.1]);
        }
        out.push(HerdPlan {
            place: HerdPlace::Paddock(p.id),
            pen: p.poly.clone(),
            stock: split(n, mix, &mut r),
            draws,
            seed: r.next_u32(),
        });
    }
    // Yards: poultry round the farm's hen house; a dog, a cat.
    for f in &land.farms {
        let mut r = rng(&["livestock".into(), "yard".into(), f.id.into()]);
        let coop = (plan.fixtures.iter())
            .find(|x| x.kind == FixtureKind::Chickens && point_in_poly(&f.yard, x.x, x.z));
        let mut stock = vec![(Stock::Hens, r.int(4, 7) as usize), (Stock::Rooster, 1)];
        let geese = if culture == "halfling" { 0.7 } else { 0.4 };
        if r.chance(geese) {
            stock.push((Stock::Geese, r.int(2, 4) as usize));
        }
        if r.chance(0.2) {
            stock.push((Stock::Ducks, r.int(2, 4) as usize));
        }
        if r.chance(0.55) {
            stock.push((Stock::Dog, 1));
        }
        let mut draws: Vec<[f64; 2]> = coop.map(|c| [c.x, c.z]).into_iter().collect();
        draws.push(poly_centroid(&f.yard));
        out.push(HerdPlan {
            place: HerdPlace::Yard(f.id),
            pen: f.yard.clone(),
            stock,
            draws,
            seed: r.next_u32(),
        });
    }
    // Hen houses outside the farm yards (cottage back yards): a few hens.
    for fx in plan
        .fixtures
        .iter()
        .filter(|x| x.kind == FixtureKind::Chickens)
    {
        if land
            .farms
            .iter()
            .any(|f| point_in_poly(&f.yard, fx.x, fx.z))
        {
            continue;
        }
        let mut r = rng(&["livestock".into(), "hens".into(), fx.id.into()]);
        // In front of the ramp (the coop's +v side).
        let (s, c) = fx.yaw.sin_cos();
        let (vx, vz) = (-s, c);
        let (cx, cz) = (fx.x + vx * 2.3, fx.z + vz * 2.3);
        let mut stock = vec![(Stock::Hens, r.int(3, 5) as usize)];
        if r.chance(0.5) {
            stock.push((Stock::Rooster, 1));
        }
        out.push(HerdPlan {
            place: HerdPlace::HenHouse(fx.id),
            pen: circle(cx, cz, 2.0),
            stock,
            draws: vec![[fx.x + vx * 1.2, fx.z + vz * 1.2]],
            seed: r.next_u32(),
        });
    }
    // The outfield: pastures carry the village herd, fallow now and then a
    // flock. Big strips only (a herd needs room).
    for field in &land.fields {
        if field.paddock.is_some() {
            continue;
        }
        let area = poly_area(&field.poly).abs();
        let mut r = rng(&["livestock".into(), "field".into(), field.id.into()]);
        let stock = match field.crop {
            CropKind::Pasture if area > 600.0 => {
                let n = ((area / 450.0) as i64).clamp(4, 12) + r.int(-1, 1);
                let sheep = match culture {
                    "halfling" | "coastal" | "valenport" => 0.55,
                    "frontier" => 0.25,
                    _ => 0.4,
                };
                if r.chance(sheep) {
                    vec![(Stock::Sheep, (n + 3) as usize)]
                } else {
                    let calves = (n / 4).max(1);
                    vec![
                        (Stock::Cattle, (n - calves) as usize),
                        (Stock::Calves, calves as usize),
                    ]
                }
            }
            CropKind::Fallow if area > 500.0 && r.chance(0.35) => {
                let n = r.int(4, 9) as usize;
                if r.chance(0.6) {
                    vec![(Stock::Sheep, n)]
                } else {
                    vec![(Stock::Goats, n.min(6))]
                }
            }
            _ => continue,
        };
        out.push(HerdPlan {
            place: HerdPlace::Field(field.id),
            pen: field.poly.clone(),
            stock,
            draws: Vec::new(),
            seed: r.next_u32(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, TownSite};

    #[test]
    fn a_halfling_paddock_gets_stock_even_without_household_yards() {
        use crate::settlement::{farmland::Paddock, town::Culture};
        let flat = |_: f64, _: f64| 0.;
        let mut plan = plan_town(&TownSite::new(5, 0., 0., 0., &flat));
        plan.culture = Culture::halfling();
        plan.yards.clear();
        plan.farmland.paddocks = vec![Paddock {
            id: 0,
            poly: vec![0., 0., 15., 0., 15., 12., 0., 12.],
            farm: 0,
            animals: 2,
            gate: [0., 6., 0.],
        }];
        let herds = plan_livestock(&plan);
        let herd = herds
            .iter()
            .find(|h| h.place == HerdPlace::Paddock(0))
            .unwrap();
        assert_eq!(herd.pen, plan.farmland.paddocks[0].poly);
        assert!(herd.count() >= 2);
    }

    #[test]
    #[ignore = "full"]
    fn a_farming_village_keeps_animals_in_its_paddocks_yards_and_pastures() {
        let height = |_x: f64, _z: f64| 0.0;
        let mut site = TownSite::new(7, 0.0, 0.0, 2.0, &height);
        site.farmland = true;
        let plan = plan_town(&site);
        let herds = plan_livestock(&plan);
        assert!(!plan.farmland.paddocks.is_empty());
        let paddocks = herds
            .iter()
            .filter(|h| matches!(h.place, HerdPlace::Paddock(_)));
        assert_eq!(paddocks.count(), plan.farmland.paddocks.len());
        for h in &herds {
            assert!(h.count() > 0, "{h:?}");
            assert!(h.pen.len() >= 6);
        }
        assert!(herds
            .iter()
            .any(|h| h.stock.iter().any(|s| s.0 == Stock::Hens)));
        // The same town keeps the same animals.
        assert_eq!(herds, plan_livestock(&plan_town(&site)));
    }
}
