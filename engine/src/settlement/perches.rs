//! Where a town's cats walk and climb (for [`crate::cats`]): the open ground
//! between its houses and fixtures, and the raised places a cat likes,
//! barrel lids, the rim of a well, benches and the posts of the yard fences.

use super::dress::{yard_fence_spans, FENCE_POST_TOP};
use super::fixtures::{fixture_blocks, BENCH_SEAT};
use super::geom2::point_in_poly;
use super::town::{dist_to_poly, Fixture, FixtureKind, TownPlan};
use crate::cats::CatSpot;
use glam::Vec3;

/// A barrel's lid (m above the ground at its foot).
const BARREL_TOP: f64 = 0.92;
/// A well's rim, and how far from the middle a cat sits on it.
const WELL_RIM: (f64, f64) = (0.76, 0.69);

/// How much a cat likes a fence post against a barrel lid or a bench: a
/// town has hundreds of posts and a dozen barrels, and a post only has room
/// to sit.
const POST_LIKING: f32 = 0.05;

/// The raised places a cat can jump onto in a planned town, in plan
/// coordinates (the same as the town's), on the ground `height` gives.
/// Every second yard-fence post (none where the culture plants hedges);
/// posts are liked less than lids, rims and benches, and only sat on.
pub fn cat_spots(plan: &TownPlan, height: &dyn Fn(f64, f64) -> f64) -> Vec<CatSpot> {
    let at = |x: f64, z: f64, up: f64| Vec3::new(x as f32, (height(x, z) + up) as f32, z as f32);
    let mut out = Vec::new();
    for f in &plan.fixtures {
        let (c, n) = (f.yaw.cos(), f.yaw.sin());
        match f.kind {
            FixtureKind::Barrel => out.push(CatSpot::new(at(f.x, f.z, BARREL_TOP))),
            FixtureKind::Well => {
                // On the rim, the two sides across the winding frame.
                for s in [-1.0, 1.0] {
                    let (x, z) = (f.x + c * WELL_RIM.1 * s, f.z + n * WELL_RIM.1 * s);
                    out.push(CatSpot::new(at(x, z, WELL_RIM.0)).liked(0.7));
                }
            }
            FixtureKind::Bench => {
                // Towards one end of the seat, which runs across the yaw.
                let (x, z) = (f.x - n * 0.55, f.z + c * 0.55);
                out.push(CatSpot::new(at(x, z, BENCH_SEAT)));
            }
            _ => {}
        }
    }
    if !plan.culture.hedges {
        for (i, [x0, z0, ..]) in yard_fence_spans(plan, &|_, _| true).into_iter().enumerate() {
            if i % 2 == 0 {
                out.push(
                    CatSpot::new(at(x0, z0, FENCE_POST_TOP + 0.02))
                        .liked(POST_LIKING)
                        .narrow(),
                );
            }
        }
    }
    out
}

/// Can a cat walk at (x, z)? Not inside or right against a house, and not
/// through a fixture (a well, a stall, a barrel). Water and the land beyond
/// the town are the game's to add.
pub fn cat_ground(plan: &TownPlan, x: f64, z: f64) -> bool {
    !plan
        .buildings
        .iter()
        .any(|b| point_in_poly(&b.poly, x, z) || dist_to_poly(&b.poly, x, z) < 0.25)
        && !plan.fixtures.iter().any(|f| {
            fixture_blocks(f, x, z, 0.12) || (f.kind == FixtureKind::Garden && in_bed(f, x, z))
        })
}

/// Inside a garden's raised beds (walked over by people, not by cats: the
/// beds' plants would hide them).
fn in_bed(f: &Fixture, x: f64, z: f64) -> bool {
    let (dx, dz) = (x - f.x, z - f.z);
    let (c, n) = (f.yaw.cos(), f.yaw.sin());
    (dx * c + dz * n).abs() < 1.1 && (-dx * n + dz * c).abs() < 1.15
}
