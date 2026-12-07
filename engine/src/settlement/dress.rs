//! Dressing a planned town: the things that make it lived in and that the
//! plan itself does not place, drawn from the plan alone (same plan, same
//! dressing). Fences round the back yards here; the dressing of buildings
//! and fixtures (thatch rolls, wares, log stacks, hens) is drawn with them
//! when `dress` is on.

use std::collections::HashSet;

use super::building::{wobble, BuildingMat, BuildingMesh, Frame, Out, Rgb};
use super::geom2::point_in_poly;
use super::town::{dist_to_line, dist_to_poly, TownPlan};

/// A colour a little lighter or darker (`w` in -1..1).
fn shade(c: Rgb, w: f64) -> Rgb {
    c.map(|v| (v as f64 * (1.0 + 0.14 * w)).clamp(0.0, 255.0) as u8)
}

/// Grey, weathered fence wood.
const FENCE: Rgb = [150, 138, 118];
/// Hedge leaves (over the grass texture).
const HEDGE: Rgb = [150, 172, 128];
/// How far apart a fence's posts stand (m).
const POST_STEP: f64 = 1.7;

/// The stretches of yard fence between two posts, `[x0, z0, x1, z1]` in
/// plan coordinates: along the edges of the back yards, where they do not run
/// into a house, a street or the market. Only the edges whose middle `take`
/// accepts; an edge two yards share comes once.
pub fn yard_fence_spans(plan: &TownPlan, take: &dyn Fn(f64, f64) -> bool) -> Vec<[f64; 4]> {
    let mut done: HashSet<(i64, i64)> = HashSet::new();
    let free = |x: f64, z: f64| -> bool {
        if point_in_poly(&plan.market, x, z) {
            return false;
        }
        if plan
            .buildings
            .iter()
            .any(|b| point_in_poly(&b.poly, x, z) || dist_to_poly(&b.poly, x, z) < 0.6)
        {
            return false;
        }
        !plan
            .streets
            .iter()
            .any(|s| dist_to_line(&s.pts, x, z) < s.width / 2.0 + 0.4)
    };
    let mut spans = Vec::new();
    for y in &plan.yards {
        let p = &y.outer;
        let k = p.len() / 2;
        for i in 0..k {
            let j = (i + 1) % k;
            let (ax, az, bx, bz) = (p[i * 2], p[i * 2 + 1], p[j * 2], p[j * 2 + 1]);
            let len = (bx - ax).hypot(bz - az);
            if len < 0.5 {
                continue;
            }
            let (mx, mz) = ((ax + bx) / 2.0, (az + bz) / 2.0);
            if !take(mx, mz) || !done.insert(((mx * 2.0).round() as i64, (mz * 2.0).round() as i64))
            {
                continue;
            }
            let steps = (len / POST_STEP).ceil().max(1.0) as usize;
            let at = |t: f64| (ax + (bx - ax) * t, az + (bz - az) * t);
            for s in 0..steps {
                let (t0, t1) = (s as f64 / steps as f64, (s + 1) as f64 / steps as f64);
                let ((x0, z0), (x1, z1)) = (at(t0), at(t1));
                let (cx, cz) = at((t0 + t1) / 2.0);
                if free(x0, z0) && free(x1, z1) && free(cx, cz) {
                    spans.push([x0, z0, x1, z1]);
                }
            }
        }
    }
    spans
}

/// How high a yard fence's posts stand (m above the ground at their foot).
pub const FENCE_POST_TOP: f64 = 1.05;

/// Split-rail fences along the edges of the back yards (see
/// [`yard_fence_spans`]); posts on the ground `height` gives. Only the
/// stretches whose middle `take` accepts are drawn. Positions relative to
/// `origin`.
pub fn yard_fences(
    plan: &TownPlan,
    height: &dyn Fn(f64, f64) -> f64,
    origin: [f64; 3],
    take: &dyn Fn(f64, f64) -> bool,
) -> BuildingMesh {
    let mut o = Out {
        t: Frame {
            cx: 0.0,
            cz: 0.0,
            ux: 1.0,
            uz: 0.0,
            vx: 0.0,
            vz: 1.0,
            y: 0.0,
            o: origin,
        },
        m: BuildingMesh::default(),
        dress: true,
        open: false,
    };
    let mut n = 0u32;
    for [x0, z0, x1, z1] in yard_fence_spans(plan, take) {
        n += 1;
        let (g0, g1) = (height(x0, z0), height(x1, z1));
        if plan.culture.hedges {
            // A clipped hedge: a lumpy loaf of leaves, a man's height or less.
            let c = shade(HEDGE, wobble(n, 23) * 0.5);
            let (ex, ez) = ((x1 - x0) * 0.06, (z1 - z0) * 0.06);
            o.tube(
                [x0 - ex, g0 + 0.35, z0 - ez],
                [x1 + ex, g1 + 0.35, z1 + ez],
                0.5,
                7,
                0.18,
                n,
                BuildingMat::Turf,
                c,
            );
            o.tube(
                [x0, g0 + 0.75, z0],
                [x1, g1 + 0.75, z1],
                0.4,
                6,
                0.25,
                n + 500,
                BuildingMat::Turf,
                c,
            );
            continue;
        }
        // A post at the start of each run (and one at its end), two rails.
        let lean = 0.03 * wobble(n, 77);
        // Round, barked poles: posts a hand across, rails thinner.
        for (k, (x, z, g)) in [(x0, z0, g0), (x1, z1, g1)].into_iter().enumerate() {
            let c = shade(FENCE, wobble(n * 2 + k as u32, 5));
            o.tube(
                [x, g - 0.2, z],
                [x + lean, g + FENCE_POST_TOP, z],
                0.06,
                7,
                0.08,
                n,
                BuildingMat::Oak,
                c,
            );
        }
        for (h, sag) in [(0.45, 0.02), (0.9, 0.03)] {
            let w = sag * wobble(n, 91 + (h * 10.0) as u32);
            // Rails run a little past their posts.
            let (ex, ez) = ((x1 - x0) * 0.04, (z1 - z0) * 0.04);
            o.tube(
                [x0 - ex, g0 + h, z0 - ez],
                [x1 + ex, g1 + h + w, z1 + ez],
                0.04,
                6,
                0.1,
                n + 1000,
                BuildingMat::Oak,
                shade(FENCE, wobble(n, 17)),
            );
        }
    }
    o.m
}
