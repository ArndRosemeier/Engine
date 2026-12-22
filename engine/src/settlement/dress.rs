//! Dressing a planned town: the things that make it lived in and that the
//! plan itself does not place, drawn from the plan alone (same plan, same
//! dressing). Fences round the back yards here; the dressing of buildings
//! and fixtures (thatch rolls, wares, log stacks, hens) is drawn with them
//! when `dress` is on.

use super::building::{wobble, BuildingMat, BuildingMesh, Frame, Out, Rgb};
use super::geom2::point_in_poly;
use super::town::{dist_to_line, dist_to_poly, FixtureKind, TownPlan};
use crate::flat;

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

/// A yard thinner than this (twice its area over its outline, m) is a
/// leftover scrap between plots: no fence goes round it.
const SLIVER_M: f64 = 2.5;
/// A stretch this close to one already fenced (m) is the same edge seen from
/// the next yard: it is fenced once.
const TWIN_M: f64 = 0.9;

/// The stretches of yard fence between two posts, `[x0, z0, x1, z1]` in
/// plan coordinates: along the edges of the back yards, where they do not run
/// into a house, a street or the market. Only the edges whose middle `take`
/// accepts. Each edge is fenced once, however many yards share it, no fence
/// crosses another. Empty plots and thin slivers get none. The bigger
/// yards are fenced first and keep theirs. The same plan always gives the
/// same fences, whatever `take` is.
pub fn yard_fence_spans(plan: &TownPlan, take: &dyn Fn(f64, f64) -> bool) -> Vec<[f64; 4]> {
    all_yard_spans(plan)
        .into_iter()
        .filter(|(_, [mx, mz])| take(*mx, *mz))
        .map(|(span, _)| span)
        .collect()
}

/// Every yard fence stretch with the middle of the yard edge it is on.
fn all_yard_spans(plan: &TownPlan) -> Vec<([f64; 4], [f64; 2])> {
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
    // Subdivision also produces leftover plots between houses. Only working
    // yards can claim a boundary. Farm paddocks have their own fences.
    let uses: Vec<_> = plan
        .fixtures
        .iter()
        .filter(|f| {
            matches!(
                f.kind,
                FixtureKind::Garden | FixtureKind::Washline | FixtureKind::Chickens
            )
        })
        .collect();
    // Bigger yards first; slivers left out.
    let mut order: Vec<(f64, usize)> = Vec::new();
    for (i, y) in plan.yards.iter().enumerate() {
        if !uses.iter().any(|f| y.contains(f.x, f.z)) {
            continue;
        }
        let p = &y.outer;
        let k = p.len() / 2;
        let (mut a2, mut per) = (0.0, 0.0);
        for i in 0..k {
            let j = (i + 1) % k;
            a2 += p[i * 2] * p[j * 2 + 1] - p[j * 2] * p[i * 2 + 1];
            per += (p[j * 2] - p[i * 2]).hypot(p[j * 2 + 1] - p[i * 2 + 1]);
        }
        let area = a2.abs() / 2.0;
        if per > 0.0 && 2.0 * area / per >= SLIVER_M {
            order.push((area, i));
        }
    }
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut done = SpanGrid::default();
    let mut spans = Vec::new();
    let mut fenced: Vec<&super::clip::Shape> = Vec::new();
    let mut candidates = Vec::new();
    for (_, yi) in order {
        candidates.clear();
        let p = &plan.yards[yi].outer;
        // (Nothing inside a bigger yard fenced before: where yards overlap, it holds the ground.)
        let inside = |x: f64, z: f64| fenced.iter().any(|q| q.contains(x, z));
        let k = p.len() / 2;
        for i in 0..k {
            let j = (i + 1) % k;
            let (ax, az, bx, bz) = (p[i * 2], p[i * 2 + 1], p[j * 2], p[j * 2 + 1]);
            let len = (bx - ax).hypot(bz - az);
            if len < 0.5 {
                continue;
            }
            let mid = [(ax + bx) / 2.0, (az + bz) / 2.0];
            let steps = (len / POST_STEP).ceil().max(1.0) as usize;
            let at = |t: f64| (ax + (bx - ax) * t, az + (bz - az) * t);
            for s in 0..steps {
                let (t0, t1) = (s as f64 / steps as f64, (s + 1) as f64 / steps as f64);
                let ((x0, z0), (x1, z1)) = (at(t0), at(t1));
                let (cx, cz) = at((t0 + t1) / 2.0);
                let span = [x0, z0, x1, z1];
                if free(x0, z0)
                    && free(x1, z1)
                    && free(cx, cz)
                    && !inside(cx, cz)
                    && done.clear(span)
                {
                    done.add(span);
                    candidates.push((span, mid));
                }
            }
        }
        // Decide on a whole boundary before splitting it between render cells.
        // Clipping an irregular yard often leaves isolated rails and straight
        // strips across empty ground. Keep one connected return per yard.
        spans.extend_from_slice(yard_boundary(&mut candidates));
        fenced.push(&plan.yards[yi]);
    }
    spans
}

type YardSpan = ([f64; 4], [f64; 2]);

fn yard_boundary(spans: &mut [YardSpan]) -> &[YardSpan] {
    use super::geom2::dist_sq_point_seg;
    if spans.is_empty() {
        return spans;
    }
    let joins = |a: &YardSpan, b: &YardSpan| flat::dist([a.0[2], a.0[3]], [b.0[0], b.0[1]]) < 0.001;
    // A cut on the far side of the polygon can leave a single run
    // straddling vertex zero. Start just after a gap.
    if let Some(i) = spans.windows(2).position(|w| !joins(&w[0], &w[1])) {
        spans.rotate_left(i + 1);
    }
    let mut best = &spans[..0];
    let mut longest = 0.0;
    for run in spans.chunk_by(joins) {
        let [ax, az, ..] = run[0].0;
        let [_, _, bx, bz] = run[run.len() - 1].0;
        let length: f64 = run
            .iter()
            .map(|([x, z, u, v], _)| (u - x).hypot(v - z))
            .sum();
        // At least four bays, wrapping far enough round the garden that
        // the return is visible (one bay away from the end-to-end chord).
        if length >= 4.0 * POST_STEP
            && length > longest
            && run.iter().any(|([x, z, ..], _)| {
                dist_sq_point_seg(*x, *z, ax, az, bx, bz) >= POST_STEP.powi(2)
            })
        {
            best = run;
            longest = length;
        }
    }
    best
}

/// The fence stretches laid so far, by 4 m cell, to find a twin or a
/// crossing near a new one.
#[derive(Default)]
struct SpanGrid {
    cells: std::collections::HashMap<(i64, i64), Vec<[f64; 4]>>,
}

impl SpanGrid {
    const CELL: f64 = 4.0;

    fn keys(s: [f64; 4]) -> impl Iterator<Item = (i64, i64)> {
        let k = |v: f64| (v / Self::CELL).floor() as i64;
        let (i0, i1) = (k(s[0].min(s[2]) - TWIN_M), k(s[0].max(s[2]) + TWIN_M));
        let (j0, j1) = (k(s[1].min(s[3]) - TWIN_M), k(s[1].max(s[3]) + TWIN_M));
        (i0..=i1).flat_map(move |i| (j0..=j1).map(move |j| (i, j)))
    }

    fn add(&mut self, s: [f64; 4]) {
        for key in Self::keys(s) {
            self.cells.entry(key).or_default().push(s);
        }
    }

    /// Whether `s` neither runs along a stretch already laid nor crosses one.
    fn clear(&self, s: [f64; 4]) -> bool {
        let (a, b) = ([s[0], s[1]], [s[2], s[3]]);
        let m = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
        for key in Self::keys(s) {
            for t in self.cells.get(&key).into_iter().flatten() {
                let (c, d) = ([t[0], t[1]], [t[2], t[3]]);
                if twins(a, b, m, c, d) {
                    return false;
                }
                let o = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
                    (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
                };
                if o(c, d, a) * o(c, d, b) < -1e-6 && o(a, b, c) * o(a, b, d) < -1e-6 {
                    return false;
                }
            }
        }
        true
    }
}

/// Whether `a`..`b` (middle `m`) runs beside `c`..`d`, nearly parallel and
/// within [`TWIN_M`]: its middle falls between `c` and `d`, not beyond an end
/// (the next stretch along the same line, or round a corner, is no twin).
fn twins(a: [f64; 2], b: [f64; 2], m: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let (ux, uz) = (b[0] - a[0], b[1] - a[1]);
    let (dx, dz) = (d[0] - c[0], d[1] - c[1]);
    let (lu, ld) = (ux.hypot(uz), dx.hypot(dz));
    if lu < 1e-9 || ld < 1e-9 || ((ux * dx + uz * dz) / (lu * ld)).abs() < 0.85 {
        return false;
    }
    let t = ((m[0] - c[0]) * dx + (m[1] - c[1]) * dz) / (ld * ld);
    if !(0.02..=0.98).contains(&t) {
        return false;
    }
    (m[0] - c[0] - dx * t).hypot(m[1] - c[1] - dz * t) < TWIN_M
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
    let mut posts = Vec::new();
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
        // Round, barked poles: posts a hand across, rails thinner.
        for (x, z, g) in [(x0, z0, g0), (x1, z1, g1)] {
            // The next run's first post is this run's last: one post for both.
            if posts
                .iter()
                .any(|p: &[f64; 2]| (p[0] - x).hypot(p[1] - z) < 0.15)
            {
                continue;
            }
            posts.push([x, z]);
            // By its place: two parts of the town that both draw it draw the same one.
            let own = (x * 8.0).round() as i64 as u32 ^ ((z * 8.0).round() as i64 as u32) << 12;
            let lean = 0.03 * wobble(own, 77);
            let c = shade(FENCE, wobble(own, 5));
            o.tube(
                [x, g - 0.2, z],
                [x + lean, g + FENCE_POST_TOP, z],
                0.06,
                7,
                0.08,
                own,
                BuildingMat::Oak,
                c,
            );
        }
        for (h, sag) in [(0.45, 0.02), (0.9, 0.03)] {
            let w = sag * wobble(n, 91 + (h * 10.0) as u32);
            // Rails run a little past their posts, over or under the next run's.
            let len = (x1 - x0).hypot(z1 - z0).max(1e-6);
            let along = (x0 * (x1 - x0) + z0 * (z1 - z0)) / (len * len);
            let h = h + if along.round() as i64 % 2 == 0 {
                0.045
            } else {
                -0.045
            };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::clip::Shape;
    use crate::settlement::town::{plan_town, Fixture, TownSite};

    fn square(x0: f64, z0: f64, x1: f64, z1: f64) -> Shape {
        Shape {
            outer: vec![x0, z0, x1, z0, x1, z1, x0, z1],
            holes: Vec::new(),
        }
    }

    #[test]
    fn yard_boundary_wraps_a_corner_and_drops_isolated_rails() {
        let edge = |a, b, c, d| ([a, b, c, d], [0., 0.]);
        let mut spans = vec![
            edge(0., 0., 1.5, 0.),
            edge(1.5, 0., 3., 0.),
            edge(3., 0., 4.5, 0.),
            edge(9., 6., 9., 7.),
            edge(0., 3., 0., 1.5),
            edge(0., 1.5, 0., 0.),
        ];
        assert_eq!(yard_boundary(&mut spans).len(), 5);
        let mut strip: Vec<_> = (0..8)
            .map(|i| edge(i as f64, 0., (i + 1) as f64, 0.))
            .collect();
        assert!(yard_boundary(&mut strip).is_empty());
        assert!(yard_boundary(&mut spans[..2]).is_empty());
    }

    fn fixture(kind: FixtureKind, x: f64, z: f64) -> Fixture {
        Fixture {
            id: 0,
            kind,
            x,
            z,
            yaw: 0.,
            building: None,
        }
    }

    #[test]
    fn only_working_yards_get_mesh_collision_and_fence_posts() {
        use crate::settlement::{perches::cat_spots, solids::yard_fence_solids, town::Culture};
        let flat = |_: f64, _: f64| 0.0;
        let mut plan = plan_town(&TownSite::new(5, 0., 0., 0., &flat));
        plan.buildings.clear();
        plan.streets.clear();
        plan.market.clear();
        plan.yards = vec![square(0., 0., 10., 10.)];
        plan.yards[0].holes.push(square(3., 3., 7., 7.).outer);
        for culture in [Culture::halfling(), Culture::human()] {
            plan.culture = culture;
            for (kind, x, used) in [
                (FixtureKind::Garden, 5., false), // In the cut-out.
                (FixtureKind::Chickens, 12., false),
                (FixtureKind::Woodpile, 2., false),
                (FixtureKind::Garden, 2., true),
                (FixtureKind::Washline, 2., true),
                (FixtureKind::Chickens, 2., true),
            ] {
                plan.fixtures = vec![fixture(kind, x, 5.)];
                let mesh = yard_fences(&plan, &flat, [0.; 3], &|_, _| true);
                assert_eq!(!mesh.index.is_empty(), used);
                assert_eq!(!yard_fence_solids(&plan, &flat).is_empty(), used);
                assert_eq!(
                    !cat_spots(&plan, &flat).is_empty(),
                    used && !plan.culture.hedges
                );
            }
        }
    }

    /// Yards that share an edge fence it once, yards that overlap do not
    /// cross their fences, and a sliver gets none: Grom-Vash's back yards
    /// were a maze of doubled and crossing fences (2026-12-12).
    #[test]
    fn yard_fences_are_single_and_never_cross() {
        let flat = |_: f64, _: f64| 0.0;
        let site = TownSite::new(5, 0.0, 0.0, 0.0, &flat);
        let mut plan = plan_town(&site);
        plan.buildings.clear();
        plan.streets.clear();
        plan.market = vec![-500.0, -500.0, -499.0, -500.0, -499.0, -499.0];
        plan.yards = vec![
            square(0.0, 0.0, 10.0, 10.0),
            // Its neighbour, the shared edge 0.3 m off.
            square(10.3, 0.0, 20.0, 10.0),
            // Overlapping the first.
            square(5.0, 5.0, 14.0, 14.0),
            // A sliver.
            Shape {
                outer: vec![0.0, 30.0, 12.0, 30.0, 12.0, 30.8],
                holes: Vec::new(),
            },
        ];
        plan.fixtures = vec![
            fixture(FixtureKind::Garden, 2., 2.),
            fixture(FixtureKind::Washline, 17., 4.),
            fixture(FixtureKind::Chickens, 8., 12.),
            fixture(FixtureKind::Garden, 6., 30.2),
        ];
        let spans = yard_fence_spans(&plan, &|_, _| true);
        let near_x = |x: f64| {
            spans
                .iter()
                .filter(|s| {
                    (s[0] - x).abs() < 0.05 && (s[2] - x).abs() < 0.05 && s[1].max(s[3]) <= 10.0
                })
                .count()
        };
        // The shared edge: once (the first yard's posts), not twice.
        assert_eq!(near_x(10.0) + near_x(10.3), 6, "{spans:?}");
        // The first yard is fenced all round: 4 edges of 6 stretches.
        let first = spans
            .iter()
            .filter(|s| s.iter().all(|v| (-0.01..=10.01).contains(v)))
            .filter(|s| {
                let on = |x: f64, z: f64| {
                    x.abs() < 0.01
                        || (x - 10.0).abs() < 0.01
                        || z.abs() < 0.01
                        || (z - 10.0).abs() < 0.01
                };
                on(s[0], s[1]) && on(s[2], s[3]) && on((s[0] + s[2]) / 2.0, (s[1] + s[3]) / 2.0)
            })
            .count();
        assert_eq!(first, 24);
        // No fence crosses another.
        let o = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
            (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        };
        for (i, a) in spans.iter().enumerate() {
            for b in &spans[i + 1..] {
                let (p1, p2, p3, p4) = ([a[0], a[1]], [a[2], a[3]], [b[0], b[1]], [b[2], b[3]]);
                let cross =
                    o(p3, p4, p1) * o(p3, p4, p2) < -1e-6 && o(p1, p2, p3) * o(p1, p2, p4) < -1e-6;
                assert!(!cross, "{a:?} crosses {b:?}");
            }
        }
        // Nothing inside the first yard from the one overlapping it.
        assert!(spans.iter().all(|s| {
            let (cx, cz) = ((s[0] + s[2]) / 2.0, (s[1] + s[3]) / 2.0);
            !(cx > 0.1 && cx < 9.9 && cz > 0.1 && cz < 9.9)
        }));
        // The sliver has none.
        assert!(spans.iter().all(|s| s[1] < 29.0 && s[3] < 29.0));
        // A `take` only picks: the same stretches, split by where their edge's middle is.
        let left = yard_fence_spans(&plan, &|x, _| x < 10.15);
        let right = yard_fence_spans(&plan, &|x, _| x >= 10.15);
        assert_eq!(left.len() + right.len(), spans.len());
    }
}
