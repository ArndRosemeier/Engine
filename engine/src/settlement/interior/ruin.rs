//! A building left to ruin, inside ([`crate::settlement::town::Ruin`]):
//! plaster fallen from the walls down to the stone, boards gone from the
//! floors, litter of plaster, slate, laths and leaves, and where the roof
//! fell in, a hole down through the top ceiling and the floors it broke,
//! ringed with splintered boards and snapped joists, the wreck heaped on the
//! floor that held. The plan carries the holes ([`InteriorFixtureKind::Fallen`])
//! and the heap ([`InteriorFixtureKind::Wreck`]), so drawing, the solids and
//! the walkable floor agree.

use super::{
    well_rects, InteriorFixture, InteriorFixtureKind as K, InteriorPlan, InteriorStorey, Rect,
    DARK, LIME, STONE, TIMBER,
};
use crate::settlement::building::{beam, shade_rgb, BuildingMat, HouseStorey, Out, Rgb, V3};
use crate::settlement::rng::Rng;
use crate::settlement::town::Ruin;

/// How high the wreck under a fallen roof is heaped (m).
const WRECK_H: f64 = 0.85;
const SLATE: Rgb = [112, 116, 122];
const LEAF: [Rgb; 3] = [[132, 96, 52], [104, 82, 46], [150, 120, 62]];

/// Where the roof fell in, cut to the top storey's room.
pub(super) fn roof_hole(plan: &InteriorPlan) -> Option<Rect> {
    let f = plan.ruin?.fall?;
    let st = plan.storeys.last()?;
    let r = Rect {
        a0: (f.a - f.ha).max(st.a0),
        a1: (f.a + f.ha).min(st.a1),
        b0: (f.b - f.hb).max(st.b0),
        b1: (f.b + f.hb).min(st.b1),
    };
    (r.a1 - r.a0 > 0.3 && r.b1 - r.b0 > 0.3).then_some(r)
}

/// The storey the fall came to rest on.
fn landing(plan: &InteriorPlan) -> Option<usize> {
    let f = plan.ruin?.fall?;
    Some((plan.storeys.len() - 1).saturating_sub(f.floors))
}

fn overlaps(f: &InteriorFixture, r: Rect, margin: f64) -> bool {
    (f.a - (r.a0 + r.a1) / 2.0).abs() < f.w / 2.0 + (r.a1 - r.a0) / 2.0 + margin
        && (f.b - (r.b0 + r.b1) / 2.0).abs() < f.d / 2.0 + (r.b1 - r.b0) / 2.0 + margin
}

/// The wreck's footprint on the floor that held: a little inside the hole.
fn wreck_rect(r: Rect) -> Rect {
    let (ma, mb) = ((r.a1 - r.a0) * 0.06, (r.b1 - r.b0) * 0.06);
    Rect {
        a0: r.a0 + ma,
        a1: r.a1 - ma,
        b0: r.b0 + mb,
        b1: r.b1 - mb,
    }
}

/// Marks the plan as ruined, opens the floors the fall broke and heaps its
/// wreck below. What stood where the floor went, or where the wreck lies,
/// is gone; stairs, their wells and the walls stay.
pub(super) fn fall_in(plan: &mut InteriorPlan, r: Ruin) {
    plan.ruin = Some(r);
    let (Some(hole), Some(land)) = (roof_hole(plan), landing(plan)) else {
        return;
    };
    let top = plan.storeys.len() - 1;
    let heap = wreck_rect(hole);
    let keeps = |f: &InteriorFixture| matches!(f.kind, K::Stair | K::Well | K::Rail | K::Door);
    plan.fixtures.retain(|f| {
        keeps(f)
            || f.storey < land
            || (f.storey == land && !overlaps(f, heap, 0.1))
            || (f.storey > land && !overlaps(f, hole, 0.2))
    });
    let inside = |storey: usize, a: f64, b: f64| {
        let r = if storey == land { heap } else { hole };
        storey >= land && a > r.a0 - 0.5 && a < r.a1 + 0.5 && b > r.b0 - 0.5 && b < r.b1 + 0.5
    };
    plan.spots.retain(|s| !inside(s.storey, s.a, s.b));
    plan.routes
        .retain(|w| !w.points.iter().any(|p| inside(w.storey, p[0], p[1])));
    let (a, b) = ((hole.a0 + hole.a1) / 2.0, (hole.b0 + hole.b1) / 2.0);
    for k in land + 1..=top {
        plan.fixtures.push(InteriorFixture {
            kind: K::Fallen,
            storey: k,
            a,
            b,
            w: hole.a1 - hole.a0,
            d: hole.b1 - hole.b0,
            h: 0.0,
        });
    }
    plan.fixtures.push(InteriorFixture {
        kind: K::Wreck,
        storey: land,
        a,
        b,
        w: heap.a1 - heap.a0,
        d: heap.b1 - heap.b0,
        h: WRECK_H,
    });
}

/// Unit axes of a piece turned `yaw` about the upright, then tipped `tilt`
/// about its own length (x) and `roll` about its width (z).
fn axes(yaw: f64, tilt: f64, roll: f64) -> [V3; 3] {
    let (sy, cy) = yaw.sin_cos();
    let (st, ct) = tilt.sin_cos();
    let (sr, cr) = roll.sin_cos();
    // Rz(roll) then Rx(tilt) then Ry(yaw), applied to the unit axes.
    let rot = |v: V3| -> V3 {
        let v = [v[0] * cr - v[1] * sr, v[0] * sr + v[1] * cr, v[2]];
        let v = [v[0], v[1] * ct - v[2] * st, v[1] * st + v[2] * ct];
        [v[0] * cy + v[2] * sy, v[1], -v[0] * sy + v[2] * cy]
    };
    [
        rot([1.0, 0.0, 0.0]),
        rot([0.0, 1.0, 0.0]),
        rot([0.0, 0.0, 1.0]),
    ]
}

/// A box of half sizes `h` round `c` along the axes `ax`.
fn turned_box(o: &mut Out, c: V3, ax: [V3; 3], h: V3, m: BuildingMat, col: Rgb) {
    let p = |i: f64, j: f64, k: f64| -> V3 {
        [
            c[0] + ax[0][0] * h[0] * i + ax[1][0] * h[1] * j + ax[2][0] * h[2] * k,
            c[1] + ax[0][1] * h[0] * i + ax[1][1] * h[1] * j + ax[2][1] * h[2] * k,
            c[2] + ax[0][2] * h[0] * i + ax[1][2] * h[1] * j + ax[2][2] * h[2] * k,
        ]
    };
    let neg = |v: V3| [-v[0], -v[1], -v[2]];
    let faces: [([V3; 4], V3, [f64; 2]); 6] = [
        (
            [
                p(1., -1., -1.),
                p(1., 1., -1.),
                p(1., 1., 1.),
                p(1., -1., 1.),
            ],
            ax[0],
            [h[1], h[2]],
        ),
        (
            [
                p(-1., -1., -1.),
                p(-1., -1., 1.),
                p(-1., 1., 1.),
                p(-1., 1., -1.),
            ],
            neg(ax[0]),
            [h[2], h[1]],
        ),
        (
            [
                p(-1., 1., -1.),
                p(-1., 1., 1.),
                p(1., 1., 1.),
                p(1., 1., -1.),
            ],
            ax[1],
            [h[2], h[0]],
        ),
        (
            [
                p(-1., -1., -1.),
                p(1., -1., -1.),
                p(1., -1., 1.),
                p(-1., -1., 1.),
            ],
            neg(ax[1]),
            [h[0], h[2]],
        ),
        (
            [
                p(-1., -1., 1.),
                p(1., -1., 1.),
                p(1., 1., 1.),
                p(-1., 1., 1.),
            ],
            ax[2],
            [h[0], h[1]],
        ),
        (
            [
                p(-1., -1., -1.),
                p(-1., 1., -1.),
                p(1., 1., -1.),
                p(1., -1., -1.),
            ],
            neg(ax[2]),
            [h[1], h[0]],
        ),
    ];
    for (q, n, [u, v]) in faces {
        o.quad(
            q,
            n,
            [
                [0.0, 0.0],
                [2.0 * u, 0.0],
                [2.0 * u, 2.0 * v],
                [0.0, 2.0 * v],
            ],
            m,
            col,
        );
    }
}

/// A board from `p` (its fixed end) `len` long along the floor direction
/// `dir` (unit, in a b), dropping `droop` radians: splintered boards
/// round a hole.
fn board(o: &mut Out, p: V3, dir: [f64; 2], len: f64, droop: f64, w: f64, col: Rgb) {
    let yaw = dir[1].atan2(dir[0]);
    let ax = axes(-yaw, 0.0, -droop);
    let half = [len / 2.0, 0.014, w / 2.0];
    let c = [
        p[0] + ax[0][0] * half[0],
        p[1] + ax[0][1] * half[0],
        p[2] + ax[0][2] * half[0],
    ];
    turned_box(o, c, ax, half, BuildingMat::Oak, col);
}

/// The broken edge of a hole at height `y`: splintered boards jutting in
/// and hanging, snapped joists under them (`joist_y`: their top).
fn broken_edge(o: &mut Out, r: Rect, y: f64, joist_y: f64, hang: f64, r_: &mut Rng) {
    let edges: [(V3, [f64; 2], [f64; 2], f64); 4] = [
        ([r.a0, y, r.b0], [1.0, 0.0], [0.0, 1.0], r.a1 - r.a0),
        ([r.a1, y, r.b1], [-1.0, 0.0], [0.0, -1.0], r.a1 - r.a0),
        ([r.a1, y, r.b0], [0.0, 1.0], [-1.0, 0.0], r.b1 - r.b0),
        ([r.a0, y, r.b1], [0.0, -1.0], [1.0, 0.0], r.b1 - r.b0),
    ];
    for (start, along, inward, len) in edges {
        let mut s = 0.08;
        while s < len - 0.08 {
            let w = r_.range(0.12, 0.2);
            let p = [start[0] + along[0] * s, y, start[2] + along[1] * s];
            if r_.chance(0.7) {
                let reach = r_.range(0.08, 0.75);
                let droop = r_.range(0.05, hang);
                let tone = r_.range(0.75, 1.1);
                board(o, p, inward, reach, droop, w * 0.9, shade_rgb(TIMBER, tone));
            }
            s += w;
        }
        // Joists run along b: snapped ends jut from the edges across them.
        if inward[1] != 0.0 {
            let mut a = r.a0 + 0.3;
            while a < r.a1 - 0.2 {
                let reach = r_.range(0.15, 0.9);
                let droop = if r_.chance(0.3) {
                    r_.range(0.3, 0.9)
                } else {
                    r_.range(0.0, 0.12)
                };
                let p = [a, joist_y - 0.1, start[2]];
                let ax = axes(-inward[1].atan2(inward[0]), 0.0, -droop);
                let c = [
                    p[0] + ax[0][0] * reach / 2.0,
                    p[1] + ax[0][1] * reach / 2.0,
                    p[2] + ax[0][2] * reach / 2.0,
                ];
                turned_box(o, c, ax, [reach / 2.0, 0.1, 0.09], BuildingMat::Oak, DARK);
                a += 0.75;
            }
        }
    }
}

/// The upper side of the top ceiling round its hole: dusty boards. The hole
/// in the roof is wider here and there, and from above one looks onto them.
fn attic_floor(o: &mut Out, hole: Rect, st: &InteriorStorey) {
    const RIM: f64 = 1.8;
    let y = st.height + 0.012;
    let (a0, a1) = ((hole.a0 - RIM).max(st.a0), (hole.a1 + RIM).min(st.a1));
    let (b0, b1) = ((hole.b0 - RIM).max(st.b0), (hole.b1 + RIM).min(st.b1));
    let sides = [
        [a0, a1, b0, hole.b0],
        [a0, a1, hole.b1, b1],
        [a0, hole.a0, hole.b0, hole.b1],
        [hole.a1, a1, hole.b0, hole.b1],
    ];
    for [a0, a1, b0, b1] in sides {
        if a1 - a0 < 0.02 || b1 - b0 < 0.02 {
            continue;
        }
        o.quad(
            [[a0, y, b0], [a1, y, b0], [a1, y, b1], [a0, y, b1]],
            [0.0, 1.0, 0.0],
            [[a0, b0], [a1, b0], [a1, b1], [a0, b1]],
            BuildingMat::Oak,
            shade_rgb(TIMBER, 0.7),
        );
    }
}

/// What came down through the roof, heaped: a mound of plaster dust and
/// rubble, slates, snapped rafters and laths, one rafter still leaning up
/// to the hole.
pub(super) fn wreck(o: &mut Out, f: &InteriorFixture, ceiling: f64, seed: u32) {
    let mut r = Rng::new(seed ^ 0x3ec4 ^ ((f.a * 10.0) as i32 as u32));
    let (ha, hb) = (f.w / 2.0, f.d / 2.0);
    let height = |a: f64, b: f64| -> f64 {
        let (x, z) = ((a - f.a) / ha, (b - f.b) / hb);
        let d = (x * x + z * z).sqrt();
        let lump = 0.12 * ((a * 3.1).sin() * (b * 2.7).cos());
        (f.h * (1.0 - d * d).max(0.0).powf(0.8) + lump * (1.0 - d).max(0.0)).max(0.0)
    };
    let n = 9;
    let at = |i: usize, j: usize| -> V3 {
        let a = f.a - ha * 1.1 + 2.2 * ha * i as f64 / n as f64;
        let b = f.b - hb * 1.1 + 2.2 * hb * j as f64 / n as f64;
        [a, height(a, b), b]
    };
    let normal = |i: usize, j: usize| -> V3 {
        let (p, e) = (at(i, j), 0.05);
        let ga = (height(p[0] + e, p[2]) - height(p[0] - e, p[2])) / (2.0 * e);
        let gb = (height(p[0], p[2] + e) - height(p[0], p[2] - e)) / (2.0 * e);
        let l = (ga * ga + 1.0 + gb * gb).sqrt();
        [-ga / l, 1.0 / l, -gb / l]
    };
    for i in 0..n {
        for j in 0..n {
            let q = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            if q.iter().all(|p| p[1] < 0.01) {
                continue;
            }
            o.quad_smooth(
                q.map(|p| [p[0], p[1] - 0.01, p[2]]),
                [
                    normal(i, j),
                    normal(i + 1, j),
                    normal(i + 1, j + 1),
                    normal(i, j + 1),
                ],
                q.map(|p| [p[0], p[2]]),
                BuildingMat::Rubble,
                shade_rgb(STONE, 0.82),
            );
        }
    }
    let spot = |r: &mut Rng, spread: f64| -> (f64, f64) {
        (
            f.a + r.range(-ha, ha) * spread,
            f.b + r.range(-hb, hb) * spread,
        )
    };
    // Slates, many still whole, lying any way up.
    for _ in 0..((f.w * f.d * 7.0) as usize).min(160) {
        let (a, b) = spot(&mut r, 1.15);
        let y = height(a, b) + 0.015;
        let ax = axes(r.range(0.0, 6.3), r.range(-0.5, 0.5), r.range(-0.5, 0.5));
        let s = r.range(0.7, 1.1);
        turned_box(
            o,
            [a, y, b],
            ax,
            [0.15 * s, 0.009, 0.1 * s],
            BuildingMat::Slate,
            shade_rgb(SLATE, r.range(0.8, 1.15)),
        );
    }
    // Lumps of plaster and stone.
    for _ in 0..((f.w * f.d * 3.0) as usize).min(70) {
        let (a, b) = spot(&mut r, 1.2);
        let s = r.range(0.06, 0.2);
        let ax = axes(r.range(0.0, 6.3), r.range(-0.6, 0.6), r.range(-0.6, 0.6));
        let (m, c) = if r.chance(0.6) {
            (BuildingMat::Plaster, shade_rgb(LIME, r.range(0.75, 0.95)))
        } else {
            (BuildingMat::Rubble, shade_rgb(STONE, r.range(0.7, 0.95)))
        };
        turned_box(
            o,
            [a, height(a, b) + s * 0.3, b],
            ax,
            [s, s * 0.45, s * 0.8],
            m,
            c,
        );
    }
    // Snapped rafters and laths across the heap.
    for i in 0..((f.w.max(f.d) * 1.4) as usize).clamp(3, 9) {
        let (a, b) = spot(&mut r, 0.8);
        let yaw = r.range(0.0, 6.3);
        let len = if i % 3 == 0 {
            r.range(2.0, 3.6)
        } else {
            r.range(0.8, 1.8)
        };
        let (da, db) = (yaw.cos() * len / 2.0, yaw.sin() * len / 2.0);
        let (pa, pb) = (a - da, b - db);
        let (qa, qb) = (a + da, b + db);
        let t = if i % 3 == 0 { 0.08 } else { 0.03 };
        let col = shade_rgb(DARK, r.range(0.9, 1.4));
        beam(
            o,
            [pa, height(pa, pb) + t, pb],
            [qa, height(qa, qb) + t + r.range(0.0, 0.3), qb],
            t,
            col,
            BuildingMat::Oak,
        );
    }
    // One rafter still leaning from the heap up to the broken edge.
    let up = (ceiling - 0.25).max(1.5);
    let foot = [f.a + ha * 0.3, 0.2, f.b - hb * 0.2];
    beam(
        o,
        foot,
        [f.a - ha * 0.85, up, f.b + hb * 0.95],
        0.075,
        shade_rgb(DARK, 1.2),
        BuildingMat::Oak,
    );
}

/// One storey's decay (see the module comment).
pub(super) fn dress(
    o: &mut Out,
    plan: &InteriorPlan,
    k: usize,
    sh: &HouseStorey,
    ruin: Ruin,
    plastered: bool,
    seed: u32,
) {
    let st = plan.storeys[k];
    let mut r = Rng::new(seed ^ 0x7a11 ^ (k as u32).wrapping_mul(0x9e37));
    let decay = ruin.decay.clamp(0.0, 1.0);
    let top = plan.storeys.len() - 1;
    // The broken edges: this storey's floor where the fall went through it,
    // and its ceiling where the roof or the floor above went.
    for f in plan
        .fixtures
        .iter()
        .filter(|f| f.storey == k && f.kind == K::Fallen)
    {
        let hole = rect_of(f);
        let gap = plan
            .storeys
            .get(k.wrapping_sub(1))
            .map_or(0.2, |below| st.y - (below.y + below.height));
        broken_edge(o, hole, 0.0, -gap, 0.5, &mut r);
    }
    if k == top {
        if let Some(hole) = roof_hole(plan) {
            broken_edge(o, hole, st.height - 0.02, st.height, 1.2, &mut r);
            attic_floor(o, hole, &st);
        }
    }
    if decay <= 0.0 {
        return;
    }
    let taken: Vec<Rect> = plan
        .fixtures
        .iter()
        .filter(|f| f.storey == k)
        .map(rect_of)
        .chain(well_rects(plan, k))
        .chain(plan.stairs.iter().filter(|s| s.storey == k).map(stair_rect))
        .collect();
    let free = |a: f64, b: f64, m: f64| {
        a > st.a0 + m
            && a < st.a1 - m
            && b > st.b0 + m
            && b < st.b1 - m
            && !taken
                .iter()
                .any(|q| a > q.a0 - m && a < q.a1 + m && b > q.b0 - m && b < q.b1 + m)
    };
    let area = (st.a1 - st.a0) * (st.b1 - st.b0);
    // Boards gone from the floor (stone floors keep their flags).
    if !(k == 0 && plan.stone_floor) {
        for _ in 0..(area * decay / 10.0) as usize {
            let (a, b) = (r.range(st.a0, st.a1), r.range(st.b0, st.b1));
            let len = r.range(0.7, 2.2);
            let w = r.range(0.15, 0.2);
            if !free(a, b, len / 2.0) {
                continue;
            }
            o.quad(
                [
                    [a - len / 2.0, 0.004, b - w / 2.0],
                    [a + len / 2.0, 0.004, b - w / 2.0],
                    [a + len / 2.0, 0.004, b + w / 2.0],
                    [a - len / 2.0, 0.004, b + w / 2.0],
                ],
                [0.0, 1.0, 0.0],
                [[0.0, 0.0], [len, 0.0], [len, w], [0.0, w]],
                BuildingMat::Oak,
                [20, 16, 13],
            );
        }
    }
    // Litter: lumps of plaster, broken boards and laths, leaves blown in.
    let near_fall = plan
        .fixtures
        .iter()
        .find(|f| f.storey == k && matches!(f.kind, K::Wreck | K::Fallen))
        .map(rect_of);
    for i in 0..(area * decay * 0.35) as usize {
        let (a, b) = match near_fall {
            Some(h) if i % 2 == 0 => (
                r.range(h.a0 - 2.5, h.a1 + 2.5),
                r.range(h.b0 - 2.5, h.b1 + 2.5),
            ),
            _ => (r.range(st.a0, st.a1), r.range(st.b0, st.b1)),
        };
        if !free(a, b, 0.15) {
            continue;
        }
        let yaw = r.range(0.0, 6.3);
        match r.index(5) {
            0 | 1 => {
                let s = r.range(0.04, 0.13);
                turned_box(
                    o,
                    [a, s * 0.3, b],
                    axes(yaw, r.range(-0.4, 0.4), r.range(-0.4, 0.4)),
                    [s, s * 0.35, s * 0.7],
                    BuildingMat::Plaster,
                    shade_rgb(LIME, r.range(0.7, 0.92)),
                );
            }
            2 => {
                let len = r.range(0.4, 1.3);
                turned_box(
                    o,
                    [a, 0.02, b],
                    axes(yaw, 0.0, r.range(-0.08, 0.08)),
                    [len / 2.0, 0.014, r.range(0.025, 0.08)],
                    BuildingMat::Oak,
                    shade_rgb(TIMBER, r.range(0.7, 1.1)),
                );
            }
            3 if near_fall.is_some() => {
                turned_box(
                    o,
                    [a, 0.012, b],
                    axes(yaw, r.range(-0.2, 0.2), r.range(-0.2, 0.2)),
                    [0.15, 0.009, 0.1],
                    BuildingMat::Slate,
                    shade_rgb(SLATE, r.range(0.8, 1.1)),
                );
            }
            _ => {
                for _ in 0..r.int(3, 8) {
                    let (la, lb) = (a + r.range(-0.4, 0.4), b + r.range(-0.4, 0.4));
                    let s = r.range(0.035, 0.06);
                    turned_box(
                        o,
                        [la, 0.006, lb],
                        axes(r.range(0.0, 6.3), r.range(-0.15, 0.15), 0.0),
                        [s, 0.002, s * 0.6],
                        BuildingMat::Hide,
                        *r.pick(&LEAF),
                    );
                }
            }
        }
    }
    if plastered {
        peel(o, &st, sh, decay, &mut r);
    }
}

/// Plaster fallen from the walls in patches, the stone showing through,
/// most near the floor where the damp rose. Clear of windows and doors.
fn peel(o: &mut Out, st: &InteriorStorey, sh: &HouseStorey, decay: f64, r: &mut Rng) {
    let y0 = sh.y0 - st.y;
    let h = st.height;
    for w in &sh.walls {
        let len = (w.a1 - w.a0).hypot(w.b1 - w.b0);
        if len < 1.0 {
            continue;
        }
        let (da, db) = ((w.a1 - w.a0) / len, (w.b1 - w.b0) / len);
        let (na, nb) = (db, -da);
        let s_of = |a: f64, b: f64| (a - w.a0) * da + (b - w.b0) * db;
        let ends = [
            s_of(st.a0, st.b0),
            s_of(st.a1, st.b0),
            s_of(st.a1, st.b1),
            s_of(st.a0, st.b1),
        ];
        let s0 = ends.iter().copied().fold(f64::MAX, f64::min).max(0.0) + 0.5;
        let s1 = ends.iter().copied().fold(f64::MIN, f64::max).min(len) - 0.5;
        if s1 <= s0 {
            continue;
        }
        let count = ((s1 - s0) * h / 5.0 * decay).round() as usize;
        for _ in 0..count {
            let rad = r.range(0.25, 0.75);
            let s = r.range(s0 + rad, (s1 - rad).max(s0 + rad));
            // Damp rises: most patches low on the wall.
            let t = (r.float().powf(1.6) * (h - 0.6) + 0.35).min(h - rad * 0.6);
            let clear = w.opens.iter().all(|q| {
                s + rad < q.s0 - 0.1
                    || s - rad > q.s1 + 0.1
                    || t + rad < q.t0 + y0 - 0.1
                    || t - rad > q.t1 + y0 + 0.1
            });
            if !clear {
                continue;
            }
            let p = |ss: f64, tt: f64, d: f64| -> V3 {
                [w.a0 + da * ss + na * d, tt, w.b0 + db * ss + nb * d]
            };
            let n = [-na, 0.0, -nb];
            let sides = 9;
            let ring: Vec<(f64, f64)> = (0..sides)
                .map(|i| {
                    let th = i as f64 / sides as f64 * std::f64::consts::TAU;
                    let k = r.range(0.55, 1.0);
                    (s + th.cos() * rad * k, t + th.sin() * rad * 0.8 * k)
                })
                .collect();
            let wall = -super::WALL;
            let stone = shade_rgb(STONE, r.range(0.55, 0.75));
            let lip = shade_rgb(LIME, 0.86);
            for i in 0..sides {
                let (s_a, t_a) = ring[i];
                let (s_b, t_b) = ring[(i + 1) % sides];
                o.tri(
                    [
                        p(s, t, wall + 0.006),
                        p(s_a, t_a, wall + 0.006),
                        p(s_b, t_b, wall + 0.006),
                    ],
                    n,
                    [[s, t], [s_a, t_a], [s_b, t_b]],
                    BuildingMat::Rubble,
                    stone,
                );
                // The broken plaster's edge, a little proud of the stone.
                let out = |ss: f64, tt: f64| (s + (ss - s) * 1.1, t + (tt - t) * 1.1);
                let (oa, ob) = (out(s_a, t_a), out(s_b, t_b));
                o.quad(
                    [
                        p(s_a, t_a, wall + 0.012),
                        p(s_b, t_b, wall + 0.012),
                        p(ob.0, ob.1, wall + 0.004),
                        p(oa.0, oa.1, wall + 0.004),
                    ],
                    n,
                    [[s_a, t_a], [s_b, t_b], [ob.0, ob.1], [oa.0, oa.1]],
                    BuildingMat::Plaster,
                    lip,
                );
            }
        }
    }
}

fn rect_of(f: &InteriorFixture) -> Rect {
    Rect {
        a0: f.a - f.w / 2.0,
        a1: f.a + f.w / 2.0,
        b0: f.b - f.d / 2.0,
        b1: f.b + f.d / 2.0,
    }
}

fn stair_rect(s: &super::InteriorStair) -> Rect {
    let run = s.steps as f64 * s.tread;
    let (ea, eb) = (s.a + s.da * run, s.b + s.db * run);
    let (pa, pb) = (s.db.abs() * s.w / 2.0, s.da.abs() * s.w / 2.0);
    Rect {
        a0: s.a.min(ea) - pa - 0.5,
        a1: s.a.max(ea) + pa + 0.5,
        b0: s.b.min(eb) - pb - 0.5,
        b1: s.b.max(eb) + pb + 0.5,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{interior_solids, plan_interior, InteriorUse};
    use super::K;
    use crate::settlement::building::{open_building_mesh, BuildingMat};
    use crate::settlement::rng::Rng;
    use crate::settlement::town::{
        make_building, BuildingKind, RoofCover, RoofFall, RoofKind, Ruin, TownBuilding, TownSite,
    };

    const FALL: RoofFall = RoofFall {
        a: 9.0,
        b: -3.75,
        ha: 3.0,
        hb: 2.75,
        floors: 2,
    };

    /// A three-storey hall, 44 by 20 m, its front to -z.
    fn hall(fall: Option<RoofFall>) -> TownBuilding {
        let flat = |_: f64, _: f64| 0.0;
        let site = TownSite::new(7, 0.0, 0.0, 1.0, &flat);
        let mut r = Rng::new(7);
        let (core, edge) = (true, false);
        let mut b = make_building(
            0,
            BuildingKind::Hall,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            22.0,
            10.0,
            false,
            core,
            edge,
            0,
            &site,
            &mut r,
        );
        b.floors = 3;
        b.floor_h = 4.2;
        b.cover = RoofCover::Slate;
        b.roof = RoofKind::Gable;
        b.style.ruin = Some(Ruin { decay: 0.8, fall });
        b
    }

    /// The fall opens the top ceiling and both floors under it, so nothing
    /// solid stands in the hole, heaps its wreck on the ground floor and
    /// leaves the stairs as they were.
    #[test]
    #[ignore = "full"]
    fn a_fallen_roof_opens_the_floors_it_broke_and_keeps_the_stairs() {
        let whole = plan_interior(&hall(None), InteriorUse::Own);
        let fallen = plan_interior(&hall(Some(FALL)), InteriorUse::Own);
        assert_eq!(whole.stairs.len(), 2);
        assert_eq!(fallen.stairs.len(), whole.stairs.len());
        let at = |p: &super::InteriorPlan, kind: K| -> Vec<usize> {
            p.fixtures
                .iter()
                .filter(|f| f.kind == kind)
                .map(|f| f.storey)
                .collect()
        };
        assert_eq!(at(&fallen, K::Fallen), vec![1, 2]);
        assert_eq!(at(&fallen, K::Wreck), vec![0]);
        let over_hole = |p: &super::InteriorPlan| {
            let ground = p.storeys[0].y + 0.5;
            interior_solids(p)
                .iter()
                .filter(|q| {
                    q.y0 > ground
                        && (q.a0..q.a1).contains(&FALL.a)
                        && (q.b0..q.b1).contains(&FALL.b)
                })
                .count()
        };
        assert!(over_hole(&whole) >= 3, "two floors and the top ceiling");
        assert_eq!(over_hole(&fallen), 0, "the hole is open to the sky");
    }

    /// The roof's slates are gone over the hole, and only there.
    #[test]
    #[ignore = "full"]
    fn a_fallen_roof_leaves_no_slates_over_its_hole() {
        let slates_over = |b: &TownBuilding, [x, z]: [f32; 2]| {
            let m = open_building_mesh(b, [0.0; 3], true, false);
            m.index
                .chunks(3)
                .filter(|t| t.iter().all(|&i| m.mat[i as usize] == BuildingMat::Slate))
                .filter(|t| {
                    let p = [0, 1, 2].map(|k| m.position[t[k] as usize]);
                    let side = |a: [f32; 3], b: [f32; 3]| {
                        (b[0] - a[0]) * (z - a[2]) - (b[2] - a[2]) * (x - a[0])
                    };
                    let s = [side(p[0], p[1]), side(p[1], p[2]), side(p[2], p[0])];
                    s.iter().all(|&v| v >= 0.0) || s.iter().all(|&v| v <= 0.0)
                })
                .count()
        };
        let middle = [FALL.a as f32, FALL.b as f32];
        let far = [-FALL.a as f32, FALL.b as f32];
        let (whole, fallen) = (hall(None), hall(Some(FALL)));
        assert!(slates_over(&whole, middle) > 0);
        assert_eq!(slates_over(&fallen, middle), 0);
        assert_eq!(slates_over(&fallen, far), slates_over(&whole, far));
    }
}
