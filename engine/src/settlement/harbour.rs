//! A harbour for a town by the sea: a quay along the waterline, piers out
//! into the water and berths for ships along them. The town planner asks for
//! it when its site names the shore ([`super::town::TownSite::harbour`]); the
//! same planner for every size, a bigger town only gets a longer quay and
//! more piers. Pure. A port of AssetGenerator's `harbour.ts` (ships are not
//! ported yet).

use super::building::{wobble, BuildingMat, BuildingMesh, Frame, Out, Rgb};
use super::geom2::{ensure_ccw, Poly};
use super::town::GroundFn;
use glam::DVec2;

mod deck;

/// Where a harbour goes: a point on the shore near the town and the way out
/// to sea from it (a unit vector).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HarbourSite {
    /// A point on the shore.
    pub x: f64,
    /// A point on the shore.
    pub z: f64,
    /// The way out to sea (unit).
    pub dx: f64,
    /// The way out to sea (unit).
    pub dz: f64,
}

/// A pier: a timber deck on piles from the quay's edge out over the water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pier {
    /// Its root at the quay's edge.
    pub x0: f64,
    /// Its root at the quay's edge.
    pub z0: f64,
    /// Its head out in the water.
    pub x1: f64,
    /// Its head out in the water.
    pub z1: f64,
    /// Half its width, m.
    pub half: f64,
    /// Its deck's height.
    pub deck_y: f64,
}

/// A ship's place at a pier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Berth {
    /// Its middle.
    pub x: f64,
    /// Its middle.
    pub z: f64,
    /// Its heading (radians, atan2(z, x), along the pier).
    pub yaw: f64,
    /// The length it has, m.
    pub length: f64,
    /// The pier it lies at.
    pub pier: usize,
    /// On which side (1: its left looking out, -1: its right).
    pub side: i8,
    /// Water under it, m.
    pub depth: f64,
}

/// A planned harbour.
/// Mutate only via [`plan_harbour`] so its access slope fits the quay.
#[derive(Clone, Debug, PartialEq)]
pub struct HarbourPlan {
    /// The quay's front along the waterline (x, z, ...).
    pub edge: Vec<f64>,
    /// The way out to sea at each front point (x, z, ...).
    pub out: Vec<f64>,
    /// The quay's back, inland of each front point (x, z, ...).
    pub back: Vec<f64>,
    /// The quay: a paved strip from its front to its back, counter-clockwise.
    pub quay: Poly,
    /// The quay's top.
    pub quay_y: f64,
    /// Piers.
    pub piers: Vec<Pier>,
    /// Berths.
    pub berths: Vec<Berth>,
    /// The sea wall's middle line (x, z, ...), from one end of the quay out
    /// past the piers and round; empty where the shore gives none.
    pub mole: Vec<f64>,
    /// The lighthouse on the sea wall's head.
    pub light: Option<[f64; 2]>,
    // Height at the street end of the ramp, measured during planning.
    landing_y: f64,
}

/// How deep inland the quay runs from the water, m.
pub const QUAY_DEPTH: f64 = 12.0;
/// The quay stands this high over the sea at least, m (and as high as the
/// ground behind it, up to `QUAY_TOP`).
const QUAY_LOW: f64 = 1.4;
const QUAY_TOP: f64 = 3.0;
/// The quay's front stands in this much water (m), so a boat comes alongside.
const QUAY_WATER: f64 = 1.2;
/// Steps along the coast and out to sea, m.
const STEP: f64 = 4.0;
/// A pier: as long as it takes to reach this depth (m), between these lengths.
const PIER_DEPTH: f64 = 3.5;
const PIER_MIN: f64 = 24.0;
const PIER_MAX: f64 = 72.0;
const PIER_HALF: f64 = 2.2;
/// One pier for about every this many metres of quay, at most `PIERS_MAX`.
const PIER_EVERY: f64 = 48.0;
const PIERS_MAX: usize = 4;
/// A berth keeps this far from the pier's root (m); a ship's beam with room to spare.
const BERTH_ROOT: f64 = 8.0;
const BEAM: f64 = 6.0;
/// The longest ship a berth is for, m.
const SHIP_MAX: f64 = 34.0;

struct LinePt {
    x: f64,
    z: f64,
    t: f64,
    strand: f64,
}

/// The harbour of a town round (cx, cz) with radius `r` (its quay within
/// `r * reach` of the middle), on the shore at `site`; `None` where the shore
/// there gives no quay of `min_length` metres. `water(x, z)` > 0 in the
/// water: its depth.
#[allow(clippy::too_many_arguments)]
pub fn plan_harbour(
    site: &HarbourSite,
    cx: f64,
    cz: f64,
    r: f64,
    height: GroundFn,
    water: GroundFn,
    reach: f64,
    min_length: f64,
) -> Option<HarbourPlan> {
    let (tx, tz) = (-site.dz, site.dx);
    // The quay's front along the coast: from inland, out to sea past the strand until the water is QUAY_WATER deep.
    let mut line: Vec<LinePt> = Vec::new();
    let span = r * reach * 1.4;
    let mut t = -span;
    while t <= span {
        let (bx, bz) = (
            site.x + tx * t - site.dx * 40.0,
            site.z + tz * t - site.dz * 40.0,
        );
        if water(bx, bz) <= 0.0 {
            let mut wet = -1.0;
            let mut s = 0.0;
            while s < 200.0 {
                let (x, z) = (bx + site.dx * s, bz + site.dz * s);
                let w = water(x, z);
                if w > 0.0 && wet < 0.0 {
                    wet = s;
                }
                if w >= QUAY_WATER {
                    if (x - cx).hypot(z - cz) <= r * reach {
                        line.push(LinePt {
                            x,
                            z,
                            t,
                            strand: s - wet,
                        });
                    }
                    break;
                }
                s += 1.0;
            }
        }
        t += STEP;
    }
    // The longest unbroken run of it, the first among equals.
    let mut runs: Vec<Vec<LinePt>> = Vec::new();
    for p in line {
        let joins = runs.last().and_then(|run| run.last()).is_some_and(|last| {
            p.t - last.t <= STEP + 1e-6 && (p.x - last.x).hypot(p.z - last.z) < STEP * 2.5
        });
        if joins {
            runs.last_mut().unwrap().push(p);
        } else {
            runs.push(vec![p]);
        }
    }
    let mut best: Option<&Vec<LinePt>> = None;
    for run in &runs {
        if best.is_none_or(|b| run.len() > b.len()) {
            best = Some(run);
        }
    }
    let best = best?;
    if (best.len() as f64) * STEP < min_length {
        return None;
    }
    // Smoothed, each point with the way out to sea across the quay's own line.
    let n = best.len();
    if n < 2 {
        return None;
    }
    let (mut edge, mut out, mut deep) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (mut x, mut z, mut d, mut k) = (0.0, 0.0, 0.0, 0.0);
        for p in &best[i.saturating_sub(2)..=(i + 2).min(n - 1)] {
            x += p.x;
            z += p.z;
            d += p.strand;
            k += 1.0;
        }
        edge.extend([x / k, z / k]);
        deep.push(d / k + QUAY_DEPTH);
    }
    for i in 0..n {
        let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
        let (mut ux, mut uz) = (edge[b * 2] - edge[a * 2], edge[b * 2 + 1] - edge[a * 2 + 1]);
        let l = ux.hypot(uz);
        let l = if l == 0.0 { 1.0 } else { l };
        ux /= l;
        uz /= l;
        // Of the two normals, the one out to sea.
        let s = if -uz * site.dx + ux * site.dz >= 0.0 {
            1.0
        } else {
            -1.0
        };
        out.extend([-uz * s, ux * s]);
    }
    // The quay's top: over the sea, and as high as the ground at its back.
    let mut back = Vec::new();
    for i in 0..n {
        back.extend([
            edge[i * 2] - out[i * 2] * deep[i],
            edge[i * 2 + 1] - out[i * 2 + 1] * deep[i],
        ]);
    }
    deck::unfold_back(&edge, &mut back);
    let mut ground: f64 = 0.0;
    for i in 0..n {
        ground = ground.max(height(back[i * 2], back[i * 2 + 1]));
    }
    let quay_y = QUAY_TOP.min(QUAY_LOW.max(ground));
    let mut quay: Poly = Vec::new();
    for i in 0..n {
        quay.extend([edge[i * 2], edge[i * 2 + 1]]);
    }
    for i in (0..n).rev() {
        quay.extend([back[i * 2], back[i * 2 + 1]]);
    }
    let quay = ensure_ccw(quay);
    // Piers, spread along the quay, out to where ships float.
    let count = ((best.len() as f64 * STEP / PIER_EVERY).floor() as usize).clamp(1, PIERS_MAX);
    let (mut piers, mut berths) = (Vec::new(), Vec::new());
    for p in 0..count {
        let i = ((((p as f64 + 0.5) / count as f64) * (n - 1) as f64).round() as usize).min(n - 1);
        let (x0, z0, ox, oz) = (edge[i * 2], edge[i * 2 + 1], out[i * 2], out[i * 2 + 1]);
        let Some((ox, oz, len)) = pier_course([x0, z0], [ox, oz], &piers, water) else {
            continue;
        };
        let id = piers.len();
        piers.push(Pier {
            x0,
            z0,
            x1: x0 + ox * len,
            z1: z0 + oz * len,
            half: PIER_HALF,
            deck_y: quay_y,
        });
        // A berth either side, out at the head where the water is deepest.
        let ship_len = SHIP_MAX.min(len - BERTH_ROOT - 2.0);
        if ship_len < 12.0 {
            continue;
        }
        for side in [1i8, -1] {
            let (along, off) = (len - 1.0 - ship_len / 2.0, PIER_HALF + BEAM / 2.0 + 1.0);
            let sd = side as f64;
            let (x, z) = (
                x0 + ox * along - oz * off * sd,
                z0 + oz * along + ox * off * sd,
            );
            let depth = water(x, z);
            if depth < 2.0 {
                continue;
            }
            berths.push(Berth {
                x,
                z,
                yaw: oz.atan2(ox),
                length: ship_len,
                pier: id,
                side,
                depth,
            });
        }
    }
    let mole = plan_mole(&edge, &out, &piers, water);
    let light = (mole.len() >= 4).then(|| [mole[mole.len() - 2], mole[mole.len() - 1]]);
    let mut h = HarbourPlan {
        edge,
        out,
        back,
        quay,
        quay_y,
        piers,
        berths,
        mole,
        light,
        landing_y: 0.,
    };
    let [x, z] = h.landing();
    h.landing_y = height(x, z) - 0.08;
    Some(h)
}

/// Keep the planned heading when clear, otherwise try a few nearby bearings
/// before shortening the pier. Even at PIER_MAX a dry head is never valid.
/// A sandbar midway along a candidate rules out the entire run past it.
fn pier_course(
    root: [f64; 2],
    heading: [f64; 2],
    others: &[Pier],
    water: GroundFn,
) -> Option<(f64, f64, f64)> {
    let root = DVec2::from_array(root);
    let mut longest = None;
    for degrees in [0_f64, 15., -15., 30., -30., 45., -45.] {
        let dir = DVec2::from_angle(degrees.to_radians()).rotate(DVec2::from_array(heading));
        for step in 0..=PIER_MAX as usize {
            let len = step as f64;
            let at = root + dir * len;
            let depth = water(at.x, at.y);
            if depth <= 0.1
                || [-PIER_HALF, PIER_HALF].into_iter().any(|side| {
                    let p = at + dir.perp() * side;
                    water(p.x, p.y) <= 0.1
                })
                || others
                    .iter()
                    .any(|p| pier_dist(p, at.x, at.y) < PIER_HALF + 2. * BEAM + 4.)
            {
                break;
            }
            if len >= PIER_MIN && depth > 1. {
                if depth >= PIER_DEPTH || len == PIER_MAX {
                    return Some((dir.x, dir.y, len));
                }
                if longest.is_none_or(|(_, _, l)| len > l) {
                    longest = Some((dir.x, dir.y, len));
                }
            }
        }
    }
    longest
}

/// The sea wall's half width on top, m.
pub const MOLE_HALF: f64 = 3.0;
/// The lighthouse's platform's radius, m.
const LIGHT_BASE: f64 = 6.5;
const MOLE_RISE: f64 = 0.2;
const PARAPET_WIDTH: f64 = 0.7;
const PARAPET_HEIGHT: f64 = 1.1;
const TOWER_RADIUS: f64 = 2.8;
const TOWER_HEIGHT: f64 = 14.;
const DECK_LAP: f64 = 1.;
const DECK_TOP: f64 = 0.02;
const DECK_DEPTH: f64 = 0.3;

/// The sea wall: from the end of the quay with the shallower water, out past
/// the pier heads, then round toward the quay's middle so it shelters the
/// water inside; its middle line every 3 m (x, z, ...). Stops short of a pier
/// or of dry land; empty where less than 30 m of it would stand.
fn plan_mole(edge: &[f64], out: &[f64], piers: &[Pier], water: GroundFn) -> Vec<f64> {
    let n = edge.len() / 2;
    if n < 4 {
        return Vec::new();
    }
    let depth_off = |i: usize| {
        water(
            edge[i * 2] + out[i * 2] * 30.0,
            edge[i * 2 + 1] + out[i * 2 + 1] * 30.0,
        )
    };
    let e = if depth_off(0) <= depth_off(n - 1) {
        0
    } else {
        n - 1
    };
    let (dx, dz) = (out[e * 2], out[e * 2 + 1]);
    let (sx, sz) = (edge[e * 2] - dx * 2.0, edge[e * 2 + 1] - dz * 2.0);
    // Inward: toward the quay's middle, square to the way out.
    let m = n / 2;
    let (mut wx, mut wz) = (edge[m * 2] - edge[e * 2], edge[m * 2 + 1] - edge[e * 2 + 1]);
    let k = wx * dx + wz * dz;
    wx -= dx * k;
    wz -= dz * k;
    let l = wx.hypot(wz);
    if l < 1e-6 {
        return Vec::new();
    }
    let (wx, wz) = (wx / l, wz / l);
    let mut quay_len = 0.0;
    for i in 0..n - 1 {
        quay_len += (edge[i * 2 + 2] - edge[i * 2]).hypot(edge[i * 2 + 3] - edge[i * 2 + 1]);
    }
    let longest = piers
        .iter()
        .map(|p| (p.x1 - p.x0).hypot(p.z1 - p.z0))
        .fold(0.0, f64::max);
    let reach = (longest + 14.0).clamp(30.0, 90.0);
    let turn = 12.0;
    let along = (quay_len * 0.35).clamp(18.0, 60.0);
    let total = reach - turn + turn * std::f64::consts::FRAC_PI_2 + along;
    let at = |t: f64| -> (f64, f64) {
        let l1 = reach - turn;
        let arc = turn * std::f64::consts::FRAC_PI_2;
        if t <= l1 {
            (sx + dx * t, sz + dz * t)
        } else if t <= l1 + arc {
            let th = (t - l1) / turn;
            let (cx, cz) = (sx + dx * l1 + wx * turn, sz + dz * l1 + wz * turn);
            (
                cx - wx * turn * th.cos() + dx * turn * th.sin(),
                cz - wz * turn * th.cos() + dz * turn * th.sin(),
            )
        } else {
            let (ex, ez) = (sx + dx * reach + wx * turn, sz + dz * reach + wz * turn);
            (ex + wx * (t - l1 - arc), ez + wz * (t - l1 - arc))
        }
    };
    let mut line = Vec::new();
    let mut t = 0.0;
    while t <= total + 1e-6 {
        let (x, z) = at(t);
        // Clear of the piers (with room for a boat), and in the water once off the quay.
        let near_pier = piers.iter().any(|p| pier_dist(p, x, z) < MOLE_HALF + 7.0);
        let dry = t > 16.0 && water(x, z) < 0.5;
        if t > 6.0 && (near_pier || dry) {
            break;
        }
        line.extend([x, z]);
        t += 3.0;
    }
    if (line.len() / 2) < 11 {
        return Vec::new();
    }
    line
}

/// Distance (m) from (x, z) to a pier's deck (negative inside).
pub fn pier_dist(p: &Pier, x: f64, z: f64) -> f64 {
    let l = (p.x1 - p.x0).hypot(p.z1 - p.z0);
    let l = if l == 0.0 { 1.0 } else { l };
    let (ux, uz) = ((p.x1 - p.x0) / l, (p.z1 - p.z0) / l);
    let a = (x - p.x0) * ux + (z - p.z0) * uz;
    let b = -(x - p.x0) * uz + (z - p.z0) * ux;
    let (qa, qb) = ((-a - DECK_LAP).max(a - l), b.abs() - p.half);
    qa.max(0.0).hypot(qb.max(0.0)) + qa.max(qb).min(0.0)
}

/// Stone and timber of the harbour.
const QUAY_STONE: Rgb = [178, 170, 156];
/// Coping blocks: on the flagstone layer, which reads darker, so lighter.
const COPING: Rgb = [226, 218, 202];
const PAVING: Rgb = [196, 188, 172];
const DECK: Rgb = [150, 122, 92];
const PILE: Rgb = [78, 62, 50];
const BOLLARD: Rgb = [70, 60, 52];
/// How far below the sea bed the quay's face and the piles reach (m), and how deep they go at least.
const SUNK: f64 = 0.6;
const LOWEST: f64 = -2.0;
/// Piles along a pier every this many metres.
const PILE_EVERY: f64 = 4.0;
/// Where the sea leaves the quay's face dark and wet, m.
const TIDE: f64 = 0.7;
const WET_STONE: Rgb = [104, 104, 90];
const WEED: Rgb = [70, 84, 44];
const IRON: Rgb = [52, 50, 48];
const ROPE: Rgb = [176, 150, 108];
const STAVES: Rgb = [150, 112, 74];
const CRATE: Rgb = [168, 140, 104];

/// The quay's near dressing: coping blocks along its edge, weed at the tide
/// line, iron bollards, and barrels, rope coils and crates along the quay.
fn quay_dressing(o: &mut Out, h: &HarbourPlan) {
    let n = h.edge.len() / 2;
    let y = h.quay_y;
    let pt = |i: usize, inland: f64| {
        (
            h.edge[i * 2] - h.out[i * 2] * inland,
            h.edge[i * 2 + 1] - h.out[i * 2 + 1] * inland,
        )
    };
    // Near a pier's root, or the sea wall's.
    let near_pier = |x: f64, z: f64, r: f64| {
        h.piers.iter().any(|p| (p.x0 - x).hypot(p.z0 - z) < r)
            || (h.mole.len() >= 2 && (h.mole[0] - x).hypot(h.mole[1] - z) < r + MOLE_HALF)
    };
    // Coping: big blocks along the edge, a hand proud of the paving.
    for i in 0..n.saturating_sub(1) {
        let ((ax, az), (bx, bz)) = (pt(i, -0.04), pt(i + 1, -0.04));
        let ((dx, dz), (cx, cz)) = (pt(i, 0.62), pt(i + 1, 0.62));
        let seg = (bx - ax).hypot(bz - az);
        let k = (seg / 1.3).round().max(1.0) as usize;
        let (fx, fz) = (h.out[i * 2], h.out[i * 2 + 1]);
        for j in 0..k {
            let (t0, t1) = (j as f64 / k as f64, (j as f64 + 0.97) / k as f64);
            let lerp = |p: f64, q: f64, t: f64| p + (q - p) * t;
            let top = y + 0.14 + 0.02 * wobble((i * 7 + j) as u32, 0xc0be);
            let c = shade(COPING, 1.0 + 0.06 * wobble((i * 7 + j) as u32, 0x5707));
            let a0 = [lerp(ax, bx, t0), top, lerp(az, bz, t0)];
            let a1 = [lerp(ax, bx, t1), top, lerp(az, bz, t1)];
            let d0 = [lerp(dx, cx, t0), top, lerp(dz, cz, t0)];
            let d1 = [lerp(dx, cx, t1), top, lerp(dz, cz, t1)];
            // Planks and breakwater meet the flags without a raised kerb.
            if near_pier(
                (a0[0] + d1[0]) * 0.5,
                (a0[2] + d1[2]) * 0.5,
                PIER_HALF + 0.9,
            ) {
                continue;
            }
            o.quad(
                [a0, a1, d1, d0],
                [0.0, 1.0, 0.0],
                [[0.0, 0.0], [1.3, 0.0], [1.3, 0.6], [0.0, 0.6]],
                BuildingMat::Flags,
                c,
            );
            let down = |p: [f64; 3], dy: f64| [p[0], dy, p[2]];
            o.quad(
                [a0, a1, down(a1, y - 0.25), down(a0, y - 0.25)],
                [fx, 0.0, fz],
                [[0.0, top], [1.3, top], [1.3, y], [0.0, y]],
                BuildingMat::Flags,
                c,
            );
            o.quad(
                [d0, d1, down(d1, y), down(d0, y)],
                [-fx, 0.0, -fz],
                [[0.0, top], [1.3, top], [1.3, y], [0.0, y]],
                BuildingMat::Flags,
                c,
            );
            for (p, q, side) in [(a0, d0, -1.0), (a1, d1, 1.0)] {
                let (ex, ez) = (bx - ax, bz - az);
                o.quad(
                    [p, q, down(q, y), down(p, y)],
                    [ex * side, 0.0, ez * side],
                    [[0.0, top], [0.6, top], [0.6, y], [0.0, y]],
                    BuildingMat::Ashlar,
                    c,
                );
            }
        }
        // Weed hanging at the tide line.
        let tide = TIDE.min(y - 0.2);
        let mut s = 0.0;
        let mut m = 0u32;
        while s < seg {
            m += 1;
            let t = s / seg;
            let (wx, wz) = (
                ax + (bx - ax) * t + fx * 0.05,
                az + (bz - az) * t + fz * 0.05,
            );
            let len = 0.35 + 0.3 * (wobble(m, i as u32 ^ 0xeed) * 0.5 + 0.5);
            let w = 0.09;
            let (tx, tz) = ((bx - ax) / seg * w, (bz - az) / seg * w);
            o.tri(
                [
                    [wx - tx, tide + 0.06, wz - tz],
                    [wx + tx, tide + 0.06, wz + tz],
                    [wx + fx * 0.04, tide - len, wz + fz * 0.04],
                ],
                [fx, 0.0, fz],
                [[0.0, 0.0], [0.2, 0.0], [0.1, len]],
                BuildingMat::Turf,
                shade(WEED, 0.9 + 0.2 * wobble(m + 50, i as u32)),
            );
            s += 0.11 + 0.05 * (wobble(m + 9, i as u32) * 0.5 + 0.5);
        }
    }
    // Bollards every few metres a little in from the edge, clear of the piers' roots.
    let mut i = 1;
    while i + 1 < n {
        let (x, z) = pt(i, 1.0);
        if !near_pier(x, z, 5.0) {
            o.tube(
                [x, y, z],
                [x, y + 0.55, z],
                0.15,
                8,
                0.0,
                i as u32,
                BuildingMat::Iron,
                IRON,
            );
            o.tube(
                [x, y + 0.55, z],
                [x, y + 0.66, z],
                0.2,
                8,
                0.0,
                i as u32,
                BuildingMat::Iron,
                IRON,
            );
            o.ball(
                [x, y + 0.66, z],
                [0.2, 0.06, 0.2],
                3,
                BuildingMat::Iron,
                IRON,
            );
        }
        i += 3;
    }
    // Mooring rings hanging from staples in the face, between the bollards.
    let mut i = 2;
    while i + 1 < n {
        let (x, z) = pt(i, -0.1);
        if !near_pier(x, z, 4.0) {
            let (ox, oz) = (h.out[i * 2], h.out[i * 2 + 1]);
            let (tx, tz) = (-oz, ox);
            let (cy, r) = (y - 0.5, 0.15);
            o.tube(
                [x - ox * 0.06, cy + r + 0.05, z - oz * 0.06],
                [x + ox * 0.02, cy + r + 0.05, z + oz * 0.02],
                0.03,
                4,
                0.0,
                i as u32,
                BuildingMat::Iron,
                IRON,
            );
            let at = |a: f64| {
                [
                    x + ox * 0.02 + tx * r * a.sin(),
                    cy + r * a.cos(),
                    z + oz * 0.02 + tz * r * a.sin(),
                ]
            };
            for j in 0..8 {
                let (a0, a1) = (
                    j as f64 / 8.0 * std::f64::consts::TAU,
                    (j + 1) as f64 / 8.0 * std::f64::consts::TAU,
                );
                o.tube(at(a0), at(a1), 0.022, 4, 0.0, j, BuildingMat::Iron, IRON);
            }
        }
        i += 3;
    }
    // Barrels, rope coils and crates in little heaps along the quay.
    let mut i = 2;
    while i + 2 < n {
        let k = i as u32;
        if wobble(k, 0xca6) > -0.45 {
            let (x, z) = pt(i, 4.5 + 3.0 * wobble(k + 3, 0xca6));
            let (ox, oz) = (h.out[i * 2], h.out[i * 2 + 1]);
            let (tx, tz) = (-oz, ox);
            if !near_pier(x, z, 7.0) && !h.blocks_approach(x, z) {
                let pick = wobble(k + 7, 0xca6);
                if pick < -0.2 {
                    // Barrels: two standing, one lying.
                    for (j, (u, v)) in [(0.0, 0.0), (0.7, 0.15), (0.3, -0.75)].iter().enumerate() {
                        let (bx, bz) = (x + tx * u + ox * v, z + tz * u + oz * v);
                        if j < 2 {
                            barrel(o, [bx, y, bz], [bx, y + 0.9, bz], k + j as u32);
                        } else {
                            let r = 0.32;
                            barrel(
                                o,
                                [bx - tx * 0.45, y + r, bz - tz * 0.45],
                                [bx + tx * 0.45, y + r, bz + tz * 0.45],
                                k + 9,
                            );
                        }
                    }
                } else if pick < 0.3 {
                    // Crates stacked, one askew.
                    for (u, v, up, sz) in [
                        (0.0, 0.0, 0.0, 0.7),
                        (0.75, 0.05, 0.0, 0.6),
                        (0.1, 0.0, 0.7, 0.6),
                    ] {
                        let (cx, cz) = (x + tx * u + ox * v, z + tz * u + oz * v);
                        let hs = sz / 2.0;
                        let mut f = Out {
                            t: Frame {
                                cx,
                                cz,
                                ux: tx,
                                uz: tz,
                                vx: ox,
                                vz: oz,
                                y: 0.0,
                                o: o.t.o,
                            },
                            m: BuildingMesh::default(),
                            dress: false,
                            open: false,
                        };
                        f.cube(
                            -hs,
                            hs,
                            y + up,
                            y + up + sz,
                            -hs,
                            hs,
                            BuildingMat::Oak,
                            CRATE,
                            false,
                        );
                        for bb in [-hs - 0.01, hs + 0.01] {
                            f.cube(
                                -hs,
                                hs,
                                y + up + sz * 0.45,
                                y + up + sz * 0.55,
                                bb - 0.01,
                                bb + 0.01,
                                BuildingMat::Oak,
                                shade(CRATE, 0.8),
                                false,
                            );
                        }
                        o.m.append(&f.m);
                    }
                }
                // A coil of rope beside most heaps.
                if pick > -0.6 {
                    let (rx, rz) = (x - tx * 0.9 + ox * 0.4, z - tz * 0.9 + oz * 0.4);
                    coil(o, [rx, y, rz], 0.38, k);
                }
            }
        }
        i += 1;
    }
    // Fishing boats tied alongside the quay between the piers, bow one way or the other.
    let mut i = 3;
    while i + 3 < n {
        let k = i as u32;
        let (ex, ez) = pt(i, 0.0);
        if wobble(k, 0xb0a7) > -0.1 && !near_pier(ex, ez, 10.0) {
            let (ox, oz) = (h.out[i * 2], h.out[i * 2 + 1]);
            let len = 5.5 + 1.5 * wobble(k + 1, 0xb0a7);
            let beam = len * 0.34;
            let dir = if wobble(k + 2, 0xb0a7) > 0.0 {
                1.0
            } else {
                -1.0
            };
            let (cx, cz) = (ex + ox * (beam / 2.0 + 0.9), ez + oz * (beam / 2.0 + 0.9));
            boat(o, [cx, 0.0, cz], (-oz * dir, ox * dir), len, k);
            // Its line to the nearest bollard's place on the quay.
            o.tube(
                [cx - ox * beam * 0.4, 0.55, cz - oz * beam * 0.4],
                [ex - ox * 1.0, y + 0.5, ez - oz * 1.0],
                0.02,
                4,
                0.0,
                k,
                BuildingMat::Plaster,
                ROPE,
            );
        }
        i += 4;
    }
}

const HULLS: [Rgb; 5] = [
    [70, 98, 120],
    [150, 64, 52],
    [62, 92, 74],
    [190, 176, 150],
    [96, 74, 56],
];

/// A clinker fishing boat floating at sea level (`c[1]`), bow along `dir`:
/// a hull of planks swept up at both ends, its inside, a gunwale and thwarts.
fn boat(o: &mut Out, c: [f64; 3], dir: (f64, f64), len: f64, seed: u32) {
    let (ux, uz) = dir;
    let (vx, vz) = (-uz, ux);
    let mut f = Out {
        t: Frame {
            cx: c[0],
            cz: c[2],
            ux,
            uz,
            vx,
            vz,
            y: c[1],
            o: o.t.o,
        },
        m: BuildingMesh::default(),
        dress: false,
        open: false,
    };
    let beam = len * 0.34;
    let draft = 0.32;
    let paint = HULLS[(seed as usize * 7) % HULLS.len()];
    let inside = [120, 96, 72];
    let k = 14; // sections along
    let m = 6; // points round each half section, keel to gunwale
               // A section at t (0 stern .. 1 bow): its half beam, sheer height and keel depth.
    let sec = |t: f64| -> (f64, f64, f64) {
        let s = (t * std::f64::consts::PI).sin().max(0.0);
        let half = beam / 2.0 * s.powf(0.55);
        let sheer = 0.55 + 0.35 * (2.0 * t - 1.0).powi(4);
        let keel = -draft * s.powf(0.4);
        (half, sheer, keel)
    };
    // Point on the hull: section t, side sd, u from keel (0) to gunwale (1).
    let p = |t: f64, sd: f64, u: f64| -> [f64; 3] {
        let (half, sheer, keel) = sec(t);
        let ang = u * std::f64::consts::FRAC_PI_2;
        [
            (t - 0.5) * len,
            keel + (sheer - keel) * (1.0 - ang.cos()),
            sd * half * ang.sin(),
        ]
    };
    for i in 0..k {
        let (t0, t1) = (i as f64 / k as f64, (i + 1) as f64 / k as f64);
        for sd in [-1.0, 1.0] {
            for j in 0..m {
                let (u0, u1) = (j as f64 / m as f64, (j + 1) as f64 / m as f64);
                let q = [p(t0, sd, u0), p(t1, sd, u0), p(t1, sd, u1), p(t0, sd, u1)];
                let mid = [
                    (q[0][0] + q[2][0]) / 2.0,
                    (q[0][1] + q[2][1]) / 2.0,
                    (q[0][2] + q[2][2]) / 2.0,
                ];
                // Outward: away from the hull's middle line, down at the keel.
                let nrm = [0.0, mid[1] - 0.45, mid[2]];
                let band = if j >= m - 2 {
                    paint
                } else {
                    shade(paint, 0.75)
                };
                let uv = [
                    [t0 * len, u0],
                    [t1 * len, u0],
                    [t1 * len, u1],
                    [t0 * len, u1],
                ];
                f.quad(q, nrm, uv, BuildingMat::Plaster, band);
                let inn = q.map(|v| [v[0], v[1] + 0.02, v[2] * 0.93]);
                f.quad(
                    inn,
                    [0.0, 0.45 - mid[1], -mid[2]],
                    uv,
                    BuildingMat::Oak,
                    inside,
                );
            }
            // The gunwale along the top.
            f.tube(
                p(t0, sd, 1.0),
                p(t1, sd, 1.0),
                0.035,
                4,
                0.0,
                seed,
                BuildingMat::Oak,
                shade(inside, 0.8),
            );
        }
    }
    // Thwarts across, and an oar or two lying along them.
    for t in [0.35, 0.62] {
        let (half, sheer, _) = sec(t);
        let a = (t - 0.5) * len;
        f.cube(
            a - 0.12,
            a + 0.12,
            sheer - 0.2,
            sheer - 0.15,
            -half * 0.92,
            half * 0.92,
            BuildingMat::Oak,
            inside,
            true,
        );
    }
    let (half, sheer, _) = sec(0.5);
    f.tube(
        [-len * 0.3, sheer - 0.1, half * 0.4],
        [len * 0.32, sheer - 0.08, half * 0.3],
        0.03,
        4,
        0.0,
        seed,
        BuildingMat::Oak,
        [170, 146, 110],
    );
    o.m.append(&f.m);
}

fn shade(c: Rgb, k: f64) -> Rgb {
    c.map(|v| (v as f64 * k).round().clamp(0.0, 255.0) as u8)
}

/// A barrel from the middle of one end to the other: bulging staves, iron hoops.
fn barrel(o: &mut Out, a: [f64; 3], b: [f64; 3], seed: u32) {
    let r = 0.3;
    let lerp = |t: f64| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    let tint = shade(STAVES, 0.9 + 0.15 * wobble(seed, 0xba7));
    let k = 6;
    for j in 0..k {
        let (t0, t1) = (j as f64 / k as f64, (j + 1) as f64 / k as f64);
        let bulge = |t: f64| r * (0.86 + 0.14 * (t * std::f64::consts::PI).sin());
        o.tube(
            lerp(t0),
            lerp(t1),
            (bulge(t0) + bulge(t1)) / 2.0,
            10,
            0.0,
            seed,
            BuildingMat::Oak,
            tint,
        );
    }
    for t in [0.12, 0.88] {
        o.tube(
            lerp(t - 0.03),
            lerp(t + 0.03),
            r * 0.95 + 0.012,
            10,
            0.0,
            seed,
            BuildingMat::Iron,
            IRON,
        );
    }
}

/// A coil of rope lying flat: three turns of rope round a hollow middle.
fn coil(o: &mut Out, c: [f64; 3], r: f64, seed: u32) {
    let turns = 3;
    for t in 0..turns {
        let rr = r * (0.55 + 0.18 * t as f64);
        let yy = c[1] + 0.045 + 0.07 * (t % 2) as f64;
        let k = 14;
        for j in 0..k {
            let (a0, a1) = (
                std::f64::consts::TAU * j as f64 / k as f64,
                std::f64::consts::TAU * (j + 1) as f64 / k as f64,
            );
            o.tube(
                [c[0] + rr * a0.cos(), yy, c[2] + rr * a0.sin()],
                [c[0] + rr * a1.cos(), yy, c[2] + rr * a1.sin()],
                0.045,
                5,
                0.0,
                seed,
                BuildingMat::Plaster,
                ROPE,
            );
        }
    }
}

/// A round of stone: a frustum about (x, z) from `y0` (radius `r0`) to `y1`
/// (radius `r1`), `sides` facets, smooth; `top` closes it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn frustum(
    o: &mut Out,
    (x, z): (f64, f64),
    (y0, r0): (f64, f64),
    (y1, r1): (f64, f64),
    sides: usize,
    top: bool,
    m: BuildingMat,
    c: Rgb,
) {
    let h = y1 - y0;
    let slope = if h.abs() < 1e-9 { 0.0 } else { (r0 - r1) / h };
    let round = std::f64::consts::TAU * r0.max(r1);
    for k in 0..sides {
        let (a0, a1) = (
            k as f64 / sides as f64 * std::f64::consts::TAU,
            (k + 1) as f64 / sides as f64 * std::f64::consts::TAU,
        );
        let (c0, s0, c1, s1) = (a0.cos(), a0.sin(), a1.cos(), a1.sin());
        let (u0, u1) = (
            round * k as f64 / sides as f64,
            round * (k + 1) as f64 / sides as f64,
        );
        o.quad_smooth(
            [
                [x + c0 * r0, y0, z + s0 * r0],
                [x + c1 * r0, y0, z + s1 * r0],
                [x + c1 * r1, y1, z + s1 * r1],
                [x + c0 * r1, y1, z + s0 * r1],
            ],
            [
                [c0, slope, s0],
                [c1, slope, s1],
                [c1, slope, s1],
                [c0, slope, s0],
            ],
            [[u0, y0], [u1, y0], [u1, y1], [u0, y1]],
            m,
            c,
        );
        if top {
            o.tri(
                [
                    [x, y1, z],
                    [x + c0 * r1, y1, z + s0 * r1],
                    [x + c1 * r1, y1, z + s1 * r1],
                ],
                [0.0, 1.0, 0.0],
                [
                    [x, z],
                    [x + c0 * r1, z + s0 * r1],
                    [x + c1 * r1, z + s1 * r1],
                ],
                m,
                c,
            );
        }
    }
}

const MOLE_TOP: Rgb = [176, 170, 158];
const TOWER: Rgb = [226, 218, 202];
const BAND: Rgb = [164, 62, 50];
const LANTERN: Rgb = [255, 222, 160];
const COPPER: Rgb = [92, 128, 116];

/// The sea wall: a battered stone mole, dark and wet below the tide line, a
/// parapet on its seaward side, and the lighthouse on a round platform at
/// its head (see [`HarbourPlan::mole`]).
fn mole_mesh(o: &mut Out, h: &HarbourPlan, height: GroundFn, detail: bool) {
    let n = h.mole.len() / 2;
    if n < 2 {
        return;
    }
    let p = |i: usize| (h.mole[i * 2], h.mole[i * 2 + 1]);
    let yt = h.quay_y + MOLE_RISE;
    let bed = |x: f64, z: f64| LOWEST.min(height(x, z) - SUNK).min(yt - 1.0);
    // The way along at each point, and its left (the harbour's side: the mole turns that way).
    let dir = |i: usize| {
        let (a, b) = (p(i.saturating_sub(1)), p((i + 1).min(n - 1)));
        let l = (b.0 - a.0).hypot(b.1 - a.1).max(1e-6);
        ((b.0 - a.0) / l, (b.1 - a.1) / l)
    };
    let (d0, dl) = (dir(0), dir(n - 1));
    let inner = if d0.0 * dl.1 - d0.1 * dl.0 >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let side = |i: usize, s: f64, off: f64| {
        let (x, z) = p(i);
        let (tx, tz) = dir(i);
        (x - tz * s * inner * off, z + tx * s * inner * off)
    };
    let light = h.light.unwrap_or([f64::INFINITY; 2]);
    let tide = if detail { TIDE.min(yt - 0.2) } else { yt };
    let mut run = 0.0;
    for i in 0..n - 1 {
        let seg = (p(i + 1).0 - p(i).0).hypot(p(i + 1).1 - p(i).1);
        let (r0, r1) = (run, run + seg);
        run = r1;
        // The top, from the parapet's foot (seaward) to the harbour's edge.
        let (a0, a1) = (side(i, 1.0, MOLE_HALF), side(i + 1, 1.0, MOLE_HALF));
        let (b0, b1) = (
            side(i, -1.0, MOLE_HALF - PARAPET_WIDTH),
            side(i + 1, -1.0, MOLE_HALF - PARAPET_WIDTH),
        );
        o.quad(
            [
                [a0.0, yt, a0.1],
                [a1.0, yt, a1.1],
                [b1.0, yt, b1.1],
                [b0.0, yt, b0.1],
            ],
            [0.0, 1.0, 0.0],
            [[a0.0, a0.1], [a1.0, a1.1], [b1.0, b1.1], [b0.0, b0.1]],
            BuildingMat::Flags,
            MOLE_TOP,
        );
        let parapet = (p(i + 1).0 - light[0]).hypot(p(i + 1).1 - light[1]) > LIGHT_BASE + 0.5;
        let hi = if parapet { yt + PARAPET_HEIGHT } else { yt };
        // Both faces, battered: wider at the bed. Dry stone above the tide, wet below.
        for (s, top) in [(1.0, yt), (-1.0, hi)] {
            let (t0, t1) = (side(i, s, MOLE_HALF), side(i + 1, s, MOLE_HALF));
            let (g0, g1) = (bed(t0.0, t0.1), bed(t1.0, t1.1));
            let (f0, f1) = (
                side(i, s, MOLE_HALF + (yt - g0) * 0.25),
                side(i + 1, s, MOLE_HALF + (yt - g1) * 0.25),
            );
            let (nx, nz) = {
                let (tx, tz) = dir(i);
                (-tz * s * inner, tx * s * inner)
            };
            let at = |a: (f64, f64), f: (f64, f64), g: f64, y: f64| {
                let k = ((top - y) / (top - g).max(1e-6)).clamp(0.0, 1.0);
                [a.0 + (f.0 - a.0) * k, y, a.1 + (f.1 - a.1) * k]
            };
            let tide = tide.min(top - 0.05);
            o.quad(
                [
                    [t0.0, top, t0.1],
                    [t1.0, top, t1.1],
                    at(t1, f1, g1, tide),
                    at(t0, f0, g0, tide),
                ],
                [nx, 0.1, nz],
                [[r0, top], [r1, top], [r1, tide], [r0, tide]],
                BuildingMat::Ashlar,
                QUAY_STONE,
            );
            o.quad(
                [
                    at(t0, f0, g0, tide),
                    at(t1, f1, g1, tide),
                    [f1.0, g1, f1.1],
                    [f0.0, g0, f0.1],
                ],
                [nx, 0.1, nz],
                [[r0, tide], [r1, tide], [r1, g1], [r0, g0]],
                BuildingMat::Ashlar,
                WET_STONE,
            );
        }
        if parapet {
            // The parapet's top and its face to the harbour.
            let (c0, c1) = (side(i, -1.0, MOLE_HALF), side(i + 1, -1.0, MOLE_HALF));
            o.quad(
                [
                    [b0.0, hi, b0.1],
                    [b1.0, hi, b1.1],
                    [c1.0, hi, c1.1],
                    [c0.0, hi, c0.1],
                ],
                [0.0, 1.0, 0.0],
                [[b0.0, b0.1], [b1.0, b1.1], [c1.0, c1.1], [c0.0, c0.1]],
                BuildingMat::Flags,
                QUAY_STONE,
            );
            let (tx, tz) = dir(i);
            o.quad(
                [
                    [b0.0, yt, b0.1],
                    [b1.0, yt, b1.1],
                    [b1.0, hi, b1.1],
                    [b0.0, hi, b0.1],
                ],
                [tz * inner, 0.0, -tx * inner],
                [[r0, yt], [r1, yt], [r1, hi], [r0, hi]],
                BuildingMat::Ashlar,
                QUAY_STONE,
            );
        }
    }
    let Some([lx, lz]) = h.light else { return };
    // The platform, the tower on it, a painted band, the gallery and the lantern.
    let sides = if detail { 24 } else { 12 };
    frustum(
        o,
        (lx, lz),
        (bed(lx, lz), LIGHT_BASE + 1.2),
        (yt, LIGHT_BASE),
        sides,
        true,
        BuildingMat::Ashlar,
        QUAY_STONE,
    );
    let t = yt + TOWER_HEIGHT;
    frustum(
        o,
        (lx, lz),
        (yt, TOWER_RADIUS),
        (yt + 1.2, 2.65),
        sides,
        true,
        BuildingMat::Rubble,
        [170, 164, 150],
    );
    frustum(
        o,
        (lx, lz),
        (yt + 1.2, 2.5),
        (t, 1.9),
        sides,
        false,
        BuildingMat::Ashlar,
        TOWER,
    );
    let k = |y: f64| 2.5 + (1.9 - 2.5) * (y - yt - 1.2) / (t - yt - 1.2);
    let (q0, q1) = (yt + 8.4, yt + 10.2);
    frustum(
        o,
        (lx, lz),
        (q0, k(q0) + 0.02),
        (q1, k(q1) + 0.02),
        sides,
        false,
        BuildingMat::Plaster,
        BAND,
    );
    // Corbels out to the gallery.
    frustum(
        o,
        (lx, lz),
        (t - 0.45, 1.9),
        (t, 2.75),
        sides,
        true,
        BuildingMat::Ashlar,
        TOWER,
    );
    // The lantern: glass round, a copper cap and a finial.
    frustum(
        o,
        (lx, lz),
        (t, 1.35),
        (t + 2.2, 1.35),
        8,
        false,
        BuildingMat::Glass,
        LANTERN,
    );
    frustum(
        o,
        (lx, lz),
        (t + 2.2, 1.6),
        (t + 2.4, 1.6),
        8,
        true,
        BuildingMat::Iron,
        COPPER,
    );
    frustum(
        o,
        (lx, lz),
        (t + 2.4, 1.6),
        (t + 3.5, 0.12),
        8,
        true,
        BuildingMat::Iron,
        COPPER,
    );
    if !detail {
        return;
    }
    o.ball([lx, t + 3.62, lz], [0.16; 3], 4, BuildingMat::Iron, COPPER);
    // Glazing bars and the gallery's railing.
    for j in 0..8 {
        let a = j as f64 / 8.0 * std::f64::consts::TAU;
        let (c, s) = (a.cos() * 1.37, a.sin() * 1.37);
        o.tube(
            [lx + c, t, lz + s],
            [lx + c, t + 2.2, lz + s],
            0.04,
            4,
            0.0,
            j,
            BuildingMat::Iron,
            IRON,
        );
    }
    let rail = 2.62;
    let posts = 16;
    for j in 0..posts {
        let (a0, a1) = (
            j as f64 / posts as f64 * std::f64::consts::TAU,
            (j + 1) as f64 / posts as f64 * std::f64::consts::TAU,
        );
        let (p0, p1) = (
            [lx + a0.cos() * rail, t + 1.0, lz + a0.sin() * rail],
            [lx + a1.cos() * rail, t + 1.0, lz + a1.sin() * rail],
        );
        o.tube(
            [p0[0], t, p0[2]],
            p0,
            0.025,
            4,
            0.0,
            j as u32,
            BuildingMat::Iron,
            IRON,
        );
        o.tube(p0, p1, 0.03, 4, 0.0, j as u32, BuildingMat::Iron, IRON);
        o.tube(
            [p0[0], t + 0.5, p0[2]],
            [p1[0], t + 0.5, p1[2]],
            0.02,
            4,
            0.0,
            j as u32,
            BuildingMat::Iron,
            IRON,
        );
    }
    // The door at its foot, toward the mole, and slit windows up the stair.
    let (bx, bz) = p(n.saturating_sub(3));
    let l = (bx - lx).hypot(bz - lz).max(1e-6);
    let (ux, uz) = ((bx - lx) / l, (bz - lz) / l);
    let opening = |o: &mut Out, a: f64, y0: f64, y1: f64, w: f64| {
        let (ca, sa) = (a.cos(), a.sin());
        let (cx, cz) = (ux * ca - uz * sa, uz * ca + ux * sa);
        let r = k(((y0 + y1) / 2.0).max(yt + 1.2)) + 0.03;
        let r = if y0 < yt + 1.2 { 2.68 } else { r };
        let (px, pz) = (-cz, cx);
        o.quad(
            [
                [lx + cx * r - px * w, y0, lz + cz * r - pz * w],
                [lx + cx * r + px * w, y0, lz + cz * r + pz * w],
                [lx + cx * r + px * w, y1, lz + cz * r + pz * w],
                [lx + cx * r - px * w, y1, lz + cz * r - pz * w],
            ],
            [cx, 0.0, cz],
            [[0.0, y0], [w * 2.0, y0], [w * 2.0, y1], [0.0, y1]],
            BuildingMat::Oak,
            [58, 46, 38],
        );
    };
    opening(o, 0.0, yt, yt + 2.2, 0.5);
    for (j, y) in [yt + 4.0, yt + 7.0, yt + 11.5].into_iter().enumerate() {
        opening(o, 1.9 * (j as f64 + 1.0), y, y + 0.8, 0.14);
    }
}

fn out_at(cx: f64, cz: f64, ux: f64, uz: f64, origin: [f64; 3]) -> Out {
    Out {
        t: Frame {
            cx,
            cz,
            ux,
            uz,
            vx: -uz,
            vz: ux,
            y: 0.0,
            o: origin,
        },
        m: BuildingMesh::default(),
        dress: false,
        open: false,
    }
}

/// The harbour as one mesh in the building format, positions relative to
/// `origin`: the quay's paving, its stone face down into the water and its
/// back down to the ground behind it; each pier's deck, its piles down into
/// the bed and its bollards. `detail` false leaves out the bollards and
/// every other pile.
pub fn harbour_mesh(
    h: &HarbourPlan,
    height: GroundFn,
    origin: [f64; 3],
    detail: bool,
) -> BuildingMesh {
    // The local frame is the world's turned so b runs along +z: a = x, b = z.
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
        dress: false,
        open: false,
    };
    let n = h.edge.len() / 2;
    let y = h.quay_y;
    let e = |i: usize| (h.edge[i * 2], h.edge[i * 2 + 1]);
    let bk = |i: usize| (h.back[i * 2], h.back[i * 2 + 1]);
    let bed = |x: f64, z: f64| LOWEST.min(height(x, z) - SUNK);
    for i in 0..n.saturating_sub(1) {
        let ((ax, az), (bx, bz), (cx, cz), (dx, dz)) = (e(i), e(i + 1), bk(i + 1), bk(i));
        // Paving.
        o.quad(
            [[ax, y, az], [bx, y, bz], [cx, y, cz], [dx, y, dz]],
            [0.0, 1.0, 0.0],
            [[ax, az], [bx, bz], [cx, cz], [dx, dz]],
            BuildingMat::Flags,
            PAVING,
        );
        // The face to the sea, down past the bed.
        let fx = (h.out[i * 2] + h.out[i * 2 + 2]) / 2.0;
        let fz = (h.out[i * 2 + 1] + h.out[i * 2 + 3]) / 2.0;
        let s0 = i as f64 * 4.0;
        let s1 = s0 + (bx - ax).hypot(bz - az);
        // Dry stone above the tide line, dark wet stone below it.
        let tide = if detail { TIDE.min(y - 0.2) } else { y };
        o.quad(
            [[ax, y, az], [bx, y, bz], [bx, tide, bz], [ax, tide, az]],
            [fx, 0.0, fz],
            [[s0, y], [s1, y], [s1, tide], [s0, tide]],
            BuildingMat::Ashlar,
            QUAY_STONE,
        );
        o.quad(
            [
                [ax, tide, az],
                [bx, tide, bz],
                [bx, bed(bx, bz), bz],
                [ax, bed(ax, az), az],
            ],
            [fx, 0.0, fz],
            [[s0, tide], [s1, tide], [s1, bed(bx, bz)], [s0, bed(ax, az)]],
            BuildingMat::Ashlar,
            WET_STONE,
        );
        // The back, down to the ground where it lies lower than the quay.
        let g0 = y.min(height(dx, dz) - 0.2);
        let g1 = y.min(height(cx, cz) - 0.2);
        if g0 < y - 0.05 || g1 < y - 0.05 {
            o.quad(
                [[dx, y, dz], [cx, y, cz], [cx, g1, cz], [dx, g0, dz]],
                [-fx, 0.0, -fz],
                [[s0, y], [s1, y], [s1, g1], [s0, g0]],
                BuildingMat::Ashlar,
                QUAY_STONE,
            );
        }
    }
    // The quay's two ends, closed down to the bed.
    for (i, s) in [(0usize, -1i64), (n - 1, 1)] {
        let ((ax, az), (dx, dz)) = (e(i), bk(i));
        let k = ((i as i64 - s).clamp(0, n as i64 - 1)) as usize;
        let (tx, tz) = (
            h.edge[i * 2] - h.edge[k * 2],
            h.edge[i * 2 + 1] - h.edge[k * 2 + 1],
        );
        let w = (dx - ax).hypot(dz - az);
        o.quad(
            [
                [ax, y, az],
                [dx, y, dz],
                [dx, y.min(height(dx, dz) - 0.2), dz],
                [ax, bed(ax, az), az],
            ],
            [tx, 0.0, tz],
            [[0.0, y], [w, y], [w, 0.0], [0.0, bed(ax, az)]],
            BuildingMat::Ashlar,
            QUAY_STONE,
        );
    }
    h.ramp_mesh(&mut o);
    mole_mesh(&mut o, h, height, detail);
    if detail {
        quay_dressing(&mut o, h);
    }
    let mut mesh = o.m;
    for p in &h.piers {
        let l = (p.x1 - p.x0).hypot(p.z1 - p.z0);
        let (ux, uz) = ((p.x1 - p.x0) / l, (p.z1 - p.z0) / l);
        let mut f = out_at(p.x0, p.z0, ux, uz, origin);
        // The deck starts a metre back on the quay, so it meets the paving.
        let (dy, hf) = (p.deck_y, p.half);
        f.cube(
            -DECK_LAP,
            l,
            dy - DECK_DEPTH,
            dy + DECK_TOP,
            -hf,
            hf,
            BuildingMat::Oak,
            DECK,
            true,
        );
        f.cube(
            -DECK_LAP,
            l,
            dy - 0.5,
            dy - DECK_DEPTH,
            -hf + 0.1,
            -hf + 0.35,
            BuildingMat::Oak,
            PILE,
            true,
        );
        f.cube(
            -DECK_LAP,
            l,
            dy - 0.5,
            dy - DECK_DEPTH,
            hf - 0.35,
            hf - 0.1,
            BuildingMat::Oak,
            PILE,
            true,
        );
        let (mut a, mut k) = (2.0, 0);
        while a <= l - 0.2 {
            if detail || k % 2 == 0 {
                for b in [-hf + 0.25, hf - 0.25] {
                    let (wx, wz) = (p.x0 + ux * a - uz * b, p.z0 + uz * a + ux * b);
                    f.cube(
                        a - 0.17,
                        a + 0.17,
                        bed(wx, wz),
                        dy - DECK_DEPTH,
                        b - 0.17,
                        b + 0.17,
                        BuildingMat::Oak,
                        PILE,
                        false,
                    );
                }
                if detail && k % 2 == 1 {
                    for b in [-hf + 0.3, hf - 0.3] {
                        f.cube(
                            a - 0.14,
                            a + 0.14,
                            dy,
                            dy + 0.55,
                            b - 0.14,
                            b + 0.14,
                            BuildingMat::Oak,
                            BOLLARD,
                            false,
                        );
                    }
                }
            }
            a += PILE_EVERY;
            k += 1;
        }
        mesh.append(&f.m);
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, BuildingKind, FixtureKind, TownSite};

    /// A town on a shore gets a quay along the water, piers out to deep
    /// water, the harbour's trades fronting the quay and cranes by the
    /// piers; the quay's mesh is whole.
    #[test]
    #[ignore = "full"]
    fn towns_by_the_sea_build_a_harbour() {
        let shore = |x: f64| 70.0 + 12.0 * (x / 60.0).sin();
        let height = move |x: f64, z: f64| {
            let d = shore(x) - z;
            if d > 0.0 {
                0.6 + (d * 0.09).min(14.0)
            } else {
                0.6 + (d * 0.18).max(-14.0)
            }
        };
        let depth = move |x: f64, z: f64| (-height(x, z)).max(0.0);
        let mut site = TownSite::new(3, 0.0, 0.0, 3.0, &height);
        site.water = Some(&depth);
        site.harbour = Some(HarbourSite {
            x: 0.0,
            z: shore(0.0),
            dx: 0.0,
            dz: 1.0,
        });
        let plan = plan_town(&site);
        let h = plan.harbour.as_ref().expect("a harbour");
        assert!(!h.piers.is_empty());
        for p in &h.piers {
            assert!(depth(p.x1, p.z1) > 1.0, "pier head on dry land");
        }
        assert!(h.quay_y >= 1.4);
        for trade in ["harbourmaster", "warehouse", "fisher"] {
            assert!(
                plan.buildings.iter().any(|b| b.trade == trade),
                "no {trade}"
            );
        }
        assert!(plan
            .buildings
            .iter()
            .any(|b| b.kind == BuildingKind::Inn && b.trade == "innkeeper"));
        assert!(plan.fixtures.iter().any(|f| f.kind == FixtureKind::Crane));
        // A sea wall out in the water with the lighthouse on its head; warehouses hoist from their gables.
        let [lx, lz] = h.light.expect("a lighthouse");
        assert!(depth(lx, lz) > 1.0, "lighthouse on dry land");
        assert!(h.mole.len() >= 22);
        for p in &h.piers {
            for i in 0..h.mole.len() / 2 {
                assert!(pier_dist(p, h.mole[i * 2], h.mole[i * 2 + 1]) > MOLE_HALF + 6.0);
            }
        }
        let hoists: Vec<_> = plan.buildings.iter().filter(|b| b.style.hoist).collect();
        assert!(!hoists.is_empty());
        for b in hoists {
            let s = crate::settlement::building::house_shape(b);
            assert!(s.hoist.is_some() && s.storeys.len() >= 3);
            assert!(s.storeys[1].walls[0].opens.iter().any(|q| q.door));
        }
        let m = harbour_mesh(h, &height, [0.0, 0.0, 0.0], true);

        assert!(!m.index.is_empty());
        assert!(m.index.iter().all(|&i| (i as usize) < m.position.len()));
        assert!(m.position.iter().flatten().all(|v| v.is_finite()));
    }
}
