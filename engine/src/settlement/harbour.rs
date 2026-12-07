//! A harbour for a town by the sea: a quay along the waterline, piers out
//! into the water and berths for ships along them. The town planner asks for
//! it when its site names the shore ([`super::town::TownSite::harbour`]); the
//! same planner for every size, a bigger town only gets a longer quay and
//! more piers. Pure. A port of AssetGenerator's `harbour.ts` (ships are not
//! ported yet).

use super::building::{BuildingMat, BuildingMesh, Frame, Out, Rgb};
use super::geom2::{ensure_ccw, Poly};
use super::town::GroundFn;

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
        let mut len = PIER_MIN;
        while len < PIER_MAX && water(x0 + ox * len, z0 + oz * len) < PIER_DEPTH {
            len += 2.0;
        }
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
    Some(HarbourPlan {
        edge,
        out,
        back,
        quay,
        quay_y,
        piers,
        berths,
    })
}

/// Distance (m) from (x, z) to a pier's deck (negative inside).
pub fn pier_dist(p: &Pier, x: f64, z: f64) -> f64 {
    let l = (p.x1 - p.x0).hypot(p.z1 - p.z0);
    let l = if l == 0.0 { 1.0 } else { l };
    let (ux, uz) = ((p.x1 - p.x0) / l, (p.z1 - p.z0) / l);
    let a = (x - p.x0) * ux + (z - p.z0) * uz;
    let b = -(x - p.x0) * uz + (z - p.z0) * ux;
    let (qa, qb) = ((-a).max(a - l), b.abs() - p.half);
    qa.max(0.0).hypot(qb.max(0.0)) + qa.max(qb).min(0.0)
}

/// Stone and timber of the harbour.
const QUAY_STONE: Rgb = [178, 170, 156];
const PAVING: Rgb = [196, 188, 172];
const DECK: Rgb = [150, 122, 92];
const PILE: Rgb = [78, 62, 50];
const BOLLARD: Rgb = [70, 60, 52];
/// How far below the sea bed the quay's face and the piles reach (m), and how deep they go at least.
const SUNK: f64 = 0.6;
const LOWEST: f64 = -2.0;
/// Piles along a pier every this many metres.
const PILE_EVERY: f64 = 4.0;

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
        o.quad(
            [
                [ax, y, az],
                [bx, y, bz],
                [bx, bed(bx, bz), bz],
                [ax, bed(ax, az), az],
            ],
            [fx, 0.0, fz],
            [[s0, y], [s1, y], [s1, bed(bx, bz)], [s0, bed(ax, az)]],
            BuildingMat::Ashlar,
            QUAY_STONE,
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
    let mut mesh = o.m;
    for p in &h.piers {
        let l = (p.x1 - p.x0).hypot(p.z1 - p.z0);
        let (ux, uz) = ((p.x1 - p.x0) / l, (p.z1 - p.z0) / l);
        let mut f = out_at(p.x0, p.z0, ux, uz, origin);
        // The deck starts a metre back on the quay, so it meets the paving.
        let (dy, hf) = (p.deck_y, p.half);
        f.cube(
            -1.0,
            l,
            dy - 0.3,
            dy + 0.02,
            -hf,
            hf,
            BuildingMat::Oak,
            DECK,
            true,
        );
        f.cube(
            -1.0,
            l,
            dy - 0.5,
            dy - 0.3,
            -hf + 0.1,
            -hf + 0.35,
            BuildingMat::Oak,
            PILE,
            true,
        );
        f.cube(
            -1.0,
            l,
            dy - 0.5,
            dy - 0.3,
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
                        dy - 0.3,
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
        let m = harbour_mesh(h, &height, [0.0, 0.0, 0.0], true);
        assert!(!m.index.is_empty());
        assert!(m.index.iter().all(|&i| (i as usize) < m.position.len()));
        assert!(m.position.iter().flatten().all(|v| v.is_finite()));
    }
}
