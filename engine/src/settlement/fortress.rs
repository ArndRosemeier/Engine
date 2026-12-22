//! War towns ([`Culture::fortress`](super::town::Culture::fortress)), as the
//! orcs build them (Grom-Vash): the buildings' own pieces (flat roofs behind
//! parapets with beam ends jutting from the walls, courses of a second stone
//! banding the walls, ragged hide awnings over the doors, the keep's stepped
//! upper tier) and the town's war dressing ([`plan_fortress`]): a duelling
//! arena of stepped stone terraces in the market, braziers, banners,
//! chained standing stones at the gates, skulls on stakes and war drums.
//!
//! The dressing is drawn with the war-camps' own pieces
//! ([`CampPiece`](super::camp::CampPiece)), so a camp and a fortress of the
//! same people look alike.

use crate::flat;
use std::f64::consts::{PI, TAU};

use super::building::{wobble, BuildingMat as M, BuildingMesh, Frame, HouseShape, Out, Rgb, V3};
use super::camp::{CampPiece, CampThing};
use super::geom2::{point_in_poly, poly_centroid};
use super::rng::Rng;
use super::solids::SolidBox;
use super::town::{dist_to_poly, TownPlan};
use super::town_wall::TownWall;

/// The parapet round a flat roof: how high over the slab, how thick (m).
pub const PARAPET_H: f64 = 0.95;
const PARAPET_T: f64 = 0.42;
/// The slab's thickness over the walls' top (m).
pub const SLAB: f64 = 0.32;
/// Packed earth on a flat roof.
const EARTH: Rgb = [150, 104, 80];

/// A flat roof over a0..a1 × b0..b1 whose walls end at `y`: a slab, a
/// parapet in `stone` (capped in `band` when it has one, crenellated when
/// `merlons`), and near by the heavy beams' ends jutting out of the front
/// and back walls under it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flat_roof(
    o: &mut Out,
    (a0, a1, b0, b1): (f64, f64, f64, f64),
    y: f64,
    stone: Rgb,
    band: Option<Rgb>,
    timber: Rgb,
    merlons: bool,
    seed: u32,
    detail: bool,
    id: usize,
) {
    // Beside a house of the same height its edges lie neither in line nor level with that one's.
    let step = (id % 4) as f64;
    let e = 0.06 + 0.01 * step;
    let slab = SLAB + 0.03 * step;
    // The slab, a little proud of the walls, and the earth on it.
    o.cube(
        a0 - e,
        a1 + e,
        y - 0.05,
        y + slab,
        b0 - e,
        b1 + e,
        M::Blockwork,
        stone,
        true,
    );
    o.cube(
        a0 + PARAPET_T,
        a1 - PARAPET_T,
        y + slab,
        y + slab + 0.03,
        b0 + PARAPET_T,
        b1 - PARAPET_T,
        M::Rock,
        EARTH,
        false,
    );
    let (p0, p1) = (y + slab, y + slab + PARAPET_H);
    let cap = band.unwrap_or(stone);
    let t = PARAPET_T;
    for (q0, q1, r0, r1) in [
        (a0 - e, a1 + e, b0 - e, b0 - e + t),
        (a0 - e, a1 + e, b1 + e - t, b1 + e),
        (a0 - e, a0 - e + t, b0 - e + t, b1 + e - t),
        (a1 + e - t, a1 + e, b0 - e + t, b1 + e - t),
    ] {
        o.cube(q0, q1, p0, p1 - 0.14, r0, r1, M::Blockwork, stone, false);
        o.cube(
            q0 - 0.03,
            q1 + 0.03,
            p1 - 0.14,
            p1,
            r0 - 0.03,
            r1 + 0.03,
            M::Blockwork,
            cap,
            false,
        );
        if merlons && detail {
            // Merlons along the parapet, 0.9 m wide with 0.7 m gaps.
            let along_a = (q1 - q0) > (r1 - r0);
            let (s0, s1) = if along_a { (q0, q1) } else { (r0, r1) };
            let n = ((s1 - s0) / 1.6).floor().max(1.0) as usize;
            let step = (s1 - s0) / n as f64;
            for k in 0..n {
                let m0 = s0 + k as f64 * step + 0.35;
                let m1 = m0 + step - 0.7;
                if along_a {
                    o.cube(m0, m1, p1, p1 + 0.75, r0, r1, M::Blockwork, stone, false);
                } else {
                    o.cube(q0, q1, p1, p1 + 0.75, m0, m1, M::Blockwork, stone, false);
                }
            }
        }
    }
    if !detail {
        return;
    }
    // Beam ends: the roof's beams run front to back and stick out of both walls.
    let span = a1 - a0;
    let n = ((span - 0.8) / 1.25).floor().max(1.0) as usize;
    let step = (span - 0.8) / n as f64;
    for k in 0..=n {
        let a = a0 + 0.4 + k as f64 * step;
        let out = 0.45 + 0.12 * wobble(k as u32, seed);
        let h = 0.13 + 0.02 * wobble(k as u32 + 40, seed);
        let yb = y - 0.36;
        o.cube(
            a - h,
            a + h,
            yb - h,
            yb + h,
            b0 - out,
            b0 + 0.05,
            M::Oak,
            timber,
            true,
        );
        let out = 0.45 + 0.12 * wobble(k as u32 + 9, seed);
        o.cube(
            a - h,
            a + h,
            yb - h,
            yb + h,
            b1 - 0.05,
            b1 + out,
            M::Oak,
            timber,
            true,
        );
    }
}

/// The top of a storey's upper course of `band` stone, for a storey that ends at `y1`.
pub(crate) fn band_top(y1: f64) -> f64 {
    y1 - 0.18
}

/// Courses of `band` stone through a stone storey's walls between `y0` and
/// `y1` (over the floor): one at its foot and one under its top, broken
/// where a door or window stands.
pub(crate) fn band_courses(o: &mut Out, s: &HouseShape, band: Rgb) {
    for (f, st) in s.storeys.iter().enumerate() {
        let courses = [
            (st.y0 + if f == 0 { 0.0 } else { -0.05 }, st.y0 + 0.42),
            (st.y1 - 0.62, band_top(st.y1)),
        ];
        for w in &st.walls {
            let (da, db) = (w.a1 - w.a0, w.b1 - w.b0);
            let len = da.hypot(db);
            if len < 0.1 {
                continue;
            }
            let (ua, ub) = (da / len, db / len);
            let (na, nb) = (ub, -ua);
            for &(c0, c1) in &courses {
                // Free stretches along the wall.
                let mut cuts: Vec<(f64, f64)> = w
                    .opens
                    .iter()
                    .filter(|q| st.y0 + q.t0 < c1 && st.y0 + q.t1 > c0)
                    .map(|q| (q.s0 - 0.12, q.s1 + 0.12))
                    .collect();
                cuts.sort_by(|p, q| p.0.total_cmp(&q.0));
                let mut s0 = -0.05;
                let mut runs = Vec::new();
                for (q0, q1) in cuts {
                    if q0 > s0 {
                        runs.push((s0, q0));
                    }
                    s0 = s0.max(q1);
                }
                runs.push((s0, len + 0.05));
                for (r0, r1) in runs {
                    if r1 - r0 < 0.15 {
                        continue;
                    }
                    let p = |s: f64, d: f64| (w.a0 + ua * s + na * d, w.b0 + ub * s + nb * d);
                    let (x0, z0) = p(r0, -0.08);
                    // Between the window frames (3.5 cm) and the plinth's face (6 cm,
                    // more on a bent wing).
                    let (x1, z1) = p(r1, 0.054);
                    o.cube(
                        x0.min(x1),
                        x0.max(x1),
                        c0,
                        c1,
                        z0.min(z1),
                        z0.max(z1),
                        M::Blockwork,
                        band,
                        false,
                    );
                }
            }
        }
    }
}

/// A ragged hide awning over the front door of a storey-high wall: sloping
/// out from the wall at `top` to poles `out` metres before it.
pub(crate) fn door_awning(
    o: &mut Out,
    (d0, d1): (f64, f64),
    front: f64,
    top: f64,
    hide: Rgb,
    pole: Rgb,
    seed: u32,
) {
    let half = (d1 - d0) / 2.0 + 1.1 + 0.3 * wobble(1, seed);
    let mid = (d0 + d1) / 2.0;
    let out = 2.3 + 0.3 * wobble(2, seed);
    let low = top - 0.75;
    for sd in [-1.0, 1.0] {
        let a = mid + sd * (half - 0.15);
        o.tube(
            [a, -0.3, front - out + 0.15],
            [a, low + 0.25, front - out + 0.15],
            0.07,
            6,
            0.08,
            seed ^ (sd as i32 as u32),
            M::Oak,
            pole,
        );
    }
    o.tube(
        [mid - half, low + 0.05, front - out + 0.15],
        [mid + half, low + 0.05, front - out + 0.15],
        0.06,
        6,
        0.06,
        seed ^ 7,
        M::Oak,
        pole,
    );
    // The hide: a grid sagging between the wall and the pole, torn at the front.
    let cols = 8;
    let rows = 4;
    let pt = |i: usize, j: usize| -> V3 {
        let t = i as f64 / rows as f64;
        let s = j as f64 / cols as f64;
        let a = mid - half + 2.0 * half * s;
        let sag = 0.22 * (PI * s).sin() * (PI * t).sin().max(0.3 * t);
        let rag = if i == rows {
            0.35 * (wobble(j as u32 + 20, seed) * 0.5 + 0.5)
        } else {
            0.0
        };
        let b = front - 0.04 - (out - 0.1) * t;
        let y = top + (low - top) * t - sag - rag;
        [a, y, b]
    };
    let shade = |c: Rgb, k: f64| c.map(|v| (v as f64 * k).clamp(0.0, 255.0) as u8);
    for i in 0..rows {
        for j in 0..cols {
            let q = [pt(i, j), pt(i, j + 1), pt(i + 1, j + 1), pt(i + 1, j)];
            let uv = [
                [j as f64 * 0.4, i as f64 * 0.5],
                [(j + 1) as f64 * 0.4, i as f64 * 0.5],
                [(j + 1) as f64 * 0.4, (i + 1) as f64 * 0.5],
                [j as f64 * 0.4, (i + 1) as f64 * 0.5],
            ];
            let k = 0.85 + 0.15 * wobble((i * cols + j) as u32, seed);
            o.quad_smooth(q, [[0.0, 0.8, -0.6]; 4], uv, M::Hide, shade(hide, k));
            let back = [q[1], q[0], q[3], q[2]];
            o.quad_smooth(
                back,
                [[0.0, -0.8, 0.6]; 4],
                uv,
                M::Hide,
                shade(hide, 0.55 * k),
            );
        }
    }
}

/// A ragged hide hung from a parapet down a wall at `front`, its middle at
/// `a`, its top at `top` (over the floor): a tall strip, torn at the foot.
pub(crate) fn hanging_hide(o: &mut Out, a: f64, front: f64, top: f64, hide: Rgb, seed: u32) {
    let half = 0.55 + 0.15 * wobble(3, seed);
    let drop = 2.6 + 0.8 * (wobble(4, seed) * 0.5 + 0.5);
    let (cols, rows) = (4, 5);
    let pt = |i: usize, j: usize| -> V3 {
        let t = i as f64 / rows as f64;
        let s = j as f64 / cols as f64;
        let rag = if i == rows {
            0.6 * (wobble(j as u32 + 60, seed) * 0.5 + 0.5)
        } else {
            0.0
        };
        let bell = 0.06 * (PI * s).sin() * t + 0.04 * (t * 5.0 + s * 3.0).sin() * t;
        [
            a - half + 2.0 * half * s,
            top + SLAB + PARAPET_H - 0.1 - (drop - rag) * t,
            front - 0.1 - bell,
        ]
    };
    let shade = |c: Rgb, k: f64| c.map(|v| (v as f64 * k).clamp(0.0, 255.0) as u8);
    for i in 0..rows {
        for j in 0..cols {
            let q = [pt(i, j), pt(i, j + 1), pt(i + 1, j + 1), pt(i + 1, j)];
            let uv = [
                [j as f64 * 0.3, i as f64 * 0.6],
                [(j + 1) as f64 * 0.3, i as f64 * 0.6],
                [(j + 1) as f64 * 0.3, (i + 1) as f64 * 0.6],
                [j as f64 * 0.3, (i + 1) as f64 * 0.6],
            ];
            let k = 0.8 + 0.2 * wobble((i * cols + j) as u32 + 5, seed);
            let c = if i == 1 {
                shade(hide, 0.55 * k)
            } else {
                shade(hide, k)
            };
            o.quad(q, [0.0, 0.0, -1.0], uv, M::Hide, c);
            o.quad(
                [q[1], q[0], q[3], q[2]],
                [0.0, 0.0, 1.0],
                uv,
                M::Hide,
                shade(hide, 0.4),
            );
        }
    }
    // The pole it hangs from, across the parapet's top.
    o.tube(
        [a - half - 0.2, top + SLAB + PARAPET_H - 0.05, front - 0.12],
        [a + half + 0.2, top + SLAB + PARAPET_H - 0.05, front - 0.12],
        0.05,
        5,
        0.05,
        seed,
        M::Oak,
        [74, 56, 44],
    );
}

/// Bones, skulls and a dropped chain or two round a piece (near only).
fn strewn(
    o: &mut Out,
    x: f64,
    z: f64,
    spread: f64,
    n: u32,
    height: &dyn Fn(f64, f64) -> f64,
    seed: u32,
) {
    let bone: Rgb = [214, 200, 172];
    for k in 0..n {
        let a = PI * wobble(k, seed ^ 0xb0);
        let d = spread * (0.45 + 0.55 * (wobble(k + 1000, seed) * 0.5 + 0.5));
        let (bx, bz) = (x + d * a.cos(), z + d * a.sin());
        let y = height(bx, bz);
        let c = bone.map(|v| (v as f64 * (0.85 + 0.15 * wobble(k + 7, seed))) as u8);
        let roll = wobble(k + 3, seed);
        if roll > 0.5 {
            o.ball([bx, y + 0.07, bz], [0.1, 0.09, 0.12], 4, M::Plaster, c);
        } else if roll > -0.75 {
            let yaw = PI * wobble(k + 9, seed);
            let len = 0.25 + 0.2 * (wobble(k + 11, seed) * 0.5 + 0.5);
            let (dx, dz) = (yaw.cos() * len / 2.0, yaw.sin() * len / 2.0);
            let (a0, a1) = ([bx - dx, y + 0.03, bz - dz], [bx + dx, y + 0.03, bz + dz]);
            o.tube(a0, a1, 0.022, 4, 0.0, 0, M::Plaster, c);
            for e in [a0, a1] {
                o.ball(e, [0.04, 0.035, 0.04], 3, M::Plaster, c);
            }
        } else {
            // A length of chain lying in a loose curve.
            let yaw = PI * wobble(k + 13, seed);
            let links = 8;
            for i in 0..links {
                let t0 = i as f64 * 0.16;
                let t1 = t0 + 0.14;
                let p = |t: f64| {
                    let bend = 0.25 * (t * 2.0).sin();
                    [
                        bx + (yaw.cos() * t - yaw.sin() * bend),
                        y + 0.03,
                        bz + (yaw.sin() * t + yaw.cos() * bend),
                    ]
                };
                o.tube(p(t0), p(t1), 0.03, 4, 0.0, i, M::Iron, [80, 74, 70]);
            }
        }
    }
}

// ------------------------------------------------------------ war dressing

/// A duelling arena: a round sand floor with stepped stone terraces round
/// it, open where its ways in are.
#[derive(Clone, Debug, PartialEq)]
pub struct Arena {
    /// Its middle (m).
    pub x: f64,
    /// Its middle (m).
    pub z: f64,
    /// The ground at its middle; the floor is laid there.
    pub y: f64,
    /// The sand floor's radius (m).
    pub floor: f64,
    /// How many terraces step up round it.
    pub tiers: usize,
    /// Each terrace's depth (m) and rise (m).
    pub tread: f64,
    /// Each terrace's rise (m).
    pub rise: f64,
    /// The ways in (radians, atan2(z, x)) and their half angle.
    pub ways: Vec<f64>,
    /// Half the angle of a way in (radians).
    pub way_half: f64,
}

impl Arena {
    /// Its outer radius (m).
    pub fn outer(&self) -> f64 {
        self.floor + self.tiers as f64 * self.tread
    }

    /// Whether angle `a` (radians) is in a way in.
    pub fn in_way(&self, a: f64) -> bool {
        self.ways
            .iter()
            .any(|w| crate::angle::wrap_rad(a - w).abs() < self.way_half)
    }
}

/// A war town's dressing: its arena and the camp pieces through its streets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FortressPlan {
    /// The duelling arena in the market.
    pub arena: Option<Arena>,
    /// Braziers, banners, standing stones, skulls on stakes, drums, racks.
    pub pieces: Vec<CampPiece>,
    /// Litter at the street sides and the walls' feet: bones, fallen
    /// blocks and dry red scrub (drawn near only; nothing to walk round).
    pub litter: Vec<Litter>,
    /// Seed of its looks.
    pub seed: u32,
}

/// A patch of litter in a war town: bones, a fallen block or two, scrub.
#[derive(Clone, Debug, PartialEq)]
pub struct Litter {
    pub x: f64,
    pub z: f64,
    /// How far it spreads (m).
    pub spread: f64,
    /// Dry scrub grows in it (it lies against a wall, out of the way).
    pub scrub: bool,
}

impl FortressPlan {
    /// Where its fires burn (braziers, and the cages on the keep's towers
    /// are the buildings'): light a lamp at each.
    pub fn fires(&self) -> Vec<[f64; 3]> {
        self.pieces
            .iter()
            .filter(|p| p.kind == CampThing::Brazier)
            .map(|p| [p.x, p.y + 1.0, p.z])
            .collect()
    }

    /// What stops a walker, as boxes: each piece as a post, each arena
    /// terrace as a ring of blocks up to its tread (a rise more than a
    /// stair's, so walkers come in by the ways).
    pub fn solids(&self) -> Vec<SolidBox> {
        let mut out: Vec<SolidBox> = self
            .pieces
            .iter()
            .filter_map(|p| {
                let (radius, height) = match p.kind {
                    CampThing::Brazier => (0.35, 1.4),
                    CampThing::Banner => (0.12, 6.0),
                    CampThing::Megalith => (0.8, 4.2),
                    CampThing::Skull => (0.1, 1.8),
                    CampThing::Drum => (0.55, 1.3),
                    CampThing::Totem => (0.3, 2.9),
                    CampThing::Rack => (0.45, 1.9),
                    CampThing::Barrels => (0.5, 0.9),
                    _ => return None,
                };
                Some(SolidBox {
                    center: [p.x, p.y + height / 2.0 - 0.25, p.z],
                    half: [radius, height / 2.0 + 0.25, radius],
                    yaw_deg: 0.0,
                    pitch_deg: 0.0,
                })
            })
            .collect();
        if let Some(a) = &self.arena {
            let segs = (TAU * a.outer() / 1.6).ceil().max(24.0) as usize;
            for tier in 0..a.tiers {
                let r0 = a.floor + tier as f64 * a.tread;
                let r1 = r0 + a.tread;
                let top = (tier + 1) as f64 * a.rise;
                for k in 0..segs {
                    let t = TAU * (k as f64 + 0.5) / segs as f64;
                    if a.in_way(t) {
                        continue;
                    }
                    let rm = (r0 + r1) / 2.0;
                    let along = r1 * TAU / segs as f64 / 2.0 + 0.05;
                    // The box's own Z runs out from the middle: yaw 0 faces +Z,
                    // 90 faces +X, so its yaw is atan2(x, z) of the way out.
                    out.push(SolidBox {
                        center: [
                            a.x + rm * t.cos(),
                            a.y + (top - 0.5) / 2.0,
                            a.z + rm * t.sin(),
                        ],
                        half: [along, (top + 0.5) / 2.0, a.tread / 2.0],
                        yaw_deg: t.cos().atan2(t.sin()).to_degrees(),
                        pitch_deg: 0.0,
                    });
                }
            }
        }
        out
    }
}

/// Lays out a war town's dressing over its plan: the arena in the market,
/// braziers at the keep's, temple's and hall's doors and at the arena's
/// ways, banners round the keep and the arena, two chained standing stones
/// and braziers outside each gate, skulls on stakes and racks along the
/// main streets. Pure: the same plan gives the same dressing.
pub fn plan_fortress(plan: &TownPlan, height: &dyn Fn(f64, f64) -> f64) -> FortressPlan {
    let seed = plan.seed ^ 0x0bc5_f047;
    let mut r = Rng::new(seed);
    let mut fp = FortressPlan {
        seed,
        ..Default::default()
    };
    let buildings = &plan.buildings;
    let free = |x: f64, z: f64, room: f64, fp: &FortressPlan| -> bool {
        let in_building = buildings.iter().any(|b| {
            (b.cx - x).hypot(b.cz - z) < b.hu.hypot(b.hv) + room + 1.0
                && (point_in_poly(&b.poly, x, z) || dist_to_poly(&b.poly, x, z) < room + 0.6)
        });
        let by_piece = fp
            .pieces
            .iter()
            .any(|p| (p.x - x).hypot(p.z - z) < room + 1.2);
        let in_arena = fp
            .arena
            .as_ref()
            .is_some_and(|a| (a.x - x).hypot(a.z - z) < a.outer() + room + 1.5);
        let in_wall = plan
            .wall
            .as_ref()
            .is_some_and(|w| super::town_wall::wall_blocks(w, x, z, room + 1.0));
        let by_fixture = plan
            .fixtures
            .iter()
            .any(|f| (f.x - x).hypot(f.z - z) < room + 1.6);
        !(in_building || by_piece || in_arena || in_wall || by_fixture)
    };
    let put = |fp: &mut FortressPlan, kind: CampThing, x: f64, z: f64, yaw: f64, size: f64| {
        fp.pieces.push(CampPiece {
            kind,
            x,
            z,
            y: height(x, z),
            yaw,
            size,
        });
    };

    // 1. The arena: as big as the market allows, ways in where the streets come.
    let [mx, mz] = poly_centroid(&plan.market);
    let room = {
        let n = plan.market.len() / 2;
        let mut best = f64::INFINITY;
        for i in 0..n {
            let (ax, az) = (plan.market[i * 2], plan.market[i * 2 + 1]);
            let (bx, bz) = (
                plan.market[(i + 1) % n * 2],
                plan.market[(i + 1) % n * 2 + 1],
            );
            best = best.min(seg_dist(mx, mz, ax, az, bx, bz));
        }
        best
    };
    let tiers = 4;
    let tread = 0.9;
    let outer = (room - 3.5).min(16.0);
    if outer > tiers as f64 * tread + 4.0 {
        let floor = outer - tiers as f64 * tread;
        // Ways in where the streets come into the market (two at least, facing).
        let mut ways: Vec<f64> = Vec::new();
        for st in &plan.streets {
            for p in st.pts.chunks_exact(2) {
                let d = (p[0] - mx).hypot(p[1] - mz);
                if d > outer + 0.5 && d < room + 14.0 {
                    let a = (p[1] - mz).atan2(p[0] - mx);
                    let near = ways
                        .iter()
                        .any(|w| crate::angle::wrap_rad(a - w).abs() < 0.6);
                    if !near {
                        ways.push(a);
                    }
                    break;
                }
            }
        }
        if ways.is_empty() {
            ways.push(r.range(-PI, PI));
        }
        if ways.len() == 1 {
            ways.push(ways[0] + PI);
        }
        let way = ways[0];
        fp.arena = Some(Arena {
            x: mx,
            z: mz,
            y: height(mx, mz),
            floor,
            tiers,
            tread,
            rise: 0.36,
            ways: ways.clone(),
            way_half: (1.6 / outer).atan() + 0.04,
        });
        // A brazier either side of each way in, banners round the rim, a drum.
        for (k, w) in ways.iter().copied().enumerate() {
            for sd in [-1.0, 1.0] {
                let t = w + sd * ((2.6 / (outer + 1.2)).atan());
                let (x, z) = (mx + (outer + 1.2) * t.cos(), mz + (outer + 1.2) * t.sin());
                if free(
                    x,
                    z,
                    0.4,
                    &FortressPlan {
                        arena: None,
                        ..fp.clone()
                    },
                ) {
                    put(&mut fp, CampThing::Brazier, x, z, 0.0, 0.0);
                }
            }
            let t = w + PI / 2.0;
            let (x, z) = (mx + (outer + 1.6) * t.cos(), mz + (outer + 1.6) * t.sin());
            let kind = if k == 0 {
                CampThing::Drum
            } else {
                CampThing::Totem
            };
            if free(
                x,
                z,
                0.6,
                &FortressPlan {
                    arena: None,
                    ..fp.clone()
                },
            ) {
                put(&mut fp, kind, x, z, (mz - z).atan2(mx - x), 0.0);
            }
        }
        for k in 0..6 {
            let t = way + PI / 6.0 + k as f64 * PI / 3.0;
            let (x, z) = (mx + (outer + 0.9) * t.cos(), mz + (outer + 0.9) * t.sin());
            if free(
                x,
                z,
                0.2,
                &FortressPlan {
                    arena: None,
                    ..fp.clone()
                },
            ) {
                put(
                    &mut fp,
                    CampThing::Banner,
                    x,
                    z,
                    (z - mz).atan2(x - mx) + PI / 2.0,
                    0.0,
                );
            }
        }
    }

    // 2. Braziers at the doors of the keep, the temple, halls and inns.
    for b in buildings.iter().filter(|b| {
        b.trade == "ruler"
            || matches!(
                b.kind,
                super::town::BuildingKind::Temple
                    | super::town::BuildingKind::Hall
                    | super::town::BuildingKind::Inn
            )
    }) {
        let (ux, uz) = (b.angle.cos(), b.angle.sin());
        for sd in [-1.0, 1.0] {
            let reach = if b.trade == "ruler" { 4.2 } else { 2.2 };
            let (x, z) = (
                b.cx - b.vx * (b.hv + 1.6) + ux * sd * reach,
                b.cz - b.vz * (b.hv + 1.6) + uz * sd * reach,
            );
            if free(x, z, 0.35, &fp) {
                put(&mut fp, CampThing::Brazier, x, z, 0.0, 0.0);
            }
        }
        if b.trade == "ruler" {
            for sd in [-1.0, 1.0] {
                let (x, z) = (
                    b.cx - b.vx * (b.hv + 3.4) + ux * sd * 6.5,
                    b.cz - b.vz * (b.hv + 3.4) + uz * sd * 6.5,
                );
                if free(x, z, 0.3, &fp) {
                    put(&mut fp, CampThing::Banner, x, z, b.angle, 0.0);
                }
            }
        }
    }

    // 3. At each gate: two chained standing stones and braziers outside.
    if let Some(w) = &plan.wall {
        gate_stones(w, &mut fp, height);
    }

    // 4. Along the streets: skulls on stakes, braziers, racks and barrels at the verge.
    for (si, st) in plan.streets.iter().enumerate() {
        let pts = &st.pts;
        if pts.len() < 4 {
            continue;
        }
        let half = st.width / 2.0 + 0.9;
        let mut walked = r.range(4.0, 12.0);
        for i in 0..pts.len() / 2 - 1 {
            let (ax, az, bx, bz) = (pts[i * 2], pts[i * 2 + 1], pts[i * 2 + 2], pts[i * 2 + 3]);
            let l = (bx - ax).hypot(bz - az);
            if l < 0.01 {
                continue;
            }
            let (ux, uz) = ((bx - ax) / l, (bz - az) / l);
            let mut s = walked;
            while s < l {
                let side = if r.chance(0.5) { 1.0 } else { -1.0 };
                let (x, z) = (
                    ax + ux * s - uz * half * side,
                    az + uz * s + ux * half * side,
                );
                let roll = r.float();
                let (kind, room) = if roll < 0.26 {
                    (CampThing::Skull, 0.2)
                } else if roll < 0.52 {
                    (CampThing::Brazier, 0.35)
                } else if roll < 0.64 {
                    (CampThing::Totem, 0.35)
                } else if roll < 0.78 {
                    (CampThing::Rack, 0.6)
                } else if roll < 0.9 {
                    (CampThing::Barrels, 0.55)
                } else {
                    (CampThing::Banner, 0.2)
                };
                let inside = flat::dist([x, z], plan.centre) < plan.radius * 1.02;
                if inside && free(x, z, room, &fp) {
                    // Racks and barrels stand along the street; the rest face it.
                    let yaw = uz.atan2(ux)
                        + if matches!(kind, CampThing::Rack) {
                            0.0
                        } else {
                            PI / 2.0 * side
                        };
                    put(&mut fp, kind, x, z, yaw, 0.0);
                }
                s += r.range(9.0, 17.0) + si as f64 * 0.0;
            }
            walked = s - l;
        }
    }

    // 5. Litter: at both street sides every few metres, bones and fallen
    // blocks; the patches tight against a wall grow dry scrub.
    for st in &plan.streets {
        let pts = &st.pts;
        for i in 0..pts.len().saturating_sub(2) / 2 {
            let (ax, az, bx, bz) = (pts[i * 2], pts[i * 2 + 1], pts[i * 2 + 2], pts[i * 2 + 3]);
            let l = (bx - ax).hypot(bz - az);
            if l < 0.01 {
                continue;
            }
            let (ux, uz) = ((bx - ax) / l, (bz - az) / l);
            let mut s = r.range(0.0, 5.0);
            while s < l {
                for side in [-1.0, 1.0] {
                    if r.chance(0.25) {
                        continue;
                    }
                    let off = st.width / 2.0 + r.range(0.3, 4.5);
                    let (x, z) = (ax + ux * s - uz * off * side, az + uz * s + ux * off * side);
                    let inside = flat::dist([x, z], plan.centre) < plan.radius * 1.02;
                    let in_building = buildings.iter().any(|b| {
                        (b.cx - x).hypot(b.cz - z) < b.hu.hypot(b.hv) + 1.5
                            && (point_in_poly(&b.poly, x, z) || dist_to_poly(&b.poly, x, z) < 0.3)
                    });
                    let by_wall = buildings.iter().any(|b| {
                        (b.cx - x).hypot(b.cz - z) < b.hu.hypot(b.hv) + 3.0
                            && dist_to_poly(&b.poly, x, z) < 4.0
                    });
                    let in_arena = fp
                        .arena
                        .as_ref()
                        .is_some_and(|a| (a.x - x).hypot(a.z - z) < a.outer() + 0.8);
                    if inside && !in_building && !in_arena {
                        fp.litter.push(Litter {
                            x,
                            z,
                            spread: r.range(0.6, 1.4),
                            scrub: r.chance(if by_wall { 0.75 } else { 0.3 }),
                        });
                    }
                }
                s += r.range(2.5, 5.0);
            }
        }
    }
    fp
}

/// Dry scrub: a knee-high clump of dry brush with red-brown twigs out of it.
fn scrub(o: &mut Out, x: f64, z: f64, height: &dyn Fn(f64, f64) -> f64, seed: u32) {
    let y = height(x, z);
    let twig: Rgb = [112, 62, 40];
    let brush: Rgb = [150, 104, 70];
    for k in 0..2 + seed % 2 {
        let a = PI * wobble(k + 200, seed);
        let d = 0.25 * k as f64;
        let r = 0.3 + 0.18 * (wobble(k + 210, seed) * 0.5 + 0.5);
        let c = brush.map(|v| (v as f64 * (0.8 + 0.2 * wobble(k + 220, seed))) as u8);
        o.ball(
            [x + a.cos() * d, y + r * 0.45, z + a.sin() * d],
            [r, r * 0.7, r * 0.9],
            5,
            M::Thatch,
            c,
        );
    }
    let n = 10 + (seed % 6);
    for k in 0..n {
        let a = PI * wobble(k, seed ^ 0x5c);
        let lean = 0.35 + 0.35 * (wobble(k + 40, seed) * 0.5 + 0.5);
        let tall = 0.4 + 0.5 * (wobble(k + 80, seed) * 0.5 + 0.5);
        let top = [
            x + a.cos() * lean * tall,
            y + tall,
            z + a.sin() * lean * tall,
        ];
        let c = twig.map(|v| (v as f64 * (0.8 + 0.25 * wobble(k + 9, seed))) as u8);
        o.tube([x, y - 0.02, z], top, 0.018, 3, 0.0, 0, M::Oak, c);
        // A side twig from halfway up.
        let mid = [(x + top[0]) / 2.0, (y + top[1]) / 2.0, (z + top[2]) / 2.0];
        let b = a + 0.9 * wobble(k + 120, seed);
        let side = [
            mid[0] + b.cos() * 0.22,
            mid[1] + 0.16,
            mid[2] + b.sin() * 0.22,
        ];
        o.tube(mid, side, 0.011, 3, 0.0, 0, M::Oak, c);
    }
}

/// A fallen block or two from the walls, half sunk in the dust.
fn fallen_blocks(
    o: &mut Out,
    x: f64,
    z: f64,
    height: &dyn Fn(f64, f64) -> f64,
    colors: (Rgb, Rgb),
    seed: u32,
) {
    let n = 1 + (seed % 2);
    for k in 0..n {
        let a = PI * wobble(k, seed ^ 0xfa);
        let (bx, bz) = (x + a.cos() * 1.4 * k as f64, z + a.sin() * 1.4 * k as f64);
        let y = height(bx, bz);
        let w = 0.3 + 0.25 * (wobble(k + 5, seed) * 0.5 + 0.5);
        let h = 0.25 + 0.15 * (wobble(k + 6, seed) * 0.5 + 0.5);
        let d = 0.25 + 0.15 * (wobble(k + 7, seed) * 0.5 + 0.5);
        let c = if wobble(k + 8, seed) > 0.3 {
            colors.1
        } else {
            colors.0
        };
        o.cube(
            bx - w,
            bx + w,
            y - 0.06,
            y + h,
            bz - d,
            bz + d,
            M::Blockwork,
            c,
            false,
        );
    }
}

/// Two chained standing stones flanking each gate outside, braziers before them.
fn gate_stones(w: &TownWall, fp: &mut FortressPlan, height: &dyn Fn(f64, f64) -> f64) {
    for (k, g) in w.gates.iter().enumerate() {
        // Outward: the road's way out.
        let (ox, oz) = (g.angle.cos(), g.angle.sin());
        let (ax, az) = (-oz, ox);
        for sd in [-1.0, 1.0] {
            let (x, z) = (
                g.x + ox * 7.0 + ax * sd * 6.2,
                g.z + oz * 7.0 + az * sd * 6.2,
            );
            fp.pieces.push(CampPiece {
                kind: CampThing::Megalith,
                x,
                z,
                y: height(x, z),
                yaw: 0.0,
                size: 0.0,
            });
            let (x, z) = (
                g.x + ox * 9.5 + ax * sd * 3.4,
                g.z + oz * 9.5 + az * sd * 3.4,
            );
            fp.pieces.push(CampPiece {
                kind: CampThing::Brazier,
                x,
                z,
                y: height(x, z),
                yaw: 0.0,
                size: k as f64 * 0.0,
            });
        }
    }
}

fn seg_dist(px: f64, pz: f64, ax: f64, az: f64, bx: f64, bz: f64) -> f64 {
    let (dx, dz) = (bx - ax, bz - az);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 0.0 {
        (((px - ax) * dx + (pz - az) * dz) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (px - ax - dx * t).hypot(pz - az - dz * t)
}

/// The arena: stepped stone terraces round a sand floor, a low wall at the
/// floor's edge, bone totems at the ways in.
fn arena_mesh(o: &mut Out, a: &Arena, stone: Rgb, band: Rgb, detail: bool) {
    let segs = (TAU * a.outer() / 1.6).ceil().max(24.0) as usize;
    // The sand floor, a hair over the ground.
    let sand: Rgb = [196, 150, 112];
    for k in 0..segs {
        let (t0, t1) = (
            TAU * k as f64 / segs as f64,
            TAU * (k + 1) as f64 / segs as f64,
        );
        let p = |t: f64, r: f64| [a.x + r * t.cos(), a.y + 0.04, a.z + r * t.sin()];
        o.tri(
            [
                p(t0, a.floor + 0.05),
                [a.x, a.y + 0.04, a.z],
                p(t1, a.floor + 0.05),
            ],
            [0.0, 1.0, 0.0],
            [[t0 * a.floor, a.floor], [0.0, 0.0], [t1 * a.floor, a.floor]],
            M::Rock,
            sand,
        );
    }
    // Terraces: each a ring of blocks from the ground to its tread; a band
    // stone course on every second one.
    for tier in 0..a.tiers {
        let r0 = a.floor + tier as f64 * a.tread;
        let r1 = r0 + a.tread;
        let top = a.y + (tier + 1) as f64 * a.rise;
        let c = if tier % 2 == 0 { band } else { stone };
        for k in 0..segs {
            let (t0, t1) = (
                TAU * k as f64 / segs as f64,
                TAU * (k + 1) as f64 / segs as f64,
            );
            let mid = (t0 + t1) / 2.0;
            if a.in_way(mid) {
                continue;
            }
            ring_block(
                o,
                a,
                r0,
                r1,
                t0,
                t1,
                a.y - 0.5,
                top,
                c,
                k as u32 * 31 + tier as u32,
            );
        }
    }
    if !detail {
        return;
    }
    // Bone totems either side of each way in, on the floor's edge.
    let bone: Rgb = [214, 200, 172];
    for w in &a.ways {
        for sd in [-1.0, 1.0] {
            let t = w + sd * (a.way_half + 0.05);
            let (x, z) = (
                a.x + (a.floor - 0.2) * t.cos(),
                a.z + (a.floor - 0.2) * t.sin(),
            );
            let h = 2.6;
            o.tube(
                [x, a.y - 0.2, z],
                [x, a.y + h, z],
                0.11,
                6,
                0.2,
                5,
                M::Oak,
                [92, 70, 52],
            );
            for i in 0..5 {
                let y = a.y + 0.9 + i as f64 * 0.32;
                o.ball([x, y, z], [0.16, 0.1, 0.16], 4, M::Plaster, bone);
            }
            o.ball(
                [x, a.y + h + 0.1, z],
                [0.17, 0.2, 0.22],
                4,
                M::Plaster,
                bone,
            );
            // Chain from the totem across the way in, sagging.
            let t2 = w - sd * (a.way_half + 0.05);
            let (x2, z2) = (
                a.x + (a.floor - 0.2) * t2.cos(),
                a.z + (a.floor - 0.2) * t2.sin(),
            );
            if sd > 0.0 {
                let n = 10;
                for i in 0..n {
                    let (s0, s1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
                    let p = |s: f64| {
                        [
                            x + (x2 - x) * s,
                            a.y + 1.5 - 0.5 * (PI * s).sin(),
                            z + (z2 - z) * s,
                        ]
                    };
                    o.tube(p(s0), p(s1), 0.035, 4, 0.3, i as u32, M::Iron, [96, 88, 84]);
                }
            }
        }
    }
    // Bones and blood-dark stains on the sand.
    for k in 0..18u32 {
        let t = TAU * (wobble(k, 77) * 0.5 + 0.5);
        let d = a.floor * 0.85 * (wobble(k + 50, 77) * 0.5 + 0.5).sqrt();
        let (x, z) = (a.x + d * t.cos(), a.z + d * t.sin());
        if k % 3 == 0 {
            o.ball(
                [x, a.y + 0.05, z],
                [0.6, 0.02, 0.45],
                5,
                M::Rock,
                [110, 60, 46],
            );
        } else {
            let yaw = PI * wobble(k + 9, 77);
            let len = 0.3;
            let (dx, dz) = (yaw.cos() * len / 2.0, yaw.sin() * len / 2.0);
            o.tube(
                [x - dx, a.y + 0.07, z - dz],
                [x + dx, a.y + 0.07, z + dz],
                0.025,
                4,
                0.0,
                0,
                M::Plaster,
                bone,
            );
        }
    }
}

/// One block of a ring between radii r0..r1 and angles t0..t1, from y0 to y1.
#[allow(clippy::too_many_arguments)]
fn ring_block(
    o: &mut Out,
    a: &Arena,
    r0: f64,
    r1: f64,
    t0: f64,
    t1: f64,
    y0: f64,
    y1: f64,
    c: Rgb,
    k: u32,
) {
    let c = c.map(|v| (v as f64 * (0.92 + 0.08 * wobble(k, 3))).clamp(0.0, 255.0) as u8);
    let p = |t: f64, r: f64, y: f64| [a.x + r * t.cos(), y, a.z + r * t.sin()];
    let (m0, m1) = ((t0.cos(), t0.sin()), (t1.cos(), t1.sin()));
    let tm = (t0 + t1) / 2.0;
    let gap = 0.012;
    let (t0, t1) = (t0 + gap, t1 - gap);
    let _ = (m0, m1);
    // Top.
    o.quad(
        [p(t0, r0, y1), p(t0, r1, y1), p(t1, r1, y1), p(t1, r0, y1)],
        [0.0, 1.0, 0.0],
        [[t0 * r0, r0], [t0 * r1, r1], [t1 * r1, r1], [t1 * r0, r0]],
        M::Blockwork,
        c,
    );
    // Inner face (towards the floor) and outer face.
    let w0 = r0 * (t1 - t0);
    o.quad(
        [p(t1, r0, y0), p(t0, r0, y0), p(t0, r0, y1), p(t1, r0, y1)],
        [-tm.cos(), 0.0, -tm.sin()],
        [[w0, y0], [0.0, y0], [0.0, y1], [w0, y1]],
        M::Blockwork,
        c,
    );
    let w1 = r1 * (t1 - t0);
    o.quad(
        [p(t0, r1, y0), p(t1, r1, y0), p(t1, r1, y1), p(t0, r1, y1)],
        [tm.cos(), 0.0, tm.sin()],
        [[0.0, y0], [w1, y0], [w1, y1], [0.0, y1]],
        M::Blockwork,
        c,
    );
    // Ends (seen at the ways in and in the joints).
    for (t, sgn) in [(t0, -1.0), (t1, 1.0)] {
        let n = [-t.sin() * sgn, 0.0, t.cos() * sgn];
        o.quad(
            [p(t, r0, y0), p(t, r1, y0), p(t, r1, y1), p(t, r0, y1)],
            n,
            [[r0, y0], [r1, y0], [r1, y1], [r0, y1]],
            M::Blockwork,
            c,
        );
    }
}

/// A war town's dressing as one mesh, positions relative to `origin`;
/// `take` picks the pieces (by where they stand) this mesh holds.
pub fn fortress_mesh(
    plan: &TownPlan,
    fp: &FortressPlan,
    height: &(dyn Fn(f64, f64) -> f64 + Sync),
    origin: [f64; 3],
    detail: bool,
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
    let culture = &plan.culture;
    let stone = culture.stones.first().copied().unwrap_or([80, 76, 72]);
    let band = culture.bands.first().copied().unwrap_or(stone);
    if let Some(a) = &fp.arena {
        if take(a.x, a.z) {
            arena_mesh(&mut o, a, stone, band, detail);
        }
    }
    for (i, p) in fp.pieces.iter().enumerate() {
        if !take(p.x, p.z) {
            continue;
        }
        if !detail
            && matches!(
                p.kind,
                CampThing::Skull | CampThing::Rack | CampThing::Barrels
            )
        {
            continue;
        }
        let seed = fp.seed ^ (i as u32).wrapping_mul(0x9e37);
        super::camp::piece_mesh(&mut o, p, seed, height, detail);
        if detail {
            let (n, spread) = match p.kind {
                CampThing::Brazier => (7, 1.3),
                CampThing::Totem | CampThing::Megalith => (9, 2.0),
                CampThing::Skull => (4, 0.9),
                CampThing::Drum => (5, 1.5),
                _ => (0, 0.0),
            };
            strewn(&mut o, p.x, p.z, spread, n, height, seed);
        }
    }
    if detail {
        for (i, l) in fp.litter.iter().enumerate() {
            if !take(l.x, l.z) {
                continue;
            }
            let seed = fp.seed ^ 0x1177 ^ (i as u32).wrapping_mul(0x85eb);
            let n = 4 + seed % 5;
            strewn(&mut o, l.x, l.z, l.spread, n, height, seed);
            let blocks = seed % 5 < 2;
            if blocks {
                fallen_blocks(&mut o, l.x, l.z, height, (stone, band), seed);
            }
            if l.scrub {
                // Beside the blocks, not in them.
                let z = if blocks { l.z + 1.0 } else { l.z };
                scrub(&mut o, l.x, z, height, seed);
            }
        }
    }
    o.m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{
        plan_town, BuildingKind, Culture, RoofCover, TownSite, WallRules,
    };

    fn flat(_: f64, _: f64) -> f64 {
        0.0
    }

    #[test]
    #[ignore = "full"]
    fn an_orc_town_has_a_keep_an_arena_and_flat_banded_buildings() {
        let mut site = TownSite::new(7, 0.0, 0.0, 3.0, &flat);
        site.culture = Culture::orc_fortress();
        site.wall = Some(WallRules {
            out: 10.0,
            height: 8.0,
            every: 50.0,
        });
        let plan = plan_town(&site);
        assert!(plan.buildings.iter().any(|b| b.trade == "ruler"), "a keep");
        assert!(plan
            .buildings
            .iter()
            .all(|b| b.cover == RoofCover::Flat && b.pitch == 0.0));
        assert!(plan
            .buildings
            .iter()
            .filter(|b| b.kind != BuildingKind::Temple && b.trade != "ruler")
            .all(|b| b.style.band.is_some()));
        let fp = plan.fortress.as_ref().expect("dressing");
        let a = fp.arena.as_ref().expect("an arena");
        assert!(a.ways.len() >= 2);
        // Nothing of the dressing stands in a building, and the gates have their stones.
        for p in &fp.pieces {
            assert!(!plan
                .buildings
                .iter()
                .any(|b| point_in_poly(&b.poly, p.x, p.z)));
        }
        let stones = fp
            .pieces
            .iter()
            .filter(|p| p.kind == CampThing::Megalith)
            .count();
        assert_eq!(stones, 2 * plan.wall.as_ref().unwrap().gates.len());
        assert!(!fp.fires().is_empty() && !fp.solids().is_empty());
        // Litter down the streets, some of it scrub against the walls.
        assert!(
            fp.litter.len() > 50,
            "{} patches of litter",
            fp.litter.len()
        );
        assert!(fp.litter.iter().any(|l| l.scrub));
        assert!(fp.pieces.iter().any(|p| p.kind == CampThing::Totem));
        let l = &fp.litter[0];
        let take = |x: f64, z: f64| flat::dist([x, z], [l.x, l.z]) < 0.01;
        let near = fortress_mesh(&plan, fp, &flat, [l.x, 0.0, l.z], true, &take);
        assert!(
            near.triangle_count() > 20,
            "{} triangles",
            near.triangle_count()
        );
        // Same plan, same dressing.
        assert_eq!(plan_town(&site).fortress, plan.fortress);
    }
}
