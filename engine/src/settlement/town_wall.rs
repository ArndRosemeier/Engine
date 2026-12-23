//! A town's wall: a ring round the town a little outside its edge, a gate
//! where each road goes through it and towers along it. Two kinds
//! ([`Rampart`]): a capital's dressed stone (square towers with merlons, an
//! arched gateway, two oak leaves: a port of AssetGenerator's `walls.ts`) and
//! a frontier palisade (sharpened logs bound with iron on a fieldstone
//! footing, a wall walk behind, timber towers under shingle roofs with
//! beacon braziers, a timber gatehouse with a walkway over the road).
//!
//! Pure: the plan ([`town_wall`]), its meshes in the building format
//! ([`wall_mesh`], [`gate_leaves`]) and what it blocks ([`wall_blocks`]).

use super::building::{shade_rgb, wobble, BuildingMat, BuildingMesh, Frame, Out, Rgb, V3};
use super::clip::{offset, shapes_to_polys, Join};
use super::geom2::{
    chaikin, dist_sq_point_seg, ensure_ccw, point_in_poly, poly_area, poly_perimeter,
    seg_intersect, Poly,
};
use super::harbour::frustum;
use super::town::{GroundFn, WallRules};
use crate::flat;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// What a town's wall is built of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rampart {
    /// Dressed stone: a capital's curtain wall with square towers.
    #[default]
    Stone,
    /// Sharpened logs on a fieldstone footing: a frontier town's stockade
    /// with timber towers and beacons.
    Palisade,
}

/// A gate: where a road goes through the ring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TownGate {
    /// Where the road crosses the ring (world metres).
    pub x: f64,
    /// Where the road crosses the ring (world metres).
    pub z: f64,
    /// The road's way out (radians, atan2(z, x)).
    pub angle: f64,
    /// Half the gateway's width, m.
    pub half: f64,
    /// The street it lets through (index in TownPlan::streets, including a harbour lane).
    pub road: usize,
    /// The ground there.
    pub y: f64,
}

/// A tower on the wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TownTower {
    /// Where it stands.
    pub x: f64,
    /// Where it stands.
    pub z: f64,
    /// The way the wall runs there (radians, atan2(z, x)).
    pub angle: f64,
    /// The lowest ground under it.
    pub y: f64,
    /// It carries a beacon brazier (palisade towers).
    pub beacon: bool,
}

/// A planned town wall. Mutate only via town_wall. All gaps use stretch_stands.
#[derive(Clone, Debug, PartialEq)]
pub struct TownWall {
    /// What it is built of.
    pub kind: Rampart,
    /// Its middle line, closed, counter-clockwise.
    pub ring: Poly,
    /// The ground under each ring corner.
    pub ring_y: Vec<f64>,
    /// Its gates.
    pub gates: Vec<TownGate>,
    /// Its towers (the gates' flanks first).
    pub towers: Vec<TownTower>,
    /// Height above the ground, m (a palisade's logs above its footing).
    pub height: f64,
    /// Thickness, m (a palisade's footing).
    pub thick: f64,
    /// A stone tower's height above its ground, m.
    pub tower_h: f64,
    /// Half a tower's width, m.
    pub tower_half: f64,
}

/// The wall round `outline`, a gate for each road that leaves through it;
/// `height` is the ground.
pub fn town_wall(
    outline: &[f64],
    roads: &[Poly],
    rules: WallRules,
    road_width: f64,
    height: GroundFn,
    kind: Rampart,
) -> TownWall {
    let mut grown = shapes_to_polys(&offset(&[outline.to_vec()], rules.out, Join::Round, 2.0));
    grown.sort_by(|a, b| poly_area(b).abs().total_cmp(&poly_area(a).abs()));
    let grown = grown.into_iter().next().unwrap_or_else(|| outline.to_vec());
    // A smooth, even line: the offset's corners rounded off, no tiny steps.
    let mut closed = grown.clone();
    closed.extend_from_slice(&grown[..2]);
    let smooth = chaikin(&closed, 1);
    let ring = ensure_ccw(even_ring(&smooth[..smooth.len() - 2], 6.0));
    let (thick, tower_half, tower_h) = match kind {
        Rampart::Stone => (2.2, 3.0, rules.height + 3.5),
        Rampart::Palisade => (1.5, 2.2, rules.height + 4.0),
    };
    let half = road_width / 2.0 + 1.0;
    let mut gates: Vec<TownGate> = Vec::new();
    for (ri, road) in roads.iter().enumerate() {
        if let Some((x, z, angle)) = crossing(&ring, road) {
            // Two roads leaving side by side go out through one gate.
            if !gates
                .iter()
                .any(|g| (g.x - x).hypot(g.z - z) < 2.0 * (half + 2.0 * tower_half))
            {
                gates.push(TownGate {
                    x,
                    z,
                    angle,
                    half,
                    road: ri,
                    y: height(x, z),
                });
            }
        }
    }
    let lowest = |x: f64, z: f64| {
        let h = tower_half;
        [(0.0, 0.0), (h, h), (-h, h), (h, -h), (-h, -h)]
            .iter()
            .map(|(dx, dz)| height(x + dx, z + dz))
            .fold(f64::INFINITY, f64::min)
    };
    let palisade = kind == Rampart::Palisade;
    let mut towers: Vec<TownTower> = Vec::new();
    // Each gate between two towers, square to the road; one of them lit.
    for g in &gates {
        let (sx, sz) = (-g.angle.sin(), g.angle.cos());
        let w = g.half + tower_half;
        for k in [1.0, -1.0] {
            let (x, z) = (g.x + sx * w * k, g.z + sz * w * k);
            towers.push(TownTower {
                x,
                z,
                angle: g.angle + FRAC_PI_2,
                y: lowest(x, z),
                beacon: palisade && k > 0.0,
            });
        }
    }
    // Then along the ring, about `every` apart, not crowding a gate.
    let l = poly_perimeter(&ring);
    let n = ((l / rules.every).round() as usize).max(3);
    let mut along = 0;
    for i in 0..n {
        let s = i as f64 / n as f64 * l;
        let [x, z] = along_ring(&ring, s);
        let [x2, z2] = along_ring(&ring, s + 1.0);
        if gates
            .iter()
            .any(|g| (g.x - x).hypot(g.z - z) < g.half + tower_half * 2.0 + 8.0)
        {
            continue;
        }
        if towers
            .iter()
            .any(|t| (t.x - x).hypot(t.z - z) < rules.every * 0.5)
        {
            continue;
        }
        towers.push(TownTower {
            x,
            z,
            angle: (z2 - z).atan2(x2 - x),
            y: lowest(x, z),
            beacon: palisade && along % 3 == 1,
        });
        along += 1;
    }
    let ring_y = ring.chunks_exact(2).map(|p| height(p[0], p[1])).collect();
    TownWall {
        kind,
        ring,
        ring_y,
        gates,
        towers,
        height: rules.height,
        thick,
        tower_h,
        tower_half,
    }
}

/// Is a lane of the given radius clear of the curtain and its towers?
/// Sample each segment of the flat [x, z, ...] polyline at metre intervals,
/// including both ends. Uses the same gate gaps as walking collision.
pub fn lane_clear(w: &TownWall, pts: &[f64], radius: f64) -> bool {
    pts.len() >= 4
        && pts.len().is_multiple_of(2)
        && pts.windows(4).step_by(2).all(|p| {
            let (dx, dz) = (p[2] - p[0], p[3] - p[1]);
            let n = dx.hypot(dz).ceil().max(1.);
            (0..=n as usize).all(|k| {
                let t = k as f64 / n;
                !wall_blocks(w, p[0] + t * dx, p[1] + t * dz, radius)
            })
        })
}

/// Whether a walker of radius `r` at (x, z) runs into the wall: its towers,
/// or its ring anywhere but through a gate.
pub fn wall_blocks(w: &TownWall, x: f64, z: f64, r: f64) -> bool {
    for t in &w.towers {
        if (x - t.x).abs() < w.tower_half * 1.5 + r
            && (z - t.z).abs() < w.tower_half * 1.5 + r
            && in_tower(w, t, x, z, r)
        {
            return true;
        }
    }
    let reach = (w.thick / 2.0 + r).powi(2);
    let n = w.ring.len() / 2;
    let rr = &w.ring;
    (0..n).any(|i| {
        let j = (i + 1) % n;
        dist_sq_point_seg(x, z, rr[i * 2], rr[i * 2 + 1], rr[j * 2], rr[j * 2 + 1]) < reach
            && stretch_stands(w, i)
    })
}

fn in_tower(w: &TownWall, t: &TownTower, x: f64, z: f64, r: f64) -> bool {
    let (ux, uz) = (t.angle.cos(), t.angle.sin());
    let (dx, dz) = (x - t.x, z - t.z);
    (dx * ux + dz * uz).abs() < w.tower_half + r && (-dx * uz + dz * ux).abs() < w.tower_half + r
}

/// Whether a point is inside the wall's ring (the town's side).
pub fn inside_wall(w: &TownWall, x: f64, z: f64) -> bool {
    point_in_poly(&w.ring, x, z)
}

/// Where a road (from the middle outwards) first goes out through the ring,
/// and its way there.
fn crossing(ring: &[f64], road: &[f64]) -> Option<(f64, f64, f64)> {
    let n = ring.len() / 2;
    let mut k = 0;
    while k + 3 < road.len() {
        let (ax, az, bx, bz) = (road[k], road[k + 1], road[k + 2], road[k + 3]);
        for i in 0..n {
            let j = (i + 1) % n;
            if let Some((t, _)) = seg_intersect(
                ax,
                az,
                bx,
                bz,
                ring[i * 2],
                ring[i * 2 + 1],
                ring[j * 2],
                ring[j * 2 + 1],
            ) {
                return Some((
                    ax + (bx - ax) * t,
                    az + (bz - az) * t,
                    (bz - az).atan2(bx - ax),
                ));
            }
        }
        k += 2;
    }
    None
}

/// The point `s` metres along a closed ring from its first corner.
pub fn along_ring(ring: &[f64], mut s: f64) -> [f64; 2] {
    let n = ring.len() / 2;
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, az, bx, bz) = (ring[i * 2], ring[i * 2 + 1], ring[j * 2], ring[j * 2 + 1]);
        let l = (bx - ax).hypot(bz - az);
        if s <= l || i == n - 1 {
            let t = if l > 0.0 { (s / l).min(1.0) } else { 0.0 };
            return [ax + (bx - ax) * t, az + (bz - az) * t];
        }
        s -= l;
    }
    [ring[0], ring[1]]
}

/// A closed ring resampled to corners about `step` metres apart.
fn even_ring(ring: &[f64], step: f64) -> Poly {
    let l = poly_perimeter(ring);
    let n = ((l / step).round() as usize).max(8);
    (0..n)
        .flat_map(|i| along_ring(ring, i as f64 / n as f64 * l))
        .collect()
}

// ---------------------------------------------------------------- meshes

/// Dressed stone, a little lighter or darker piece by piece.
const STONE: Rgb = [178, 170, 156];
/// Fieldstone under a palisade.
const FIELD: Rgb = [150, 142, 128];
/// Pine logs, stained dark with resin (on the oak layer, which the draw lifts).
const PINE: Rgb = [52, 60, 72];
/// Sawn planks of the walk and the towers, a little lighter.
const PLANKS: Rgb = [72, 78, 88];
/// Cedar shingles on the towers' roofs.
const SHINGLES: Rgb = [150, 132, 116];
/// Iron bands and baskets.
const IRON_BAND: Rgb = [120, 112, 106];
/// Coals in a beacon's basket.
const COALS: Rgb = [70, 50, 40];
/// The wall goes this far into the ground (m); a stone gateway's opening is
/// this high.
const FOOT: f64 = 1.6;
const GATEWAY: f64 = 5.2;
/// A palisade's footing stands this high; its gateway is this high.
const FOOTING: f64 = 0.8;
const PAL_GATEWAY: f64 = 3.7;
/// Merlons: wide, high and deep (m), with gaps as wide between.
const MERLON: (f64, f64, f64) = (1.0, 1.0, 0.6);

fn turned(origin: V3, x: f64, z: f64, angle: f64) -> Frame {
    Frame {
        cx: x,
        cz: z,
        ux: angle.cos(),
        uz: angle.sin(),
        vx: -angle.sin(),
        vz: angle.cos(),
        y: 0.0,
        o: origin,
    }
}

fn out_in(t: Frame) -> Out {
    Out {
        t,
        m: BuildingMesh::default(),
        dress: false,
        open: false,
    }
}

/// A box turned to `angle` round (x, z): a along the angle, b across (to its
/// left), from y0 to y1; no underside.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
fn turned_box(
    m: &mut BuildingMesh,
    origin: V3,
    (x, z, angle): (f64, f64, f64),
    (a0, a1): (f64, f64),
    (b0, b1): (f64, f64),
    (y0, y1): (f64, f64),
    mat: BuildingMat,
    c: Rgb,
) {
    let mut o = out_in(turned(origin, x, z, angle));
    o.cube(a0, a1, y0, y1, b0, b1, mat, c, false);
    m.append(&o.m);
}

/// Merlons along the outer edge of a top from a0 to a1 (at b, facing out),
/// standing on y.
#[allow(clippy::too_many_arguments)]
fn merlons(
    m: &mut BuildingMesh,
    origin: V3,
    at: (f64, f64, f64),
    a0: f64,
    a1: f64,
    b: f64,
    y: f64,
    c: Rgb,
) {
    let (mw, mh, md) = MERLON;
    let l = a1 - a0;
    let k = ((l / (mw * 2.0)).floor() as usize).max(1);
    let step = l / k as f64;
    for i in 0..k {
        let s = a0 + step * (i as f64 + 0.25);
        // Centuries of frost: no two alike, some broken down, a few gone.
        let (cx, cz) = (
            at.0 + at.2.cos() * (s + mw / 2.0),
            at.1 + at.2.sin() * (s + mw / 2.0),
        );
        let seed = (cx * 3.0).round() as i64 as u32 ^ ((cz * 5.0).round() as i64 as u32) << 7;
        let fate = (wobble(seed, 21) + 1.0) / 2.0;
        if fate < 0.04 {
            continue;
        }
        let (h, w0, w1) = if fate < 0.14 {
            // Broken: a stump with a ragged, lower top.
            let k = 0.45 + 0.2 * (wobble(seed, 22) + 1.0) / 2.0;
            (mh * k, 0.08, 0.12)
        } else {
            (mh * (0.94 + 0.06 * wobble(seed, 23)), 0.0, 0.0)
        };
        turned_box(
            m,
            origin,
            at,
            (s + w0, s + mw - w1),
            (b - md, b),
            (y, y + h),
            BuildingMat::Ashlar,
            shade(c, cx * 1.7, cz * 1.3),
        );
    }
}

/// Stone, a little lighter or darker piece by piece.
fn shade(c: Rgb, x: f64, z: f64) -> Rgb {
    let h = (wobble(x.round() as i64 as u32, (z.round() as i64 as u32) ^ 5) + 1.0) / 2.0;
    shade_rgb(c, 0.93 + 0.12 * h)
}

/// The point `off` metres inside (left of the way round) ring corner `i`,
/// where the stretches either side meet (mitred): they neither overlap nor gape.
fn mitre_at(ring: &[f64], i: usize, off: f64) -> [f64; 2] {
    let n = ring.len() / 2;
    let (h, j) = ((i + n - 1) % n, (i + 1) % n);
    let unit = |x: f64, z: f64| {
        let l = x.hypot(z);
        let l = if l > 0.0 { l } else { 1.0 };
        [x / l, z / l]
    };
    let d0 = unit(ring[i * 2] - ring[h * 2], ring[i * 2 + 1] - ring[h * 2 + 1]);
    let d1 = unit(ring[j * 2] - ring[i * 2], ring[j * 2 + 1] - ring[i * 2 + 1]);
    let m = unit(-d0[1] - d1[1], d0[0] + d1[0]);
    let cos = m[0] * -d0[1] + m[1] * d0[0];
    let k = off / cos.max(0.35);
    [ring[i * 2] + m[0] * k, ring[i * 2 + 1] + m[1] * k]
}

/// One stretch of the ring from corner i to the next, `thick` through, from
/// y0 to y1: its two faces, its mitred ends and its top. Returns the
/// stretch's length and heading.
#[allow(clippy::too_many_arguments)]
fn stretch(
    o: &mut Out,
    ring: &[f64],
    i: usize,
    (inner, outer): (f64, f64),
    y0: f64,
    y1: f64,
    mat: BuildingMat,
    c: Rgb,
) -> (f64, f64) {
    let n = ring.len() / 2;
    let j = (i + 1) % n;
    let (ax, az, bx, bz) = (ring[i * 2], ring[i * 2 + 1], ring[j * 2], ring[j * 2 + 1]);
    let l = (bx - ax).hypot(bz - az);
    let angle = (bz - az).atan2(bx - ax);
    let (ux, uz) = (angle.cos(), angle.sin());
    let (vx, vz) = (-uz, ux);
    let (ai, ao) = (mitre_at(ring, i, inner), mitre_at(ring, i, -outer));
    let (bi, bo) = (mitre_at(ring, j, inner), mitre_at(ring, j, -outer));
    let p = |q: [f64; 2], y: f64| [q[0], y, q[1]];
    let along = |q: [f64; 2]| (q[0] - ax) * ux + (q[1] - az) * uz;
    let face = |o: &mut Out, a: [f64; 2], b: [f64; 2], nn: V3| {
        let (s0, s1) = (along(a), along(b));
        o.quad(
            [p(a, y0), p(b, y0), p(b, y1), p(a, y1)],
            nn,
            [[s0, y0], [s1, y0], [s1, y1], [s0, y1]],
            mat,
            c,
        );
    };
    face(o, ao, bo, [-vx, 0.0, -vz]);
    face(o, bi, ai, [vx, 0.0, vz]);
    // The ends, on the mitres: square to them, facing back along the stretch
    // at its start and on at its end.
    for (a, b, way) in [(ai, ao, -1.0), (bo, bi, 1.0)] {
        let (ex, ez) = (b[0] - a[0], b[1] - a[1]);
        let le = ex.hypot(ez).max(1e-9);
        let flip = if (ez * ux - ex * uz) * way < 0.0 {
            -1.0
        } else {
            1.0
        };
        o.quad(
            [p(a, y0), p(b, y0), p(b, y1), p(a, y1)],
            [ez / le * flip, 0.0, -ex / le * flip],
            [[0.0, y0], [le, y0], [le, y1], [0.0, y1]],
            mat,
            c,
        );
    }
    let top = [ao, bo, bi, ai];
    o.quad(
        top.map(|q| p(q, y1)),
        [0.0, 1.0, 0.0],
        top.map(|q| [along(q), (q[0] - ax) * vx + (q[1] - az) * vz]),
        mat,
        c,
    );
    (l, angle)
}

/// The middle of the ring's stretch from corner `i` to the next: the spot
/// [`wall_mesh`] asks its `pick` about for that stretch.
pub fn stretch_mid(w: &TownWall, i: usize) -> [f64; 2] {
    let (rr, n) = (&w.ring, w.ring.len() / 2);
    let j = (i + 1) % n;
    [
        (rr[i * 2] + rr[j * 2]) / 2.0,
        (rr[i * 2 + 1] + rr[j * 2 + 1]) / 2.0,
    ]
}

/// Whether the ring's stretch from corner `i` to the next stands (is built
/// and blocks), or is left out for a gateway. The one test both the wall's
/// meshes ([`wall_mesh`]) and its solids (`settlement::solids`) go by, so
/// what one sees is what one walks into.
pub fn stretch_stands(w: &TownWall, i: usize) -> bool {
    let [mx, mz] = stretch_mid(w, i);
    !w.gates
        .iter()
        .any(|g| (g.x - mx).hypot(g.z - mz) < g.half + w.tower_half)
}

/// Every spot [`wall_mesh`] asks its `pick` about: each stretch's middle,
/// each tower and each gate. Whoever cuts the wall into cells takes its
/// cells from these, so no piece falls in a cell nobody draws.
pub fn wall_spots(w: &TownWall) -> Vec<[f64; 2]> {
    (0..w.ring.len() / 2)
        .map(|i| stretch_mid(w, i))
        .chain(w.towers.iter().map(|t| [t.x, t.z]))
        .chain(w.gates.iter().map(|g| [g.x, g.z]))
        .collect()
}

/// The wall's meshes in the building format, positions relative to
/// `origin`: every piece (a stretch of the ring, a tower, a gatehouse's span
/// over its road) whose middle `pick` takes. `detail` false: the far version
/// (no merlons, logs or iron).
pub fn wall_mesh(
    w: &TownWall,
    height: GroundFn,
    origin: V3,
    detail: bool,
    pick: &dyn Fn(f64, f64) -> bool,
) -> BuildingMesh {
    // The world's frame: a = x, b = z.
    let mut o = out_in(turned(origin, 0.0, 0.0, 0.0));
    let mut m = BuildingMesh::default();
    let rr = &w.ring;
    for i in 0..w.ring.len() / 2 {
        let j = (i + 1) % (w.ring.len() / 2);
        let [mx, mz] = stretch_mid(w, i);
        if !pick(mx, mz) || !stretch_stands(w, i) {
            continue;
        }
        let (ya, yb) = (w.ring_y[i], w.ring_y[j]);
        match w.kind {
            Rampart::Stone => {
                let c = shade(STONE, mx, mz);
                let t = w.thick / 2.0;
                let y1 = (ya + yb) / 2.0 + w.height;
                let (l, angle) = stretch(
                    &mut o,
                    rr,
                    i,
                    (t, t),
                    ya.min(yb) - FOOT,
                    y1,
                    BuildingMat::Ashlar,
                    c,
                );
                if detail {
                    merlons(
                        &mut m,
                        origin,
                        (rr[i * 2], rr[i * 2 + 1], angle + PI),
                        -l,
                        0.0,
                        t,
                        y1,
                        c,
                    );
                }
            }
            Rampart::Palisade => palisade_stretch(&mut o, &mut m, w, i, detail),
        }
    }
    for t in &w.towers {
        if pick(t.x, t.z) {
            match w.kind {
                Rampart::Stone => stone_tower(&mut m, origin, w, t, detail),
                Rampart::Palisade => timber_tower(&mut m, origin, w, t, detail),
            }
        }
    }
    for g in &w.gates {
        if pick(g.x, g.z) {
            match w.kind {
                Rampart::Stone => stone_gate(&mut m, origin, w, g, detail),
                Rampart::Palisade => timber_gate(&mut m, origin, w, g, detail),
            }
        }
    }
    if detail {
        weeds_and_rubble(&mut o, w, height, pick);
    }
    m.append(&o.m);
    m
}

/// A clump of long grass and weeds rooted at (x, y, z).
fn tuft(o: &mut Out, x: f64, y: f64, z: f64, s: u32) {
    const GRASS: [Rgb; 4] = [
        [150, 176, 104],
        [176, 186, 112],
        [128, 160, 96],
        [196, 190, 128],
    ];
    let tall = 0.3 + 0.5 * (wobble(s, 35) + 1.0) / 2.0;
    let c = GRASS[(s % 4) as usize];
    for b in 0..8 {
        let bs = s.wrapping_add(b * 131);
        let a = wobble(bs, 36) * PI;
        let (dx, dz) = (a.cos(), a.sin());
        let lean = 0.15 + 0.3 * (wobble(bs, 37) + 1.0) / 2.0;
        let h = tall * (0.55 + 0.45 * (wobble(bs, 38) + 1.0) / 2.0);
        let r = 0.04 + 0.06 * (wobble(bs, 39) + 1.0) / 2.0;
        let root = [x + dx * r, y, z + dz * r];
        let tip = [root[0] + dx * lean * h, y + h, root[2] + dz * lean * h];
        let wd = 0.04;
        let (l0, r0) = (
            [root[0] - dz * wd, y, root[2] + dx * wd],
            [root[0] + dz * wd, y, root[2] - dx * wd],
        );
        let uv = [[0.0, 0.0], [0.05, 0.0], [0.02, 0.3]];
        let up = [0.0, 1.0, 0.0];
        o.tri_lit([l0, r0, tip], [dx, 0.4, dz], up, uv, BuildingMat::Turf, c);
        o.tri_lit([r0, l0, tip], [-dx, 0.4, -dz], up, uv, BuildingMat::Turf, c);
    }
}

/// Grass and weeds along the foot of the wall on both sides, where no
/// scythe reaches, and (a stone wall) the odd block fallen from its top.
fn weeds_and_rubble(o: &mut Out, w: &TownWall, height: GroundFn, pick: &dyn Fn(f64, f64) -> bool) {
    let rr = &w.ring;
    let n = rr.len() / 2;
    let blocked = |x: f64, z: f64| {
        w.towers.iter().any(|t| in_tower(w, t, x, z, 0.4))
            || w.gates
                .iter()
                .any(|g| (g.x - x).hypot(g.z - z) < g.half + w.tower_half + 0.5)
    };
    let foot = match w.kind {
        Rampart::Stone => w.thick / 2.0,
        Rampart::Palisade => w.thick / 2.0,
    };
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, az, bx, bz) = (rr[i * 2], rr[i * 2 + 1], rr[j * 2], rr[j * 2 + 1]);
        let [mx, mz] = stretch_mid(w, i);
        if !pick(mx, mz) {
            continue;
        }
        let l = (bx - ax).hypot(bz - az);
        if l < 1e-6 {
            continue;
        }
        let (ux, uz) = ((bx - ax) / l, (bz - az) / l);
        // Outward is to the right of the way round (the ring runs counter-clockwise).
        let (ox, oz) = (uz, -ux);
        let seed0 = ((ax * 11.0).round() as i64 as u32) ^ ((az * 17.0).round() as i64 as u32) << 3;
        let clumps = (l / 0.55).ceil() as usize;
        for q in 0..clumps {
            for side in [-1.0f64, 1.0] {
                let s = seed0
                    .wrapping_add(q as u32 * 97)
                    .wrapping_add(if side > 0.0 { 7 } else { 0 });
                // Patchy: thick in places, bare in others.
                let patch = wobble(seed0.wrapping_add((q / 6) as u32 * 13), 31);
                if wobble(s, 32) + 0.6 * patch < 0.1 {
                    continue;
                }
                let f = (q as f64 + 0.5 + 0.4 * wobble(s, 33)) / clumps as f64;
                let d = foot + 0.08 + 0.35 * (wobble(s, 34) + 1.0) / 2.0;
                let (x, z) = (
                    ax + (bx - ax) * f + ox * d * side,
                    az + (bz - az) * f + oz * d * side,
                );
                if blocked(x, z) {
                    continue;
                }
                tuft(o, x, height(x, z) - 0.05, z, s);
            }
        }
        // A block fallen from the battlements now and then, half in the grass.
        if w.kind == Rampart::Stone && wobble(seed0, 40) > 0.55 {
            for k in 0..1 + ((wobble(seed0, 41) + 1.0) * 1.2) as u32 {
                let s = seed0.wrapping_add(k * 53);
                let f = 0.15 + 0.7 * (wobble(s, 42) + 1.0) / 2.0;
                let d = foot + 0.6 + 1.6 * (wobble(s, 43) + 1.0) / 2.0;
                let (x, z) = (ax + (bx - ax) * f + ox * d, az + (bz - az) * f + oz * d);
                if blocked(x, z) {
                    continue;
                }
                let y = height(x, z);
                let (hx, hy, hz) = (
                    0.22 + 0.1 * wobble(s, 44),
                    0.18 + 0.06 * wobble(s, 45),
                    0.16 + 0.06 * wobble(s, 46),
                );
                let c = shade(STONE, x * 3.0, z * 3.0);
                super::pieces::fallen_stone(o, [x, y, z], [hx, hy, hz], s, c);
            }
        }
    }
    // Round the towers' feet too (outside their plinths), but not across a gateway.
    for t in &w.towers {
        if !pick(t.x, t.z) {
            continue;
        }
        let h = w.tower_half + if w.kind == Rampart::Stone { 0.45 } else { 0.1 };
        let (ux, uz) = (t.angle.cos(), t.angle.sin());
        let seed0 = ((t.x * 7.0).round() as i64 as u32) ^ ((t.z * 19.0).round() as i64 as u32) << 5;
        let per = ((2.0 * h) / 0.5).ceil() as usize;
        for side in 0..4u32 {
            for q in 0..per {
                let s = seed0.wrapping_add(side * 1009 + q as u32 * 37);
                if wobble(s, 50) < -0.35 {
                    continue;
                }
                let a = -h + 2.0 * h * (q as f64 + 0.5 + 0.3 * wobble(s, 51)) / per as f64;
                let b = h + 0.06 + 0.25 * (wobble(s, 52) + 1.0) / 2.0;
                let (la, lb) = match side {
                    0 => (a, b),
                    1 => (b, -a),
                    2 => (-a, -b),
                    _ => (-b, a),
                };
                let (x, z) = (t.x + ux * la - uz * lb, t.z + uz * la + ux * lb);
                if w.gates
                    .iter()
                    .any(|g| (g.x - x).hypot(g.z - z) < g.half + 0.3)
                {
                    continue;
                }
                tuft(o, x, height(x, z) - 0.05, z, s);
            }
        }
    }
}

/// A stone tower: square, higher than the wall, a corbelled band and
/// merlons all round its top.
fn stone_tower(m: &mut BuildingMesh, origin: V3, w: &TownWall, t: &TownTower, detail: bool) {
    let c = shade(STONE, t.x, t.z);
    let h = w.tower_half;
    let top = t.y + w.tower_h;
    let at = (t.x, t.z, t.angle);
    turned_box(
        m,
        origin,
        at,
        (-h, h),
        (-h, h),
        (t.y - FOOT, top - 0.6),
        BuildingMat::Ashlar,
        c,
    );
    // A battered plinth at its foot.
    turned_box(
        m,
        origin,
        at,
        (-h - 0.35, h + 0.35),
        (-h - 0.35, h + 0.35),
        (t.y - FOOT, t.y + 1.3),
        BuildingMat::Ashlar,
        shade_rgb(c, 0.9),
    );
    if detail {
        // Arrow slits, staggered up its faces.
        for side in 0..4 {
            let a = t.angle + side as f64 * FRAC_PI_2;
            for (q, y) in [t.y + 3.2, top - 3.6].into_iter().enumerate() {
                let s = if (q + side) % 2 == 0 {
                    -h * 0.35
                } else {
                    h * 0.35
                };
                turned_box(
                    m,
                    origin,
                    (t.x, t.z, a),
                    (s - 0.09, s + 0.09),
                    (h, h + 0.02),
                    (y, y + 1.3),
                    BuildingMat::Rock,
                    SLIT,
                );
            }
        }
        if w.gates
            .iter()
            .any(|g| flat::dist([g.x, g.z], [t.x, t.z]) < g.half + h + 0.5)
        {
            banner(m, origin, t, h, top - 1.3, (t.x * 10.0) as i64 as u32);
        }
    }
    // The fighting top juts out a hand on a course of corbels (closed
    // underneath: one looks up at it from the gate).
    let k = h + 0.3;
    let mut o = out_in(turned(origin, t.x, t.z, t.angle));
    let light = shade_rgb(c, 0.92);
    o.cube(
        -k,
        k,
        top - 0.6,
        top,
        -k,
        k,
        BuildingMat::Ashlar,
        light,
        true,
    );
    m.append(&o.m);
    if detail {
        for q in 0..9 {
            let s = -h + 0.3 + (2.0 * h - 0.6) * q as f64 / 8.0;
            for side in 0..4 {
                let a = t.angle + side as f64 * FRAC_PI_2;
                turned_box(
                    m,
                    origin,
                    (t.x, t.z, a),
                    (s - 0.15, s + 0.15),
                    (h - 0.05, h + 0.28),
                    (top - 1.1, top - 0.58),
                    BuildingMat::Ashlar,
                    shade_rgb(c, 0.88),
                );
            }
        }
        // Each side's row stops a merlon's depth short of the corners.
        for side in 0..4 {
            let a = t.angle + side as f64 * FRAC_PI_2;
            merlons(
                m,
                origin,
                (t.x, t.z, a),
                -k + MERLON.2,
                k - MERLON.2,
                k,
                top,
                c,
            );
        }
    }
}

/// A dark slot in stone.
const SLIT: Rgb = [34, 32, 30];
/// Banner cloths: deep blue, red and green.
const BANNERS: [Rgb; 3] = [[52, 66, 118], [138, 40, 36], [60, 92, 64]];

/// A banner hung from a tower's outer face (its -b side), a little wavy,
/// with a swallowtail.
fn banner(m: &mut BuildingMesh, origin: V3, t: &TownTower, h: f64, y0: f64, seed: u32) {
    let mut o = out_in(turned(origin, t.x, t.z, t.angle));
    let c = BANNERS[(seed % 3) as usize];
    let (half, len) = (0.65, 3.8);
    let (cols, rows) = (4, 8);
    let p = |i: usize, j: usize| -> V3 {
        let a = -half + 2.0 * half * i as f64 / cols as f64;
        let f = j as f64 / rows as f64;
        let mut y = y0 - len * f;
        if j == rows {
            // The swallowtail: the middle cut up.
            y += 0.7 * (1.0 - (a / half).abs() * 1.4).max(0.0);
        }
        let wave = 0.05 * (a * 5.0 + j as f64 * 0.9).sin() * f;
        [a, y, -h - 0.04 - wave - 0.03 * f]
    };
    for i in 0..cols {
        for j in 0..rows {
            let q = [p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)];
            let uv = q.map(|v| [v[0], v[1]]);
            o.quad(q, [0.0, 0.0, -1.0], uv, BuildingMat::Plaster, c);
        }
    }
    // The pole it hangs from.
    o.tube(
        [-half - 0.15, y0 + 0.05, -h - 0.1],
        [half + 0.15, y0 + 0.05, -h - 0.1],
        0.04,
        5,
        0.0,
        3,
        BuildingMat::Iron,
        IRON_BAND,
    );
    m.append(&o.m);
}

/// A gateway's arch: its half span, its spring and its rise over the road.
#[derive(Clone, Copy)]
struct Arch {
    a: f64,
    spring: f64,
    rise: f64,
}

fn arch_of(g: &TownGate) -> Arch {
    let a = g.half + 0.2;
    let rise = a.min(3.2);
    Arch {
        a,
        spring: g.y + GATEWAY + 0.6 - rise,
        rise,
    }
}

/// The arch's underside `s` metres across the road from its middle.
fn arch_y(a: Arch, s: f64) -> f64 {
    a.spring + a.rise * (1.0 - (s / a.a).powi(2)).max(0.0).sqrt()
}

const ARCH_SEG: usize = 12;
const VOUSSOIR: f64 = 0.7;

/// A gate's own frame: a across the road (tower to tower), b along it (+b
/// into the town), y as the world's.
fn gate_frame(g: &TownGate, origin: V3) -> Frame {
    turned(origin, g.x, g.z, g.angle + FRAC_PI_2)
}

/// A stone gatehouse's span: the wall carried over the road between its two
/// towers, an arch over the gateway below.
fn stone_gate(m: &mut BuildingMesh, origin: V3, w: &TownWall, g: &TownGate, detail: bool) {
    let c = shade(STONE, g.x, g.z);
    let ar = arch_of(g);
    let b = w.thick / 2.0 + 0.6;
    let top = g.y + w.height + 1.2;
    let mut o = out_in(gate_frame(g, origin));
    let ring_c = shade_rgb(c, 0.84);
    let outer = Arch {
        a: ar.a + VOUSSOIR,
        spring: ar.spring,
        rise: ar.rise + VOUSSOIR,
    };
    for k in 0..ARCH_SEG {
        let s0 = -ar.a + 2.0 * ar.a * k as f64 / ARCH_SEG as f64;
        let s1 = s0 + 2.0 * ar.a / ARCH_SEG as f64;
        let (y0, y1) = (arch_y(ar, s0), arch_y(ar, s1));
        for side in [-1.0, 1.0] {
            let d = side * b;
            o.quad(
                [[s0, y0, d], [s1, y1, d], [s1, top, d], [s0, top, d]],
                [0.0, 0.0, side],
                [[s0, y0], [s1, y1], [s1, top], [s0, top]],
                BuildingMat::Ashlar,
                c,
            );
            if detail {
                // The voussoirs: a ring of darker stone blocks round the
                // arch, proud of the face, a dark joint between each.
                let e = d + side * 0.1;
                let (z0, z1) = (arch_y(outer, s0), arch_y(outer, s1));
                let kc = shade_rgb(ring_c, 0.92 + 0.1 * wobble(k as u32, 11));
                o.quad(
                    [[s0, y0, e], [s1, y1, e], [s1, z1, e], [s0, z0, e]],
                    [0.0, 0.0, side],
                    [[s0, y0], [s1, y1], [s1, z1], [s0, z0]],
                    BuildingMat::Ashlar,
                    kc,
                );
                // Its outer edge (the extrados), facing up and out.
                o.quad(
                    [[s0, z0, d], [s1, z1, d], [s1, z1, e], [s0, z0, e]],
                    [-(z1 - z0), s1 - s0, 0.0],
                    [[s0, 0.0], [s1, 0.0], [s1, 0.1], [s0, 0.1]],
                    BuildingMat::Ashlar,
                    kc,
                );
                if k > 0 {
                    let j = e + side * 0.005;
                    o.quad(
                        [
                            [s0 - 0.02, y0, j],
                            [s0 + 0.02, y0, j],
                            [s0 + 0.02, z0, j],
                            [s0 - 0.02, z0, j],
                        ],
                        [0.0, 0.0, side],
                        [[0.0, 0.0], [0.04, 0.0], [0.04, z0 - y0], [0.0, z0 - y0]],
                        BuildingMat::Rock,
                        SLIT,
                    );
                }
            }
        }
        // The arch's underside, facing in towards its middle.
        let sm = (s0 + s1) / 2.0;
        let ym = arch_y(ar, sm) - ar.spring;
        let (nu, ny) = (-sm / (ar.a * ar.a), -ym / (ar.rise * ar.rise));
        o.quad(
            [[s0, y0, -b], [s1, y1, -b], [s1, y1, b], [s0, y0, b]],
            [nu, ny, 0.0],
            [[s0, -b], [s1, -b], [s1, b], [s0, b]],
            BuildingMat::Ashlar,
            ring_c,
        );
    }
    // Paving through the gateway.
    o.cube(
        -ar.a,
        ar.a,
        g.y - 0.3,
        g.y + 0.04,
        -b - 2.0,
        b + 2.0,
        BuildingMat::Flags,
        [196, 188, 172],
        false,
    );
    o.quad(
        [
            [-ar.a, top, -b],
            [ar.a, top, -b],
            [ar.a, top, b],
            [-ar.a, top, b],
        ],
        [0.0, 1.0, 0.0],
        [[-ar.a, -b], [ar.a, -b], [ar.a, b], [-ar.a, b]],
        BuildingMat::Ashlar,
        c,
    );
    if detail {
        let (mw, mh, md) = MERLON;
        let kk = ((2.0 * ar.a / (mw * 2.0)).floor() as usize).max(1);
        let step = 2.0 * ar.a / kk as f64;
        for i in 0..kk {
            let s = -ar.a + step * (i as f64 + 0.25);
            for side in [-1.0, 1.0] {
                let (d0, d1) = if side > 0.0 {
                    (b - md, b)
                } else {
                    (-b, -b + md)
                };
                o.cube(
                    s,
                    s + mw,
                    top,
                    top + mh,
                    d0,
                    d1,
                    BuildingMat::Ashlar,
                    c,
                    false,
                );
            }
        }
    }
    m.append(&o.m);
}

// ---------------------------------------------------------------- palisade

/// A pine log from `y0` up to `y1` at (x, z) (the Out's local frame), `r`
/// thick, six-sided, sharpened to a point `tip` above its top.
#[allow(clippy::too_many_arguments)]
fn log(o: &mut Out, x: f64, z: f64, y0: f64, y1: f64, r: f64, tip: f64, seed: u32, c: Rgb) {
    const SIDES: usize = 6;
    let turn = wobble(seed, 7) * PI;
    let lean = (wobble(seed, 8) * 0.09, wobble(seed, 9) * 0.09);
    let at = |k: usize| {
        let t = turn + k as f64 / SIDES as f64 * TAU;
        (t.cos(), t.sin())
    };
    let top = [x + lean.0, y1 + tip, z + lean.1];
    let round = TAU * r;
    for k in 0..SIDES {
        let ((c0, s0), (c1, s1)) = (at(k), at(k + 1));
        let (u0, u1) = (
            round * k as f64 / SIDES as f64,
            round * (k + 1) as f64 / SIDES as f64,
        );
        let (p0, p1) = ([x + c0 * r, y0, z + s0 * r], [x + c1 * r, y0, z + s1 * r]);
        let (q0, q1) = (
            [x + c0 * r + lean.0 * 0.6, y1, z + s0 * r + lean.1 * 0.6],
            [x + c1 * r + lean.0 * 0.6, y1, z + s1 * r + lean.1 * 0.6],
        );
        o.quad_smooth(
            [p0, p1, q1, q0],
            [[c0, 0.0, s0], [c1, 0.0, s1], [c1, 0.0, s1], [c0, 0.0, s0]],
            [[u0, y0], [u1, y0], [u1, y1], [u0, y1]],
            BuildingMat::Oak,
            c,
        );
        // The axed point: end grain, a little paler, long since greyed.
        let n = [c0 + c1, r / tip * 2.0, s0 + s1];
        o.tri(
            [q0, q1, top],
            n,
            [[u0, 0.0], [u1, 0.0], [(u0 + u1) / 2.0, tip]],
            BuildingMat::Oak,
            shade_rgb(c, 1.15),
        );
    }
}

/// One stretch of palisade: the fieldstone footing, the logs bound with two
/// iron bands, and the wall walk behind on posts.
fn palisade_stretch(o: &mut Out, m: &mut BuildingMesh, w: &TownWall, i: usize, detail: bool) {
    let rr = &w.ring;
    let n = rr.len() / 2;
    let j = (i + 1) % n;
    let (ya, yb) = (w.ring_y[i], w.ring_y[j]);
    let (ax, az, bx, bz) = (rr[i * 2], rr[i * 2 + 1], rr[j * 2], rr[j * 2 + 1]);
    let mid = (ya + yb) / 2.0;
    let field = shade(FIELD, ax, az);
    let t = w.thick / 2.0;
    let (l, angle) = stretch(
        o,
        rr,
        i,
        (t, t),
        ya.min(yb) - FOOT,
        mid + FOOTING,
        BuildingMat::Rubble,
        field,
    );
    let origin = o.t.o;
    let at = (ax, az, angle);
    let (ux, uz) = (angle.cos(), angle.sin());
    if detail {
        let k = ((l / 0.36).ceil() as usize).max(1);
        let seed0 = ((ax * 7.0).round() as i64 as u32) ^ ((az * 13.0).round() as i64 as u32);
        for q in 0..k {
            let f = (q as f64 + 0.5) / k as f64;
            let (x, z) = (ax + (bx - ax) * f, az + (bz - az) * f);
            if w.towers.iter().any(|t| in_tower(w, t, x, z, 0.3)) {
                continue;
            }
            let yg = ya + (yb - ya) * f;
            let s = seed0.wrapping_add(q as u32 * 31);
            let mut y1 = yg + FOOTING + w.height + 0.3 * wobble(s, 3);
            let r = 0.17 + 0.025 * wobble(s, 4);
            let mut tip = 0.45 + 0.1 * wobble(s, 5);
            // A few points rotted or split off.
            if wobble(s, 10) > 0.86 {
                y1 -= 0.35 + 0.3 * (wobble(s, 11) + 1.0) / 2.0;
                tip = 0.08;
            }
            // Old logs, silvered unevenly; a fresh one here and there.
            let shade_k = if wobble(s, 12) > 0.93 {
                1.35
            } else {
                1.0 + 0.16 * wobble(s, 6)
            };
            log(
                o,
                x,
                z,
                yg + FOOTING - 0.15,
                y1,
                r,
                tip,
                s,
                shade_rgb(PINE, shade_k),
            );
        }
        // Two iron bands round the outside.
        for y in [mid + FOOTING + 1.0, mid + FOOTING + w.height - 1.2] {
            turned_box(
                m,
                origin,
                at,
                (0.0, l),
                (-0.22, -0.15),
                (y, y + 0.09),
                BuildingMat::Iron,
                IRON_BAND,
            );
        }
    } else {
        // Far: the logs as one dark slab.
        stretch(
            o,
            rr,
            i,
            (0.17, 0.17),
            mid + FOOTING - 0.1,
            mid + FOOTING + w.height,
            BuildingMat::Oak,
            PINE,
        );
    }
    // The wall walk: planks on posts behind the logs, mitred like the wall.
    let deck = walk_y(w, mid);
    let (pi0, pi1) = (mitre_at(rr, i, 0.22), mitre_at(rr, i, 1.45));
    let (pj0, pj1) = (mitre_at(rr, j, 0.22), mitre_at(rr, j, 1.45));
    let p = |q: [f64; 2], y: f64| [q[0], y, q[1]];
    let along = |q: [f64; 2]| {
        [
            (q[0] - ax) * ux + (q[1] - az) * uz,
            (q[0] - ax) * -uz + (q[1] - az) * ux,
        ]
    };
    o.quad(
        [p(pi0, deck), p(pj0, deck), p(pj1, deck), p(pi1, deck)],
        [0.0, 1.0, 0.0],
        [along(pi0), along(pj0), along(pj1), along(pi1)],
        BuildingMat::Oak,
        PLANKS,
    );
    let under = deck - 0.12;
    o.quad(
        [p(pi0, under), p(pj0, under), p(pj1, under), p(pi1, under)],
        [0.0, -1.0, 0.0],
        [along(pi0), along(pj0), along(pj1), along(pi1)],
        BuildingMat::Oak,
        PLANKS,
    );
    let (sa, sb) = (along(pi1)[0], along(pj1)[0]);
    o.quad(
        [p(pi1, under), p(pj1, under), p(pj1, deck), p(pi1, deck)],
        [-uz, 0.0, ux],
        [[sa, under], [sb, under], [sb, deck], [sa, deck]],
        BuildingMat::Oak,
        PLANKS,
    );
    if detail {
        for a in [l * 0.25, l * 0.75] {
            let f = a / l.max(1e-9);
            let yg = ya + (yb - ya) * f;
            turned_box(
                m,
                origin,
                at,
                (a - 0.1, a + 0.1),
                (1.2, 1.4),
                (yg - 0.3, under),
                BuildingMat::Oak,
                PINE,
            );
        }
    }
}

/// The wall walk's floor over ground at `y`.
fn walk_y(w: &TownWall, y: f64) -> f64 {
    y + FOOTING + w.height - 1.55
}

/// A timber tower's floors: its fighting stage, its eaves and its roof's
/// peak.
fn tower_levels(w: &TownWall, t: &TownTower) -> (f64, f64, f64) {
    let stage = walk_y(w, t.y) + 1.2;
    let eave = stage + 2.4;
    let peak = eave + (w.tower_half + 0.9) * 1.15;
    (stage, eave, peak)
}

/// Where the beacons burn (world metres): one above each lit tower's roof.
pub fn beacons(w: &TownWall) -> Vec<[f64; 3]> {
    if w.kind != Rampart::Palisade {
        return Vec::new();
    }
    w.towers
        .iter()
        .filter(|t| t.beacon)
        .map(|t| {
            let (_, _, peak) = tower_levels(w, t);
            [t.x, peak + 1.3, t.z]
        })
        .collect()
}

/// A timber tower: plank-clad below, an open fighting stage with a
/// breastwork, a steep shingle roof, maybe a beacon basket on its peak.
fn timber_tower(m: &mut BuildingMesh, origin: V3, w: &TownWall, t: &TownTower, detail: bool) {
    let h = w.tower_half;
    let (stage, eave, peak) = tower_levels(w, t);
    let mut o = out_in(turned(origin, t.x, t.z, t.angle));
    let field = shade(FIELD, t.x, t.z);
    o.cube(
        -h - 0.2,
        h + 0.2,
        t.y - FOOT,
        t.y + FOOTING + 0.04, // over the palisade's own footing
        -h - 0.2,
        h + 0.2,
        BuildingMat::Rubble,
        field,
        false,
    );
    // Plank cladding between corner posts, braced across each face.
    let ci = h - 0.12;
    o.cube(
        -ci,
        ci,
        t.y + FOOTING,
        stage - 0.2, // the corner posts carry the stage
        -ci,
        ci,
        BuildingMat::Oak,
        PLANKS,
        false,
    );
    if detail {
        // Board joints down the cladding.
        let n = ((2.0 * ci / 0.28) as usize).max(1);
        for q in 1..n {
            let a = -ci + 2.0 * ci * q as f64 / n as f64;
            for (a0, a1, b0, b1) in [
                (a - 0.012, a + 0.012, -ci - 0.01, -ci),
                (a - 0.012, a + 0.012, ci, ci + 0.01),
                (-ci - 0.01, -ci, a - 0.012, a + 0.012),
                (ci, ci + 0.01, a - 0.012, a + 0.012),
            ] {
                o.cube(
                    a0,
                    a1,
                    t.y + FOOTING,
                    stage - 0.18,
                    b0,
                    b1,
                    BuildingMat::Rock,
                    SLIT,
                    false,
                );
            }
        }
    }
    for (sa, sb) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let (pa, pb) = (sa * (h - 0.14), sb * (h - 0.14));
        o.cube(
            pa - 0.16,
            pa + 0.16,
            t.y + FOOTING - 0.2,
            stage - 0.18,
            pb - 0.16,
            pb + 0.16,
            BuildingMat::Oak,
            PINE,
            false,
        );
    }
    if detail {
        let (y0, y1) = (t.y + FOOTING + 0.3, stage - 0.4);
        let e = h - 0.3;
        for q in 0..4u32 {
            let face = |a: f64, y: f64| -> V3 {
                match q {
                    0 => [a, y, -ci - 0.06],
                    1 => [ci + 0.06, y, a],
                    2 => [-a, y, ci + 0.06],
                    _ => [-ci - 0.06, y, -a],
                }
            };
            o.tube(
                face(-e, y0),
                face(e, y1),
                0.09,
                5,
                0.0,
                q,
                BuildingMat::Oak,
                PINE,
            );
            o.tube(
                face(e, y0),
                face(-e, y1),
                0.09,
                5,
                0.0,
                q + 4,
                BuildingMat::Oak,
                PINE,
            );
            let ym = (y0 + y1) / 2.0;
            o.tube(
                face(-e - 0.2, ym),
                face(e + 0.2, ym),
                0.08,
                5,
                0.0,
                q + 8,
                BuildingMat::Oak,
                PINE,
            );
        }
    }
    let k = h + 0.35;
    o.cube(
        -k,
        k,
        stage - 0.18,
        stage,
        -k,
        k,
        BuildingMat::Oak,
        PLANKS,
        true,
    );
    // The breastwork round the stage.
    let bw = 1.1;
    for (a0, a1, b0, b1) in [
        (-k, k, -k, -k + 0.08),
        (-k, k, k - 0.08, k),
        (-k, -k + 0.08, -k + 0.08, k - 0.08),
        (k - 0.08, k, -k + 0.08, k - 0.08),
    ] {
        o.cube(
            a0,
            a1,
            stage,
            stage + bw,
            b0,
            b1,
            BuildingMat::Oak,
            PLANKS,
            false,
        );
    }
    // Corner posts up into the roof's planks, which lie well above the
    // eaves where the posts stand.
    let r = h + 0.9;
    let under_roof = eave - 0.04 + (r - (k - 0.07)) * (peak - eave) / r;
    for (sa, sb) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let (pa, pb) = (sa * (k - 0.2), sb * (k - 0.2));
        o.cube(
            pa - 0.13,
            pa + 0.13,
            stage,
            under_roof,
            pb - 0.13,
            pb + 0.13,
            BuildingMat::Oak,
            PINE,
            false,
        );
    }
    // The roof: a steep pyramid of shingles, plank underside.
    let apex = [0.0, peak, 0.0];
    let corners = [[-r, eave, -r], [r, eave, -r], [r, eave, r], [-r, eave, r]];
    let rise = peak - eave;
    let slope = (r * r + rise * rise).sqrt();
    for q in 0..4 {
        let (c0, c1) = (corners[q], corners[(q + 1) % 4]);
        let (mx, mz) = ((c0[0] + c1[0]) / 2.0, (c0[2] + c1[2]) / 2.0);
        let n = [mx / r * rise, r, mz / r * rise];
        o.tri(
            [c0, c1, apex],
            n,
            [[-r, 0.0], [r, 0.0], [0.0, slope]],
            BuildingMat::Shingle,
            SHINGLES,
        );
        let lo = |c: V3| [c[0], c[1] - 0.14, c[2]];
        o.tri(
            [lo(c0), lo(c1), lo(apex)],
            [-n[0], -n[1], -n[2]],
            [[-r, 0.0], [r, 0.0], [0.0, slope]],
            BuildingMat::Oak,
            PLANKS,
        );
        // The fascia between them.
        o.quad(
            [lo(c0), lo(c1), c1, c0],
            [mx, 0.0, mz],
            [[-r, 0.0], [r, 0.0], [r, 0.14], [-r, 0.14]],
            BuildingMat::Oak,
            PINE,
        );
    }
    if t.beacon && detail {
        // An iron pole through the peak, a basket of coals on it.
        o.tube(
            [0.0, peak - 0.4, 0.0],
            [0.0, peak + 0.85, 0.0],
            0.06,
            6,
            0.0,
            1,
            BuildingMat::Iron,
            IRON_BAND,
        );
        let base = peak + 0.85;
        // The basket's floor on the pole's head.
        frustum(
            &mut o,
            (0.0, 0.0),
            (base - 0.04, 0.23),
            (base + 0.03, 0.23),
            10,
            true,
            BuildingMat::Iron,
            IRON_BAND,
        );
        frustum(
            &mut o,
            (0.0, 0.0),
            (base, 0.22),
            (base + 0.4, 0.5),
            10,
            false,
            BuildingMat::Iron,
            IRON_BAND,
        );
        frustum(
            &mut o,
            (0.0, 0.0),
            (base + 0.3, 0.44),
            (base + 0.32, 0.44),
            10,
            true,
            BuildingMat::Rock,
            COALS,
        );
        for q in 0..6 {
            let th = q as f64 / 6.0 * TAU;
            o.tube(
                [th.cos() * 0.48, base + 0.38, th.sin() * 0.48],
                [th.cos() * 0.62, base + 0.85, th.sin() * 0.62],
                0.025,
                4,
                0.0,
                2,
                BuildingMat::Iron,
                IRON_BAND,
            );
        }
    }
    m.append(&o.m);
}

/// A timber gatehouse between two towers: posts each side of the road, a
/// lintel, logs on above it, a walkway over the road with a rail.
fn timber_gate(m: &mut BuildingMesh, origin: V3, w: &TownWall, g: &TownGate, detail: bool) {
    let mut o = out_in(gate_frame(g, origin));
    let half = g.half;
    let lintel = g.y + PAL_GATEWAY;
    let deck = walk_y(w, g.y).max(lintel + 0.5);
    let top = g.y + FOOTING + w.height;
    for side in [-1.0, 1.0] {
        let (s0, s1) = (side * (half - 0.45), side * half);
        o.cube(
            s0.min(s1),
            s0.max(s1),
            g.y - 0.6,
            deck + 1.1,
            -0.25,
            0.25,
            BuildingMat::Oak,
            PINE,
            false,
        );
        // Diagonal braces from the posts up under the lintel, inside.
        let (bs, be) = (side * (half - 0.45), side * (half - 1.6));
        o.tube(
            [bs, lintel - 1.3, 0.35],
            [be, lintel - 0.05, 0.35],
            0.09,
            5,
            0.0,
            3,
            BuildingMat::Oak,
            PINE,
        );
        o.tube(
            [bs, lintel - 1.3, -0.35],
            [be, lintel - 0.05, -0.35],
            0.09,
            5,
            0.0,
            4,
            BuildingMat::Oak,
            PINE,
        );
    }
    o.cube(
        -half,
        half,
        lintel,
        lintel + 0.4,
        -0.45,
        0.45,
        BuildingMat::Oak,
        PINE,
        true,
    );
    // Logs on over the lintel, as the palisade runs.
    if detail {
        let k = ((2.0 * half / 0.36).ceil() as usize).max(1);
        for q in 0..k {
            let s = -half + (q as f64 + 0.5) * 2.0 * half / k as f64;
            let seed = (q as u32).wrapping_mul(97) ^ (g.road as u32 * 7919);
            let y1 = top + 0.3 * wobble(seed, 3);
            if y1 > lintel + 0.6 {
                log(&mut o, s, -0.25, lintel + 0.35, y1, 0.17, 0.45, seed, PINE);
            }
        }
    } else if top > lintel + 0.6 {
        o.cube(
            -half,
            half,
            lintel + 0.35,
            top,
            -0.42,
            -0.08,
            BuildingMat::Oak,
            PINE,
            false,
        );
    }
    // The walkway over the road, between the towers, and its inner rail.
    o.cube(
        -half - 0.02,
        half + 0.02,
        deck - 0.14,
        deck,
        0.0,
        1.6,
        BuildingMat::Oak,
        PLANKS,
        true,
    );
    if detail {
        for q in 0..5 {
            let s = -half + 2.0 * half * q as f64 / 4.0;
            o.cube(
                s - 0.07,
                s + 0.07,
                deck,
                deck + 1.05,
                1.45,
                1.59,
                BuildingMat::Oak,
                PINE,
                false,
            );
        }
        o.cube(
            -half,
            half,
            deck + 0.95,
            deck + 1.07,
            1.43,
            1.6,
            BuildingMat::Oak,
            PINE,
            true,
        );
        // Joists under the walkway, resting on the lintel.
        for q in 0..4 {
            let s = -half + 0.5 + (2.0 * half - 1.0) * q as f64 / 3.0;
            o.cube(
                s - 0.08,
                s + 0.08,
                deck - 0.34,
                deck - 0.14,
                -0.4,
                1.6,
                BuildingMat::Oak,
                PINE,
                true,
            );
        }
    }
    m.append(&o.m);
}

// ---------------------------------------------------------------- leaves

/// One leaf of a gate: its mesh with the hinge at the origin (shut), where
/// the hinge stands (world metres) and the turn (radians about +y, as an
/// entity's yaw) that opens it into the town.
#[derive(Clone, Debug)]
pub struct GateLeaf {
    /// The leaf, shut, positions relative to its hinge's foot.
    pub mesh: BuildingMesh,
    /// The hinge's foot (world metres).
    pub hinge: V3,
    /// The yaw that opens it, radians.
    pub open: f64,
}

impl GateLeaf {
    /// The leaf turned `frac` of the way open, positions relative to `origin`.
    pub fn turned(&self, frac: f64, origin: V3) -> BuildingMesh {
        let turn = flat::Turn::rad(self.open * frac);
        let rot = |p: [f32; 3]| {
            let [x, z] = turn.to_world([p[0] as f64, p[2] as f64]);
            [x, p[1] as f64, z]
        };
        let mut m = self.mesh.clone();
        for p in &mut m.position {
            let q = rot(*p);
            *p = [
                (q[0] + self.hinge[0] - origin[0]) as f32,
                (q[1] + self.hinge[1] - origin[1]) as f32,
                (q[2] + self.hinge[2] - origin[2]) as f32,
            ];
        }
        for n in &mut m.normal {
            let q = rot(*n);
            *n = [q[0] as f32, q[1] as f32, q[2] as f32];
        }
        m
    }
}

/// Oak planks of the leaves (the oak layer is dark already: the tint lifts it).
const GATE_OAK: Rgb = [226, 191, 158];
const SEAM_OAK: Rgb = [120, 96, 76];
const PLANK: f64 = 0.34;
const SEAM: f64 = 0.025;
const BAND: f64 = 0.16;
const BAND_OUT: f64 = 0.04;
const LEAF: f64 = 0.14;
const LEAF_GAP: f64 = 0.03;

/// A gate's two leaves: oak planks with iron bands under a stone arch, or
/// pine planks with battens and a brace in a palisade's gateway; each turns
/// on its hinge (a game swings them: open by day, shut at night).
pub fn gate_leaves(w: &TownWall, g: &TownGate) -> Vec<GateLeaf> {
    let stone = w.kind == Rampart::Stone;
    let ar = arch_of(g);
    let (d0, hinge_s) = if stone {
        (w.thick / 2.0 + 0.6 + 0.04, g.half - 0.15)
    } else {
        (0.45 + 0.04, g.half - 0.47)
    };
    let d1 = d0 + LEAF;
    let top_at = |s: f64| {
        if stone {
            arch_y(ar, s) - LEAF_GAP
        } else {
            g.y + PAL_GATEWAY - LEAF_GAP
        }
    };
    let wood = if stone {
        GATE_OAK
    } else {
        shade_rgb(PINE, 1.25)
    };
    let pieces = 4;
    let inward = gate_frame(g, [0.0; 3]).dir(0.0, 0.0, 1.0);
    [1.0, -1.0]
        .into_iter()
        .map(|side: f64| {
            let world = gate_frame(g, [0.0; 3]);
            let hinge = world.point(side * hinge_s, g.y, (d0 + d1) / 2.0);
            let mut o = out_in(gate_frame(g, hinge));
            let at = |k: usize| side * (hinge_s - (hinge_s - LEAF_GAP) * k as f64 / pieces as f64);
            for k in 0..pieces {
                let (s0, s1) = (at(k), at(k + 1));
                let (y0, t0, t1) = (g.y, top_at(s0), top_at(s1));
                for (d, n) in [(d0, -1.0), (d1, 1.0)] {
                    o.quad(
                        [[s0, y0, d], [s1, y0, d], [s1, t1, d], [s0, t0, d]],
                        [0.0, 0.0, n],
                        [[s0, y0], [s1, y0], [s1, t1], [s0, t0]],
                        BuildingMat::Oak,
                        wood,
                    );
                }
                let sg = (s1 - s0).signum();
                o.quad(
                    [[s0, t0, d0], [s1, t1, d0], [s1, t1, d1], [s0, t0, d1]],
                    [-(t1 - t0) * sg, (s1 - s0) * sg, 0.0],
                    [[s0, d0], [s1, d0], [s1, d1], [s0, d1]],
                    BuildingMat::Oak,
                    wood,
                );
            }
            for (s, out) in [(at(0), 1.0), (at(pieces), -1.0)] {
                let t = top_at(s);
                o.quad(
                    [[s, g.y, d0], [s, g.y, d1], [s, t, d1], [s, t, d0]],
                    [s.signum() * out, 0.0, 0.0],
                    [[d0, g.y], [d1, g.y], [d1, t], [d0, t]],
                    BuildingMat::Oak,
                    wood,
                );
            }
            let (lo, hi) = (at(0).min(at(pieces)), at(0).max(at(pieces)));
            let mut s = lo + PLANK;
            while s < hi - PLANK / 2.0 {
                o.cube(
                    s - SEAM / 2.0,
                    s + SEAM / 2.0,
                    g.y + 0.05,
                    top_at(s) - 0.05,
                    d0 - 0.008,
                    d1 + 0.008,
                    BuildingMat::Oak,
                    SEAM_OAK,
                    true,
                );
                s += PLANK;
            }
            if stone {
                for y in [g.y + 0.7, g.y + 1.9, ar.spring - 0.3] {
                    o.cube(
                        lo + 0.05,
                        hi - 0.05,
                        y,
                        y + BAND,
                        d0 - BAND_OUT,
                        d1 + BAND_OUT,
                        BuildingMat::Iron,
                        IRON_BAND,
                        true,
                    );
                }
            } else {
                // Battens across the inside, a brace between them (a Z),
                // iron straps from the hinge across the outside.
                let (ya, yb) = (g.y + 0.5, g.y + PAL_GATEWAY - 0.7);
                for y in [ya, yb] {
                    o.cube(
                        lo + 0.05,
                        hi - 0.05,
                        y,
                        y + 0.2,
                        d1,
                        d1 + 0.07,
                        BuildingMat::Oak,
                        PINE,
                        true,
                    );
                    let (h0, h1) = if side > 0.0 {
                        (hi - 0.9, hi - 0.02)
                    } else {
                        (lo + 0.02, lo + 0.9)
                    };
                    o.cube(
                        h0,
                        h1,
                        y + 0.04,
                        y + 0.14,
                        d0 - 0.025,
                        d0,
                        BuildingMat::Iron,
                        IRON_BAND,
                        true,
                    );
                }
                // The brace rises from the hinge side's foot to the far top.
                let (sa, sb) = if side > 0.0 {
                    (hi - 0.15, lo + 0.15)
                } else {
                    (lo + 0.15, hi - 0.15)
                };
                let (ya, yb) = (ya + 0.2, yb);
                let (dx, dy) = (sb - sa, yb - ya);
                let l = dx.hypot(dy);
                let (px, py) = (-dy / l * 0.09, dx / l * 0.09);
                let dd = d1 + 0.07;
                o.quad(
                    [
                        [sa - px, ya - py, dd],
                        [sa + px, ya + py, dd],
                        [sb + px, yb + py, dd],
                        [sb - px, yb - py, dd],
                    ],
                    [0.0, 0.0, 1.0],
                    [[0.0, 0.0], [0.18, 0.0], [0.18, l], [0.0, l]],
                    BuildingMat::Oak,
                    PINE,
                );
            }
            // From the hinge the leaf runs towards the middle; opened it turns
            // into the town, flat against the gatehouse.
            let dir = world.dir(-side, 0.0, 0.0);
            let turned = [dir[2], -dir[0]];
            let open = if turned[0] * inward[0] + turned[1] * inward[2] > 0.0 {
                FRAC_PI_2
            } else {
                -FRAC_PI_2
            };
            GateLeaf {
                mesh: o.m,
                hinge: [hinge[0], g.y, hinge[2]],
                open,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, Culture, StreetKind, TownSite};

    /// Near a gate the renderer and solids omit whole stretches. A separate
    /// radius check at the walker would leave an invisible wall at the ends.
    #[test]
    fn wall_queries_obey_the_same_gate_gap_as_the_mesh() {
        let w = TownWall {
            kind: Rampart::Stone,
            ring: vec![
                -9., 0., -3., 0., 3., 0., 9., 0., 15., 0., 15., 12., -9., 12.,
            ],
            ring_y: vec![0.; 7],
            gates: vec![TownGate {
                x: 0.,
                z: 0.,
                angle: -FRAC_PI_2,
                half: 4.,
                road: 0,
                y: 0.,
            }],
            towers: vec![], // isolate the curtain wall
            height: 5.,
            thick: 1.,
            tower_h: 8.,
            tower_half: 3.,
        };
        assert!(!stretch_stands(&w, 2));
        assert!(!wall_blocks(&w, 7.5, 0., 0.4));
        assert!(stretch_stands(&w, 3));
        assert!(wall_blocks(&w, 10., 0., 0.4));
        // A lane can have both ends clear and still cross the curtain.
        assert!(!lane_clear(&w, &[11., -5., 11., 5.], 2.1));
        assert!(!lane_clear(&w, &[11., -5., 11., -2.], 2.1));
        assert!(lane_clear(&w, &[0., -5., 0., 5.], 2.1));
    }

    /// Each wall piece lands in exactly one of the cells cut from
    /// [`wall_spots`], so a town drawn cell by cell has its whole wall. The
    /// cells used to come from the ring's corners, and a stretch whose
    /// middle fell in a cell holding no corner was never drawn, though its
    /// solid stood (a see-through gap one could not walk through,
    /// Valenport).
    #[test]
    fn a_wall_cut_into_cells_is_whole() {
        let outline: Vec<f64> = (0..72)
            .flat_map(|k| {
                let a = k as f64 / 72.0 * TAU;
                [137.0 * a.cos() + 3.0, 121.0 * a.sin() - 7.0]
            })
            .collect();
        let road = vec![0.0, 0.0, 400.0, 37.0];
        let flat = |_: f64, _: f64| 0.0;
        let rules = WallRules {
            out: 8.0,
            height: 9.0,
            every: 70.0,
        };
        let w = town_wall(&outline, &[road], rules, 6.0, &flat, Rampart::Stone);
        assert!(!w.gates.is_empty());
        let whole = wall_mesh(&w, &flat, [0.0; 3], false, &|_, _| true).triangle_count();
        let mut missed_before = 0;
        for cell in [48.0, 31.0, 23.0] {
            let key = |x: f64, z: f64| ((x / cell).floor() as i64, (z / cell).floor() as i64);
            let cells = |spots: Vec<[f64; 2]>| {
                let mut c: Vec<(i64, i64)> = spots.iter().map(|p| key(p[0], p[1])).collect();
                c.sort_unstable();
                c.dedup();
                c
            };
            let drawn = |cs: &[(i64, i64)]| -> usize {
                cs.iter()
                    .map(|&c| {
                        wall_mesh(&w, &flat, [0.0; 3], false, &|x, z| key(x, z) == c)
                            .triangle_count()
                    })
                    .sum()
            };
            assert_eq!(drawn(&cells(wall_spots(&w))), whole, "cell {cell} m");
            let corners: Vec<[f64; 2]> = w
                .ring
                .chunks_exact(2)
                .map(|p| [p[0], p[1]])
                .chain(w.towers.iter().map(|t| [t.x, t.z]))
                .chain(w.gates.iter().map(|g| [g.x, g.z]))
                .collect();
            missed_before += whole - drawn(&cells(corners));
        }
        // The old cells (the ring's corners) left stretches out here.
        assert!(missed_before > 0);
    }

    fn walled(kind: Rampart, farmland: bool) -> crate::settlement::town::TownPlan {
        let flat = |_: f64, _: f64| 0.0;
        let mut site = TownSite::new(3, 0.0, 0.0, 3.0, &flat);
        site.farmland = farmland;
        site.culture = if kind == Rampart::Palisade {
            Culture::frontier()
        } else {
            Culture::human()
        };
        site.wall = Some(WallRules {
            out: 8.0,
            height: 4.6,
            every: 38.0,
        });
        plan_town(&site)
    }

    #[test]
    #[ignore = "full"]
    fn field_paths_stay_clear_of_both_kinds_of_wall() {
        for kind in [Rampart::Palisade, Rampart::Stone] {
            let plan = walled(kind, true);
            let w = plan.wall.as_ref().expect("a walled town has its wall");
            let mut tracks = plan
                .streets
                .iter()
                .filter(|s| s.kind == StreetKind::Path)
                .peekable();
            assert!(tracks.peek().is_some());
            for track in tracks {
                assert!(lane_clear(w, &track.pts, track.width / 2.0 + 0.6));
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn every_road_leaves_through_a_gate() {
        for kind in [Rampart::Palisade, Rampart::Stone] {
            let plan = walled(kind, false);
            let w = plan.wall.as_ref().expect("a walled town has its wall");
            let roads = plan
                .streets
                .iter()
                .filter(|s| s.kind == StreetKind::Road)
                .count();
            assert!(
                !w.gates.is_empty() && w.gates.len() <= roads,
                "{} gates for {roads} roads",
                w.gates.len()
            );
            assert!(w.towers.len() >= 2 * w.gates.len() + 3);
            for g in &w.gates {
                // Through the gate, not into the wall beside it.
                assert!(!wall_blocks(w, g.x, g.z, 0.4));
                let (sx, sz) = (-g.angle.sin(), g.angle.cos());
                let d = g.half + w.tower_half;
                assert!(wall_blocks(w, g.x + sx * d, g.z + sz * d, 0.4));
            }
            let [cx, cz] = plan.centre;
            assert!(inside_wall(w, cx, cz));
            for b in &plan.buildings {
                assert!(inside_wall(w, b.cx, b.cz), "a building outside the wall");
            }
            if kind == Rampart::Palisade {
                assert!(!beacons(w).is_empty());
            }
            let m = wall_mesh(w, &|_, _| 0.0, [0.0; 3], true, &|_, _| true);
            assert!(m.triangle_count() > 1000);
            assert!(m.normal.iter().flatten().all(|x| x.is_finite()));
            for g in &w.gates {
                for l in gate_leaves(w, g) {
                    assert!(l.open.abs() > 1.0);
                    assert!(l
                        .turned(1.0, [0.0; 3])
                        .position
                        .iter()
                        .flatten()
                        .all(|x| x.is_finite()));
                }
            }
        }
    }
}
