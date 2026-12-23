//! A town's fixtures out of doors: what stops a walker, where a user stands,
//! and whether a fixture and its users keep clear of the buildings.

use super::geom2::Poly;
use super::town::{Fixture, FixtureKind};

/// A bench's seat, metres above the ground (a sitter's hips go there).
pub const BENCH_SEAT: f64 = 0.45;

/// How far round its middle a fixture stops a walker (m, a box: along its
/// yaw, across it). None: walked through or over.
pub fn fixture_solid(kind: FixtureKind) -> Option<(f64, f64)> {
    use FixtureKind::*;
    Some(match kind {
        Well => (0.85, 0.85),
        Stall => (0.5, 1.25),
        Table => (0.42, 0.82),
        Barrel => (0.32, 0.32),
        Forge => (0.6, 0.65),
        Anvil => (0.3, 0.2),
        Quench => (0.28, 0.48),
        Oven => (0.65, 0.65),
        Workbench => (0.32, 0.92),
        Trough => (0.28, 0.92),
        Woodpile => (0.35, 0.85),
        Chickens => (0.45, 0.55),
        Offering => (0.35, 0.35),
        Hayrack => (0.4, 0.9),
        Washline => (0.08, 0.08),
        Crane => (0.9, 0.9),
        Cargo => (1.1, 1.45),
        Nets => (0.12, 1.7),
        Fishstall => (0.5, 1.25),
        _ => return None,
    })
}

/// Does a body of radius `r` at (x, z) run into this fixture?
pub fn fixture_blocks(f: &Fixture, x: f64, z: f64, r: f64) -> bool {
    let Some(s) = fixture_solid(f.kind) else {
        return false;
    };
    let (dx, dz) = (x - f.x, z - f.z);
    if dx.abs() > 2.0 + r || dz.abs() > 2.0 + r {
        return false;
    }
    let (c, n) = (f.yaw.cos(), f.yaw.sin());
    if f.kind == FixtureKind::Washline {
        return [-1.5, 1.5]
            .iter()
            .any(|b| (dx + n * b).hypot(dz - c * b) < 0.08 + r);
    }
    (dx * c + dz * n).abs() < s.0 + r && (-dx * n + dz * c).abs() < s.1 + r
}

/// Where a fixture's user stands (x, z) and the way they face: a step before
/// it, facing it (a stall's buyer in front, facing the seller); on a bench, on it.
pub fn fixture_stand(f: &Fixture) -> [f64; 3] {
    let stall = matches!(f.kind, FixtureKind::Stall | FixtureKind::Fishstall);
    let dir = if stall {
        f.yaw + std::f64::consts::PI
    } else {
        f.yaw
    };
    let back = match f.kind {
        FixtureKind::Stall | FixtureKind::Fishstall => 1.4,
        FixtureKind::Bench => 0.0,
        FixtureKind::Crane => 1.2,
        FixtureKind::Cargo => 1.6,
        _ => 0.9,
    };
    [f.x - dir.cos() * back, f.z - dir.sin() * back, dir]
}

/// A body's room round where a fixture's user stands (m), and how far to each
/// side a second or third user stands.
const STAND_R: f64 = 0.45;
const SIDE: f64 = 0.75;
const SIDE_R: f64 = 0.35;
/// A fixture's own clearance off a wall (m).
const WALL_GAP: f64 = 0.15;

/// Whether a fixture and the people using it stay out of every footprint in
/// `polys`: its solid box with a little gap, where its user stands with room
/// for a body, and the places beside that for a second and third user.
pub fn fixture_clear(
    f: &Fixture,
    polys: &[&Poly],
    inside: impl Fn(&[f64], f64, f64) -> bool,
    dist: impl Fn(&[f64], f64, f64) -> f64,
) -> bool {
    let (c, n) = (f.yaw.cos(), f.yaw.sin());
    let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(14);
    if let Some(s) = fixture_solid(f.kind) {
        for i in [-1.0, 0.0, 1.0] {
            for j in [-1.0, 0.0, 1.0] {
                pts.push((
                    f.x + c * s.0 * i - n * s.1 * j,
                    f.z + n * s.0 * i + c * s.1 * j,
                    WALL_GAP,
                ));
            }
        }
    } else {
        pts.push((f.x, f.z, WALL_GAP));
    }
    let [sx, sz, dir] = fixture_stand(f);
    let (ac, an) = (-dir.sin(), dir.cos());
    pts.push((sx, sz, STAND_R));
    for k in [-SIDE, -SIDE / 2.0, SIDE / 2.0, SIDE] {
        pts.push((sx + ac * k, sz + an * k, SIDE_R));
    }
    polys.iter().all(|p| {
        let p: &[f64] = p;
        pts.iter()
            .all(|&(x, z, r)| !inside(p, x, z) && dist(p, x, z) >= r)
    })
}

// ---------------------------------------------------------------- meshes

use super::building::{
    beam, greenery, normalise, wobble, BuildingMat, BuildingMesh, Frame, Out, Rgb, V2, V3,
};
use super::interior::{planks, Rect};
use super::rng::Rng;
use super::{pieces, wares};

const TIMBER: Rgb = [128, 100, 78];
const DARK: Rgb = [84, 62, 48];
const LIGHT_WOOD: Rgb = [196, 166, 126];
const STONE: Rgb = [206, 198, 184];
const RUBBLE: Rgb = [170, 160, 146];
const SOOT: Rgb = [92, 84, 78];
const IRON: Rgb = [70, 72, 78];
/// Worked iron that must read as iron in daylight.
const FORGED: Rgb = [112, 116, 126];
const WATER: Rgb = [52, 74, 84];
/// What still water in a tub is made of: nothing grows on it.
const STILL: BuildingMat = BuildingMat::Iron;
const EARTH: Rgb = [110, 86, 62];
const LEAVES: Rgb = [96, 138, 72];
const LINEN: Rgb = [236, 230, 214];
/// Awnings and washing: dyed cloth.
const CLOTHS: [Rgb; 7] = [
    [196, 72, 58],
    [64, 104, 156],
    [214, 172, 72],
    [92, 140, 92],
    [176, 112, 64],
    [146, 82, 132],
    [230, 222, 204],
];
/// The catch on a fish stall.
const FISH: [Rgb; 4] = [
    [190, 196, 202],
    [128, 146, 160],
    [170, 180, 168],
    [206, 150, 140],
];
/// Wares on a stall's counter.
const WARES: [Rgb; 6] = [
    [196, 60, 44],
    [120, 168, 84],
    [236, 206, 120],
    [190, 136, 76],
    [126, 120, 170],
    [178, 104, 72],
];

/// How deep below the lowest ground under its foot a fixture is set (m).
const SINK: f64 = 0.02;
/// How far a bench's legs reach below its middle's ground (m).
const LEG_DOWN: f64 = 0.45;
/// How far above a piece's lowest point its foot reaches (m).
const SEAT_REACH: f64 = 0.5;

/// Laid as the ground lies, at its middle's height, not seated.
fn lies(k: FixtureKind) -> bool {
    matches!(
        k,
        FixtureKind::Garden | FixtureKind::Field | FixtureKind::Paddock | FixtureKind::Bench
    )
}

fn pick<T: Copy>(r: &mut Rng, items: &[T]) -> T {
    items[(r.float() * items.len() as f64).floor() as usize]
}

/// The fixtures among `list` that `pick` takes as one mesh, positions
/// relative to `origin`, each set on the ground `height` gives.
pub fn fixture_mesh(
    list: &[Fixture],
    height: &dyn Fn(f64, f64) -> f64,
    origin: [f64; 3],
    detail: bool,
    take: &dyn Fn(f64, f64) -> bool,
) -> BuildingMesh {
    fixture_mesh_with(list, height, origin, detail, false, take)
}

/// [`fixture_mesh`], with dressing when `dress` is true: produce heaped in
/// baskets on the stalls, sacks and firewood beside them (near meshes only).
pub fn fixture_mesh_with(
    list: &[Fixture],
    height: &dyn Fn(f64, f64) -> f64,
    origin: [f64; 3],
    detail: bool,
    dress: bool,
    take: &dyn Fn(f64, f64) -> bool,
) -> BuildingMesh {
    let mut all = BuildingMesh::default();
    for f in list {
        if !take(f.x, f.z) {
            continue;
        }
        let (c, s) = (f.yaw.cos(), f.yaw.sin());
        let frame = Frame {
            cx: f.x,
            cz: f.z,
            ux: c,
            uz: s,
            vx: -s,
            vz: c,
            y: height(f.x, f.z),
            o: origin,
        };
        let mut o = Out {
            t: frame,
            m: BuildingMesh::default(),
            dress,
            open: false,
        };
        draw(
            &mut o,
            f,
            &mut Rng::new((f.id as u32).wrapping_mul(7919).wrapping_add(17)),
            detail,
        );
        if !lies(f.kind) {
            seat(
                &|x, z| height(x + origin[0], z + origin[2]) - origin[1],
                &mut o.m.position,
                SINK,
            );
        }
        all.append(&o.m);
    }
    all
}

/// Lowers (or raises) a piece so its foot is `sink` below the lowest ground under it.
fn seat(ground: &dyn Fn(f64, f64) -> f64, pos: &mut [[f32; 3]], sink: f64) {
    let bottom = pos
        .iter()
        .map(|p| p[1] as f64)
        .fold(f64::INFINITY, f64::min);
    let mut under = f64::INFINITY;
    for p in pos.iter() {
        if (p[1] as f64) > bottom + SEAT_REACH {
            continue;
        }
        under = under.min(ground(p[0] as f64, p[2] as f64));
    }
    if !(bottom.is_finite() && under.is_finite()) {
        return;
    }
    let dy = (under - sink - bottom) as f32;
    for p in pos.iter_mut() {
        p[1] += dy;
    }
}

#[allow(clippy::too_many_arguments)]
fn slab(o: &mut Out, a0: f64, a1: f64, y0: f64, y1: f64, b0: f64, b1: f64, c: Rgb) {
    o.cube(a0, a1, y0, y1, b0, b1, BuildingMat::Oak, c, true);
}

/// [`slab`] of planks.
#[allow(clippy::too_many_arguments)]
fn planks_slab(o: &mut Out, a0: f64, a1: f64, y0: f64, y1: f64, b0: f64, b1: f64, c: Rgb) {
    planks(o, a0, a1, y0, y1, b0, b1, 0x5ea7, c);
}

#[allow(clippy::too_many_arguments)]
fn legs(o: &mut Out, a0: f64, a1: f64, b0: f64, b1: f64, top: f64, t: f64, c: Rgb) {
    for (a, b) in [
        (a0 + t, b0 + t),
        (a1 - t, b0 + t),
        (a0 + t, b1 - t),
        (a1 - t, b1 - t),
    ] {
        o.cube(
            a - t,
            a + t,
            0.0,
            top,
            b - t,
            b + t,
            BuildingMat::Oak,
            c,
            false,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn prism(
    o: &mut Out,
    a: f64,
    b: f64,
    r: f64,
    y0: f64,
    y1: f64,
    n: usize,
    m: BuildingMat,
    c: Rgb,
    top: bool,
) {
    let tau = std::f64::consts::TAU;
    let p = |k: usize, y: f64| -> V3 {
        let t = (k as f64 / n as f64) * tau;
        [a + t.cos() * r, y, b + t.sin() * r]
    };
    for k in 0..n {
        let t = ((k as f64 + 0.5) / n as f64) * tau;
        let (s0, s1) = (
            (k as f64 / n as f64) * tau * r,
            ((k + 1) as f64 / n as f64) * tau * r,
        );
        o.quad(
            [p(k, y0), p(k + 1, y0), p(k + 1, y1), p(k, y1)],
            [t.cos(), 0.0, t.sin()],
            [[s0, y0], [s1, y0], [s1, y1], [s0, y1]],
            m,
            c,
        );
        if top {
            let (q0, q1) = (p(k, y1), p(k + 1, y1));
            o.tri(
                [q0, q1, [a, y1, b]],
                [0.0, 1.0, 0.0],
                [[q0[0], q0[2]], [q1[0], q1[2]], [a, b]],
                m,
                c,
            );
        }
    }
}

/// A thing turned about an upright axis at (a, b), `n` flat sides round it.
/// `profile` runs over it as (radius, height): up its outside, inwards over
/// the top, and down its inside again where it is hollow.
fn turned(o: &mut Out, [a, b]: V2, profile: &[(f64, f64)], n: usize, m: BuildingMat, c: Rgb) {
    let tau = std::f64::consts::TAU;
    let mut run = 0.0;
    for w in profile.windows(2) {
        let [(r0, y0), (r1, y1)] = [w[0], w[1]];
        let (dr, dy) = (r1 - r0, y1 - y0);
        let len = dr.hypot(dy);
        let round = r0.max(r1);
        for k in 0..n {
            let turn = |k: f64| (k / n as f64 * tau).sin_cos();
            let at = |k: usize, r: f64, y: f64| {
                let (sin, cos) = turn(k as f64);
                [a + cos * r, y, b + sin * r]
            };
            let (sin, cos) = turn(k as f64 + 0.5);
            let normal = [cos * dy / len, -dr / len, sin * dy / len];
            let [s0, s1] = [k, k + 1].map(|k| k as f64 / n as f64 * tau * round);
            if r0 == 0.0 || r1 == 0.0 {
                // A disc's facet, from the middle out.
                let uv = |k: usize| {
                    let (sin, cos) = turn(k as f64);
                    [cos * round, sin * round]
                };
                let p = [at(k, round, y0), at(k + 1, round, y0), [a, y1, b]];
                o.tri(p, normal, [uv(k), uv(k + 1), [0.0, 0.0]], m, c);
            } else {
                o.quad(
                    [
                        at(k, r0, y0),
                        at(k + 1, r0, y0),
                        at(k + 1, r1, y1),
                        at(k, r1, y1),
                    ],
                    normal,
                    [[s0, run], [s1, run], [s1, run + len], [s0, run + len]],
                    m,
                    shade(c, 0.6 * wobble(k as u32, 0x7e11)),
                );
            }
        }
        run += len;
    }
}

/// An open box of planks, `a` by `b` from its middle to its sides and `top`
/// high, filled to `water`: a trough, a smith's quench tub.
fn tub(o: &mut Out, a: f64, b: f64, top: f64, water: f64) {
    use BuildingMat::Oak;
    const PLANK: f64 = 0.05;
    let inner = [a - PLANK, b - PLANK];
    for s in [-1.0, 1.0] {
        // The long sides run past the ends, which are let in between them.
        let side = [s * inner[0], s * a];
        o.cube(
            side[0].min(side[1]),
            side[0].max(side[1]),
            0.0,
            top,
            -b,
            b,
            Oak,
            DARK,
            true,
        );
        let end = [s * (inner[1] - 0.03), s * (b - 0.03)];
        let (b0, b1) = (end[0].min(end[1]), end[0].max(end[1]));
        o.cube(
            -inner[0],
            inner[0],
            0.0,
            top - 0.025,
            b0,
            b1,
            Oak,
            TIMBER,
            true,
        );
    }
    let in_b = inner[1] - 0.03;
    flat(o, -inner[0], inner[0], water, -in_b, in_b, STILL, WATER);
}

/// What draws the water over a well: a drum with a crank, the rope wound on
/// it and the pail hanging from it by its handle.
fn windlass(o: &mut Out) {
    use BuildingMat as M;
    let axle = 1.65;
    o.tube(
        [0.0, axle, -0.66],
        [0.0, axle, 0.66],
        0.06,
        10,
        0.0,
        1,
        M::Oak,
        TIMBER,
    );
    o.tube(
        [0.0, axle, -0.16],
        [0.0, axle, 0.16],
        0.075,
        10,
        0.0,
        2,
        M::Plaster,
        SACKING,
    );
    let crank = [
        [0.0, axle, 0.64],
        [0.0, axle, 0.88],
        [0.0, axle - 0.24, 0.88],
        [0.0, axle - 0.24, 1.06],
    ];
    for (w, r) in crank.windows(2).zip([0.018, 0.016, 0.022]) {
        o.tube(w[0], w[1], r, 6, 0.0, 3, M::Iron, FORGED);
    }
    // The pail: staves, two hoops, a bail from rim to rim.
    let (foot, rim) = (1.0, 1.24);
    let staves = [
        (0.0, foot),
        (0.105, foot),
        (0.135, rim),
        (0.118, rim),
        (0.092, foot + 0.03),
        (0.0, foot + 0.03),
    ];
    turned(o, [0.0, 0.0], &staves, 10, M::Oak, LIGHT_WOOD);
    for t in [0.2, 0.75] {
        let at = |t: f64| (0.105 + 0.03 * t, foot + (rim - foot) * t);
        let ((r0, y0), (r1, y1)) = (at(t), at(t + 0.1));
        let hoop = [(r0, y0), (r0 + 0.006, y0), (r1 + 0.006, y1), (r1, y1)];
        turned(o, [0.0, 0.0], &hoop, 10, M::Iron, FORGED);
    }
    let knot = [0.0, rim + 0.17, 0.0];
    for s in [-1.0, 1.0] {
        let ear = [0.0, rim - 0.015, s * 0.125];
        let bend = [0.0, rim + 0.11, s * 0.085];
        o.tube(ear, bend, 0.007, 5, 0.0, 4, M::Iron, FORGED);
        o.tube(bend, knot, 0.007, 5, 0.0, 5, M::Iron, FORGED);
    }
    let coil = [0.0, axle - 0.05, 0.0];
    o.tube(
        [0.0, knot[1] - 0.02, 0.0],
        coil,
        0.013,
        6,
        0.0,
        6,
        M::Plaster,
        SACKING,
    );
}

#[allow(clippy::too_many_arguments)]
fn dome(o: &mut Out, a: f64, b: f64, r: f64, y0: f64, h: f64, n: usize, m: BuildingMat, c: Rgb) {
    let bands = 4;
    let tau = std::f64::consts::TAU;
    let hp = std::f64::consts::FRAC_PI_2;
    let p = |k: usize, i: usize| -> V3 {
        let t = (i as f64 / bands as f64) * hp;
        let q = (k as f64 / n as f64) * tau;
        [
            a + q.cos() * r * t.cos(),
            y0 + h * t.sin(),
            b + q.sin() * r * t.cos(),
        ]
    };
    for k in 0..n {
        for i in 0..bands {
            let q = ((k as f64 + 0.5) / n as f64) * tau;
            let t = ((i as f64 + 0.5) / bands as f64) * hp;
            let nrm = [q.cos() * t.cos() * h, t.sin() * r, q.sin() * t.cos() * h];
            let pts = [p(k, i), p(k + 1, i), p(k + 1, i + 1), p(k, i + 1)];
            if i == bands - 1 {
                o.tri(
                    [pts[0], pts[1], pts[2]],
                    nrm,
                    [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                    m,
                    c,
                );
            } else {
                o.quad(
                    pts,
                    nrm,
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    m,
                    c,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gable(
    o: &mut Out,
    a0: f64,
    a1: f64,
    y0: f64,
    y1: f64,
    b0: f64,
    b1: f64,
    m: BuildingMat,
    c: Rgb,
) {
    let am = (a0 + a1) / 2.0;
    let (rise, run) = (y1 - y0, am - a0);
    for (ae, s) in [(a0, -1.0), (a1, 1.0)] {
        let p = [[ae, y0, b0], [am, y1, b0], [am, y1, b1], [ae, y0, b1]];
        let uv = p.map(|q: V3| [q[2], (q[0] - ae).hypot(q[1] - y0)]);
        o.quad(p, [s * rise, run, 0.0], uv, m, c);
        o.quad(p, [-s * rise, -run, 0.0], uv, m, c);
    }
    for b in [b0, b1] {
        o.tri(
            [[a0, y0, b], [a1, y0, b], [am, y1, b]],
            [0.0, 0.0, if b == b0 { -1.0 } else { 1.0 }],
            [[a0, y0], [a1, y0], [am, y1]],
            m,
            c,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn lean(o: &mut Out, a0: f64, a1: f64, y0: f64, y1: f64, b0: f64, b1: f64, m: BuildingMat, c: Rgb) {
    let p = [[a0, y0, b0], [a1, y1, b0], [a1, y1, b1], [a0, y0, b1]];
    let n = [y0 - y1, a1 - a0, 0.0];
    let uv = p.map(|q: V3| [q[2], q[0]]);
    o.quad(p, n, uv, m, c);
    o.quad(p, [-n[0], -n[1], 0.0], uv, m, c);
}

#[allow(clippy::too_many_arguments)]
fn flat(o: &mut Out, a0: f64, a1: f64, y: f64, b0: f64, b1: f64, m: BuildingMat, c: Rgb) {
    o.quad(
        [[a0, y, b0], [a1, y, b0], [a1, y, b1], [a0, y, b1]],
        [0.0, 1.0, 0.0],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        m,
        c,
    );
}

/// A cloth awning over a stall: `p` its corners (back eave, front eave, front
/// eave, back eave, as the flat roof had them). It sags between the posts,
/// creases, is striped (`a` and `b` across it) and hangs a scalloped flap at
/// the front. Two-sided.
fn awning(o: &mut Out, p: [V3; 4], a: Rgb, b: Rgb, seed: u32) {
    let (na, nb) = (7usize, 16usize);
    let pt = |s: f64, t: f64| -> V3 {
        let back = [
            p[0][0] + (p[3][0] - p[0][0]) * t,
            p[0][1] + (p[3][1] - p[0][1]) * t,
            p[0][2] + (p[3][2] - p[0][2]) * t,
        ];
        let front = [
            p[1][0] + (p[2][0] - p[1][0]) * t,
            p[1][1] + (p[2][1] - p[1][1]) * t,
            p[1][2] + (p[2][2] - p[1][2]) * t,
        ];
        let pi = std::f64::consts::PI;
        let sag = 0.11 * (pi * t).sin() * (0.35 + 0.65 * (pi * s).sin())
            + 0.012 * (t * 37.0 + s * 5.0 + seed as f64).sin() * (pi * s).sin();
        [
            back[0] + (front[0] - back[0]) * s,
            back[1] + (front[1] - back[1]) * s - sag,
            back[2] + (front[2] - back[2]) * s,
        ]
    };
    let normal = |s: f64, t: f64| -> V3 {
        let e = 0.01;
        let ds = sub3(pt(s + e, t), pt(s - e, t));
        let dt = sub3(pt(s, t + e), pt(s, t - e));
        let n = cross3(dt, ds);
        let n = if n[1] < 0.0 { [-n[0], -n[1], -n[2]] } else { n };
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        [n[0] / l, n[1] / l, n[2] / l]
    };
    let stripe = |j: usize| if (j / 2).is_multiple_of(2) { a } else { b };
    let neg = |n: V3| [-n[0], -n[1], -n[2]];
    for j in 0..nb {
        let (t0, t1) = (j as f64 / nb as f64, (j + 1) as f64 / nb as f64);
        let c = stripe(j);
        for i in 0..na {
            let (s0, s1) = (i as f64 / na as f64, (i + 1) as f64 / na as f64);
            let q = [pt(s0, t0), pt(s1, t0), pt(s1, t1), pt(s0, t1)];
            let n = [
                normal(s0, t0),
                normal(s1, t0),
                normal(s1, t1),
                normal(s0, t1),
            ];
            let uv = q.map(|v| [v[0], v[2]]);
            o.quad_smooth(q, n, uv, BuildingMat::Plaster, c);
            o.quad_smooth(q, n.map(neg), uv, BuildingMat::Plaster, dim(c, 0.75));
        }
        // The flap: hangs from the front edge, cut in scallops.
        let (f0, f1) = (pt(1.0, t0), pt(1.0, t1));
        let drop = |t: f64| 0.2 + 0.07 * (std::f64::consts::PI * t * nb as f64 / 2.0).sin().abs();
        let q = [
            f0,
            f1,
            [f1[0] + 0.01, f1[1] - drop(t1), f1[2]],
            [f0[0] + 0.01, f0[1] - drop(t0), f0[2]],
        ];
        let uv = q.map(|v| [v[2], v[1]]);
        o.quad(q, [1.0, 0.0, 0.0], uv, BuildingMat::Plaster, c);
        o.quad(q, [-1.0, 0.0, 0.0], uv, BuildingMat::Plaster, dim(c, 0.75));
    }
}

fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dim(c: Rgb, k: f64) -> Rgb {
    c.map(|v| (v as f64 * k).round() as u8)
}

/// Produce a stall sells: colour, size (m) and how many fit a basket.
const PRODUCE: [(Rgb, f64, usize); 7] = [
    ([178, 38, 30], 0.038, 22),  // apples
    ([206, 150, 70], 0.042, 18), // onions
    ([104, 150, 70], 0.085, 4),  // cabbages
    ([226, 214, 200], 0.05, 12), // turnips
    ([220, 112, 34], 0.03, 26),  // carrots, heaped
    ([120, 60, 96], 0.034, 24),  // plums
    ([214, 190, 96], 0.045, 16), // pears
];
/// Wicker, sacking and crate wood.
const WICKER: Rgb = [214, 178, 118];
const SACKING: Rgb = [156, 130, 96];

/// Baskets of produce on a stall's counter, sacks and a crate in front.
fn stall_wares(o: &mut Out, id: u32) {
    let top = 0.92;
    for i in 0..4u32 {
        let b = -0.9 + i as f64 * 0.6 + 0.06 * wobble(i, id);
        let a = 0.04 * wobble(i + 9, id);
        let rb = 0.19 + 0.02 * wobble(i + 17, id);
        o.tube(
            [a, top, b],
            [a, top + 0.12, b],
            rb,
            12,
            0.0,
            id ^ i,
            BuildingMat::Thatch,
            WICKER,
        );
        let k = ((wobble(i + 31, id) * 0.5 + 0.5) * PRODUCE.len() as f64) as usize;
        let (c, size, n) = PRODUCE[k.min(PRODUCE.len() - 1)];
        heap(
            o,
            [a, top + 0.11, b],
            rb - size * 0.6,
            size,
            n,
            c,
            id * 7 + i,
        );
    }
    // Sacks leaning by the counter, a crate of cabbages in front.
    for (j, (a, b)) in [(0.62, -1.15), (0.66, -0.78), (0.6, 1.1)]
        .into_iter()
        .enumerate()
    {
        let j = j as u32;
        if wobble(j + 40, id) < -0.5 {
            continue;
        }
        // Standing tied at the neck, or laid on its side.
        let c = shade(SACKING, 0.25 * wobble(j + 46, id));
        let m = BuildingMat::Plaster;
        if j == 2 {
            o.tube(
                [a - 0.05, 0.19, b - 0.28],
                [a + 0.05, 0.17, b + 0.22],
                0.19,
                9,
                0.18,
                id * 31 + j,
                m,
                c,
            );
            o.ball(
                [a + 0.06, 0.15, b + 0.3],
                [0.13, 0.12, 0.1],
                4,
                m,
                shade(c, -0.15),
            );
            continue;
        }
        let h = 0.5 + 0.06 * wobble(j + 44, id);
        wares::sack(o, [a, 0.0, b], 0.24, h, id * 31 + j);
    }
    if wobble(50, id) > -0.3 {
        let (a0, a1, b0, b1) = (0.5, 0.95, 0.05, 0.6);
        let q = Rect { a0, a1, b0, b1 };
        wares::crate_box(o, q, [0.0, 0.3], false, id, [176, 132, 88]);
        let (c, size, _) = PRODUCE[(id as usize) % PRODUCE.len()];
        let mut i = 0;
        let step = size * 2.1;
        let mut x = a0 + size;
        while x < a1 - size * 0.8 {
            let mut z = b0 + size;
            while z < b1 - size * 0.8 {
                let y = 0.28 + size * 0.6 * (1.0 + 0.3 * wobble(i, id + 3));
                o.ball(
                    [x, y, z],
                    [size; 3],
                    4,
                    BuildingMat::Plaster,
                    shade(c, wobble(i, id)),
                );
                z += step;
                i += 1;
            }
            x += step;
        }
    }
}

/// A colour a little lighter or darker (`w` in -1..1).
fn shade(c: Rgb, w: f64) -> Rgb {
    c.map(|v| (v as f64 * (1.0 + 0.14 * w)).clamp(0.0, 255.0) as u8)
}

/// `n` round things of radius `size` heaped in a disc of radius `rad` round `at`.
fn heap(o: &mut Out, at: [f64; 3], rad: f64, size: f64, n: usize, c: Rgb, seed: u32) {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    for i in 0..n {
        let f = (i as f64 + 0.5) / n as f64;
        let rr = rad * f.sqrt() * 0.9;
        let th = i as f64 * golden;
        let y = at[1] + size * 0.7 + (1.0 - f) * rad * 0.45;
        o.ball(
            [at[0] + rr * th.cos(), y, at[2] + rr * th.sin()],
            [size * (1.0 + 0.1 * wobble(i as u32, seed)); 3],
            4,
            BuildingMat::Plaster,
            shade(c, wobble(i as u32 + 100, seed)),
        );
    }
}

/// A headstone from close by: one of four outlines (round, shouldered,
/// pointed, a cross), its edges worn off, leaning a little as the ground gave
/// way; before a new grave's lies a mound of earth.
fn draw_grave(o: &mut Out, id: u32) {
    use BuildingMat as M;
    let roll = |k: u32| wobble(id, 0x67a5 ^ k) * 0.5 + 0.5;
    let (half, high, thick) = (
        0.25 + 0.06 * roll(1),
        0.66 + 0.24 * roll(2),
        0.11 + 0.05 * roll(3),
    );
    // Half an outline (across, up) from the foot to the top, both 0..1; the
    // other half mirrors it. Seen whole from the middle at height `eye`.
    let round = |across: f64, from: f64| {
        (0..5).map(move |i| {
            let (s, c) = (i as f64 / 5.0 * std::f64::consts::FRAC_PI_2).sin_cos();
            [across * c, from + (1.0 - from) * s]
        })
    };
    let kind = (roll(4) * 8.0) as u32;
    let (side, eye): (Vec<V2>, f64) = match kind {
        0..=2 => (
            [[1.0, 0.0]].into_iter().chain(round(1.0, 0.62)).collect(),
            0.5,
        ),
        3 | 4 => (
            [[1.0, 0.0], [1.0, 0.74], [0.7, 0.76]]
                .into_iter()
                .chain(round(0.64, 0.8))
                .collect(),
            0.5,
        ),
        5 | 6 => (
            vec![[1.0, 0.0], [1.0, 0.6], [0.86, 0.76], [0.52, 0.91]],
            0.5,
        ),
        _ => (
            vec![
                [0.4, 0.0],
                [0.33, 0.56],
                [1.0, 0.57],
                [1.0, 0.79],
                [0.31, 0.8],
                [0.29, 1.0],
            ],
            0.68,
        ),
    };
    let top = (side.last().unwrap()[0] > 0.0 && kind < 7).then_some([0.0, 1.0]);
    let mirrored = side.iter().rev().map(|[b, y]| [-b, *y]);
    let rim: Vec<V2> = (side.iter().copied().chain(top).chain(mirrored))
        .enumerate()
        .map(|(i, [b, y])| {
            // Frost and rain: no corner stands where the mason left it.
            let worn = if y > 0.0 {
                1.0 + 0.025 * wobble(i as u32, id)
            } else {
                1.0
            };
            [b * worn * half, y * worn * high]
        })
        .collect();
    let (lean, tip) = (0.09 * (roll(5) * 2.0 - 1.0), 0.05 * (roll(6) * 2.0 - 1.0));
    let mid = [0.0, eye * high];
    // The foot stays flat on the ground; only what is above it leans.
    let at = |a: f64, [b, y]: V2| -> V3 { [a + lean * y, y, b + tip * y] };
    let inner = |[b, y]: V2| -> V2 {
        let (db, dy) = (mid[0] - b, mid[1] - y);
        let k = 0.022 / db.hypot(dy).max(0.05);
        [b + db * k, if y > 0.0 { y + dy * k } else { y }]
    };
    let c = pick(
        &mut Rng::new(id.wrapping_mul(31).wrapping_add(5)),
        &[STONE, RUBBLE, [186, 182, 172], [150, 150, 146]],
    );
    // Cut from one block: the wall texture's joints stay beside the stone.
    let uv = |a: f64, [b, y]: V2| [0.3 + (b + a) * 0.55, 0.05 + y * 0.55];
    let (a0, a1, edge) = (1.0, 1.0 + thick, 0.018);
    for i in 0..rim.len() {
        let (p, q) = (rim[i], rim[(i + 1) % rim.len()]);
        let (pi, qi) = (inner(p), inner(q));
        for (a, f) in [(a0, -1.0), (a1, 1.0)] {
            o.tri(
                [at(a, pi), at(a, qi), at(a, mid)],
                [f, 0.0, 0.0],
                [uv(0.0, pi), uv(0.0, qi), uv(0.0, mid)],
                M::Ashlar,
                c,
            );
        }
        if p[1] <= 0.0 && q[1] <= 0.0 {
            continue; // the underside
        }
        let out = [q[1] - p[1], p[0] - q[0]];
        let mut strip = |pts: [(f64, V2); 4], n: V3| {
            o.quad(
                pts.map(|(a, v)| at(a, v)),
                n,
                pts.map(|(a, v)| uv(a, v)),
                M::Ashlar,
                c,
            );
        };
        let len = out[0].hypot(out[1]).max(1e-6);
        let n = [0.0, out[1] / len, out[0] / len];
        let (b0, b1) = (a0 + edge, a1 - edge);
        strip([(b0, p), (b0, q), (b1, q), (b1, p)], n);
        strip([(a0, pi), (a0, qi), (b0, q), (b0, p)], [-0.8, n[1], n[2]]);
        strip([(a1, pi), (a1, qi), (b1, q), (b1, p)], [0.8, n[1], n[2]]);
    }
    // A new grave has its mound; the years level it and grass grows over.
    if roll(7) > 0.3 {
        return;
    }
    let (m, tint, rise) = (M::Rubble, EARTH, 0.2);
    const ROUND: usize = 12;
    const RINGS: usize = 3;
    let p = |k: usize, i: usize| -> (V3, V3) {
        let (s, c) = (k as f64 / ROUND as f64 * std::f64::consts::TAU).sin_cos();
        let r = 1.0 - i as f64 / RINGS as f64;
        let bump = 1.0 + 0.07 * wobble((k % ROUND) as u32 + 40, id) * r;
        let y = -0.02 + rise * (1.0 - r * r);
        let slope = 2.0 * rise * r;
        (
            [0.2 + c * r * 0.76 * bump, y, s * r * 0.4 * bump],
            [c * slope / 0.76, 1.0, s * slope / 0.4],
        )
    };
    for k in 0..ROUND {
        for i in 0..RINGS {
            let v = [p(k, i), p(k + 1, i), p(k + 1, i + 1), p(k, i + 1)];
            let uv = v.map(|(q, _)| [q[0], q[2]]);
            if i + 1 == RINGS {
                o.tri(
                    [v[0].0, v[1].0, v[2].0],
                    [0.0, 1.0, 0.0],
                    [uv[0], uv[1], uv[2]],
                    m,
                    tint,
                );
            } else {
                o.quad_smooth(v.map(|q| q.0), v.map(|q| q.1), uv, m, tint);
            }
        }
    }
}

/// A hen house on legs with its ramp.
fn draw_coop(o: &mut Out, detail: bool) {
    use BuildingMat as M;
    for (a, b) in [(-0.35, -0.45), (0.35, -0.45), (-0.35, 0.45), (0.35, 0.45)] {
        o.cube(
            a - 0.04,
            a + 0.04,
            0.0,
            0.35,
            b - 0.04,
            b + 0.04,
            M::Oak,
            DARK,
            false,
        );
    }
    o.cube(-0.4, 0.4, 0.35, 0.95, -0.5, 0.5, M::Oak, TIMBER, false);
    // The roof lies on the walls' tops, its eaves lower.
    gable(o, -0.5, 0.5, 0.893, 1.193, -0.6, 0.6, M::Shingle, DARK);
    if detail {
        o.quad(
            [
                [-0.12, 0.4, 0.52],
                [0.12, 0.4, 0.52],
                [0.12, 0.0, 1.0],
                [-0.12, 0.0, 1.0],
            ],
            [0.0, 0.77, 0.64],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            M::Oak,
            LIGHT_WOOD,
        );
    }
}

/// A bed of greens: cabbages, leeks or beans, one kind to a bed.
fn garden_row(o: &mut Out, b: f64, id: u32) {
    use BuildingMat as M;
    let seed = id ^ ((b * 10.0) as i32 as u32);
    let kind = ((wobble(1, seed) * 0.5 + 0.5) * 2.99) as u32;
    let mut n = 0u32;
    for row in [-0.2, 0.2] {
        let mut a = -0.85;
        while a < 0.86 {
            n += 1;
            let w = wobble(n, seed);
            match kind {
                0 => {
                    greenery::cabbage(o, [a, 0.14, b + row], seed ^ n);
                    a += 0.36;
                }
                1 => {
                    greenery::leek(o, [a, 0.1, b + row], seed ^ n);
                    a += 0.17;
                }
                // Beans on a cane.
                _ => {
                    let (foot, top) = ([a, 0.1, b + row], [a, 1.2, b + row * 0.3]);
                    o.tube(foot, top, 0.012, 4, 0.0, n, M::Oak, LIGHT_WOOD);
                    greenery::beans(o, foot, top, seed ^ n);
                    a += 0.42 + 0.03 * w;
                }
            }
        }
    }
}

/// Logs stacked under the lean-to, cut ends out: round ones in their bark
/// and split ones, no two alike.
fn log_stack(o: &mut Out, id: u32) {
    let mut n = 0u32;
    let mut row = 0u32;
    while row < 7 {
        let y = 0.08 + 0.125 * row as f64;
        let mut b = -0.78 + if row.is_multiple_of(2) { 0.0 } else { 0.07 };
        while b < 0.78 {
            n += 1;
            log(o, [y, b], n, id);
            b += 0.145;
        }
        row += 1;
    }
}

/// One log of a stack along a, its middle at (y, b).
fn log(o: &mut Out, [y, b]: V2, n: u32, id: u32) {
    const BARK: Rgb = [104, 84, 68];
    const CUT: Rgb = [232, 194, 142];
    use BuildingMat::Oak;
    let w = |k: u32| wobble(n * 11 + k, id);
    let split = w(0) > 0.1;
    let r = 0.07 + 0.012 * w(1);
    // Round, or a quarter of a thicker trunk: two flat sides and its bark.
    let turn = 3.1 * w(2);
    let rim: Vec<V2> = if split {
        [
            (0.95, 0.0),
            (0.98, 0.7),
            (0.95, 1.4),
            (1.0, 2.9),
            (0.9, 4.4),
        ]
        .map(|(q, a)| (q, a + turn))
        .to_vec()
    } else {
        (0..6)
            .map(|k| {
                (
                    1.0 + 0.1 * w(k + 3),
                    turn + k as f64 * std::f64::consts::PI / 3.0,
                )
            })
            .collect()
    }
    .into_iter()
    .map(|(q, a): (f64, f64)| [y + a.sin() * r * q, b + a.cos() * r * q])
    .collect();
    let ends = [-0.3 + 0.03 * w(20), 0.31 + 0.035 * w(21)];
    let cut = shade(CUT, 0.9 * w(22));
    let bark = shade(BARK, w(23));
    let start = 7.0 * w(24);
    for k in 0..rim.len() {
        let (p, q) = (rim[k], rim[(k + 1) % rim.len()]);
        let mid = [(p[0] + q[0]) * 0.5 - y, (p[1] + q[1]) * 0.5 - b];
        // (The first two sides of a split log are its bark.)
        let side = if split && k > 1 { cut } else { bark };
        let l = mid[0].hypot(mid[1]);
        let across = 0.1 * k as f64;
        let face = [
            [ends[0], p[0], p[1]],
            [ends[1], p[0], p[1]],
            [ends[1], q[0], q[1]],
            [ends[0], q[0], q[1]],
        ];
        let uv = [
            [start, across],
            [start + 0.6, across],
            [start + 0.6, across + 0.1],
            [start, across + 0.1],
        ];
        o.quad(face, [0.0, mid[0] / l, mid[1] / l], uv, Oak, side);
        // The ends: cut wood within a rim of bark.
        let inner = |v: V2| [y + (v[0] - y) * 0.84, b + (v[1] - b) * 0.84];
        let (pi, qi) = (inner(p), inner(q));
        let at = |v: V2| [start + v[0] - y, v[1] - b + 0.3 * w(25)];
        for (a, way) in [(ends[1], 1.0), (ends[0], -1.0)] {
            let f = |v: V2| [a, v[0], v[1]];
            o.tri(
                [f([y, b]), f(pi), f(qi)],
                [way, 0.0, 0.0],
                [at([y, b]), at(pi), at(qi)],
                Oak,
                cut,
            );
            o.quad(
                [f(pi), f(p), f(q), f(qi)],
                [way, 0.0, 0.0],
                [at(pi), at(p), at(q), at(qi)],
                Oak,
                side,
            );
        }
    }
}

/// A bed of dug earth held by boards, its middle at `b`.
fn garden_bed(o: &mut Out, b: f64, id: u32) {
    use BuildingMat as M;
    let mut n = 0u32;
    let mut board = |o: &mut Out, a: V2, c: V2| {
        n += 1;
        let tint = shade(TIMBER, wobble(n, id ^ 0x71));
        let top = 0.15 + 0.012 * wobble(n, id ^ 0x73);
        o.cube(a[0], a[1], -0.1, top, c[0], c[1], M::Oak, tint, false);
    };
    for side in [-1.0, 1.0] {
        let c = [b + side * 0.42 - 0.02, b + side * 0.42 + 0.02];
        board(o, [-1.02, 1.02], c);
        let a = [side * 1.0 - 0.018, side * 1.0 + 0.018];
        board(o, a, [b - 0.4, b + 0.4]);
    }
    // Clods and furrows, a little heaped along the rows.
    const ACROSS: usize = 8;
    const ALONG: usize = 16;
    let rows: Vec<Vec<(V3, V3, V2)>> = (0..=ACROSS)
        .map(|i| {
            (0..=ALONG)
                .map(|j| {
                    let c = -0.4 + 0.8 * i as f64 / ACROSS as f64;
                    let a = -0.985 + 1.97 * j as f64 / ALONG as f64;
                    let w = |k: u32| wobble((i * 31 + j) as u32 * 3 + k, id ^ 0x5e);
                    let heap = 0.022 * (c / 0.2 * std::f64::consts::PI).cos();
                    let y = 0.11 - heap + 0.012 * w(0);
                    let n = normalise([0.35 * w(1), 1.0, 0.35 * w(2)]);
                    ([a, y, b + c], n, [a + 1.0, c + b])
                })
                .collect()
        })
        .collect();
    o.net(&rows, M::Rock, [88, 66, 48]);
}

/// Hens: white, brown and speckled, pecking round their house.
fn hens(o: &mut Out, id: u32) {
    use BuildingMat as M;
    const FEATHERS: [Rgb; 4] = [
        [236, 230, 214],
        [150, 86, 46],
        [118, 70, 40],
        [196, 150, 96],
    ];
    for i in 0..5u32 {
        let ang = 0.8 + i as f64 * 1.1 + 0.4 * wobble(i, id);
        let d = 1.0 + 0.6 * (wobble(i + 10, id) * 0.5 + 0.5);
        let (a, b) = (ang.cos() * d, ang.sin() * d + 0.6);
        let yaw = wobble(i + 20, id) * std::f64::consts::PI;
        let (fa, fb) = (yaw.cos(), yaw.sin());
        let pecking = wobble(i + 30, id) > 0.2;
        let c = FEATHERS[((wobble(i + 40, id) * 0.5 + 0.5) * 3.99) as usize];
        let at = |f: f64, y: f64| [a + fa * f, y, b + fb * f];
        // Body, tail, head with comb and beak; legs are too thin to see.
        o.ball(at(0.0, 0.2), [0.13, 0.11, 0.13], 5, M::Plaster, c);
        o.ball(
            at(-0.12, 0.28),
            [0.06, 0.08, 0.06],
            4,
            M::Plaster,
            shade(c, -0.5),
        );
        let (hf, hy) = if pecking { (0.17, 0.12) } else { (0.13, 0.33) };
        o.ball(at(hf, hy), [0.05, 0.055, 0.05], 4, M::Plaster, c);
        o.ball(
            at(hf, hy + 0.05),
            [0.02, 0.025, 0.02],
            3,
            M::Plaster,
            [190, 30, 26],
        );
        o.ball(
            at(hf + 0.05, hy - 0.01),
            [0.02, 0.012, 0.012],
            3,
            M::Plaster,
            [214, 170, 60],
        );
        o.tube(
            at(0.0, 0.0),
            at(0.0, 0.11),
            0.012,
            4,
            0.0,
            i,
            M::Plaster,
            [214, 170, 60],
        );
    }
}

fn draw(o: &mut Out, f: &Fixture, r: &mut Rng, detail: bool) {
    use BuildingMat as M;
    let sides = if detail { 10 } else { 6 };
    match f.kind {
        FixtureKind::Bench => {
            let top = if o.dress && detail { planks_slab } else { slab };
            top(
                o,
                -0.17,
                0.17,
                BENCH_SEAT - 0.06,
                BENCH_SEAT,
                -0.9,
                0.9,
                TIMBER,
            );
            for b in [-0.75, 0.75] {
                o.cube(
                    -0.13,
                    0.13,
                    -LEG_DOWN,
                    BENCH_SEAT - 0.06,
                    b - 0.04,
                    b + 0.04,
                    M::Oak,
                    DARK,
                    false,
                );
            }
        }
        FixtureKind::Table if o.dress && detail => {
            let id = f.id as u32;
            planks(o, -0.4, 0.4, 0.73, 0.78, -0.8, 0.8, id, TIMBER);
            legs(o, -0.37, 0.37, -0.76, 0.76, 0.73, 0.04, DARK);
            for b in [-0.72, 0.72] {
                o.cube(
                    -0.33,
                    0.33,
                    0.62,
                    0.7,
                    b - 0.015,
                    b + 0.015,
                    M::Oak,
                    DARK,
                    true,
                );
            }
            wares::jug(
                o,
                [-0.05, 0.78, 0.25],
                0.08,
                0.24,
                wobble(1, id) * 3.0,
                [168, 104, 70],
            );
            wares::bowl(o, [0.12, 0.78, -0.3], 0.09, [150, 122, 92]);
            wares::loaf(o, [-0.12, 0.78, -0.12], 0.1, id);
        }
        FixtureKind::Table => {
            slab(o, -0.4, 0.4, 0.72, 0.78, -0.8, 0.8, TIMBER);
            legs(o, -0.4, 0.4, -0.8, 0.8, 0.72, 0.05, DARK);
            if detail {
                o.cube(-0.1, 0.0, 0.78, 0.92, 0.2, 0.3, M::Oak, LIGHT_WOOD, false);
                o.cube(0.05, 0.15, 0.78, 0.9, -0.35, -0.25, M::Slate, IRON, false);
            }
        }
        FixtureKind::Barrel if o.dress && detail => {
            pieces::barrel(o, [0.0; 3], [0.0, 0.9, 0.0], 0.31, f.id as u32, TIMBER);
        }
        FixtureKind::Barrel => {
            prism(o, 0.0, 0.0, 0.3, 0.0, 0.9, sides, M::Oak, TIMBER, true);
            if detail {
                for y in [0.15, 0.72] {
                    prism(
                        o,
                        0.0,
                        0.0,
                        0.315,
                        y,
                        y + 0.05,
                        sides,
                        M::Slate,
                        IRON,
                        false,
                    );
                }
            }
        }
        FixtureKind::Stall => {
            let cloth = pick(r, &CLOTHS);
            if o.dress && detail {
                let (a0, a1, b0, b1) = (-0.38, 0.38, -1.18, 1.18);
                let id = f.id as u32;
                wares::counter_body(o, Rect { a0, a1, b0, b1 }, [0.0, 0.87], id, TIMBER);
                planks(o, -0.42, 0.42, 0.87, 0.92, -1.23, 1.23, id, TIMBER);
            } else {
                o.cube(-0.4, 0.4, 0.0, 0.92, -1.2, 1.2, M::Oak, TIMBER, false);
            }
            for (a, b, h) in [
                (-1.55, -1.3, 2.25),
                (-1.55, 1.3, 2.25),
                (0.45, -1.3, 1.95),
                (0.45, 1.3, 1.95),
            ] {
                // (A sagging cloth: its posts end a finger under it.)
                let h = if o.dress { h - 0.03 } else { h };
                o.cube(
                    a - 0.05,
                    a + 0.05,
                    0.0,
                    h,
                    b - 0.05,
                    b + 0.05,
                    M::Oak,
                    DARK,
                    false,
                );
            }
            let p = [
                [-1.7, 2.3, -1.4],
                [0.75, 1.9, -1.4],
                [0.75, 1.9, 1.4],
                [-1.7, 2.3, 1.4],
            ];
            let n = [0.16, 0.99, 0.0];
            let uv = p.map(|q: V3| [q[0], q[2]]);
            if o.dress && detail {
                awning(o, p, cloth, LINEN, f.id as u32);
            } else {
                o.quad(p, n, uv, M::Plaster, cloth);
                o.quad(p, [-n[0], -n[1], 0.0], uv, M::Plaster, dim(cloth, 0.75));
            }
            if detail && !o.dress {
                o.quad(
                    [
                        [0.75, 1.9, -1.4],
                        [0.75, 1.9, 1.4],
                        [0.75, 1.62, 1.4],
                        [0.75, 1.62, -1.4],
                    ],
                    [1.0, 0.0, 0.0],
                    [[-1.4, 1.9], [1.4, 1.9], [1.4, 1.62], [-1.4, 1.62]],
                    M::Plaster,
                    cloth,
                );
            }
            if detail {
                if o.dress {
                    stall_wares(o, f.id as u32);
                }
                for i in 0..(if o.dress { 0 } else { 4 }) {
                    let b = -0.9 + i as f64 * 0.6 + r.range(-0.1, 0.1);
                    let w = r.range(0.14, 0.24);
                    let h = r.range(0.1, 0.22);
                    let c = pick(r, &WARES);
                    o.cube(
                        -0.25,
                        0.25,
                        0.92,
                        0.92 + h,
                        b - w,
                        b + w,
                        M::Plaster,
                        c,
                        false,
                    );
                }
            }
        }
        FixtureKind::Well => {
            // The drum, a kerb of flat stones on it, and the shaft inside.
            let n = if detail { 14 } else { 8 };
            turned(
                o,
                [0.0, 0.0],
                &[(0.78, 0.0), (0.78, 0.65)],
                n,
                M::Rubble,
                RUBBLE,
            );
            let kerb = [
                (0.78, 0.65),
                (0.83, 0.65),
                (0.83, 0.77),
                (0.54, 0.77),
                (0.54, 0.6),
            ];
            turned(o, [0.0, 0.0], &kerb, n, M::Flags, STONE);
            let shaft = [(0.54, 0.6), (0.54, 0.1)];
            turned(o, [0.0, 0.0], &shaft, n, M::Basalt, dim(STONE, 0.42));
            let water = [(0.54, 0.14), (0.0, 0.14)];
            turned(o, [0.0, 0.0], &water, n, STILL, dim(WATER, 0.6));
            for b in [-0.72, 0.72] {
                o.cube(
                    -0.07,
                    0.07,
                    0.7,
                    2.55, // under the roof's ridge
                    b - 0.07,
                    b + 0.07,
                    M::Oak,
                    DARK,
                    false,
                );
            }
            gable(o, -0.65, 0.65, 2.15, 2.6, -0.95, 0.95, M::Shingle, TIMBER);
            if detail {
                windlass(o);
            } else {
                o.cube(-0.06, 0.06, 1.59, 1.71, -0.78, 0.78, M::Oak, TIMBER, false);
            }
        }
        FixtureKind::Forge => {
            o.cube(-0.55, 0.55, 0.0, 0.73, -0.6, 0.6, M::Rubble, RUBBLE, false);
            // The hearth: a slab the fire keeps clean, coals on it.
            o.cube(-0.57, 0.57, 0.73, 0.8, -0.62, 0.62, M::Flags, SOOT, true);
            flat(o, -0.4, 0.4, 0.81, -0.45, 0.45, STILL, [150, 64, 34]);
            o.cube(0.15, 0.55, 0.8, 1.9, -0.45, 0.45, M::Rubble, SOOT, false);
            o.cube(0.2, 0.5, 1.9, 2.7, -0.2, 0.2, M::Rubble, SOOT, false);
        }
        FixtureKind::Anvil => {
            prism(o, 0.0, 0.0, 0.23, 0.0, 0.5, sides, M::Oak, TIMBER, true);
            o.cube(-0.12, 0.12, 0.5, 0.6, -0.2, 0.2, M::Plaster, FORGED, false);
            o.cube(
                -0.07,
                0.07,
                0.6,
                0.68,
                -0.13,
                0.13,
                M::Plaster,
                FORGED,
                false,
            );
            o.cube(
                -0.13,
                0.13,
                0.68,
                0.8,
                -0.3,
                0.26,
                M::Plaster,
                FORGED,
                false,
            );
            if detail {
                o.cube(
                    -0.07,
                    0.07,
                    0.71,
                    0.79,
                    0.26,
                    0.44,
                    M::Plaster,
                    FORGED,
                    false,
                );
            }
        }
        FixtureKind::Quench => {
            tub(o, 0.25, 0.45, 0.55, 0.46);
            if detail {
                for y in [0.08, 0.44] {
                    o.cube(
                        -0.26,
                        0.26,
                        y,
                        y + 0.05,
                        -0.46,
                        0.46,
                        M::Plaster,
                        FORGED,
                        false,
                    );
                }
            }
        }
        FixtureKind::Oven => {
            o.cube(-0.6, 0.6, 0.0, 0.6, -0.6, 0.6, M::Rubble, RUBBLE, false);
            dome(
                o,
                0.0,
                0.0,
                0.55,
                0.6,
                0.6,
                sides,
                M::Rubble,
                [196, 160, 128],
            );
            o.quad(
                [
                    [-0.56, 0.62, -0.2],
                    [-0.56, 0.62, 0.2],
                    [-0.5, 0.92, 0.2],
                    [-0.5, 0.92, -0.2],
                ],
                [-1.0, 0.0, 0.0],
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                M::Slate,
                [34, 26, 22],
            );
        }
        FixtureKind::Workbench => {
            slab(o, -0.3, 0.3, 0.8, 0.88, -0.9, 0.9, LIGHT_WOOD);
            legs(o, -0.3, 0.3, -0.9, 0.9, 0.8, 0.05, DARK);
            if detail {
                o.cube(-0.15, 0.15, 0.88, 0.98, 0.3, 0.7, M::Oak, TIMBER, false);
                o.cube(-0.05, 0.05, 0.88, 0.93, -0.6, -0.2, M::Slate, IRON, false);
            }
        }
        FixtureKind::Trough => {
            tub(o, 0.25, 0.9, 0.5, 0.39);
        }
        FixtureKind::Woodpile if o.dress && detail => {
            log_stack(o, f.id as u32);
            // Posts under the little roof, a hand taller at the back.
            for (a, top) in [(-0.37, 1.24), (0.42, 1.0)] {
                for b in [-0.86, 0.86] {
                    let (a, b) = ([a - 0.03, a + 0.03], [b - 0.03, b + 0.03]);
                    o.cube(a[0], a[1], -0.2, top, b[0], b[1], M::Oak, TIMBER, false);
                }
            }
            lean(o, -0.4, 0.45, 1.25, 1.0, -0.9, 0.9, M::Shingle, TIMBER);
        }
        FixtureKind::Woodpile => {
            o.cube(-0.3, 0.3, 0.0, 0.9, -0.8, 0.8, M::Oak, LIGHT_WOOD, false);
            if detail {
                for i in 0..3 {
                    let y = i as f64 * 0.28;
                    o.cube(
                        0.3,
                        0.32,
                        0.1 + y,
                        0.32 + y,
                        -0.75,
                        0.75,
                        M::Oak,
                        [176, 146, 108],
                        false,
                    );
                }
            }
            lean(o, -0.4, 0.45, 1.25, 1.0, -0.9, 0.9, M::Shingle, TIMBER);
        }
        FixtureKind::Chopblock => {
            prism(o, 0.0, 0.0, 0.28, 0.0, 0.45, sides, M::Oak, TIMBER, true);
            if detail {
                o.cube(
                    -0.03,
                    0.03,
                    0.45,
                    0.62,
                    -0.015,
                    0.015,
                    M::Oak,
                    LIGHT_WOOD,
                    false,
                );
                o.cube(-0.06, 0.06, 0.6, 0.66, -0.02, 0.1, M::Slate, IRON, false);
            }
        }
        FixtureKind::Garden => {
            for b in [-0.6, 0.6] {
                if detail && o.dress {
                    garden_bed(o, b, f.id as u32);
                    garden_row(o, b, f.id as u32);
                    continue;
                }
                o.cube(
                    -1.0,
                    1.0,
                    0.0,
                    0.14,
                    b - 0.42,
                    b + 0.42,
                    M::Rubble,
                    EARTH,
                    false,
                );
                if detail {
                    for i in 0..5 {
                        let a = -0.8 + i as f64 * 0.4;
                        let top = 0.3 + r.range(0.0, 0.1);
                        o.cube(
                            a - 0.12,
                            a + 0.12,
                            0.14,
                            top,
                            b - 0.12,
                            b + 0.12,
                            M::Thatch,
                            LEAVES,
                            false,
                        );
                    }
                }
            }
        }
        FixtureKind::Washline => {
            for b in [-1.5, 1.5] {
                o.cube(
                    -0.05,
                    0.05,
                    0.0,
                    1.85,
                    b - 0.05,
                    b + 0.05,
                    M::Oak,
                    DARK,
                    false,
                );
            }
            o.cube(-0.01, 0.01, 1.76, 1.78, -1.5, 1.5, M::Oak, LINEN, false);
            for i in 0..(if detail { 4 } else { 2 }) {
                let b = -1.1 + i as f64 * 0.7 + r.range(-0.1, 0.1);
                let w = r.range(0.2, 0.32);
                let h = r.range(0.45, 0.8);
                let c = pick(r, &CLOTHS);
                // Neighbours overlap: one hangs before the line, the next behind it.
                let a = if i % 2 == 0 { 0.012 } else { -0.012 };
                let p = [
                    [a, 1.76, b - w],
                    [a, 1.76, b + w],
                    [a, 1.76 - h, b + w],
                    [a, 1.76 - h, b - w],
                ];
                let uv = p.map(|q: V3| [q[2], q[1]]);
                o.quad(p, [1.0, 0.0, 0.0], uv, M::Plaster, c);
                o.quad(p, [-1.0, 0.0, 0.0], uv, M::Plaster, c);
            }
        }
        FixtureKind::Chickens if o.dress && detail => {
            hens(o, f.id as u32);
            draw_coop(o, detail);
        }
        FixtureKind::Chickens => draw_coop(o, detail),
        FixtureKind::Grave if o.dress => draw_grave(o, f.id as u32),
        FixtureKind::Grave => {
            o.cube(
                -0.45,
                0.95,
                -0.02,
                0.18,
                -0.38,
                0.38,
                M::Rubble,
                EARTH,
                false,
            );
            let c = pick(r, &[STONE, RUBBLE, [186, 182, 172]]);
            o.cube(1.0, 1.13, 0.0, 0.75, -0.28, 0.28, M::Ashlar, c, false);
        }
        FixtureKind::Offering => {
            o.cube(-0.32, 0.32, 0.0, 0.94, -0.32, 0.32, M::Ashlar, STONE, false);
            o.cube(
                -0.38,
                0.38,
                0.85,
                0.95,
                -0.38,
                0.38,
                M::Ashlar,
                STONE,
                false,
            );
            if detail {
                prism(
                    o,
                    0.0,
                    0.0,
                    0.16,
                    0.95,
                    1.03,
                    8,
                    M::Slate,
                    [150, 120, 80],
                    true,
                );
            }
        }
        FixtureKind::Hayrack => {
            o.cube(-0.35, 0.35, 0.0, 1.3, -0.85, 0.85, M::Oak, DARK, false);
            o.cube(
                -0.3,
                0.3,
                0.6,
                1.45,
                -0.8,
                0.8,
                M::Thatch,
                [236, 214, 150],
                false,
            );
        }
        FixtureKind::Crane => {
            for (a0, a1, b0, b1) in [(-0.9, 0.9, -0.14, 0.14), (-0.14, 0.14, -0.9, 0.9)] {
                o.cube(a0, a1, 0.0, 0.22, b0, b1, M::Oak, DARK, false);
            }
            o.cube(-0.18, 0.18, 0.22, 6.5, -0.18, 0.18, M::Oak, TIMBER, false);
            beam(o, [-0.6, 6.3, 0.0], [4.6, 6.75, 0.0], 0.13, DARK, M::Oak);
            beam(o, [0.1, 3.6, 0.0], [2.8, 6.55, 0.0], 0.09, TIMBER, M::Oak);
            beam(o, [0.0, 0.22, 0.7], [0.0, 2.2, 0.12], 0.07, TIMBER, M::Oak);
            beam(
                o,
                [0.0, 0.22, -0.7],
                [0.0, 2.2, -0.12],
                0.07,
                TIMBER,
                M::Oak,
            );
            o.cube(4.42, 4.46, 2.4, 6.7, -0.02, 0.02, M::Oak, LINEN, false);
            o.cube(3.9, 5.0, 1.3, 2.4, -0.55, 0.55, M::Oak, LIGHT_WOOD, false);
            if detail {
                // The winch behind the mast: a drum between two cheeks that
                // stand on a sill, its rope up to the jib's tail, a crank.
                o.cube(-0.62, -0.48, 0.0, 0.18, -0.48, 0.48, M::Oak, DARK, false);
                for b in [-0.42, 0.36] {
                    o.cube(-0.62, -0.48, 0.18, 1.3, b, b + 0.06, M::Oak, DARK, false);
                }
                let at = |a: f64, y: f64, b: f64| [a, y, b];
                o.tube(
                    at(-0.55, 0.95, -0.37),
                    at(-0.55, 0.95, 0.37),
                    0.17,
                    10,
                    0.0,
                    1,
                    M::Oak,
                    TIMBER,
                );
                o.tube(
                    at(-0.55, 0.95, 0.4),
                    at(-0.55, 0.95, 0.52),
                    0.025,
                    6,
                    0.0,
                    2,
                    M::Iron,
                    FORGED,
                );
                o.tube(
                    at(-0.55, 0.95, 0.5),
                    at(-0.86, 0.95, 0.5),
                    0.022,
                    6,
                    0.0,
                    3,
                    M::Iron,
                    FORGED,
                );
                o.tube(
                    at(-0.85, 0.95, 0.48),
                    at(-0.85, 0.95, 0.7),
                    0.028,
                    6,
                    0.0,
                    4,
                    M::Oak,
                    TIMBER,
                );
                o.tube(
                    at(-0.7, 0.95, 0.0),
                    at(-0.58, 6.3, 0.0),
                    0.015,
                    5,
                    0.0,
                    5,
                    M::Oak,
                    LINEN,
                );
            }
        }
        FixtureKind::Cargo => {
            let n = if detail { 9 } else { 6 };
            let mut base: Vec<(f64, f64, f64, f64)> = Vec::new();
            for i in 0..n {
                let h = r.range(0.5, 0.8);
                let c = pick(r, &[LIGHT_WOOD, TIMBER, [168, 138, 98]]);
                let (a, b, w, y);
                if i < 6 {
                    let row = i % 2;
                    a = if row == 1 { 0.5 } else { -0.5 } + r.range(-0.1, 0.1);
                    b = -0.9 + ((i / 2) % 3) as f64 * 0.9 + r.range(-0.08, 0.08);
                    w = r.range(0.32, 0.44);
                    y = 0.0;
                    base.push((a, b, w, h));
                } else {
                    let under = base[i - 6];
                    a = under.0;
                    b = under.1;
                    w = under.2.min(r.range(0.32, 0.44));
                    y = under.3;
                }
                // (Near by, a barrel stands in the last one's place.)
                if o.dress && detail && i != 5 {
                    let q = Rect {
                        a0: a - w,
                        a1: a + w,
                        b0: b - w,
                        b1: b + w,
                    };
                    wares::crate_box(o, q, [y, y + h], true, f.id as u32 * 13 + i as u32, c);
                } else if !(detail && i == 5) {
                    o.cube(a - w, a + w, y, y + h, b - w, b + w, M::Oak, c, false);
                }
            }
            if detail {
                let (a, b, _, y) = base[4];
                if o.dress {
                    let id = f.id as u32;
                    pieces::barrel(o, [0.6, 0.0, 1.0], [0.6, 0.82, 1.0], 0.29, id, TIMBER);
                    wares::sack(o, [a, y, b], 0.23, 0.44, id);
                    return;
                }
                prism(o, 0.6, 1.0, 0.28, 0.0, 0.82, sides, M::Oak, TIMBER, true);
                // A sack on the crate beside it.
                o.cube(
                    a - 0.2,
                    a + 0.2,
                    y,
                    y + 0.32,
                    b - 0.2,
                    b + 0.2,
                    M::Thatch,
                    [190, 170, 130],
                    false,
                );
            }
        }
        FixtureKind::Nets => {
            for b in [-1.6, 1.6] {
                o.cube(
                    -0.06,
                    0.06,
                    0.0,
                    2.3,
                    b - 0.06,
                    b + 0.06,
                    M::Oak,
                    DARK,
                    false,
                );
            }
            o.cube(-0.03, 0.03, 2.08, 2.14, -1.6, 1.6, M::Oak, DARK, false);
            let net = pick(r, &[[92, 98, 76], [118, 96, 70], [70, 86, 90]]);
            let p = [
                [0.0, 2.08, -1.5],
                [0.0, 2.08, 1.5],
                [0.0, 0.35, 1.3],
                [0.0, 0.45, -1.35],
            ];
            let uv = p.map(|q: V3| [q[2], q[1]]);
            o.quad(p, [1.0, 0.0, 0.0], uv, M::Thatch, net);
            o.quad(p, [-1.0, 0.0, 0.0], uv, M::Thatch, net);
            if detail {
                for i in 0..6 {
                    let b = -1.3 + i as f64 * 0.52;
                    o.cube(
                        -0.06,
                        0.06,
                        1.96,
                        2.06,
                        b - 0.06,
                        b + 0.06,
                        M::Plaster,
                        [206, 150, 70],
                        false,
                    );
                }
            }
        }
        FixtureKind::Fishstall => {
            if o.dress && detail {
                let (a0, a1, b0, b1) = (-0.38, 0.38, -1.18, 1.18);
                let id = f.id as u32;
                wares::counter_body(o, Rect { a0, a1, b0, b1 }, [0.0, 0.87], id, TIMBER);
                planks(o, -0.42, 0.42, 0.87, 0.92, -1.23, 1.23, id, TIMBER);
            } else {
                o.cube(-0.4, 0.4, 0.0, 0.92, -1.2, 1.2, M::Oak, TIMBER, false);
            }
            for (a, b, h) in [
                (-1.35, -1.2, 2.15),
                (-1.35, 1.2, 2.15),
                (0.45, -1.2, 1.85),
                (0.45, 1.2, 1.85),
            ] {
                o.cube(
                    a - 0.05,
                    a + 0.05,
                    0.0,
                    h,
                    b - 0.05,
                    b + 0.05,
                    M::Oak,
                    DARK,
                    false,
                );
            }
            let p = [
                [-1.5, 2.2, -1.3],
                [0.6, 1.8, -1.3],
                [0.6, 1.8, 1.3],
                [-1.5, 2.2, 1.3],
            ];
            let n = [0.19, 0.98, 0.0];
            let uv = p.map(|q: V3| [q[0], q[2]]);
            if o.dress && detail {
                awning(o, p, LINEN, LINEN, f.id as u32 ^ 0xf15);
            } else {
                o.quad(p, n, uv, M::Plaster, LINEN);
                o.quad(p, [-n[0], -n[1], 0.0], uv, M::Plaster, [200, 194, 178]);
            }
            if detail {
                for i in 0..4 {
                    let b = -0.9 + i as f64 * 0.6;
                    o.cube(
                        -0.32,
                        0.32,
                        0.92,
                        0.98,
                        b - 0.26,
                        b + 0.26,
                        M::Oak,
                        DARK,
                        false,
                    );
                    for k in 0..3 {
                        let c = pick(r, &FISH);
                        let a = -0.24 + k as f64 * 0.17;
                        o.cube(a, a + 0.1, 0.98, 1.04, b - 0.2, b + 0.2, M::Slate, c, false);
                    }
                }
                prism(o, 0.75, -0.7, 0.3, 0.0, 0.5, sides, M::Oak, TIMBER, true);
            }
        }
        FixtureKind::Field | FixtureKind::Paddock => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Fixture meshes match the TypeScript generator's.
    #[test]
    #[ignore = "full"]
    fn meshes_match_typescript() {
        use FixtureKind::*;
        let kinds = [
            Well, Stall, Bench, Table, Barrel, Forge, Anvil, Quench, Oven, Workbench, Trough,
            Woodpile, Chopblock, Garden, Washline, Chickens, Grave, Offering, Hayrack, Crane,
            Cargo, Nets, Fishstall,
        ];
        let height = |x: f64, z: f64| 3.0 * (x / 40.0).sin() + 2.0 * (z / 55.0).cos();
        let data: Value = serde_json::from_str(include_str!("testdata_fixtures.json")).unwrap();
        for case in data.as_array().unwrap() {
            let v = &case["f"];
            let id = v["id"].as_u64().unwrap() as usize;
            let f = Fixture {
                id,
                kind: kinds[(id - 1) / 3],
                x: v["x"].as_f64().unwrap(),
                z: v["z"].as_f64().unwrap(),
                yaw: v["yaw"].as_f64().unwrap(),
                building: None,
            };
            let detail = case["detail"].as_bool().unwrap();
            if detail && f.kind == Cargo {
                continue; // its barrel and sack no longer stand inside a crate
            }
            if matches!(f.kind, Well | Chickens | Offering | Trough | Quench | Forge)
                || (detail && f.kind == Crane)
            {
                continue; // no longer hang free, or are hollow and hold water now
            }
            let m = fixture_mesh(&[f], &height, [f.x, 0.0, f.z], detail, &|_, _| true);
            assert_eq!(
                m.position.len() as u64,
                case["verts"].as_u64().unwrap(),
                "{:?} {detail}",
                f.kind
            );
            assert_eq!(
                m.triangle_count() as u64,
                case["tris"].as_u64().unwrap(),
                "{:?} {detail}",
                f.kind
            );
            let mut sum = [0f64; 4];
            for p in &m.position {
                for i in 0..3 {
                    sum[i] += p[i] as f64;
                }
            }
            for uv in &m.uv {
                sum[3] += (uv[0] + uv[1]) as f64;
            }
            // Since the port some pieces moved a finger so that none is flush
            // with another (`flicker_tests`): a millimetre a corner on average.
            let slack = 0.05 + 0.001 * m.position.len() as f64;
            for i in 0..4 {
                let want = case["sum"][i].as_f64().unwrap();
                assert!(
                    (sum[i] - want).abs() < slack + want.abs() * 1e-5,
                    "{:?} {detail} sum {i}: {} vs {want}",
                    f.kind,
                    sum[i]
                );
            }
        }
    }
}
