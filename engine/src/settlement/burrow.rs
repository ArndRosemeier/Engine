//! Hill homes: a home dug into a turf mound, as halflings build them. The
//! mound is cut straight down at the front, so the front wall's top follows
//! the mound in an arch; a round door sits in the middle, round windows
//! either side, a brick chimney comes straight out of the grass.
//!
//! Drawn by [`building_mesh_with`](super::building::building_mesh_with) for a
//! building whose `form` is [`BuildingForm::Burrow`](super::town::BuildingForm).

use super::building::BuildingMat as M;
use super::building::{wobble, ChimneyStack, Out, Rgb, BLOOMS, FOLIAGE, V3};
use super::town::TownBuilding;

/// Cob: limewash over clay and straw, a warm cream.
const COB: Rgb = [244, 232, 190];
/// Fieldstone at the foot of the front wall and round the door.
const FIELDSTONE: Rgb = [214, 206, 192];
/// The mound's grass.
const TURF: Rgb = [232, 238, 214];
/// Round doors: green, red, blue, yellow, brown.
const DOORS: [Rgb; 6] = [
    [70, 120, 62],
    [56, 96, 70],
    [164, 52, 40],
    [52, 86, 140],
    [214, 170, 60],
    [128, 84, 52],
];
/// Door and window frames.
const FRAME: Rgb = [150, 108, 72];
/// Chimney brick.
const BRICK: Rgb = [226, 164, 132];

/// The mound over a hill home, in the building's frame (a across, y over the
/// floor, b from the front back).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mound {
    /// Its foot, under the ground.
    base: f64,
    /// Its rise over the foot.
    rise: f64,
    /// Half its width.
    half_a: f64,
    /// Half its depth.
    half_b: f64,
    /// Its middle along b (behind the house's middle).
    mid_b: f64,
    /// The front wall's plane (b).
    front: f64,
    seed: u32,
}

/// How round the mound's outline is: 2 an ellipse, more a rounded box.
const ROUND: f64 = 3.0;
/// The front wall's height over the floor at the door (m).
const FRONT_HIGH: f64 = 2.55;

impl Mound {
    pub(crate) fn of(b: &TownBuilding) -> Mound {
        let ground = b.ground_y - b.floor_y;
        let mut m = Mound {
            base: ground - 0.4,
            rise: 1.0,
            half_a: b.hu + 1.5,
            half_b: b.hv + 2.2,
            mid_b: 1.0,
            front: -b.hv,
            seed: b.seed,
        };
        let f = m.profile(0.0, m.front).max(0.2);
        m.rise = (FRONT_HIGH + 0.08 * wobble(3, b.seed) - m.base) / f;
        m
    }

    /// 0 at the foot, 1 at the top.
    fn profile(&self, a: f64, b: f64) -> f64 {
        let r = (a / self.half_a).abs().powf(ROUND)
            + ((b - self.mid_b) / self.half_b).abs().powf(ROUND);
        (1.0 - r).max(0.0).powf(0.45)
    }

    /// The mound's height over the floor at (a, b).
    pub(crate) fn height(&self, a: f64, b: f64) -> f64 {
        let p = self.profile(a, b);
        let s = (self.seed % 997) as f64;
        // Low swells in the grass.
        let swell = 0.12 * (a * 1.3 + s).sin() * (b * 1.1 + s * 0.7).cos();
        self.base + self.rise * p + swell * p.min(0.3) / 0.3
    }

    fn normal(&self, a: f64, b: f64) -> V3 {
        let e = 0.08;
        let da = (self.height(a + e, b) - self.height(a - e, b)) / (2.0 * e);
        let db = (self.height(a, b + e) - self.height(a, b - e)) / (2.0 * e);
        let l = (da * da + 1.0 + db * db).sqrt();
        [-da / l, 1.0 / l, -db / l]
    }
}

/// The chimney of a hill home: a square brick stack out of the mound, behind
/// the door to one side.
pub(crate) fn burrow_chimney(b: &TownBuilding) -> ChimneyStack {
    let m = Mound::of(b);
    let side = if wobble(9, b.seed) > 0.0 { 1.0 } else { -1.0 };
    let a = side * (0.3 + 0.15 * wobble(10, b.seed)) * b.hu;
    let bb = m.mid_b - 0.1 * b.hv;
    let half = 0.28;
    let mut y0 = f64::INFINITY;
    for da in [-half, half] {
        for db in [-half, half] {
            y0 = y0.min(m.height(a + da, bb + db));
        }
    }
    ChimneyStack {
        a,
        b: bb,
        half,
        y0: y0 - 0.3,
        y1: m.height(a, bb) + 1.25 + 0.25 * wobble(11, b.seed),
    }
}

/// A round hole in the front wall: its middle across and up, its radius.
#[derive(Clone, Copy)]
struct Hole {
    a: f64,
    y: f64,
    r: f64,
}

impl Hole {
    fn half(&self, a: f64) -> f64 {
        (self.r * self.r - (a - self.a) * (a - self.a))
            .max(0.0)
            .sqrt()
    }
}

#[derive(Clone, Copy)]
enum Edge {
    Foot,
    Top,
    Line(f64),
    Under(usize),
    Over(usize),
}

/// The openings in a hill home's front: the door in the middle first, then
/// round windows where the wall is high enough.
fn holes(m: &Mound) -> Vec<Hole> {
    let mut holes = vec![Hole {
        a: 0.0,
        y: 0.85,
        r: 0.92,
    }];
    let window_y = 1.2;
    let mut wa = 1.75;
    while wa + 0.6 < m.half_a && m.height(wa + 0.55, m.front) > window_y + 0.75 {
        for s in [-1.0, 1.0] {
            holes.push(Hole {
                a: s * wa,
                y: window_y,
                r: 0.4,
            });
        }
        wa += 1.45;
    }
    holes
}

/// Where ivy can climb a hill home's front: (middle across, width, height
/// over the ground), on the bare wall out beyond the windows.
pub(crate) fn burrow_ivy(b: &TownBuilding) -> Vec<(f64, f64, f64)> {
    let m = Mound::of(b);
    let ground = b.ground_y - b.floor_y;
    let holes = holes(&m);
    let mut out = Vec::new();
    for s in [-1.0, 1.0] {
        // The wall's edge: where its top comes down to 1.7 m.
        let mut a = 0.0;
        while a < m.half_a && m.height(s * (a + 0.05), m.front) > 1.7 {
            a += 0.05;
        }
        let mid = a - 0.45;
        let clear = holes.iter().all(|h| (mid - h.a.abs()).abs() > h.r + 0.5);
        if clear && mid > 1.0 {
            let top = m.height(s * mid, m.front) - 0.15 - ground;
            out.push((s * mid, 0.9, top));
        }
    }
    out
}

/// A hill home's triangles.
pub(crate) fn burrow(o: &mut Out, b: &TownBuilding, detail: bool) {
    let m = Mound::of(b);
    let ground = b.ground_y - b.floor_y;
    let front = m.front;
    mound(o, &m, detail);

    let holes = holes(&m);
    let door = holes[0];
    front_wall(o, &m, ground, &holes, detail);

    // The door: painted boards in a timber frame, set back in the wall.
    let paint = DOORS[((wobble(20, b.seed) * 0.5 + 0.5) * 5.99) as usize];
    let set_back = 0.14;
    disk(o, door, front + set_back, true, M::Oak, paint);
    reveal(o, door, front, set_back, true, M::Plaster, COB);
    ring(
        o,
        door,
        door.r + 0.05,
        front - 0.02,
        0.09,
        true,
        M::Oak,
        FRAME,
        b.seed,
    );
    if wobble(21, b.seed) > -0.4 {
        // A ring of fieldstones round the frame.
        ring(
            o,
            door,
            door.r + 0.27,
            front - 0.01,
            0.14,
            true,
            M::Rubble,
            FIELDSTONE,
            b.seed ^ 0x51,
        );
    }
    if detail {
        o.ball(
            [0.0, door.y, front + set_back - 0.05],
            [0.07, 0.07, 0.05],
            5,
            M::Glass,
            [214, 170, 70],
        );
        // Boards: thin grooves down the door.
        let mut x = -door.r + 0.18;
        while x < door.r - 0.1 {
            let h = door.half(x);
            let (y0, y1) = ((door.y - h).max(0.02), door.y + h - 0.02);
            if y1 > y0 + 0.1 {
                o.tube(
                    [x, y0, front + set_back - 0.012],
                    [x, y1, front + set_back - 0.012],
                    0.012,
                    4,
                    0.0,
                    0,
                    M::Oak,
                    shade(paint, 0.7),
                );
            }
            x += 0.2;
        }
    }

    // The windows: glass behind a round frame, a cross of glazing bars, a box of flowers.
    for (i, w) in holes.iter().enumerate().skip(1) {
        let i = i as u32;
        disk(o, *w, front + 0.1, false, M::Glass, [190, 200, 205]);
        reveal(o, *w, front, 0.1, false, M::Plaster, COB);
        ring(
            o,
            *w,
            w.r + 0.04,
            front - 0.02,
            0.07,
            false,
            M::Oak,
            FRAME,
            b.seed ^ i,
        );
        if detail {
            let bar = 0.022;
            let z = front + 0.07;
            o.tube(
                [w.a - w.r, w.y, z],
                [w.a + w.r, w.y, z],
                bar,
                4,
                0.0,
                0,
                M::Oak,
                FRAME,
            );
            o.tube(
                [w.a, w.y - w.r, z],
                [w.a, w.y + w.r, z],
                bar,
                4,
                0.0,
                0,
                M::Oak,
                FRAME,
            );
        }
        if o.dress && wobble(i + 30, b.seed) > -0.5 {
            let t = w.y - w.r - 0.06;
            o.cube(
                w.a - 0.42,
                w.a + 0.42,
                t - 0.2,
                t,
                front - 0.26,
                front,
                M::Oak,
                [150, 112, 80],
                true,
            );
            let bloom = BLOOMS[((wobble(i + 50, b.seed) * 0.5 + 0.5) * 4.99) as usize];
            let mut k = 0u32;
            let mut x = w.a - 0.35;
            while x < w.a + 0.36 {
                k += 1;
                let wv = wobble(k, b.seed ^ i);
                o.ball(
                    [x, t + 0.02, front - 0.13 + 0.04 * wv],
                    [0.08, 0.07, 0.08],
                    4,
                    M::Thatch,
                    FOLIAGE,
                );
                for f in 0..3u32 {
                    let u = wobble(k * 3 + f, b.seed ^ 0x77);
                    let v = wobble(k * 3 + f + 900, b.seed ^ 0x77);
                    o.ball(
                        [x + 0.06 * u, t + 0.07 + 0.03 * v, front - 0.13 - 0.07 * v],
                        [0.035; 3],
                        3,
                        M::Plaster,
                        bloom,
                    );
                }
                x += 0.13;
            }
        }
    }

    // Grass hanging over the wall's top: a lumpy roll along the arch.
    let step = if detail { 0.35 } else { 0.9 };
    let mut a = -m.half_a;
    let mut n = 0u32;
    let lip = |a: f64| [a, m.height(a, front) - 0.1, front - 0.04];
    while a < m.half_a {
        let a1 = (a + step).min(m.half_a);
        if m.height(a, front) > ground + 0.15 || m.height(a1, front) > ground + 0.15 {
            n += 1;
            o.tube(
                lip(a),
                lip(a1),
                0.2,
                if detail { 7 } else { 4 },
                0.3,
                b.seed ^ n,
                M::Turf,
                TURF,
            );
        }
        a = a1;
    }

    if o.dress && detail {
        dressing(o, &m, b, ground, &holes);
    }

    // The chimney: a brick stack with a pot.
    let k = burrow_chimney(b);
    o.cube(
        k.a - k.half,
        k.a + k.half,
        k.y0,
        k.y1 - 0.06,
        k.b - k.half,
        k.b + k.half,
        M::Brick,
        BRICK,
        false,
    );
    o.cube(
        k.a - k.half - 0.05,
        k.a + k.half + 0.05,
        k.y1 - 0.12,
        k.y1,
        k.b - k.half - 0.05,
        k.b + k.half + 0.05,
        M::Brick,
        shade(BRICK, 0.9),
        true,
    );
    o.tube(
        [k.a, k.y1, k.b],
        [k.a, k.y1 + 0.28, k.b],
        0.12,
        8,
        0.0,
        0,
        M::Tile,
        [222, 140, 104],
    );
}

/// Long grass: a blade from `root` to `tip`, `w` wide at the root, seen from
/// both sides and lit as the ground under it (`lit`).
fn blade(o: &mut Out, root: V3, tip: V3, side: V3, w: f64, lit: V3, c: Rgb) {
    let (l, r) = (
        [
            root[0] - side[0] * w,
            root[1] - side[1] * w,
            root[2] - side[2] * w,
        ],
        [
            root[0] + side[0] * w,
            root[1] + side[1] * w,
            root[2] + side[2] * w,
        ],
    );
    let d = [tip[0] - root[0], tip[1] - root[1], tip[2] - root[2]];
    let n = super::building::normalise([
        side[1] * d[2] - side[2] * d[1],
        side[2] * d[0] - side[0] * d[2],
        side[0] * d[1] - side[1] * d[0],
    ]);
    let uv = [[0.0, 0.0], [0.05, 0.0], [0.02, 0.3]];
    o.tri_lit([l, r, tip], n, lit, uv, M::Turf, c);
    o.tri_lit([l, r, tip], [-n[0], -n[1], -n[2]], lit, uv, M::Turf, c);
}

/// What grows on and round a hill home: grass hanging over the front's
/// edge, tufts of long grass and wildflowers on the mound, pots by the door.
fn dressing(o: &mut Out, m: &Mound, b: &TownBuilding, ground: f64, holes: &[Hole]) {
    let seed = b.seed ^ 0x9a55;
    let grass: [Rgb; 3] = [[170, 196, 120], [196, 206, 130], [150, 180, 110]];
    // The fringe: blades from the lip, hanging down over the wall.
    let mut a = -m.half_a;
    let mut k = 0u32;
    while a < m.half_a {
        k += 1;
        let top = m.height(a, m.front);
        if top > ground + 0.25 {
            for layer in 0..2u32 {
                let w = wobble(k * 2 + layer, seed);
                let len = 0.25 + 0.22 * (wobble(k * 7 + layer, seed) * 0.5 + 0.5);
                let l = layer as f64;
                let odd = (k % 2) as f64 * 0.012; // no blade in its neighbour's plane
                let root = [a, top - 0.2 - 0.05 * l, m.front - 0.2 - 0.04 * l - odd];
                let tip = [
                    a + 0.07 * w,
                    top - 0.2 - len,
                    m.front - 0.3 - 0.06 * l - odd,
                ];
                let c = grass[(k + layer) as usize % 3];
                blade(o, root, tip, [1.0, 0.0, 0.0], 0.035, [0.0, 0.6, -0.8], c);
            }
        }
        a += 0.07;
    }
    // Tufts of long grass and wildflowers over the mound.
    let flowers: [Rgb; 4] = [[250, 248, 240], [244, 214, 70], BLOOMS[1], [170, 120, 210]];
    let (b0, b1) = (m.front + 0.3, m.mid_b + m.half_b * 0.9);
    let mut n = 0u32;
    let mut bb = b0;
    while bb < b1 {
        let mut a = -m.half_a * 0.95;
        while a < m.half_a * 0.95 {
            n += 1;
            let (ja, jb) = (a + 0.5 * wobble(n, seed), bb + 0.5 * wobble(n + 7000, seed));
            let p = m.profile(ja, jb);
            if p > 0.08 {
                let h = m.height(ja, jb);
                let nrm = m.normal(ja, jb);
                // A tuft: blades leaning out from one root.
                for t in 0..9u32 {
                    let th =
                        std::f64::consts::TAU * (t as f64 / 9.0 + 0.1 * wobble(n * 9 + t, seed));
                    let (ca, cb) = (th.cos(), th.sin());
                    let len = 0.18 + 0.18 * (wobble(n * 3 + t, seed ^ 5) * 0.5 + 0.5);
                    let root = [ja + ca * 0.025, h - 0.02, jb + cb * 0.025];
                    let tip = [
                        ja + ca * 0.16 + nrm[0] * len,
                        // (Each a little higher: on the mound's steep foot they would lie in one plane.)
                        h + nrm[1] * len + 0.012 * t as f64,
                        jb + cb * 0.16 + nrm[2] * len,
                    ];
                    blade(
                        o,
                        root,
                        tip,
                        [-cb, 0.0, ca],
                        0.03,
                        nrm,
                        grass[t as usize % 3],
                    );
                }
                // Now and then a few flowers among them.
                if wobble(n + 300, seed) > 0.2 {
                    let c = flowers[((wobble(n + 400, seed) * 0.5 + 0.5) * 3.99) as usize];
                    for f in 0..3u32 {
                        let (fa, fb) = (
                            ja + 0.25 * wobble(n * 3 + f, seed ^ 9),
                            jb + 0.25 * wobble(n * 3 + f + 50, seed ^ 9),
                        );
                        let turf = m.height(fa, fb);
                        let fh = turf + 0.16 + 0.08 * wobble(f, n);
                        // Its stem, from the turf up into the flower.
                        blade(
                            o,
                            [fa, turf - 0.02, fb],
                            [fa, fh, fb],
                            [1.0, 0.0, 0.0],
                            0.012,
                            nrm,
                            grass[2],
                        );
                        o.ball([fa, fh, fb], [0.045, 0.03, 0.045], 3, M::Plaster, c);
                    }
                }
            }
            a += 0.7;
        }
        bb += 0.7;
    }
    // Pots by the door: terracotta, with something green in them.
    let door = holes[0];
    for (i, s) in [(0u32, -1.0), (1, 1.0)] {
        if wobble(i + 600, seed) < -0.3 {
            continue;
        }
        let pots = 1 + ((wobble(i + 610, seed) * 0.5 + 0.5) * 2.5) as u32;
        for p in 0..pots {
            let r = 0.12 + 0.05 * wobble(p + i * 9, seed);
            let x = s * (door.r + 0.45 + 0.32 * p as f64);
            let z = m.front - 0.35 - 0.12 * wobble(p + 40, seed);
            let y0 = ground;
            o.tube(
                [x, y0, z],
                [x, y0 + r * 2.2, z],
                r,
                8,
                0.0,
                0,
                M::Tile,
                [222, 140, 104],
            );
            o.ball(
                [x, y0 + r * 2.2 + 0.05, z],
                [r * 1.1, r * 0.9, r * 1.1],
                4,
                M::Thatch,
                FOLIAGE,
            );
        }
    }
}

fn shade(c: Rgb, k: f64) -> Rgb {
    c.map(|v| (v as f64 * k).clamp(0.0, 255.0) as u8)
}

/// The mound: a grid of smooth quads over the home and round it, from the
/// front wall back.
fn mound(o: &mut Out, m: &Mound, detail: bool) {
    let step = if detail { 0.4 } else { 0.9 };
    let (a0, a1) = (-m.half_a, m.half_a);
    let (b0, b1) = (m.front, m.mid_b + m.half_b);
    let na = ((a1 - a0) / step).ceil() as usize;
    let nb = ((b1 - b0) / step).ceil() as usize;
    let at = |i: usize, j: usize| -> (f64, f64) {
        (
            a0 + (a1 - a0) * i as f64 / na as f64,
            b0 + (b1 - b0) * j as f64 / nb as f64,
        )
    };
    for i in 0..na {
        for j in 0..nb {
            let c = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            if c.iter().all(|&(a, bb)| m.profile(a, bb) <= 0.0) {
                continue;
            }
            let p = c.map(|(a, bb)| [a, m.height(a, bb), bb]);
            let n = c.map(|(a, bb)| m.normal(a, bb));
            let uv = c.map(|(a, bb)| [a, bb]);
            o.quad_smooth(p, n, uv, M::Turf, TURF);
        }
    }
}

/// The front wall: the face of the cut in the mound, in thin upright strips
/// with the round holes left out. Fieldstone at the foot, cob above.
fn front_wall(o: &mut Out, m: &Mound, ground: f64, holes: &[Hole], detail: bool) {
    let step = if detail { 0.1 } else { 0.3 };
    let foot = ground - 0.3;
    let stone_line = 0.45;
    let y_of = |e: Edge, a: f64| -> f64 {
        match e {
            Edge::Foot => foot,
            Edge::Top => m.height(a, m.front),
            Edge::Line(y) => y,
            // The door's hole stops at the floor.
            Edge::Under(k) => {
                (holes[k].y - holes[k].half(a)).max(if k == 0 { 0.0 } else { f64::MIN })
            }
            Edge::Over(k) => holes[k].y + holes[k].half(a),
        }
    };
    let mut a = -m.half_a;
    while a < m.half_a {
        let a1 = (a + step).min(m.half_a);
        let mid = (a + a1) / 2.0;
        if m.height(mid, m.front) <= foot + 0.02 {
            a = a1;
            continue;
        }
        // The spans of wall at this strip: foot to top, less the holes.
        let mut spans: Vec<(Edge, Edge)> = vec![(Edge::Foot, Edge::Top)];
        for (k, h) in holes.iter().enumerate() {
            if (mid - h.a).abs() >= h.r {
                continue;
            }
            let (lo, hi) = (y_of(Edge::Under(k), mid), y_of(Edge::Over(k), mid));
            let mut next = Vec::new();
            for (s0, s1) in spans {
                let (y0, y1) = (y_of(s0, mid), y_of(s1, mid));
                if hi <= y0 || lo >= y1 {
                    next.push((s0, s1));
                    continue;
                }
                if lo > y0 {
                    next.push((s0, Edge::Under(k)));
                }
                if hi < y1 {
                    next.push((Edge::Over(k), s1));
                }
            }
            spans = next;
        }
        for (s0, s1) in spans {
            let (y0, y1) = (y_of(s0, mid), y_of(s1, mid));
            let parts: Vec<(Edge, Edge, bool)> = if y0 < stone_line && y1 > stone_line {
                vec![
                    (s0, Edge::Line(stone_line), true),
                    (Edge::Line(stone_line), s1, false),
                ]
            } else {
                vec![(s0, s1, y1 <= stone_line + 1e-6)]
            };
            for (e0, e1, stone) in parts {
                let lo = |x: f64| y_of(e0, x);
                let hi = |x: f64| y_of(e1, x).max(lo(x));
                let p = [
                    [a, lo(a), m.front],
                    [a1, lo(a1), m.front],
                    [a1, hi(a1), m.front],
                    [a, hi(a), m.front],
                ];
                let uv = p.map(|q| [q[0], q[1]]);
                let (mat, tint) = if stone {
                    (M::Rubble, FIELDSTONE)
                } else {
                    (M::Plaster, COB)
                };
                o.quad(p, [0.0, 0.0, -1.0], uv, mat, tint);
            }
        }
        a = a1;
    }
}

/// Points round a hole (the door's cut at the floor), every `sides` of a turn.
fn round_points(h: Hole, r: f64, sides: usize, floor_cut: bool) -> Vec<(f64, f64)> {
    (0..=sides)
        .map(|k| {
            let th = std::f64::consts::TAU * k as f64 / sides as f64;
            let y = h.y + r * th.sin();
            (h.a + r * th.cos(), if floor_cut { y.max(0.0) } else { y })
        })
        .collect()
}

/// A flat round panel (door or glass) facing the front, at depth `z`.
fn disk(o: &mut Out, h: Hole, z: f64, floor_cut: bool, mat: M, c: Rgb) {
    let pts = round_points(h, h.r + 0.01, 28, floor_cut);
    let mid = [h.a, if floor_cut { h.y.max(h.r * 0.5) } else { h.y }, z];
    for w in pts.windows(2) {
        o.tri(
            [mid, [w[0].0, w[0].1, z], [w[1].0, w[1].1, z]],
            [0.0, 0.0, -1.0],
            [[mid[0], mid[1]], [w[0].0, w[0].1], [w[1].0, w[1].1]],
            mat,
            c,
        );
    }
}

/// The inside of a hole through the wall, from the face to `depth` behind it.
fn reveal(o: &mut Out, h: Hole, front: f64, depth: f64, floor_cut: bool, mat: M, c: Rgb) {
    let pts = round_points(h, h.r, 28, floor_cut);
    for w in pts.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if (y0 - y1).abs() < 1e-9 && y0 <= 0.0 {
            continue;
        }
        let mx = (x0 + x1) / 2.0 - h.a;
        let my = (y0 + y1) / 2.0 - h.y;
        let l = (mx * mx + my * my).sqrt().max(1e-6);
        o.quad(
            [
                [x0, y0, front],
                [x1, y1, front],
                [x1, y1, front + depth],
                [x0, y0, front + depth],
            ],
            [-mx / l, -my / l, 0.0],
            [[x0, 0.0], [x1, 0.0], [x1, depth], [x0, depth]],
            mat,
            c,
        );
    }
}

/// A ring round a hole: short tubes along a circle of radius `r`.
#[allow(clippy::too_many_arguments)]
fn ring(
    o: &mut Out,
    h: Hole,
    r: f64,
    z: f64,
    thick: f64,
    floor_cut: bool,
    mat: M,
    c: Rgb,
    seed: u32,
) {
    let pts = round_points(h, r, 20, false);
    for (k, w) in pts.windows(2).enumerate() {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if floor_cut && y0.min(y1) < 0.0 {
            continue;
        }
        let tint = if mat == M::Rubble {
            shade(c, 0.85 + 0.15 * wobble(k as u32, seed))
        } else {
            c
        };
        let lumps = if mat == M::Rubble { 0.15 } else { 0.0 };
        o.tube(
            [x0, y0, z],
            [x1, y1, z],
            thick,
            6,
            lumps,
            seed ^ k as u32,
            mat,
            tint,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::building::building_mesh_with;
    use super::super::town::{plan_town, BuildingForm, Culture, RoofCover, TownSite};
    use super::*;

    /// A halfling village digs its homes into mounds (one floor, a door,
    /// a chimney out of the grass) and roofs the rest with turf or thatch;
    /// every mesh is whole.
    #[test]
    #[ignore = "full"]
    fn halfling_villages_dig_hill_homes() {
        let height = |x: f64, z: f64| 2.5 * (x / 45.0).sin() + 1.8 * (z / 60.0).cos();
        let mut site = TownSite::new(3, 0.0, 0.0, 2.0, &height);
        site.culture = Culture::halfling();
        let plan = plan_town(&site);
        let burrows: Vec<_> = plan
            .buildings
            .iter()
            .filter(|b| b.form == BuildingForm::Burrow)
            .collect();
        assert!(burrows.len() > 5, "only {} hill homes", burrows.len());
        for b in &plan.buildings {
            assert!(b.floors == 1, "building {} has {} floors", b.id, b.floors);
            if b.form == BuildingForm::Framed && b.kind != super::super::town::BuildingKind::Temple
            {
                assert!(matches!(b.cover, RoofCover::Turf | RoofCover::Thatch));
            }
        }
        for b in burrows {
            let m = building_mesh_with(b, [b.cx, b.floor_y, b.cz], true, true);
            assert!(!m.index.is_empty());
            assert!(m.index.iter().all(|&i| (i as usize) < m.position.len()));
            assert!(m.position.iter().flatten().all(|v| v.is_finite()));
            let mound = Mound::of(b);
            let k = burrow_chimney(b);
            assert!(
                k.y1 > mound.height(k.a, k.b) + 0.5,
                "chimney under the grass"
            );
            assert!(
                mound.height(0.0, mound.front) > 2.3,
                "front too low for the door"
            );
        }
    }
}
