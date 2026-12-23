//! What a joiner and a smith fit into the walls of a house seen from close
//! by (drawn with its dressing): casements with their own lights of glass,
//! shutters of planks on ledges, plank doors on iron straps.

use super::super::{interior::Rect, wares};
use super::{shade_rgb, wobble, BuildingMat, Out, Rgb, Run, V2, V3, WHITE};

/// Which edges of a slab are drawn beside its front: left, right, below,
/// above (one that lies against something else is left out).
type Edges = [bool; 4];
const ALL: Edges = [true; 4];
const LEVEL: Edges = [false, false, true, true];

/// A repeatable number from where a piece sits.
fn key(p: V3) -> u32 {
    let q = |v: f64| (v * 50.0).round() as i64 as u32;
    q(p[0]).wrapping_mul(0x9e37_79b1) ^ q(p[1]).wrapping_mul(0x85eb_ca77) ^ q(p[2])
}

/// Texture coordinates (m) on a face of a piece of timber: `at` from the
/// piece's corner, `size` its three sides, `face` the axis the face looks
/// along. The grain runs along the longest side, and every piece (`corner`)
/// is cut from its own part of the oak layer.
pub(crate) fn grain(at: V3, size: V3, face: usize, corner: V3) -> V2 {
    let long = (0..3).fold(0, |l, k| if size[k] > size[l] { k } else { l });
    let k = key(corner);
    let from = [wobble(k, 0x6a1) * 4.0, wobble(k, 0x6a2) * 4.0];
    let across = |but: usize| (0..3).find(|&k| k != but && k != face).unwrap_or(1);
    let (u, v) = if face == long {
        // The sawn end: its rings, not a length of grain.
        let v = across(long);
        (at[3 - face - v], at[v])
    } else {
        (at[long], at[across(long)] + at[face])
    };
    [from[0] + u, from[1] + v]
}

/// A board on the wall over `s` and `t`, from `d[0]` to `d[1]` out of it.
#[allow(clippy::too_many_arguments)]
fn slab(o: &mut Out, w: &Run, s: V2, t: V2, d: V2, edges: Edges, m: BuildingMat, c: Rgb) {
    let size = [s[1] - s[0], t[1] - t[0], d[1] - d[0]];
    let corner = w.p(s[0], t[0], d[0]);
    let mut face = |axis: usize, q: [V3; 4], n: V3| {
        let uv = q.map(|p| {
            let at = [p[0] - s[0], p[1] - t[0], p[2] - d[0]];
            if m == BuildingMat::Oak {
                grain(at, size, axis, corner)
            } else {
                match axis {
                    0 => [p[2], p[1]],
                    1 => [p[0], p[2]],
                    _ => [p[0], p[1]],
                }
            }
        });
        o.quad(q.map(|p| w.p(p[0], p[1], p[2])), n, uv, m, c);
    };
    face(
        2,
        [
            [s[0], t[0], d[1]],
            [s[1], t[0], d[1]],
            [s[1], t[1], d[1]],
            [s[0], t[1], d[1]],
        ],
        w.n(),
    );
    for (k, sv, n) in [(0, s[0], [-w.da, 0.0, -w.db]), (1, s[1], [w.da, 0.0, w.db])] {
        if edges[k] {
            face(
                0,
                [
                    [sv, t[0], d[0]],
                    [sv, t[1], d[0]],
                    [sv, t[1], d[1]],
                    [sv, t[0], d[1]],
                ],
                n,
            );
        }
    }
    for (k, tv, n) in [(2, t[0], [0.0, -1.0, 0.0]), (3, t[1], [0.0, 1.0, 0.0])] {
        if edges[k] {
            face(
                1,
                [
                    [s[0], tv, d[0]],
                    [s[1], tv, d[0]],
                    [s[1], tv, d[1]],
                    [s[0], tv, d[1]],
                ],
                n,
            );
        }
    }
}

/// The casement in a window's opening, its glass plane at `d`: a frame,
/// mullions and a transom, and (`pane`) a sheet of glass in each light, set
/// a little out of true like all old glazing, so that no two catch the sky
/// alike.
pub(super) fn casement(o: &mut Out, w: &Run, s: V2, t: V2, d: f64, c: Rgb, pane: Option<Rgb>) {
    const RAIL: f64 = 0.055;
    let (wide, tall) = (s[1] - s[0], t[1] - t[0]);
    let oak = BuildingMat::Oak;
    let front = [d, d + 0.05];
    slab(
        o,
        w,
        [s[0], s[0] + RAIL],
        t,
        front,
        [false, true, false, false],
        oak,
        c,
    );
    slab(
        o,
        w,
        [s[1] - RAIL, s[1]],
        t,
        front,
        [true, false, false, false],
        oak,
        c,
    );
    let within = [s[0] + RAIL, s[1] - RAIL];
    slab(
        o,
        w,
        within,
        [t[0], t[0] + RAIL],
        front,
        [false, false, false, true],
        oak,
        c,
    );
    slab(
        o,
        w,
        within,
        [t[1] - RAIL, t[1]],
        front,
        [false, false, true, false],
        oak,
        c,
    );
    let lights = (wide / 0.62).round().max(1.0) as usize;
    let step = wide / lights as f64;
    for i in 1..lights {
        let m = s[0] + step * i as f64;
        slab(
            o,
            w,
            [m - 0.028, m + 0.028],
            [t[0] + RAIL, t[1] - RAIL],
            [d, d + 0.042],
            [true, true, false, false],
            oak,
            c,
        );
    }
    let transom = (tall > 1.05).then_some(t[0] + tall * 0.66);
    if let Some(y) = transom {
        slab(
            o,
            w,
            within,
            [y - 0.022, y + 0.022],
            [d, d + 0.034],
            LEVEL,
            oak,
            c,
        );
    }
    let Some(tint) = pane else { return };
    let rows = match transom {
        Some(y) => vec![[t[0], y], [y, t[1]]],
        None => vec![t],
    };
    for i in 0..lights {
        let ls = [s[0] + step * i as f64, s[0] + step * (i + 1) as f64];
        for r in &rows {
            let q = [[ls[0], r[0]], [ls[1], r[0]], [ls[1], r[1]], [ls[0], r[1]]];
            let k = key(w.p(ls[0], r[0], d));
            let (lean, turn) = (wobble(k, 0x71) * 0.03, wobble(k, 0x72) * 0.04);
            let n = w.n();
            let n = [n[0] + w.da * turn, lean, n[2] + w.db * turn];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            o.quad(
                q.map(|p| w.p(p[0], p[1], d)),
                n.map(|v| v / l),
                q,
                BuildingMat::Glass,
                tint,
            );
        }
    }
}

/// One shutter folded back on the wall: upright planks on two ledges, a
/// strap hinge on each. It stands clear of the timbers behind it.
pub(super) fn shutter(o: &mut Out, w: &Run, s: V2, t: V2, m: BuildingMat, c: Rgb) {
    let wide = s[1] - s[0];
    let k = key(w.p(s[0], t[0], 0.0));
    // The dark between the planks, and the edges.
    let e = 0.006;
    slab(
        o,
        w,
        [s[0] + e, s[1] - e],
        [t[0] + e, t[1] - e],
        [0.0, 0.058],
        ALL,
        m,
        shade_rgb(c, 0.45),
    );
    let n = (wide / 0.15).round().clamp(1.0, 6.0) as usize;
    let step = wide / n as f64;
    for i in 0..n {
        let tone = 0.93 + 0.11 * wobble(i as u32, k);
        let gap = |end: bool| if end { 0.0 } else { 0.004 };
        slab(
            o,
            w,
            [
                s[0] + step * i as f64 + gap(i == 0),
                s[0] + step * (i + 1) as f64 - gap(i + 1 == n),
            ],
            [t[0], t[1] - 0.012 * (wobble(i as u32, k ^ 5) + 1.0)],
            [0.058, 0.07],
            [false, false, false, true],
            m,
            shade_rgb(c, tone),
        );
    }
    if wide < 0.2 {
        return;
    }
    let tall = t[1] - t[0];
    for f in [0.17, 0.8] {
        let y = t[0] + tall * f;
        let ledge = [s[0] + 0.03, s[1] - 0.03];
        slab(
            o,
            w,
            ledge,
            [y - 0.05, y + 0.05],
            [0.07, 0.092],
            LEVEL,
            m,
            shade_rgb(c, 0.9),
        );
        slab(
            o,
            w,
            ledge,
            [y - 0.014, y + 0.014],
            [0.092, 0.099],
            LEVEL,
            BuildingMat::Iron,
            WHITE,
        );
    }
}

/// The outside of a plank door whose leaf's face lies at `d`: planks with
/// dark joints, straps with nails, a plate and a handle.
pub(super) fn plank_door(o: &mut Out, w: &Run, s: V2, t: V2, d: f64, m: BuildingMat, c: Rgb) {
    let wide = s[1] - s[0];
    let k = key(w.p(s[0], t[0], d));
    let n = (wide / 0.2).round().clamp(2.0, 9.0) as usize;
    let step = wide / n as f64;
    for i in 0..n {
        slab(
            o,
            w,
            [
                s[0] + step * i as f64 + 0.004,
                s[0] + step * (i + 1) as f64 - 0.004,
            ],
            t,
            [d, d + 0.016],
            [false; 4],
            m,
            shade_rgb(c, 0.92 + 0.1 * wobble(i as u32, k)),
        );
    }
    let iron = BuildingMat::Iron;
    let tall = t[1] - t[0];
    for f in [0.14, 0.8] {
        let y = t[0] + tall * f;
        slab(
            o,
            w,
            [s[0] + 0.02, s[1] - 0.12],
            [y - 0.03, y + 0.03],
            [d + 0.016, d + 0.026],
            [false, true, true, true],
            iron,
            WHITE,
        );
        for j in 0..n {
            let x = s[0] + step * (j as f64 + 0.5);
            if x < s[1] - 0.16 {
                let r = 0.013;
                slab(
                    o,
                    w,
                    [x - r, x + r],
                    [y - r, y + r],
                    [d + 0.026, d + 0.036],
                    ALL,
                    iron,
                    WHITE,
                );
            }
        }
    }
    let (x, y) = (s[1] - 0.13, t[0] + tall * 0.46);
    slab(
        o,
        w,
        [x - 0.03, x + 0.03],
        [y - 0.1, y + 0.1],
        [d + 0.016, d + 0.024],
        ALL,
        iron,
        WHITE,
    );
    o.tube(
        w.p(x, y - 0.07, d + 0.055),
        w.p(x, y + 0.07, d + 0.055),
        0.011,
        5,
        0.0,
        k,
        iron,
        WHITE,
    );
    for e in [-0.07, 0.07] {
        slab(
            o,
            w,
            [x - 0.009, x + 0.009],
            [y + e - 0.009, y + e + 0.009],
            [d + 0.024, d + 0.058],
            ALL,
            iron,
            WHITE,
        );
    }
}

/// Where the render has come off a bare plastered wall: a ragged stretch or
/// two along its foot, where the wet gets into it, and on some walls one
/// more higher up. Few and large: many small ones read as holes. `s` and `t`
/// span the wall, `opens` are its openings, `foot` says it stands on the
/// ground.
pub(super) fn lost_plaster(
    o: &mut Out,
    w: &Run,
    s: V2,
    t: V2,
    opens: &[[V2; 2]],
    foot: bool,
    c: Rgb,
) {
    let (wide, tall) = (s[1] - s[0], t[1] - t[0]);
    let seed = key(w.p(s[0], t[0], 0.0)) ^ 0x9d1a;
    let mut lost: Vec<[V2; 2]> = Vec::new();
    for i in 0..3 {
        let roll = |k: u32| wobble(i * 23 + k, seed) * 0.5 + 0.5;
        let low = i < 2;
        if low && !foot || roll(0) < if low { 0.35 } else { 0.72 } {
            continue;
        }
        let r = if low {
            [0.55 + 0.75 * roll(1), 0.4 + 0.45 * roll(2)]
        } else {
            [0.45 + 0.35 * roll(1), 0.35 + 0.3 * roll(2)]
        };
        if wide < 2.0 * r[0] + 0.3 || tall < 2.2 * r[1] + 0.1 {
            continue;
        }
        let at = [
            s[0] + 0.1 + r[0] + (wide - 0.2 - 2.0 * r[0]) * roll(3),
            if low {
                t[0] + 0.02
            } else {
                t[0] + r[1] * 1.1 + 0.02 + (tall - 2.2 * r[1] - 0.04) * roll(4)
            },
        ];
        let near = |q: &[V2; 2]| {
            at[0] + r[0] > q[0][0] - 0.75
                && at[0] - r[0] < q[0][1] + 0.75
                && at[1] + r[1] > q[1][0] - 0.35
                && at[1] - r[1] < q[1][1] + 0.3
        };
        let over = |q: &[V2; 2]| (0..2).all(|k| (at[k] - q[0][k]).abs() < (r[k] + q[1][k]) * 1.12);
        if opens.iter().any(near) || lost.iter().any(over) {
            continue;
        }
        lost.push([at, r]);
        // Round the patch, or over the half of it that stands on the foot.
        const POINTS: usize = 22;
        let turn = std::f64::consts::PI * if low { 1.0 } else { 2.0 };
        let rim = |k: usize, grow: f64| -> V2 {
            let k = if low { k } else { k % POINTS };
            let a = k as f64 / POINTS as f64 * turn;
            // Large bays and small chips.
            let bay = |n: usize| wobble((k / n) as u32 * 7 + i, seed ^ 0x33 ^ n as u32);
            let part = (k % 4) as f64 / 4.0;
            let next = wobble(
                ((k / 4 + 1) % if low { 99 } else { POINTS.div_ceil(4) }) as u32 * 7 + i,
                seed ^ 0x37,
            );
            let wave = bay(4) * (1.0 - part) + next * part;
            let ragged = 0.76 + 0.15 * wave + 0.08 * bay(1) + grow;
            [
                at[0] + a.cos() * r[0] * ragged,
                at[1] + a.sin() * r[1] * ragged,
            ]
        };
        // The stones keep some of the wash and its lime.
        let stone = [0, 1, 2].map(|k| ((c[k] as u32 + [172, 164, 150][k]) / 2) as u8);
        let stone = shade_rgb(stone, 0.95 + 0.1 * roll(6));
        for k in 0..POINTS {
            let (p, q) = (rim(k, 0.0), rim(k + 1, 0.0));
            o.tri(
                [at, p, q].map(|v| w.p(v[0], v[1], 0.015)),
                w.n(),
                [at, p, q],
                BuildingMat::Rubble,
                stone,
            );
            // The broken edge of the render, turned up a little to the light.
            let (p1, q1) = (rim(k, 0.05), rim(k + 1, 0.05));
            let under = p[1] + q[1] < 2.0 * at[1];
            o.quad(
                [
                    w.p(p[0], p[1], 0.015),
                    w.p(q[0], q[1], 0.015),
                    w.p(q1[0], q1[1], 0.001),
                    w.p(p1[0], p1[1], 0.001),
                ],
                w.n(),
                [p, q, q1, p1],
                BuildingMat::Plaster,
                shade_rgb(c, if under { 1.04 } else { 0.72 }),
            );
        }
    }
}

/// A shop open to the street under an arch of the front wall (its face at
/// `b`, outward along -b): a panelled counter with goods on it, and shelves
/// of them against the dark `back` of the vault.
pub(super) fn shop_bay(o: &mut Out, [a0, a1]: V2, [y0, spring]: V2, [b, back]: V2, c: Rgb) {
    const HIGH: f64 = 0.92;
    const TOP: f64 = 0.05;
    let seed = key([a0, y0, b]);
    let oak = BuildingMat::Oak;
    let q = Rect {
        a0: a0 + 0.05,
        a1: a1 - 0.05,
        b0: b + 0.14,
        b1: b + 0.42,
    };
    wares::counter_body(o, q, [y0, y0 + HIGH], seed, c);
    o.cube(
        a0 + 0.045,
        a1 - 0.045,
        y0 + HIGH,
        y0 + HIGH + TOP,
        b + 0.09,
        b + 0.46,
        oak,
        shade_rgb(c, 1.12),
        false,
    );
    let mid = (a0 + a1) / 2.0;
    let goods = |o: &mut Out, from: f64, y: f64, deep: f64, tall: f64, k: u32| {
        let at = |t: f64| [mid + t, from + deep / 2.0];
        let len = a1 - a0 - 0.24;
        wares::on_shelf(
            o,
            &at,
            true,
            len,
            y,
            deep,
            tall,
            seed ^ k.wrapping_mul(0x51c7),
        );
    };
    goods(o, b + 0.12, y0 + HIGH + TOP, 0.3, 0.45, 1);
    for (k, y) in [1.42, 1.86].into_iter().enumerate() {
        let y = y0 + y;
        if y + 0.4 > spring + 0.5 {
            break;
        }
        o.cube(
            a0 + 0.045,
            a1 - 0.045,
            y - 0.03,
            y,
            back - 0.285,
            back - 0.008,
            oak,
            c,
            false,
        );
        // (Clear of the back: along a curved street it is a chord of the bend.)
        goods(o, back - 0.275, y, 0.2, 0.38, k as u32 + 2);
    }
}

/// The front of an arch's shop when its house can be walked into: boards up
/// to the sill under a plank, in the wall's own thickness (the room and its
/// window are behind them).
pub(super) fn shop_sill(o: &mut Out, [a0, a1]: V2, y0: f64, b: f64, c: Rgb) {
    const HIGH: f64 = 0.9;
    let q = Rect {
        a0: a0 + 0.05,
        a1: a1 - 0.05,
        b0: b + 0.04,
        b1: b + 0.13,
    };
    wares::counter_body(o, q, [y0, y0 + HIGH], key([a0, y0, b]), c);
    o.cube(
        a0 + 0.045,
        a1 - 0.045,
        y0 + HIGH,
        y0 + HIGH + 0.05,
        b + 0.008,
        b + 0.145,
        BuildingMat::Oak,
        shade_rgb(c, 1.12),
        false,
    );
}
