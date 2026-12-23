//! Things people keep and use indoors and at market, as their makers shape
//! them: thrown pots, tied sacks, folded cloth, books, caskets, bottles, boards laid into
//! floors, counters and round table tops. Curved ones are drawn as nets
//! ([`Out::net`]), so they cost few vertices.

use super::building::{greenery, shade_rgb, wobble, BuildingMat, Out, Rgb, V3};
use super::interior::{lathe, metal, planks, Rect, BREAD, CLAY, DARK, IRON, LINEN, TIMBER};
use std::f64::consts::{PI, TAU};

/// Leather, dyed and plain.
const LEATHER: [Rgb; 4] = [[112, 62, 40], [84, 48, 36], [64, 78, 58], [120, 92, 60]];
/// Cloth: madder, woad, weld, undyed, walnut.
const CLOTH: [Rgb; 5] = [
    [148, 66, 50],
    [74, 94, 128],
    [190, 156, 84],
    [206, 194, 166],
    [112, 88, 66],
];
/// Pots: red clay, buff, brown salt glaze, grey stoneware, green glaze.
const POTS: [Rgb; 5] = [
    CLAY,
    [196, 164, 120],
    [104, 70, 48],
    [142, 138, 128],
    [104, 118, 78],
];
const GLASS: [Rgb; 3] = [[58, 76, 52], [82, 62, 36], [64, 84, 88]];

/// One of `list` by a number in -1..1.
fn pick(list: &[Rgb], w: f64) -> Rgb {
    let i = ((w + 1.0) * 0.5 * list.len() as f64) as usize;
    list[i.min(list.len() - 1)]
}

/// A thrown or turned vessel at (a, b) standing on `y`: rings of (radius,
/// height), smooth from foot to lip; open at the top (`mouth`: the dark
/// inside a finger below the lip) or closed by its last ring.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn thrown(
    o: &mut Out,
    [a, y, b]: V3,
    rings: &[(f64, f64)],
    sides: usize,
    mouth: bool,
    m: BuildingMat,
    c: Rgb,
) {
    let n = rings.len();
    let row = |i: usize| -> Vec<(V3, V3, [f64; 2])> {
        let (r, h) = rings[i];
        let (p, q) = (rings[i.saturating_sub(1)], rings[(i + 1).min(n - 1)]);
        let lean = (p.0 - q.0).atan2(q.1 - p.1);
        let (ny, nr) = (lean.sin(), lean.cos());
        (0..=sides)
            .map(|k| {
                let t = k as f64 / sides as f64 * TAU;
                (
                    [a + t.cos() * r, y + h, b + t.sin() * r],
                    [t.cos() * nr, ny, t.sin() * nr],
                    [t * r.max(0.03), h],
                )
            })
            .collect()
    };
    o.net(&(0..n).map(row).collect::<Vec<_>>(), m, c);
    if mouth {
        let (r, h) = rings[n - 1];
        disc(
            o,
            [a, y + h - 0.02, b],
            r * 0.96,
            sides,
            m,
            shade_rgb(c, 0.3),
        );
    }
}

/// A flat disc looking up.
#[cfg_attr(test, track_caller)]
fn disc(o: &mut Out, [a, y, b]: V3, r: f64, sides: usize, m: BuildingMat, c: Rgb) {
    let up = [0.0, 1.0, 0.0];
    let ring = |r: f64| -> Vec<(V3, V3, [f64; 2])> {
        (0..=sides)
            .map(|k| {
                let t = k as f64 / sides as f64 * TAU;
                let (x, z) = (t.cos() * r, t.sin() * r);
                ([a + x, y, b + z], up, [x, z])
            })
            .collect()
    };
    o.net(&[ring(r), ring(0.0)], m, c);
}

/// Something soft with rounded corners round `at`, `half` its half sides: a
/// pillow, folded cloth, a loaf, a cheese. `square` 0 is an egg, 1 a box.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn soft(
    o: &mut Out,
    at: V3,
    half: V3,
    square: f64,
    lumps: f64,
    seed: u32,
    m: BuildingMat,
    c: Rgb,
) {
    let e = 1.0 - 0.8 * square;
    let bend = |v: f64| v.signum() * v.abs().powf(e);
    let (rings, segs) = (6usize, 12usize);
    let rows: Vec<Vec<(V3, V3, [f64; 2])>> = (0..=rings)
        .map(|i| {
            let la = PI * (i as f64 / rings as f64) - PI / 2.0;
            (0..=segs)
                .map(|k| {
                    let lo = TAU * k as f64 / segs as f64;
                    let u = [
                        bend(la.cos()) * bend(lo.cos()),
                        bend(la.sin()),
                        bend(la.cos()) * bend(lo.sin()),
                    ];
                    let g = 1.0 + lumps * wobble((i * segs + k % segs) as u32, seed);
                    let p = [0, 1, 2].map(|q| at[q] + u[q] * half[q] * g);
                    // Softer than the true normal: cloth has no edges.
                    let n = [
                        la.cos() * lo.cos() / half[0],
                        la.sin() / half[1],
                        la.cos() * lo.sin() / half[2],
                    ];
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    (p, n.map(|v| v / l), [p[0] + p[2], p[1] + p[2] * 0.3])
                })
                .collect()
        })
        .collect();
    o.net(&rows, m, c);
}

/// A full sack slumped on the floor (or a shelf): bulging at the bottom,
/// creased up to a neck tied with cord, its mouth a ruffle above.
#[cfg_attr(test, track_caller)]
pub(super) fn sack(o: &mut Out, [a, y, b]: V3, r: f64, h: f64, seed: u32) {
    let own = seed ^ (a * 53.0) as i32 as u32 ^ ((b * 41.0) as i32 as u32) << 7;
    let c = shade_rgb([176, 150, 112], 0.92 + 0.1 * wobble(5, own));
    let (lean, way) = (0.12 * r * (1.0 + wobble(6, own)), wobble(7, own) * PI);
    let segs = 14;
    let folds = 5.0 + (wobble(8, own) + 1.0) * 1.5;
    // (radius, height, how deep the folds are)
    let shape = [
        (0.0, 0.0, 0.0),
        (0.86, 0.0, 0.02),
        (0.99, 0.1, 0.03),
        (1.0, 0.27, 0.03),
        (0.93, 0.46, 0.05),
        (0.74, 0.64, 0.1),
        (0.42, 0.79, 0.2),
        (0.17, 0.86, 0.22),
        (0.16, 0.88, 0.2),
        (0.3, 0.94, 0.3),
        (0.38, 1.0, 0.35),
    ];
    let point = |i: usize, k: usize| -> V3 {
        let (rr, hh, fold) = shape[i];
        let t = (k % segs) as f64 / segs as f64 * TAU;
        let crease = 1.0 + fold * (t * folds.round() + wobble(9, own) * 3.0).sin();
        // A sack is wider than deep, and no side bulges like another.
        let bulge = 1.0 + 0.06 * wobble((k % segs) as u32 * 3 + i as u32 / 3, own);
        let q = rr * r * crease * bulge;
        let s = hh * hh * lean;
        let ruffle = if i + 1 == shape.len() {
            0.03 * r / 0.25 * wobble(60 + (k % segs) as u32, own)
        } else {
            0.0
        };
        [
            a + t.cos() * q + way.cos() * s,
            y + hh * h + ruffle,
            b + t.sin() * q * 0.86 + way.sin() * s,
        ]
    };
    let n = shape.len();
    let sub = |p: V3, q: V3| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    let rows: Vec<Vec<(V3, V3, [f64; 2])>> = (0..n)
        .map(|i| {
            (0..=segs)
                .map(|k| {
                    let du = sub(point(i, k + 1), point(i, k + segs - 1));
                    let dv = sub(point((i + 1).min(n - 1), k), point(i.saturating_sub(1), k));
                    let q = [
                        dv[1] * du[2] - dv[2] * du[1],
                        dv[2] * du[0] - dv[0] * du[2],
                        dv[0] * du[1] - dv[1] * du[0],
                    ];
                    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                    let nn = if l < 1e-9 {
                        [0.0, -1.0, 0.0]
                    } else {
                        q.map(|v| v / l)
                    };
                    let u = k as f64 / segs as f64 * TAU * r;
                    (point(i, k), nn, [u, shape[i].1 * h])
                })
                .collect()
        })
        .collect();
    o.net(&rows, BuildingMat::Cloth, c);
    // The dark of its mouth, and the cord.
    let top = [a + way.cos() * lean, y + h * 0.975, b + way.sin() * lean];
    disc(o, top, r * 0.27, 8, BuildingMat::Cloth, shade_rgb(c, 0.35));
    let s = 0.87 * 0.87 * lean;
    thrown(
        o,
        [a + way.cos() * s, y + h * 0.845, b + way.sin() * s],
        &[(0.17 * r, 0.0), (0.235 * r, 0.012), (0.17 * r, 0.03)],
        8,
        false,
        BuildingMat::Thatch,
        [150, 120, 80],
    );
}

/// A round wicker basket, open, `r` at its rim and `h` high: a flared woven
/// body, a thick plaited rim and an ear on each side. Fill it to a finger
/// below the rim.
#[cfg_attr(test, track_caller)]
pub(super) fn basket(o: &mut Out, at: V3, r: f64, h: f64, seed: u32) {
    let c = shade_rgb([224, 192, 136], 0.92 + 0.1 * wobble(3, seed));
    let rings = [
        (r * 0.74, 0.0),
        (r * 0.84, h * 0.3),
        (r * 0.93, h * 0.84),
        // The plait on top, standing out on both sides.
        (r * 1.0, h * 0.86),
        (r * 1.03, h * 0.95),
        (r * 0.98, h * 1.04),
        (r * 0.91, h * 0.98),
        (r * 0.88, h * 0.7),
        // Straw under what it holds.
        (0.0, h * 0.66),
    ];
    thrown(o, at, &rings, 14, false, BuildingMat::Wicker, c);
    let turn = wobble(4, seed) * PI;
    for s in [turn, turn + PI] {
        let (p, q) = ((r * 0.99, h * 1.0), (r * 0.9, h * 0.62));
        handle(
            o,
            at,
            s,
            p,
            q,
            r * 0.2,
            0.011,
            BuildingMat::Wicker,
            shade_rgb(c, 0.85),
        );
    }
}

/// What a stall sells by the basket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Produce {
    Apple,
    Onion,
    Cabbage,
    Turnip,
    Carrot,
    Plum,
    Pear,
}

impl Produce {
    pub const ALL: [Produce; 7] = [
        Produce::Apple,
        Produce::Onion,
        Produce::Cabbage,
        Produce::Turnip,
        Produce::Carrot,
        Produce::Plum,
        Produce::Pear,
    ];

    /// Its radius (m) and how many fill a basket.
    pub fn size(self) -> (f64, usize) {
        match self {
            Produce::Apple => (0.038, 22),
            Produce::Onion => (0.042, 18),
            Produce::Cabbage => (0.085, 4),
            Produce::Turnip => (0.05, 12),
            Produce::Carrot => (0.03, 26),
            Produce::Plum => (0.034, 24),
            Produce::Pear => (0.045, 16),
        }
    }

    /// Its colour, its outline from foot to top (radius, height), what
    /// stands on top (reach, width, colour) and how far it lies over
    /// (radians), measured in radii.
    #[allow(clippy::type_complexity)]
    fn form(
        self,
    ) -> (
        Rgb,
        &'static [(f64, f64)],
        Option<(f64, f64, Rgb)>,
        [f64; 2],
    ) {
        const STALK: Rgb = [92, 66, 40];
        const GREEN: Rgb = [104, 140, 62];
        match self {
            Produce::Apple => (
                [186, 44, 34],
                &[
                    (0.0, -0.72),
                    (0.6, -0.84),
                    (1.0, -0.1),
                    (0.82, 0.6),
                    (0.4, 0.84),
                    (0.0, 0.6),
                ],
                Some((1.15, 0.07, STALK)),
                [0.0, 1.0],
            ),
            Produce::Onion => (
                [206, 146, 70],
                &[
                    (0.0, -0.8),
                    (0.66, -0.66),
                    (1.0, 0.0),
                    (0.72, 0.55),
                    (0.22, 0.86),
                    (0.07, 1.3),
                ],
                None,
                [0.0, 1.3],
            ),
            Produce::Cabbage => ([126, 156, 92], &[], None, [0.0, 0.0]),
            Produce::Turnip => (
                [228, 212, 204],
                &[
                    (0.0, -1.5),
                    (0.16, -0.95),
                    (0.86, -0.35),
                    (1.0, 0.15),
                    (0.62, 0.62),
                    (0.0, 0.66),
                ],
                Some((1.15, 0.2, GREEN)),
                [0.3, 1.5],
            ),
            Produce::Carrot => (
                [222, 112, 34],
                &[
                    (0.0, -3.4),
                    (0.36, -2.0),
                    (0.68, -0.6),
                    (0.84, 0.3),
                    (0.56, 0.66),
                    (0.0, 0.6),
                ],
                Some((1.1, 0.24, GREEN)),
                [1.25, 1.65],
            ),
            Produce::Plum => (
                [112, 54, 96],
                &[
                    (0.0, -1.1),
                    (0.62, -0.85),
                    (0.95, 0.0),
                    (0.66, 0.8),
                    (0.0, 1.02),
                ],
                None,
                [0.3, 1.6],
            ),
            Produce::Pear => (
                [204, 184, 84],
                &[
                    (0.0, -0.86),
                    (0.7, -0.8),
                    (1.0, -0.2),
                    (0.72, 0.5),
                    (0.4, 1.05),
                    (0.0, 1.3),
                ],
                Some((1.75, 0.07, STALK)),
                [0.3, 1.5],
            ),
        }
    }
}

/// One apple, onion or other [`Produce`] of radius `size`, its middle at
/// `at`, lying as it fell.
#[cfg_attr(test, track_caller)]
pub(super) fn produce(o: &mut Out, at: V3, what: Produce, size: f64, seed: u32) {
    let w = |k: u32| wobble(k, seed);
    let size = size * (1.0 + 0.1 * w(1));
    if what == Produce::Cabbage {
        greenery::cabbage_head(o, at, size, seed);
        return;
    }
    let (c, outline, top, [lie0, lie1]) = what.form();
    let c = shade_rgb(c, 1.0 + 0.14 * w(2));
    let lie = lie0 + (lie1 - lie0) * (w(3) + 1.0) / 2.0;
    let way = PI * w(4);
    // Its own axes: up along the outline, two across.
    let up = [lie.sin() * way.cos(), lie.cos(), lie.sin() * way.sin()];
    let e1 = [-way.sin(), 0.0, way.cos()];
    let e2 = [
        up[1] * e1[2] - up[2] * e1[1],
        up[2] * e1[0] - up[0] * e1[2],
        up[0] * e1[1] - up[1] * e1[0],
    ];
    let mut turned = |outline: &[(f64, f64)], sides: usize, c: Rgb| {
        let n = outline.len();
        let rows: Vec<Vec<(V3, V3, [f64; 2])>> = (0..n)
            .map(|i| {
                let (r, h) = outline[i];
                let (p, q) = (outline[i.saturating_sub(1)], outline[(i + 1).min(n - 1)]);
                let lean = (p.0 - q.0).atan2(q.1 - p.1);
                let (nu, nr) = (lean.sin(), lean.cos());
                (0..=sides)
                    .map(|k| {
                        let t = k as f64 / sides as f64 * TAU;
                        let (x, z) = (t.cos(), t.sin());
                        let on = |r: f64, h: f64| -> V3 {
                            std::array::from_fn(|j| (e1[j] * x + e2[j] * z) * r + up[j] * h)
                        };
                        let p = on(r * size, h * size);
                        let p = std::array::from_fn(|j| at[j] + p[j]);
                        (p, on(nr, nu), [t * size, h * size])
                    })
                    .collect()
            })
            .collect();
        o.net(&rows, BuildingMat::Plaster, c);
    };
    turned(outline, 7, c);
    if let Some((reach, wide, c)) = top {
        turned(
            &[(wide, reach * 0.4), (wide * 0.8, reach), (0.0, reach)],
            3,
            c,
        );
    }
}

/// A piece of washing pegged to the line by its two upper corners at
/// (`a`, `y`, `b` ± `w`), `h` long: it sags between the pegs, falls in folds
/// and stirs a little. A shirt has its sleeves hanging.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn washing(
    o: &mut Out,
    a: f64,
    y: f64,
    b: f64,
    w: f64,
    h: f64,
    shirt: bool,
    seed: u32,
    c: Rgb,
) {
    let f = |k: u32| wobble(k, seed);
    let (phase, waves) = (PI * f(1), 6.0 + 2.5 * f(2));
    let blow = 0.05 * f(3);
    // `s` -1..1 across, `t` 0..1 down.
    let fall = |s: f64, t: f64| {
        let fold = (s * waves + phase).sin() * 0.7 + (s * waves * 1.9 - phase + t).sin() * 0.3;
        a + fold * (0.008 + 0.03 * t) + blow * t * t
    };
    let mut hang = |mid: [f64; 2], half: [f64; 2], from: f64, len: f64| {
        let (nb, nh) = (10usize, 5usize);
        let p = |s: f64, t: f64| -> V3 {
            let wide = half[0] + (half[1] - half[0]) * t;
            let z = mid[0] + (mid[1] - mid[0]) * t + s * wide;
            let sag = 0.035 * half[0] / w * (1.0 - s * s) * (1.0 - 0.6 * t);
            let hem = 0.018 * half[1] / w * t * (s * 5.0 + phase).sin();
            [fall((z - b) / w, t), y - from - sag - (len + hem) * t, z]
        };
        for side in [1.0, -1.0] {
            let rows: Vec<Vec<(V3, V3, [f64; 2])>> = (0..=nh)
                .map(|i| {
                    let t = i as f64 / nh as f64;
                    (0..=nb)
                        .map(|k| {
                            let s = k as f64 / nb as f64 * 2.0 - 1.0;
                            let e = 0.02;
                            let slope = (p(s + e, t)[0] - p(s - e, t)[0])
                                / (p(s + e, t)[2] - p(s - e, t)[2]);
                            let l = side * (1.0 + slope * slope).sqrt();
                            let q = p(s, t);
                            (q, [1.0 / l, 0.0, -slope / l], [q[2], q[1]])
                        })
                        .collect()
                })
                .collect();
            o.net(&rows, BuildingMat::Cloth, c);
        }
    };
    if shirt {
        hang([b, b], [w * 0.62, w * 0.68], 0.0, h);
        for s in [-1.0, 1.0] {
            // From the shoulder outwards and down, a hand short of the hem.
            hang(
                [b + s * w * 0.68, b + s * w * 0.86],
                [w * 0.07, w * 0.14],
                0.012,
                h * 0.72,
            );
        }
    } else {
        hang([b, b], [w, w * 0.97], 0.0, h);
    }
    let hold = if shirt { w * 0.55 } else { w * 0.94 };
    for s in [-1.0, 1.0] {
        let z = b + s * hold;
        o.cube(
            a - 0.02,
            a + 0.02,
            y - 0.045,
            y + 0.035,
            z - 0.007,
            z + 0.007,
            BuildingMat::Oak,
            [206, 178, 136],
            false,
        );
    }
}

/// A handle in the plane through the vessel's axis and `turn`: from
/// (radius, height) `p` out to `reach` and back in at `q`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn handle(
    o: &mut Out,
    [a, y, b]: V3,
    turn: f64,
    p: (f64, f64),
    q: (f64, f64),
    reach: f64,
    thick: f64,
    m: BuildingMat,
    c: Rgb,
) {
    let (cs, sn) = (turn.cos(), turn.sin());
    let at = |r: f64, h: f64| [a + cs * r, y + h, b + sn * r];
    let steps = 5;
    // Round the bow; four corners across it.
    let rows: Vec<Vec<(V3, V3, [f64; 2])>> = (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            let out = (t * PI).sin();
            let r = p.0 + (q.0 - p.0) * t + reach * out;
            let h = p.1 + (q.1 - p.1) * t;
            // Along the radius and across it.
            let (nr, nh) = (out, -(t * PI).cos() * (q.1 - p.1).signum());
            let l = nr.hypot(nh).max(1e-6);
            let (nr, nh) = (nr / l, nh / l);
            (0..=4)
                .map(|k| {
                    let f = k as f64 / 4.0 * TAU;
                    let (u, v) = (f.cos(), f.sin());
                    let e = at(r + nr * u * thick, h + nh * u * thick);
                    (
                        [e[0] - sn * v * thick, e[1], e[2] + cs * v * thick],
                        [cs * nr * u - sn * v, nh * u, sn * nr * u + cs * v],
                        [t * 0.1, k as f64 * thick],
                    )
                })
                .collect()
        })
        .collect();
    o.net(&rows, m, c);
}

/// A round table's or stool's top over (a, b): planks cut to a circle, each
/// its own tone, with a worn rim; `y0..y1` is its thickness.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn round_top(
    o: &mut Out,
    [a, b]: [f64; 2],
    r: f64,
    [y0, y1]: [f64; 2],
    boards: usize,
    seed: u32,
    c: Rgb,
) {
    let oak = BuildingMat::Oak;
    let rim = r - 0.012;
    lathe(
        o,
        a,
        b,
        y0,
        &[
            (r * 0.9, 0.0),
            (r, 0.014),
            (r, y1 - y0 - 0.012),
            (rim, y1 - y0 - 0.0005),
        ],
        22,
        oak,
        shade_rgb(c, 0.8),
    );
    let up = [0.0, 1.0, 0.0];
    let wide = 2.0 * rim / boards as f64;
    let half = |z: f64| (rim * rim - z * z).max(0.0).sqrt();
    for i in 0..boards {
        let (z0, z1) = (-rim + wide * i as f64, -rim + wide * (i + 1) as f64);
        let tone = 0.94 + 0.14 * wobble(i as u32, seed ^ 0x70b);
        let from = [
            wobble(i as u32, seed) * 3.0,
            wobble(i as u32 + 9, seed) * 3.0,
        ];
        // Three strips follow the curve of the ends; the last is the joint.
        let cuts = [z0, z0 + wide * 0.35, z0 + wide * 0.7, z1 - 0.005, z1];
        for (k, z) in cuts.windows(2).enumerate() {
            let (h0, h1) = (half(z[0]), half(z[1]));
            let p = [[-h0, z[0]], [h0, z[0]], [h1, z[1]], [-h1, z[1]]];
            let tint = if k == 3 && i + 1 < boards { 0.3 } else { tone };
            o.quad(
                p.map(|q| [a + q[0], y1, b + q[1]]),
                up,
                p.map(|q| [from[0] + q[0], from[1] + q[1]]),
                oak,
                shade_rgb(c, tint),
            );
        }
    }
}

/// Boards over `q` at height `y`, seen from above (a floor) or below (a
/// ceiling): rows along the room, cut to lengths, every board its own tone
/// and its own piece of the grain, dark joints between. The rows are counted
/// from the frame's middle, so the pieces round a stairwell line up.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn boards(o: &mut Out, q: Rect, along: bool, y: f64, up: bool, c: Rgb, seed: u32) {
    const JOINT: f64 = 0.007;
    let wide = if up { 0.24 } else { 0.3 };
    let (l0, l1, s0, s1) = if along {
        (q.a0, q.a1, q.b0, q.b1)
    } else {
        (q.b0, q.b1, q.a0, q.a1)
    };
    let n = [0.0, if up { 1.0 } else { -1.0 }, 0.0];
    let oak = BuildingMat::Oak;
    let put = |o: &mut Out, l: [f64; 2], s: [f64; 2], from: [f64; 2], c: Rgb| {
        if l[1] - l[0] < 1e-4 || s[1] - s[0] < 1e-4 {
            return;
        }
        let p = [[l[0], s[0]], [l[1], s[0]], [l[1], s[1]], [l[0], s[1]]];
        o.quad(
            p.map(|p| {
                if along {
                    [p[0], y, p[1]]
                } else {
                    [p[1], y, p[0]]
                }
            }),
            n,
            p.map(|p| [from[0] + p[0], from[1] + p[1]]),
            oak,
            c,
        );
    };
    let mut row = (s0 / wide).floor() as i32;
    while (row as f64) * wide < s1 {
        let (b0, b1) = (row as f64 * wide, (row + 1) as f64 * wide);
        let key = seed ^ (row as u32).wrapping_mul(0x9e37_79b9);
        let (r0, r1) = (b0.max(s0), (b1 - JOINT).min(s1));
        put(
            o,
            [l0, l1],
            [r1.max(s0), b1.min(s1)],
            [0.0; 2],
            shade_rgb(c, 0.22),
        );
        // Lengths of 2.2 to 4.4 m, from a start of the row's own.
        let mut at = -40.0 + 2.0 * wobble(1, key);
        let mut i = 0u32;
        while at < l1 {
            let end = at + 3.3 + 1.1 * wobble(10 + i, key);
            let tone = 1.0 + 0.16 * wobble(200 + i, key);
            let from = [wobble(400 + i, key) * 4.0, wobble(600 + i, key) * 4.0];
            let (e0, e1) = (at.max(l0), (end - 0.004).min(l1));
            // Short enough for the light and the grime, which are by the corner.
            let parts = ((e1 - e0) / 1.4).ceil().max(1.0) as usize;
            if e1 > e0 {
                for k in 0..parts {
                    let f = |k: usize| e0 + (e1 - e0) * k as f64 / parts as f64;
                    put(o, [f(k), f(k + 1)], [r0, r1], from, shade_rgb(c, tone));
                }
                put(o, [e1, end.min(l1)], [r0, r1], [0.0; 2], shade_rgb(c, 0.22));
            }
            at = end;
            i += 1;
        }
        row += 1;
    }
}

/// A counter's body: upright boards all round between a plinth and a rail,
/// under the slab laid on top.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn counter_body(o: &mut Out, q: Rect, [y0, y1]: [f64; 2], seed: u32, c: Rgb) {
    let oak = BuildingMat::Oak;
    let t = 0.022;
    let cube = |o: &mut Out, a: [f64; 2], y: [f64; 2], b: [f64; 2], c: Rgb| {
        o.cube(a[0], a[1], y[0], y[1], b[0], b[1], oak, c, false);
    };
    cube(
        o,
        [q.a0 + t, q.a1 - t],
        [y0, y1],
        [q.b0 + t, q.b1 - t],
        shade_rgb(c, 0.4),
    );
    let run = |o: &mut Out, along: bool, from: f64, to: f64, side: [f64; 2]| {
        let n = ((to - from) / 0.19).round().max(1.0) as usize;
        let step = (to - from) / n as f64;
        for i in 0..n {
            let l = [
                from + step * i as f64 + 0.004,
                from + step * (i + 1) as f64 - 0.004,
            ];
            let tone = 1.02 + 0.16 * wobble(i as u32, seed ^ side[0].to_bits() as u32);
            let y = [y0 + 0.02, y1 - 0.02];
            if along {
                cube(o, l, y, side, shade_rgb(c, tone));
            } else {
                cube(o, side, y, l, shade_rgb(c, tone));
            }
        }
    };
    run(o, true, q.a0, q.a1, [q.b0, q.b0 + t]);
    run(o, true, q.a0, q.a1, [q.b1 - t, q.b1]);
    run(o, false, q.b0 + t, q.b1 - t, [q.a0, q.a0 + t]);
    run(o, false, q.b0 + t, q.b1 - t, [q.a1 - t, q.a1]);
    // A plinth and a rail, a finger proud of the boards.
    for (low, high, e) in [(y0, y0 + 0.11, 0.018), (y1 - 0.1, y1 - 0.004, 0.014)] {
        cube(
            o,
            [q.a0 - e, q.a1 + e],
            [low, high],
            [q.b0 - e, q.b1 + e],
            shade_rgb(c, 0.86),
        );
    }
}

/// A plank chest: boards all round, a lid of planks, iron bands and a lock.
#[cfg_attr(test, track_caller)]
pub(super) fn chest(o: &mut Out, q: Rect, h: f64, lid: bool, seed: u32) {
    let c = shade_rgb(TIMBER, 1.0 + 0.1 * wobble(3, seed));
    let oak = BuildingMat::Oak;
    let rows = 3;
    let body = if lid { h - 0.05 } else { h };
    for i in 0..rows {
        // Each course of boards a little in or out of the next.
        let e = 0.004 * wobble(20 + i as u32, seed).abs() + if i % 2 == 0 { 0.0 } else { 0.005 };
        let (y0, y1) = (
            0.03 + (body - 0.03) * i as f64 / rows as f64,
            0.03 + (body - 0.03) * (i + 1) as f64 / rows as f64 - 0.004,
        );
        o.cube(
            q.a0 + e,
            q.a1 - e,
            y0,
            y1,
            q.b0 + e,
            q.b1 - e,
            oak,
            shade_rgb(c, 0.95 + 0.12 * wobble(30 + i as u32, seed)),
            false,
        );
    }
    let along = q.a1 - q.a0 >= q.b1 - q.b0;
    if lid {
        planks(
            o,
            q.a0 - 0.015,
            q.a1 + 0.015,
            h - 0.05,
            h,
            q.b0 - 0.015,
            q.b1 + 0.015,
            seed,
            c,
        );
    }
    let (iron, tint) = metal(IRON);
    let (l0, l1) = if along { (q.a0, q.a1) } else { (q.b0, q.b1) };
    for f in [0.16, 0.84] {
        let l = l0 + (l1 - l0) * f;
        let (w, e) = (0.02, 0.009);
        let top = if lid { h + 0.007 } else { h - 0.02 };
        let e = if lid { e + 0.015 } else { e };
        if along {
            o.cube(
                l - w,
                l + w,
                0.025,
                top,
                q.b0 - e,
                q.b1 + e,
                iron,
                tint,
                false,
            );
        } else {
            o.cube(
                q.a0 - e,
                q.a1 + e,
                0.025,
                top,
                l - w,
                l + w,
                iron,
                tint,
                false,
            );
        }
    }
}

/// What stands on one board of a shelf, along it (`t`, metres from the
/// shelf's middle) from one end to the other: `at` gives a place on the
/// board, `deep` its depth, `tall` the room over it.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn on_shelf(
    o: &mut Out,
    at: &dyn Fn(f64) -> [f64; 2],
    along: bool,
    len: f64,
    y: f64,
    deep: f64,
    tall: f64,
    seed: u32,
) {
    let clay = BuildingMat::Plaster;
    let end = len / 2.0 - 0.09;
    let mut t = -end;
    let mut i = 0u32;
    // One kind of ware mostly keeps to one board, as a shopkeeper sorts it.
    let theme = ((wobble(1, seed) + 1.0) * 3.5) as u32;
    while t < end {
        let nth = i;
        let w = |k: u32| wobble(nth * 19 + k, seed);
        let kind = if w(2) > 0.35 {
            ((w(3) + 1.0) * 3.5) as u32
        } else {
            theme
        };
        let size = 1.0 + 0.2 * w(4);
        let half = match kind {
            0 => 0.075 * size,
            1 => 0.16,
            2 => 0.045,
            3 => 0.1 * size,
            4 => 0.14 * size,
            5 => 0.15 * size,
            _ => 0.085 * size,
        };
        let half = half.min(deep / 2.0 - 0.01).max(0.035);
        if t + half * 2.0 > end {
            break;
        }
        let mid = t + half;
        t += half * 2.0 + 0.025 + 0.05 * (w(5) + 1.0);
        i += 1;
        let [a, b] = at(mid);
        let back = 0.25 * deep * w(6) * (1.0 - 2.0 * half / deep).max(0.0);
        let (a, b) = if along { (a, b + back) } else { (a + back, b) };
        // A box of the board's own directions: along it, up, into it.
        let sides = |l: f64, h: f64, d: f64| if along { [l, h, d] } else { [d, h, l] };
        match kind {
            0 => {
                // A crock with a cloth tied over its mouth, or a lid.
                let h = (0.24 * size).min(tall - 0.06);
                let c = shade_rgb(pick(&POTS, w(7)), 0.95 + 0.1 * w(8));
                let r = half;
                thrown(
                    o,
                    [a, y, b],
                    &[
                        (r * 0.68, 0.0),
                        (r * 0.96, h * 0.3),
                        (r, h * 0.55),
                        (r * 0.72, h * 0.86),
                        (r * 0.78, h),
                    ],
                    10,
                    false,
                    clay,
                    c,
                );
                let cap = if w(9) > 0.0 {
                    LINEN
                } else {
                    pick(&CLOTH, w(10))
                };
                thrown(
                    o,
                    [a, y + h * 0.86, b],
                    &[
                        (r * 0.98, -0.012),
                        (r * 0.8, 0.012),
                        (r * 0.82, h * 0.16),
                        (r * 0.5, h * 0.2),
                        (0.0, h * 0.21),
                    ],
                    10,
                    false,
                    clay,
                    cap,
                );
            }
            1 => {
                // Folded cloth in a pile.
                let n = 2 + ((w(7) + 1.0) * 1.6) as u32;
                let mut yy = y;
                for k in 0..n {
                    let th = 0.028 + 0.012 * (w(20 + k) + 1.0);
                    if yy + th * 2.0 > y + tall - 0.05 {
                        break;
                    }
                    let d = (deep / 2.0 - 0.03).min(0.15);
                    soft(
                        o,
                        [a, yy + th, b],
                        sides(half - 0.01 * (w(30 + k) + 1.0), th, d),
                        0.86,
                        0.015,
                        seed ^ (nth * 7 + k),
                        clay,
                        shade_rgb(pick(&CLOTH, w(40 + k)), 0.96),
                    );
                    yy += th * 1.9;
                }
            }
            2 => {
                // A bottle, corked.
                let h = (0.27 * size).min(tall - 0.05);
                let r = 0.042;
                thrown(
                    o,
                    [a, y, b],
                    &[
                        (r * 0.9, 0.0),
                        (r, h * 0.1),
                        (r, h * 0.55),
                        (r * 0.4, h * 0.74),
                        (r * 0.36, h * 0.93),
                        (r * 0.44, h * 0.95),
                    ],
                    9,
                    false,
                    clay,
                    pick(&GLASS, w(8)),
                );
                thrown(
                    o,
                    [a, y + h * 0.94, b],
                    &[(r * 0.34, 0.0), (r * 0.34, h * 0.06), (0.0, h * 0.065)],
                    7,
                    false,
                    clay,
                    [170, 132, 88],
                );
            }
            3 => {
                // A jug.
                let h = (0.25 * size).min(tall - 0.05);
                jug(o, [a, y, b], half * 0.86, h, w(7) * PI, pick(&POTS, w(8)));
            }
            4 => {
                // Books, some leaning.
                let n = (half * 2.0 / 0.05) as u32;
                for k in 0..n {
                    let l = -half + 0.05 * (k as f64 + 0.5);
                    let (h, d) = (
                        (0.21 + 0.035 * w(20 + k)).min(tall - 0.04),
                        (deep / 2.0 - 0.03).min(0.09 + 0.012 * w(30 + k)),
                    );
                    let th = 0.018 + 0.004 * w(40 + k);
                    let (x, z) = if along { (a + l, b) } else { (a, b + l) };
                    let s = sides(th, h / 2.0, d);
                    book(o, [x, y + h / 2.0, z], s, along, pick(&LEATHER, w(50 + k)));
                }
            }
            5 => {
                // A small casket.
                let d = (deep / 2.0 - 0.02).min(0.12);
                let s = sides(half, 0.0, d);
                let h = (0.17 * size).min(tall - 0.05);
                casket(
                    o,
                    Rect {
                        a0: a - s[0],
                        a1: a + s[0],
                        b0: b - s[2],
                        b1: b + s[2],
                    },
                    [y, y + h],
                    seed ^ nth,
                );
            }
            _ => {
                // A small sack, or bowls one in another.
                if w(7) > 0.0 {
                    sack(
                        o,
                        [a, y, b],
                        half,
                        (0.24 * size).min(tall - 0.04),
                        seed ^ nth,
                    );
                } else {
                    let c = pick(&POTS, w(8));
                    for k in 0..3 {
                        bowl(
                            o,
                            [a, y + 0.022 * k as f64, b],
                            half,
                            shade_rgb(c, 1.0 - 0.05 * k as f64),
                        );
                    }
                }
            }
        }
    }
}

/// A pot-bellied jug with a handle and a lip.
#[cfg_attr(test, track_caller)]
pub(super) fn jug(o: &mut Out, at: V3, r: f64, h: f64, turn: f64, c: Rgb) {
    let clay = BuildingMat::Plaster;
    thrown(
        o,
        at,
        &[
            (r * 0.66, 0.0),
            (r * 0.72, h * 0.03),
            (r * 0.98, h * 0.28),
            (r, h * 0.42),
            (r * 0.8, h * 0.64),
            (r * 0.52, h * 0.8),
            (r * 0.52, h * 0.9),
            (r * 0.64, h),
        ],
        12,
        true,
        clay,
        c,
    );
    handle(
        o,
        at,
        turn,
        (r * 0.88, h * 0.5),
        (r * 0.52, h * 0.9),
        r * 0.62,
        r * 0.11,
        clay,
        shade_rgb(c, 0.92),
    );
}

/// A shallow bowl on a foot.
#[cfg_attr(test, track_caller)]
pub(super) fn bowl(o: &mut Out, at: V3, r: f64, c: Rgb) {
    let h = r * 0.62;
    thrown(
        o,
        at,
        &[
            (r * 0.45, 0.0),
            (r * 0.5, h * 0.12),
            (r * 0.85, h * 0.55),
            (r, h),
            (r * 0.93, h * 0.98),
            (r * 0.7, h * 0.5),
            (0.0, h * 0.3),
        ],
        12,
        false,
        BuildingMat::Plaster,
        c,
    );
}

/// A round loaf, floured and slashed on top.
#[cfg_attr(test, track_caller)]
pub(super) fn loaf(o: &mut Out, [a, y, b]: V3, r: f64, seed: u32) {
    let m = BuildingMat::Plaster;
    let c = shade_rgb(BREAD, 0.95 + 0.1 * wobble(1, seed));
    soft(
        o,
        [a, y + r * 0.42, b],
        [r, r * 0.46, r * 0.92],
        0.12,
        0.03,
        seed,
        m,
        c,
    );
    let t = wobble(2, seed) * PI;
    for k in [-1.0, 0.0, 1.0] {
        let (x, z) = (a - t.sin() * k * r * 0.34, b + t.cos() * k * r * 0.34);
        let l = r * (0.5 - 0.12 * k.abs());
        let half = [t.cos().abs() * l + 0.012, 0.012, t.sin().abs() * l + 0.012];
        soft(
            o,
            [x, y + r * (0.86 - 0.07 * k.abs()), z],
            half,
            0.1,
            0.0,
            seed,
            m,
            [226, 190, 134],
        );
    }
}

/// A book standing on its foot: leather boards and spine, the pale edges of
/// its pages between them. (No page has a face beside a board's: in a house
/// swept along its street the two would meet.)
#[cfg_attr(test, track_caller)]
fn book(o: &mut Out, at: V3, half: V3, along: bool, c: Rgb) {
    let m = BuildingMat::Plaster;
    // The way its boards look, and its depth on the shelf.
    let (k, d) = if along { (0, 2) } else { (2, 0) };
    let boxed = |o: &mut Out, at: V3, h: V3, c: Rgb| {
        o.cube(
            at[0] - h[0],
            at[0] + h[0],
            at[1] - h[1],
            at[1] + h[1],
            at[2] - h[2],
            at[2] + h[2],
            m,
            c,
            false,
        );
    };
    let (w, l) = (half[k] - 0.005, half[d]);
    let y = at[1] + half[1] - 0.006;
    let edge = [[-w, -l], [w, -l], [w, l], [-w, l]].map(|e| {
        let mut p = [at[0], y, at[2]];
        p[k] += e[0];
        p[d] += e[1];
        p
    });
    let uv = edge.map(|p| [p[0], p[2]]);
    o.quad(edge, [0.0, 1.0, 0.0], uv, m, [214, 200, 168]);
    for s in [-1.0, 1.0] {
        let (mut p, mut h) = (at, half);
        p[k] += s * (half[k] - 0.0025);
        h[k] = 0.0025;
        boxed(o, p, h, c);
        // The spine, at either end of the shelf's depth: one stands with its
        // back to whoever looks. It starts where the boards end.
        let (mut p, mut h) = (at, half);
        p[d] += s * (half[d] + 0.0025);
        h[d] = 0.0025;
        h[k] += 0.005;
        h[1] -= 0.002;
        boxed(o, p, h, shade_rgb(c, 0.9));
    }
}

/// A little box of boards with an iron band.
#[cfg_attr(test, track_caller)]
fn casket(o: &mut Out, q: Rect, [y0, y1]: [f64; 2], seed: u32) {
    let oak = BuildingMat::Oak;
    let c = shade_rgb([124, 102, 80], 1.0 + 0.15 * wobble(1, seed));
    let lid = y0 + (y1 - y0) * 0.72;
    o.cube(q.a0, q.a1, y0, lid - 0.004, q.b0, q.b1, oak, c, false);
    let e = 0.006;
    o.cube(
        q.a0 - e,
        q.a1 + e,
        lid,
        y1,
        q.b0 - e,
        q.b1 + e,
        oak,
        shade_rgb(c, 0.92),
        true,
    );
    let (iron, tint) = metal(IRON);
    let along = q.a1 - q.a0 >= q.b1 - q.b0;
    let e = 0.011;
    let (ma, mb) = ((q.a0 + q.a1) / 2.0, (q.b0 + q.b1) / 2.0);
    if along {
        o.cube(
            ma - 0.012,
            ma + 0.012,
            y0,
            y1 + 0.005,
            q.b0 - e,
            q.b1 + e,
            iron,
            tint,
            false,
        );
    } else {
        o.cube(
            q.a0 - e,
            q.a1 + e,
            y0,
            y1 + 0.005,
            mb - 0.012,
            mb + 0.012,
            iron,
            tint,
            false,
        );
    }
}

/// A door leaf standing open: upright boards, three ledges across the back
/// and the front, iron straps on them.
#[cfg_attr(test, track_caller)]
pub(super) fn leaf(o: &mut Out, q: Rect, h: f64, seed: u32) {
    let oak = BuildingMat::Oak;
    let along = q.a1 - q.a0 >= q.b1 - q.b0;
    let (l0, l1, s0, s1) = if along {
        (q.a0, q.a1, q.b0, q.b1)
    } else {
        (q.b0, q.b1, q.a0, q.a1)
    };
    let put = |o: &mut Out, l: [f64; 2], y: [f64; 2], s: [f64; 2], m: BuildingMat, c: Rgb| {
        if along {
            o.cube(l[0], l[1], y[0], y[1], s[0], s[1], m, c, true);
        } else {
            o.cube(s[0], s[1], y[0], y[1], l[0], l[1], m, c, true);
        }
    };
    let e = ((s1 - s0) * 0.22).min(0.012);
    let n = ((l1 - l0) / 0.2).round().max(2.0) as usize;
    let step = (l1 - l0) / n as f64;
    for i in 0..n {
        put(
            o,
            [
                l0 + step * i as f64 + 0.002,
                l0 + step * (i + 1) as f64 - 0.002,
            ],
            [0.01, h],
            [s0 + e, s1 - e],
            oak,
            shade_rgb(TIMBER, 0.9 + 0.14 * wobble(i as u32, seed)),
        );
    }
    let (iron, tint) = metal(IRON);
    for f in [0.12, 0.5, 0.86] {
        let y = h * f;
        put(
            o,
            [l0 + 0.03, l1 - 0.03],
            [y - 0.06, y + 0.06],
            [s0, s1],
            oak,
            DARK,
        );
        put(
            o,
            [l0 + 0.03, l1 - 0.16],
            [y - 0.018, y + 0.018],
            [s0 - 0.006, s1 + 0.006],
            iron,
            tint,
        );
    }
}

/// A packing crate at (a, b): slats with dark gaps between, battens up its
/// corners, a boarded lid (or open: `lid` false, filled by who draws it).
#[cfg_attr(test, track_caller)]
pub(super) fn crate_box(o: &mut Out, q: Rect, [y0, y1]: [f64; 2], lid: bool, seed: u32, c: Rgb) {
    let oak = BuildingMat::Oak;
    let (t, w) = (0.016, 0.035);
    let cube = |o: &mut Out, a: [f64; 2], y: [f64; 2], b: [f64; 2], c: Rgb| {
        o.cube(a[0], a[1], y[0], y[1], b[0], b[1], oak, c, false);
    };
    // What one sees between the slats.
    let e = t + 0.004;
    let inner = if lid { y1 - 0.028 } else { y1 - 0.05 };
    let dark = shade_rgb(c, 0.25);
    cube(
        o,
        [q.a0 + e, q.a1 - e],
        [y0, inner],
        [q.b0 + e, q.b1 - e],
        dark,
    );
    let n = ((y1 - y0) / 0.17).round().max(2.0) as usize;
    let step = (y1 - y0 - 0.02) / n as f64;
    for i in 0..n {
        let tone = 1.0 + 0.16 * wobble(i as u32, seed);
        let gap = 0.006 + 0.005 * (wobble(i as u32 + 9, seed) + 1.0);
        let y = [y0 + step * i as f64 + gap, y0 + step * (i + 1) as f64];
        // (Their ends lie under the battens, one pair short of the other.)
        let g = 0.003 * (i % 2) as f64;
        cube(
            o,
            [q.a0 + g, q.a1 - g],
            y,
            [q.b0 + g, q.b1 - g],
            shade_rgb(c, tone),
        );
    }
    let p = 0.012;
    for (sa, sb) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let a = if sa == 0 {
            [q.a0 - p, q.a0 + w]
        } else {
            [q.a1 - w, q.a1 + p]
        };
        let b = if sb == 0 {
            [q.b0 - p, q.b0 + w]
        } else {
            [q.b1 - w, q.b1 + p]
        };
        cube(o, a, [y0, y1 - 0.012], b, shade_rgb(c, 0.84));
    }
    if lid {
        planks(
            o,
            q.a0 - 0.006,
            q.a1 + 0.006,
            y1 - 0.02,
            y1,
            q.b0 - 0.006,
            q.b1 + 0.006,
            seed,
            c,
        );
    }
}

/// A round shield of planks hung up: painted, its rim and boss of iron.
/// `at` is the middle of its back, `out` the way it looks (level).
#[cfg_attr(test, track_caller)]
pub(super) fn shield(o: &mut Out, at: V3, out: [f64; 2], r: f64, c: Rgb) {
    let side = [-out[1], out[0]];
    let p = |u: f64, v: f64, d: f64| {
        [
            at[0] + side[0] * u + out[0] * d,
            at[1] + v,
            at[2] + side[1] * u + out[1] * d,
        ]
    };
    // Rings from the rim in: (radius, how far out, material, tint).
    let (iron, tint) = metal(IRON);
    let paint = BuildingMat::Plaster;
    let segs = 20;
    let ring = |rr: f64, d: f64, lean: f64| -> Vec<(V3, V3, [f64; 2])> {
        (0..=segs)
            .map(|k| {
                let t = k as f64 / segs as f64 * TAU;
                let (u, v) = (t.cos(), t.sin());
                let (ns, no) = (lean.sin(), lean.cos());
                let n = [
                    side[0] * u * ns + out[0] * no,
                    v * ns,
                    side[1] * u * ns + out[1] * no,
                ];
                (p(u * rr, v * rr, d), n, [u * rr, v * rr])
            })
            .collect()
    };
    let rim = [
        ring(r, 0.0, 1.5),
        ring(r, 0.018, 0.9),
        ring(r * 0.93, 0.026, 0.0),
    ];
    o.net(&rim, iron, tint);
    // Four painted quarters, two of them pale.
    for q in 0..4 {
        let (from, to) = (q * segs / 4, (q + 1) * segs / 4);
        let cut = |v: Vec<(V3, V3, [f64; 2])>| v[from..=to].to_vec();
        let k = if q % 2 == 0 { c } else { LINEN };
        o.net(
            &[
                cut(ring(r * 0.93, 0.022, 0.2)),
                cut(ring(r * 0.2, 0.05, 0.1)),
            ],
            paint,
            shade_rgb(k, 0.9),
        );
    }
    let boss = [
        ring(r * 0.26, 0.05, 0.6),
        ring(r * 0.2, 0.075, 0.8),
        ring(r * 0.1, 0.1, 0.4),
        ring(0.0, 0.106, 0.0),
    ];
    o.net(&boss, iron, tint);
}

/// A bunch of herbs hung by its stalks from (a, top, b): stalks tied in a
/// neck, a loose head of leaves below.
#[cfg_attr(test, track_caller)]
pub(super) fn bunch(o: &mut Out, [a, top, b]: V3, len: f64, r: f64, seed: u32, c: Rgb) {
    // The string it hangs by, wound round the stalks.
    let neck = top - len * 0.16;
    thrown(
        o,
        [a, neck - len * 0.1, b],
        &[
            (r * 0.13, 0.0),
            (r * 0.15, len * 0.04),
            (0.006, len * 0.09),
            (0.005, len * 0.26),
        ],
        6,
        false,
        BuildingMat::Thatch,
        [150, 124, 84],
    );
    greenery::herbs(o, [a, neck, b], len * 0.84, r, c, seed);
}
