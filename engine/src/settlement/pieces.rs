//! Small things several builders lay about: barrels, skulls, chains, dry
//! bushes and stones out of a wall. One shape each, so a street, a room, a camp and a quay show
//! the same barrel.

use super::building::{normalise, shade_rgb, wobble, BuildingMat as M, Out, Rgb, V2, V3};
use std::f64::consts::{PI, TAU};

/// Rust-dark iron.
const HOOP: Rgb = [104, 96, 92];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn along(a: V3, d: V3, k: f64) -> V3 {
    [a[0] + d[0] * k, a[1] + d[1] * k, a[2] + d[2] * k]
}

/// A cask from the middle of one end to the middle of the other, `r` at its
/// belly: staves of slightly different wood that swell towards the middle,
/// heads let in below the rim, and four iron hoops.
pub(crate) fn barrel(o: &mut Out, a: V3, b: V3, r: f64, seed: u32, wood: Rgb) {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len < 1e-6 || r <= 0.0 {
        return;
    }
    let d = normalise(d);
    // Two directions across it.
    let e1 = if d[1].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        normalise([d[2], 0.0, -d[0]])
    };
    let e2 = [
        d[1] * e1[2] - d[2] * e1[1],
        d[2] * e1[0] - d[0] * e1[2],
        d[0] * e1[1] - d[1] * e1[0],
    ];
    let staves = 12;
    let turn = PI * wobble(seed, 0xc057);
    let out = |k: f64| -> V3 {
        let (s, c) = (turn + TAU * k / staves as f64).sin_cos();
        add(along([0.0; 3], e1, c), along([0.0; 3], e2, s))
    };
    let swell = |t: f64| r * (0.8 + 0.2 * (PI * t).sin());
    let on = |t: f64, r: f64, k: f64| along(along(a, d, len * t), out(k), r);
    let bands = 6;
    let rim = 0.035;
    let tint = shade_rgb(wood, 0.95 + 0.08 * wobble(seed, 0xba7));
    for k in 0..staves {
        let stave = shade_rgb(tint, 0.93 + 0.1 * wobble(k, seed ^ 0x57a));
        let (k0, k1) = (k as f64, (k + 1) as f64);
        let mid = out(k0 + 0.5);
        let arc = TAU * r / staves as f64;
        let across = |k: f64| 0.31 * wobble(seed, k0 as u32) + arc * (k - k0);
        for j in 0..bands {
            let (t0, t1) = (j as f64 / bands as f64, (j + 1) as f64 / bands as f64);
            let (r0, r1) = (swell(t0), swell(t1));
            let lean = |t: f64| along(mid, d, -0.2 * PI * r / len * (PI * t).cos());
            o.quad_smooth(
                [
                    on(t0, r0, k0),
                    on(t1, r1, k0),
                    on(t1, r1, k1),
                    on(t0, r0, k1),
                ],
                [lean(t0), lean(t1), lean(t1), lean(t0)],
                [
                    [len * t0, across(k0)],
                    [len * t1, across(k0)],
                    [len * t1, across(k1)],
                    [len * t0, across(k1)],
                ],
                M::Oak,
                stave,
            );
        }
        // Both ends: the staves' own thickness, then the head a finger down.
        let r0 = swell(0.0);
        let inner = r0 - 0.022;
        for (t, sunk, face) in [(0.0, rim / len, -1.0), (1.0, 1.0 - rim / len, 1.0)] {
            let n = along([0.0; 3], d, face);
            let flat = |r: f64, k: f64| -> V2 {
                let (s, c) = (turn + TAU * k / staves as f64).sin_cos();
                [c * r, s * r]
            };
            o.quad(
                [
                    on(t, r0, k0),
                    on(t, r0, k1),
                    on(t, inner, k1),
                    on(t, inner, k0),
                ],
                n,
                [flat(r0, k0), flat(r0, k1), flat(inner, k1), flat(inner, k0)],
                M::Oak,
                stave,
            );
            o.quad(
                [
                    on(t, inner, k0),
                    on(t, inner, k1),
                    on(sunk, inner, k1),
                    on(sunk, inner, k0),
                ],
                along([0.0; 3], mid, -1.0),
                [
                    [0.0, across(k0)],
                    [0.0, across(k1)],
                    [rim, across(k1)],
                    [rim, across(k0)],
                ],
                M::Oak,
                shade_rgb(stave, 0.7),
            );
            o.tri(
                [
                    on(sunk, inner, k0),
                    on(sunk, inner, k1),
                    along(a, d, len * sunk),
                ],
                n,
                [flat(inner, k0), flat(inner, k1), [0.0, 0.0]],
                M::Oak,
                shade_rgb(tint, 0.8),
            );
        }
        // Hoops hammered on: up from the wood to a ridge and down again.
        for t in [0.055, 0.27, 0.73, 0.945] {
            let half = 0.024 / len;
            for (t0, t1) in [(t - half, t), (t, t + half)] {
                let proud = |u: f64| swell(u) + if u == t { 0.012 } else { -0.002 };
                let (r0, r1) = (proud(t0), proud(t1));
                o.quad_smooth(
                    [
                        on(t0, r0, k0),
                        on(t1, r1, k0),
                        on(t1, r1, k1),
                        on(t0, r0, k1),
                    ],
                    [out(k0), out(k0), out(k1), out(k1)],
                    [
                        [len * t0, arc * k0],
                        [len * t1, arc * k0],
                        [len * t1, arc * k1],
                        [len * t0, arc * k1],
                    ],
                    M::Iron,
                    HOOP,
                );
            }
        }
    }
}

/// A skull whose middle is at `c`, looking along `yaw` (sin, cos), `k` times
/// a person's size, with or without horns.
pub(crate) fn skull(o: &mut Out, c: V3, yaw: f64, k: f64, horns: bool, bone: Rgb) {
    let (s, co) = yaw.sin_cos();
    let at = |side: f64, up: f64, fwd: f64| -> V3 {
        add(
            c,
            [(s * fwd + co * side) * k, up * k, (co * fwd - s * side) * k],
        )
    };
    o.ball(c, [0.12 * k, 0.13 * k, 0.14 * k], 4, M::Plaster, bone);
    o.ball(
        at(0.0, -0.07, 0.12),
        [0.075 * k, 0.06 * k, 0.1 * k],
        3,
        M::Plaster,
        shade_rgb(bone, 0.9),
    );
    for side in [-1.0, 1.0] {
        o.ball(
            at(side * 0.05, 0.02, 0.115),
            [0.03 * k, 0.03 * k, 0.02 * k],
            3,
            M::Rock,
            [40, 34, 30],
        );
        if horns {
            super::camp::spike(
                o,
                at(side * 0.09, 0.07, 0.0),
                at(side * 0.34, 0.42, 0.05),
                0.035 * k,
                5,
                M::Plaster,
                shade_rgb(bone, 0.8),
            );
        }
    }
}

/// A squared stone out of a broken wall, lying as it fell: half sizes
/// `half`, its foot in the ground at `at`, turned and tipped, every edge
/// knocked off and a corner or two gone.
pub(crate) fn fallen_stone(o: &mut Out, at: V3, half: V3, seed: u32, c: Rgb) {
    let yaw = PI * wobble(21, seed);
    let (tip, roll) = (0.16 * wobble(22, seed), 0.12 * wobble(23, seed));
    let lay = |p: V3| -> V3 {
        // Tipped along and across, then turned.
        let (x, y, z) = (p[0], p[1] + p[0] * tip + p[2] * roll, p[2]);
        let (x, z) = (x - p[1] * tip, z - p[1] * roll);
        let (s, co) = yaw.sin_cos();
        [
            at[0] + x * co + z * s,
            at[1] + half[1] * 0.72 + y,
            at[2] + z * co - x * s,
        ]
    };
    let least = half[0].min(half[1]).min(half[2]);
    // How much of each corner is gone, along each of its three edges.
    let loss = |corner: usize, axis: usize| {
        let i = (corner * 3 + axis) as u32;
        let big = wobble(corner as u32 + 60, seed) > 0.45;
        let k = 0.5 + 0.5 * wobble(i + 30, seed);
        least
            * if big {
                0.35 + 0.35 * k
            } else {
                0.06 + 0.12 * k
            }
    };
    let sign = |corner: usize, axis: usize| if corner >> axis & 1 == 1 { 1.0 } else { -1.0 };
    // The corner's point on the face square to `face`: in from both edges.
    let point = |corner: usize, face: usize| -> V3 {
        std::array::from_fn(|i| {
            let short = if i == face { 0.0 } else { loss(corner, i) };
            sign(corner, i) * (half[i] - short)
        })
    };
    let turned = |n: V3| -> V3 {
        let (p, q) = (lay(n), lay([0.0; 3]));
        normalise([p[0] - q[0], p[1] - q[1], p[2] - q[2]])
    };
    let shift = [0.5 * wobble(40, seed), 0.5 * wobble(41, seed)];
    let uv = |p: V3, n: V3| -> V2 {
        let [u, v] = if n[1].abs() > 0.6 {
            [p[0], p[2]]
        } else if n[0].abs() > 0.6 {
            [p[2], p[1]]
        } else {
            [p[0], p[1]]
        };
        [u + shift[0], v + shift[1]]
    };
    let fresh = shade_rgb(c, 1.12);
    for face in 0..3 {
        let (u, v) = ((face + 1) % 3, (face + 2) % 3);
        for side in 0..2 {
            let corner = |a: usize, b: usize| side << face | a << u | b << v;
            let p = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(a, b)| point(corner(a, b), face));
            let mut n = [0.0; 3];
            n[face] = if side == 1 { 1.0 } else { -1.0 };
            o.quad(p.map(lay), turned(n), p.map(|p| uv(p, n)), M::Rock, c);
        }
        // The four edges that run along `face`.
        for (a, b) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            let (c0, c1) = (a << u | b << v, 1 << face | a << u | b << v);
            let p = [point(c0, u), point(c1, u), point(c1, v), point(c0, v)];
            let mut n = [0.0; 3];
            n[u] = sign(c0, u);
            n[v] = sign(c0, v);
            o.quad(p.map(lay), turned(n), p.map(|p| uv(p, n)), M::Rock, fresh);
        }
    }
    for corner in 0..8 {
        let p = [0, 1, 2].map(|face| point(corner, face));
        let n = std::array::from_fn(|i| sign(corner, i));
        o.tri(p.map(lay), turned(n), p.map(|p| uv(p, n)), M::Rock, fresh);
    }
}

/// One link of a chain, `len` long from `a` towards `b`, forged of `wire`
/// thick iron, its flat side leaning `lean` radians out of level.
fn link(o: &mut Out, a: V3, b: V3, lean: f64, wire: f64, c: Rgb) {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len < 1e-6 {
        return;
    }
    let d = normalise(d);
    let flat = if d[1].abs() > 0.95 {
        [1.0, 0.0, 0.0]
    } else {
        normalise([d[2], 0.0, -d[0]])
    };
    let up = [
        d[1] * flat[2] - d[2] * flat[1],
        d[2] * flat[0] - d[0] * flat[2],
        d[0] * flat[1] - d[1] * flat[0],
    ];
    let (s, co) = lean.sin_cos();
    let across = add(along([0.0; 3], flat, co), along([0.0; 3], up, s));
    let face = add(along([0.0; 3], flat, -s), along([0.0; 3], up, co));
    let mid = along(a, d, len / 2.0);
    let n = 8;
    // Its ring, and the way out of the ring there.
    let ring = |i: usize| -> (V3, V3) {
        let (s, co) = (TAU * (i as f64 + 0.5) / n as f64).sin_cos();
        let out = add(along([0.0; 3], d, co), along([0.0; 3], across, s));
        let p = along(along(mid, d, co * len / 2.0), across, s * len * 0.3);
        (p, normalise(out))
    };
    for i in 0..n {
        let ((p0, o0), (p1, o1)) = (ring(i), ring(i + 1));
        for side in 0..4 {
            let round = |out: V3, k: usize| -> V3 {
                let (s, co) = (TAU * k as f64 / 4.0).sin_cos();
                add(along([0.0; 3], out, co), along([0.0; 3], face, s))
            };
            let (n0, n1) = (round(o0, side), round(o0, side + 1));
            let (n2, n3) = (round(o1, side + 1), round(o1, side));
            o.quad_smooth(
                [
                    along(p0, n0, wire),
                    along(p0, n1, wire),
                    along(p1, n2, wire),
                    along(p1, n3, wire),
                ],
                [n0, n1, n2, n3],
                [[0.0, 0.0], [0.0, 0.02], [0.05, 0.02], [0.05, 0.0]],
                M::Iron,
                c,
            );
        }
    }
}

/// A chain along `p` (0..1): links as long as `step` metres of it, each
/// through the next, turned about in turns as links hang.
pub(crate) fn chain(o: &mut Out, p: &dyn Fn(f64) -> V3, length: f64, step: f64, c: Rgb) {
    let n = (length / step).round().max(1.0) as u32;
    // A link reaches past its share, into the ones beside it.
    let over = 0.28 / n as f64;
    for i in 0..n {
        let t = |k: f64| (i as f64 + k) / n as f64;
        let lean = if i % 2 == 0 { 0.25 } else { 1.25 };
        link(o, p(t(0.0) - over), p(t(1.0) + over), lean, step * 0.13, c);
    }
}

/// A dry bush, knee high: stems that fork and fork again, dead leaves here
/// and there on the last twigs.
pub(crate) fn dry_bush(o: &mut Out, foot: V3, tall: f64, seed: u32, wood: Rgb, leaf: Rgb) {
    let roll = |k: u32| wobble(k, seed ^ 0xb45);
    // A twig or a leaf: a sliver seen from both sides, lit from above.
    let sliver = |o: &mut Out, a: V3, b: V3, wide: f64, c: Rgb| {
        let d = normalise([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
        let w = normalise([d[2] + 1e-6, 0.0, -d[0]]);
        let face = [
            d[1] * w[2] - d[2] * w[1],
            d[2] * w[0] - d[0] * w[2],
            d[0] * w[1] - d[1] * w[0],
        ];
        let p = [along(a, w, -wide), along(a, w, wide), b];
        let lit = normalise([d[0] * 0.5, 1.0, d[2] * 0.5]);
        for f in [face, along([0.0; 3], face, -1.0)] {
            o.tri_lit(p, f, lit, [[0.0, 0.0], [0.0, 0.03], [0.2, 0.0]], M::Oak, c);
        }
    };
    let stems = 7 + seed % 4;
    for k in 0..stems {
        let turn = TAU * k as f64 / stems as f64 + 0.5 * roll(k);
        let lean = 0.35 + 0.6 * (roll(k + 20) * 0.5 + 0.5);
        let high = tall * (0.7 + 0.3 * roll(k + 40));
        let c = shade_rgb(wood, 0.9 + 0.2 * roll(k + 60));
        // Out and up by `by` from `from`, bent up a little.
        let grow = |from: V3, turn: f64, lean: f64, by: f64| -> V3 {
            [
                from[0] + turn.cos() * lean.sin() * by,
                from[1] + lean.cos() * by,
                from[2] + turn.sin() * lean.sin() * by,
            ]
        };
        let root = [foot[0], foot[1] - 0.03, foot[2]];
        let fork = grow(root, turn, lean, high * 0.45);
        o.tube(root, fork, 0.014, 3, 0.0, 0, M::Oak, c);
        for f in 0..2 {
            let q = k * 2 + f + 100;
            let away = if f == 0 { 0.5 } else { -0.5 };
            let turn = turn + away + 0.4 * roll(q);
            let tip = grow(fork, turn, lean * 0.8 + 0.2 * roll(q + 50), high * 0.4);
            o.tube(fork, tip, 0.008, 3, 0.0, 0, M::Oak, c);
            for t in 0..4 {
                let q = q * 7 + t;
                let at = 0.35 + 0.2 * t as f64;
                let from: V3 = std::array::from_fn(|i| fork[i] + (tip[i] - fork[i]) * at);
                let turn = turn + 1.9 * roll(q);
                let end = grow(from, turn, 0.5 + 0.4 * roll(q + 9), high * 0.3);
                sliver(o, from, end, 0.005, c);
                for l in 0..2 {
                    let q = q * 3 + l;
                    let at = 0.4 + 0.5 * l as f64;
                    let from: V3 = std::array::from_fn(|i| from[i] + (end[i] - from[i]) * at);
                    let end = grow(from, TAU * roll(q), 1.2 + 0.5 * roll(q + 5), 0.075);
                    sliver(
                        o,
                        from,
                        end,
                        0.014,
                        shade_rgb(leaf, 0.85 + 0.25 * roll(q + 11)),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::building::{BuildingMesh, Frame};
    use super::*;
    use crate::fast_map::HashMap;

    fn drawn(draw: impl Fn(&mut Out)) -> BuildingMesh {
        let mut o = Out {
            t: Frame {
                cx: 0.0,
                cz: 0.0,
                ux: 1.0,
                uz: 0.0,
                vx: 0.0,
                vz: 1.0,
                y: 0.0,
                o: [0.0; 3],
            },
            m: BuildingMesh::default(),
            dress: true,
            open: false,
        };
        draw(&mut o);
        o.m
    }

    /// The room inside the mesh's faces of `mat` (m³), negative when they
    /// face inward, and how many edges have no face on their other side.
    fn inside(m: &BuildingMesh, mat: M) -> (f64, usize) {
        let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::default();
        let mut room = 0.0;
        for t in m.index.chunks(3).filter(|t| m.mat[t[0] as usize] == mat) {
            let p = [0, 1, 2].map(|i| glam::Vec3::from(m.position[t[i] as usize]).as_dvec3());
            room += p[0].dot(p[1].cross(p[2])) / 6.0;
            let q = p.map(|p| (p * 1e4).round().as_i64vec3().to_array());
            for i in 0..3 {
                let (a, b) = (q[i], q[(i + 1) % 3]);
                if a != b {
                    *edges.entry((a, b)).or_default() += 1;
                    *edges.entry((b, a)).or_default() -= 1;
                }
            }
        }
        (room, edges.values().filter(|n| **n != 0).count())
    }

    /// Nothing one can see into or through, whichever way it lies.
    #[test]
    #[ignore = "full"]
    fn barrels_stones_and_chains_are_closed_and_face_out() {
        for seed in 0..20 {
            let lying = drawn(|o| {
                barrel(
                    o,
                    [0.0, 0.3, 0.0],
                    [0.7, 0.3, 0.5],
                    0.3,
                    seed,
                    [150, 112, 74],
                );
            });
            let standing = drawn(|o| barrel(o, [0.0; 3], [0.0, 0.9, 0.0], 0.3, seed, HOOP));
            for m in [lying, standing] {
                let (room, open) = inside(&m, M::Oak);
                assert_eq!(open, 0, "barrel {seed}");
                assert!((0.15..0.25).contains(&room), "barrel {seed}: {room} m³");
            }
            let half = [0.5, 0.2, 0.3];
            let stone = drawn(|o| fallen_stone(o, [0.0; 3], half, seed, HOOP));
            let (room, open) = inside(&stone, M::Rock);
            assert_eq!(open, 0, "stone {seed}");
            assert!((0.15..0.25).contains(&room), "stone {seed}: {room} m³");
            let links = drawn(|o| chain(o, &|t| [t, 0.1 * t * t, 0.0], 1.0, 0.1, HOOP));
            let (room, open) = inside(&links, M::Iron);
            assert_eq!(open, 0);
            assert!(room > 0.0);
        }
    }
}
