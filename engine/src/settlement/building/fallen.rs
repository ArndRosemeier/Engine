//! Where an abandoned building's roof fell in ([`RoofFall`]): the cover and
//! its underside are cut away over a ragged hole, and the rafters and laths
//! that held it show, some still spanning, most snapped and hanging. The
//! inside ([`crate::settlement::interior`]) opens its top ceiling under the
//! same hole and heaps the wreck below.

use super::{
    beam, cover_mat, dot, roof_at, roof_thick, shade_rgb, sub, BuildingMat, HouseShape, Out, Rgb,
    V3,
};
use crate::settlement::rng::{Noise, Rng};
use crate::settlement::town::{RoofFall, TownBuilding};

/// The longest edge a roof triangle keeps near the hole (m): the hole's
/// rim is ragged at this size, like slates broken away course by course.
const RAG: f64 = 0.24;
const RAFTER_GAP: f64 = 0.6;
const RAFTER: Rgb = [58, 48, 40];

/// Whether (a, b) of the building's frame is open sky.
fn open(f: &RoofFall, n: &Noise, a: f64, b: f64) -> bool {
    let d = ((a - f.a) / f.ha).abs().max(((b - f.b) / f.hb).abs());
    d + 0.22 * n.fbm2(a * 0.9, b * 0.9, 3) < 1.0
}

/// Cuts the hole out of the roof and draws its broken timbers.
pub(super) fn fall_in(o: &mut Out, b: &TownBuilding, s: &HouseShape, f: &RoofFall) {
    let Some(last) = s.storeys.last() else {
        return;
    };
    let noise = Noise::new(b.seed ^ 0xfa11);
    let wall_top = last.y1 - 0.25;
    let roofing = [cover_mat(b.cover), BuildingMat::Oak];
    let t = o.t;
    let local = |p: [f32; 3]| -> V3 {
        let (x, z) = (p[0] as f64 + t.o[0] - t.cx, p[2] as f64 + t.o[2] - t.cz);
        [
            x * t.ux + z * t.uz,
            p[1] as f64 + t.o[1] - t.y,
            x * t.vx + z * t.vz,
        ]
    };
    let reach = [f.ha * 1.3 + RAG, f.hb * 1.3 + RAG];
    let near = |q: &[V3; 3]| {
        let lo = |k: usize| q.iter().map(|p| p[k]).fold(f64::MAX, f64::min);
        let hi = |k: usize| q.iter().map(|p| p[k]).fold(f64::MIN, f64::max);
        hi(1) > wall_top
            && lo(0) < f.a + reach[0]
            && hi(0) > f.a - reach[0]
            && lo(2) < f.b + reach[1]
            && hi(2) > f.b - reach[1]
    };
    let m = &mut o.m;
    let old = std::mem::take(&mut m.index);
    let mut index = Vec::with_capacity(old.len());
    for tri in old.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]];
        let q = ids.map(|i| local(m.position[i as usize]));
        if !roofing.contains(&m.mat[ids[0] as usize]) || !near(&q) {
            index.extend_from_slice(&ids);
            continue;
        }
        // Split the triangle finely, keep the pieces outside the hole.
        let mut stack = vec![(ids, q)];
        while let Some((ids, q)) = stack.pop() {
            let edge = |i: usize, j: usize| {
                let d = sub(q[i], q[j]);
                dot(d, d).sqrt()
            };
            let lens = [edge(0, 1), edge(1, 2), edge(2, 0)];
            let (k, longest) = lens
                .iter()
                .copied()
                .enumerate()
                .fold(
                    (0, 0.0),
                    |best, (i, l)| if l > best.1 { (i, l) } else { best },
                );
            if longest > RAG {
                let (i, j, other) = (k, (k + 1) % 3, (k + 2) % 3);
                let mid = split(m, ids[i], ids[j]);
                let qm = [
                    (q[i][0] + q[j][0]) / 2.0,
                    (q[i][1] + q[j][1]) / 2.0,
                    (q[i][2] + q[j][2]) / 2.0,
                ];
                stack.push(([ids[i], mid, ids[other]], [q[i], qm, q[other]]));
                stack.push(([mid, ids[j], ids[other]], [qm, q[j], q[other]]));
                continue;
            }
            let c = [
                (q[0][0] + q[1][0] + q[2][0]) / 3.0,
                (q[0][1] + q[1][1] + q[2][1]) / 3.0,
                (q[0][2] + q[1][2] + q[2][2]) / 3.0,
            ];
            if c[1] < wall_top || !open(f, &noise, c[0], c[2]) {
                index.extend_from_slice(&ids);
            }
        }
    }
    o.m.index = index;
    timbers(o, b, s, f, &noise);
}

/// A new vertex half way between two, sharing their look.
fn split(m: &mut super::BuildingMesh, i: u32, j: u32) -> u32 {
    let (i, j) = (i as usize, j as usize);
    let mid3 = |a: [f32; 3], b: [f32; 3]| {
        [
            (a[0] + b[0]) / 2.0,
            (a[1] + b[1]) / 2.0,
            (a[2] + b[2]) / 2.0,
        ]
    };
    let n = mid3(m.normal[i], m.normal[j]);
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
    m.position.push(mid3(m.position[i], m.position[j]));
    m.normal.push([n[0] / l, n[1] / l, n[2] / l]);
    m.uv.push([
        (m.uv[i][0] + m.uv[j][0]) / 2.0,
        (m.uv[i][1] + m.uv[j][1]) / 2.0,
    ]);
    m.mat.push(m.mat[i]);
    m.tint.push(m.tint[i]);
    #[cfg(test)]
    m.drawn_at.push(m.drawn_at[i]);
    (m.position.len() - 1) as u32
}

/// The rafters under the hole, some whole, most snapped and hanging, with
/// laths still nailed across a few.
fn timbers(o: &mut Out, b: &TownBuilding, s: &HouseShape, f: &RoofFall, noise: &Noise) {
    let mut r = Rng::new(b.seed ^ 0x2af7);
    let under = roof_thick(b) + 0.06;
    let along_u = b.ridge_along_u;
    // Rafters run down the slope: across the ridge.
    let (p0, p1, q0, q1) = if along_u {
        (
            f.a - f.ha * 1.2,
            f.a + f.ha * 1.2,
            f.b - f.hb * 1.25,
            f.b + f.hb * 1.25,
        )
    } else {
        (
            f.b - f.hb * 1.2,
            f.b + f.hb * 1.2,
            f.a - f.ha * 1.25,
            f.a + f.ha * 1.25,
        )
    };
    let at = |p: f64, q: f64| -> V3 {
        let (a, bb) = if along_u { (p, q) } else { (q, p) };
        [a, roof_at(b, s, a, bb) - under, bb]
    };
    let gone = |p: f64, q: f64| {
        let (a, bb) = if along_u { (p, q) } else { (q, p) };
        open(f, noise, a, bb)
    };
    let mut p = (p0 / RAFTER_GAP).ceil() * RAFTER_GAP;
    while p < p1 {
        // Where along it the hole is, from either side.
        let steps = 24;
        let qs: Vec<f64> = (0..=steps)
            .map(|i| q0 + (q1 - q0) * i as f64 / steps as f64)
            .collect();
        let first = qs.iter().position(|&q| gone(p, q));
        let last = qs.iter().rposition(|&q| gone(p, q));
        if let (Some(i0), Some(i1)) = (first, last) {
            let (e0, e1) = (qs[i0.saturating_sub(1)], qs[(i1 + 1).min(steps)]);
            if r.chance(0.3) {
                // Still whole: it spans the hole.
                beam(o, at(p, e0), at(p, e1), 0.07, RAFTER, BuildingMat::Oak);
            } else {
                for (from, dir) in [(e0, 1.0), (e1, -1.0)] {
                    let len = r.range(0.2, (e1 - e0) * 0.55);
                    let start = at(p, from);
                    let mut end = at(p, from + dir * len);
                    // Snapped and sagging, some hanging straight down.
                    end[1] -= if r.chance(0.35) {
                        r.range(0.6, 1.4)
                    } else {
                        r.range(0.05, 0.35)
                    };
                    beam(
                        o,
                        start,
                        end,
                        0.065,
                        shade_rgb(RAFTER, r.range(0.85, 1.2)),
                        BuildingMat::Oak,
                    );
                }
            }
        }
        p += RAFTER_GAP;
    }
    // A few laths still across, broken off ragged.
    let mut q = q0 + 0.2;
    while q < q1 {
        if r.chance(0.35) {
            let a0 = p0 + r.range(0.0, (p1 - p0) * 0.3);
            let a1 = p1 - r.range(0.0, (p1 - p0) * 0.3);
            let lift = 0.09;
            let (mut s0, mut s1) = (at(a0, q), at(a1, q));
            s0[1] += lift;
            s1[1] += lift;
            beam(o, s0, s1, 0.018, shade_rgb(RAFTER, 1.3), BuildingMat::Oak);
        }
        q += 0.35;
    }
}
