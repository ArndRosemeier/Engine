//! Lots: a street block cut into building plots that face the street, and
//! the yards left behind.

use super::clip::{difference, intersection, shape_area, shapes_to_polys, union, Shape};
use super::geom2::{
    clean_poly, dist_sq_point_seg, ensure_ccw, min_area_rect, poly_area, poly_centroid,
    rectangularity, simplify_closed, split_poly_by_line, Poly,
};
use super::rng::Rng;

/// A building plot; `front` is the edge on the street, `[ax, az, bx, bz]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Lot {
    /// The plot.
    pub poly: Poly,
    /// The street edge.
    pub front: [f64; 4],
    /// On more than one street.
    pub corner: bool,
}

/// Frontage and depth ranges (m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LotRules {
    /// Frontage width range.
    pub width: (f64, f64),
    /// Depth from the street.
    pub depth: (f64, f64),
}

/// Lots and yards.
#[derive(Clone, Debug, Default)]
pub struct Lots {
    /// The plots.
    pub lots: Vec<Lot>,
    /// What the plots left: back yards, gardens, courtyards.
    pub yards: Vec<Shape>,
}

fn edge_len(p: &[f64], i: usize) -> f64 {
    let n = p.len() / 2;
    let j = (i + 1) % n;
    (p[j * 2] - p[i * 2]).hypot(p[j * 2 + 1] - p[i * 2 + 1])
}

/// A ring of plots along every street edge of a block, round a yard.
pub fn perimeter_lots(blk: &Shape, rules: &LotRules, r: &mut Rng) -> Lots {
    let mut out = Lots::default();
    let outer = &blk.outer;
    let area = shape_area(blk);
    if area < rules.width.1 * rules.depth.1 * 1.3 {
        let parts = split_free(
            outer,
            area / if area > rules.width.1 * rules.depth.0 {
                2.0
            } else {
                1.0
            },
            r,
            1,
        );
        for q in parts {
            let front = front_edge(&q, outer).unwrap_or_else(|| longest_edge(&q));
            out.lots.push(Lot {
                poly: q,
                front,
                corner: true,
            });
        }
        return out;
    }
    let depth = r.range(rules.depth.0, rules.depth.1);
    let simp = ensure_ccw(simplify_closed(outer, 0.9));
    let n = simp.len() / 2;
    if n < 3 {
        return out;
    }
    let mut nrm = Vec::with_capacity(n * 2);
    for i in 0..n {
        let j = (i + 1) % n;
        let (dx, dz) = (simp[j * 2] - simp[i * 2], simp[j * 2 + 1] - simp[i * 2 + 1]);
        let mut l = dx.hypot(dz);
        if l == 0.0 {
            l = 1.0;
        }
        nrm.push(-dz / l);
        nrm.push(dx / l);
    }
    let mut inner = Vec::with_capacity(n * 2);
    for i in 0..n {
        let a = (i + n - 1) % n;
        let (mut bx, mut bz) = (nrm[a * 2] + nrm[i * 2], nrm[a * 2 + 1] + nrm[i * 2 + 1]);
        let bl = bx.hypot(bz);
        if bl < 1e-3 {
            bx = nrm[i * 2];
            bz = nrm[i * 2 + 1];
        } else {
            bx /= bl;
            bz /= bl;
        }
        let sc = (depth * 2.2).min(depth / (bx * nrm[i * 2] + bz * nrm[i * 2 + 1]).max(0.35));
        inner.push(simp[i * 2] + bx * sc);
        inner.push(simp[i * 2 + 1] + bz * sc);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| {
        edge_len(&simp, y)
            .partial_cmp(&edge_len(&simp, x))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut taken: Vec<Poly> = Vec::new();
    let min_lot = rules.width.0 * depth * 0.45;
    for i in order {
        let j = (i + 1) % n;
        let l = edge_len(&simp, i);
        if l < 2.0 {
            continue;
        }
        let strip = vec![
            simp[i * 2],
            simp[i * 2 + 1],
            simp[j * 2],
            simp[j * 2 + 1],
            inner[j * 2],
            inner[j * 2 + 1],
            inner[i * 2],
            inner[i * 2 + 1],
        ];
        let strip_clean: Vec<Shape> = union(&[strip])
            .into_iter()
            .filter(|sh| shape_area(sh) > 1.0)
            .collect();
        if strip_clean.is_empty() {
            continue;
        }
        let mut pieces = intersection(&shapes_to_polys(&strip_clean), std::slice::from_ref(outer));
        if !taken.is_empty() {
            pieces = difference(&shapes_to_polys(&pieces), &taken);
        }
        taken.extend(shapes_to_polys(&strip_clean));
        let (ax, az) = (simp[i * 2], simp[i * 2 + 1]);
        let (dx, dz) = ((simp[j * 2] - ax) / l, (simp[j * 2 + 1] - az) / l);
        for pc in pieces {
            let mut rest = ensure_ccw(clean_poly(&pc.outer, 0.05));
            if poly_area(&rest).abs() < min_lot {
                if poly_area(&rest).abs() > 20.0 {
                    out.yards.push(Shape {
                        outer: rest,
                        holes: vec![],
                    });
                }
                continue;
            }
            let (mut t0, mut t1) = (f64::INFINITY, f64::NEG_INFINITY);
            for k in 0..rest.len() / 2 {
                let t = (rest[k * 2] - ax) * dx + (rest[k * 2 + 1] - az) * dz;
                t0 = t0.min(t);
                t1 = t1.max(t);
            }
            let mut cuts_t = Vec::new();
            let mut t = t0;
            loop {
                let w = r.range(rules.width.0, rules.width.1);
                if t + w > t1 - rules.width.0 * 0.7 {
                    break;
                }
                t += w;
                cuts_t.push(t);
            }
            let mut lots_here: Vec<Poly> = Vec::new();
            for ct in cuts_t {
                let res = split_poly_by_line(&rest, ax + dx * ct, az + dz * ct, -dz, dx);
                if res.pieces.len() < 2 {
                    continue;
                }
                let along = |p: &Poly| {
                    let c = poly_centroid(p);
                    c[0] * dx + c[1] * dz
                };
                let mut ps = res.pieces;
                ps.sort_by(|p1, p2| {
                    along(p1)
                        .partial_cmp(&along(p2))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let last = ps.len() - 1;
                lots_here.push(ps[0].clone());
                for p in ps.iter().take(last).skip(1) {
                    lots_here.push(p.clone());
                }
                rest = ps.swap_remove(last);
            }
            // The TypeScript pushes the middle pieces after the first, then rest at the end: same set.
            lots_here.push(rest);
            for q0 in lots_here {
                let q = ensure_ccw(clean_poly(&q0, 0.05));
                if q.len() < 6 || poly_area(&q).abs() < 20.0 {
                    continue;
                }
                let fr = front_edge(&q, outer).or_else(|| front_edge(&q, &simp));
                match fr {
                    None => out.yards.push(Shape {
                        outer: q,
                        holes: vec![],
                    }),
                    Some(front) => {
                        let corner = count_front_edges(&q, &simp) > 1;
                        out.lots.push(Lot {
                            poly: q,
                            front,
                            corner,
                        });
                    }
                }
            }
        }
    }
    if !taken.is_empty() {
        for s in difference(std::slice::from_ref(outer), &taken) {
            if shape_area(&s) >= 30.0 {
                out.yards.push(s);
            }
        }
    }
    out
}

/// Splits across the long side until the pieces are near `target` m².
pub fn split_free(poly: &[f64], target: f64, r: &mut Rng, max_depth: u32) -> Vec<Poly> {
    let mut out = Vec::new();
    let mut stack: Vec<(Poly, u32)> = vec![(poly.to_vec(), 0)];
    while let Some((q, d)) = stack.pop() {
        let a = poly_area(&q).abs();
        if a < target * 1.6 || d >= max_depth {
            out.push(q);
            continue;
        }
        let o = min_area_rect(&q);
        let long_u = o.hu >= o.hv;
        let (lx, lz) = if long_u { (o.ux, o.uz) } else { (-o.uz, o.ux) };
        let c = poly_centroid(&q);
        let shift = r.range(-0.12, 0.12) * o.hu.max(o.hv);
        let res = split_poly_by_line(&q, c[0] + lx * shift, c[1] + lz * shift, -lz, lx);
        if res.pieces.len() < 2
            || res
                .pieces
                .iter()
                .any(|pc| rectangularity(pc) < 0.45 && poly_area(pc).abs() > 80.0)
        {
            out.push(q);
            continue;
        }
        for pc in res.pieces {
            stack.push((pc, d + 1));
        }
    }
    out
}

/// The longest edge of `q` lying on `outer` (the street side).
pub fn front_edge(q: &[f64], outer: &[f64]) -> Option<[f64; 4]> {
    let (mut best, mut bl) = (None, 0.0);
    let n = q.len() / 2;
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, az, bx, bz) = (q[i * 2], q[i * 2 + 1], q[j * 2], q[j * 2 + 1]);
        let l = (bx - ax).hypot(bz - az);
        if l < 2.5 || !on_outline((ax + bx) / 2.0, (az + bz) / 2.0, outer) {
            continue;
        }
        if l > bl {
            bl = l;
            best = Some([ax, az, bx, bz]);
        }
    }
    best
}

fn count_front_edges(q: &[f64], outer: &[f64]) -> usize {
    let n = q.len() / 2;
    (0..n)
        .filter(|&i| {
            let j = (i + 1) % n;
            let l = (q[j * 2] - q[i * 2]).hypot(q[j * 2 + 1] - q[i * 2 + 1]);
            l > 4.0
                && on_outline(
                    (q[i * 2] + q[j * 2]) / 2.0,
                    (q[i * 2 + 1] + q[j * 2 + 1]) / 2.0,
                    outer,
                )
        })
        .count()
}

fn on_outline(x: f64, z: f64, outer: &[f64]) -> bool {
    let n = outer.len() / 2;
    (0..n).any(|i| {
        let j = (i + 1) % n;
        dist_sq_point_seg(
            x,
            z,
            outer[i * 2],
            outer[i * 2 + 1],
            outer[j * 2],
            outer[j * 2 + 1],
        ) < 0.3
    })
}

/// The longest edge, `[ax, az, bx, bz]`.
pub fn longest_edge(q: &[f64]) -> [f64; 4] {
    let (mut best, mut bl) = ([0.0, 0.0, 1.0, 0.0], -1.0);
    let n = q.len() / 2;
    for i in 0..n {
        let j = (i + 1) % n;
        let l = (q[j * 2] - q[i * 2]).hypot(q[j * 2 + 1] - q[i * 2 + 1]);
        if l > bl {
            bl = l;
            best = [q[i * 2], q[i * 2 + 1], q[j * 2], q[j * 2 + 1]];
        }
    }
    best
}
