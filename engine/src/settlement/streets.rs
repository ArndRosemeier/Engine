//! Organic street cuts: a polygon split again and again across its long side,
//! with a jittered angle and offset, until the pieces are block sized. The
//! cuts are the streets.

use crate::flat;
use std::collections::VecDeque;

use super::geom2::{min_area_rect, poly_area, poly_centroid, split_poly_by_line, Poly};
use super::rng::Rng;

/// Finished pieces and the cut lines.
#[derive(Clone, Debug, Default)]
pub struct Cuts {
    /// The pieces (block sized).
    pub pieces: Vec<Poly>,
    /// The cut lines, `[ax, az, bx, bz]`.
    pub cuts: Vec<[f64; 4]>,
}

/// Splits `poly` into pieces near `block` = (short, long) metres. Cut lines
/// shorter than `min_cut` become no street.
pub fn organic_cuts(poly: &[f64], block: (f64, f64), rng: &mut Rng, min_cut: f64) -> Cuts {
    let (short_t, long_t) = block;
    let mut out = Cuts::default();
    let mut queue: VecDeque<(Poly, u32)> = VecDeque::from([(poly.to_vec(), 0)]);
    let sliver = |q: &Poly| poly_area(q).abs() < short_t * short_t * 0.35;
    let keep = |chords: &[[f64; 4]], cuts: &mut Vec<[f64; 4]>| {
        for ch in chords {
            if flat::dist([ch[2], ch[3]], [ch[0], ch[1]]) > min_cut {
                cuts.push(*ch);
            }
        }
    };
    let mut guard = 0;
    while !queue.is_empty() && guard < 600 {
        guard += 1;
        let (p, depth) = queue.pop_front().unwrap();
        let area = poly_area(&p).abs();
        let obb = min_area_rect(&p);
        let long_len = obb.hu.max(obb.hv) * 2.0;
        let short_len = obb.hu.min(obb.hv) * 2.0;
        if (area < short_t * long_t * 1.35 && long_len < long_t * 1.4)
            || (short_len < short_t * 0.9 && long_len < long_t * 1.6)
        {
            out.pieces.push(p);
            continue;
        }
        let long_u = obb.hu >= obb.hv;
        let (lx, lz) = if long_u {
            (obb.ux, obb.uz)
        } else {
            (-obb.uz, obb.ux)
        };
        let c = poly_centroid(&p);
        let ja = rng.range(-0.3, 0.3);
        let (nx, nz) = (lx * ja.cos() - lz * ja.sin(), lx * ja.sin() + lz * ja.cos());
        let shift = rng.range(-0.18, 0.18) * long_len;
        let res = split_poly_by_line(&p, c[0] + nx * shift, c[1] + nz * shift, -nz, nx);
        if res.pieces.len() < 2 {
            out.pieces.push(p);
            continue;
        }
        if res.pieces.iter().any(sliver) {
            let r2 = if depth < 3 {
                Some(split_poly_by_line(&p, c[0], c[1], -lz, lx))
            } else {
                None
            };
            match r2 {
                Some(r2) if r2.pieces.len() >= 2 && !r2.pieces.iter().any(sliver) => {
                    keep(&r2.chords, &mut out.cuts);
                    for q in r2.pieces {
                        queue.push_back((q, depth + 1));
                    }
                }
                _ => out.pieces.push(p),
            }
            continue;
        }
        keep(&res.chords, &mut out.cuts);
        for q in res.pieces {
            queue.push_back((q, depth + 1));
        }
    }
    for (q, _) in queue {
        out.pieces.push(q);
    }
    out
}
