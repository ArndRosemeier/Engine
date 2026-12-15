//! Flush paving, built with the harbour before its normal material split.
//! The cross-section follows the plan on both LODs. No second surface,
//! overlay texture, extra collision, or per-frame work.
use super::{shade, BuildingMat, DVec2, HarbourPlan, Out, Rgb, COPING, PAVING};
use crate::proc::Noise;

// From water to warehouses. The hauling lane has a pale binding course,
// two worn wheel lines and a drain on the landward side.
const ROWS: [f64; 23] = [
    0., 0.045, 0.11, 0.17, 0.195, 0.22, 0.27, 0.34, 0.38, 0.401, 0.43, 0.46, 0.506, 0.527, 0.56,
    0.62, 0.66, 0.68, 0.707, 0.728, 0.8, 0.9, 1.,
];

#[derive(Clone, Copy)]
struct Sample {
    p: DVec2,
    uv: [f64; 2],
    tint: Rgb,
}

fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    std::array::from_fn(|i| (a[i] as f64 + (b[i] as f64 - a[i] as f64) * t).round() as u8)
}

fn weather(noise: &Noise, p: DVec2, across: f64) -> Rgb {
    let (x, z) = (p.x as f32, p.y as f32);
    let blotch = noise.fbm2(x * 0.28, z * 0.28, 3, 2.1, 0.56) as f64;
    let grain = noise.sample2(x * 1.73, z * 1.73) as f64;
    let shoulder = (across - 0.46).abs();
    let damp = (0.13 + shoulder * 0.8 + 1.25 * blotch + grain * 0.19).clamp(0., 1.);
    let base = if across < 0.195 {
        [76, 91, 87]
    } else {
        [104, 76, 53]
    };
    let tint = mix(PAVING, base, damp);
    // Discontinuous tracks. Abrasion reveals pale stone beside the ruts.
    let track = (0.39 + 0.51 * blotch + 0.38 * grain).clamp(0., 0.8);
    let wheel = ((across - 0.401).abs().min((across - 0.527).abs()) / 0.027).min(1.);
    shade(tint, 1.06 + grain * 0.14 - (1. - wheel) * track)
}

/// Lay each course directly between corresponding water and inland points.
/// Accumulated metres keep stone joints in register around bends.
pub(super) fn lay(o: &mut Out, h: &HarbourPlan, detail: bool) {
    let noise = Noise::new(0x5ea7);
    let pt = |a: &[f64], i: usize| DVec2::new(a[2 * i], a[2 * i + 1]);
    let y = h.quay_y;
    let mut run = 0.;
    for i in 0..(h.edge.len() / 2).saturating_sub(1) {
        let (a, b) = (pt(&h.edge, i), pt(&h.edge, i + 1));
        let (d, c) = (pt(&h.back, i), pt(&h.back, i + 1));
        let length = a.distance(b);
        // On a very tight bend the two original triangles may meet in a
        // concave panel. Subdividing it as a rectangular grid would fold.
        let turns = [
            (b - a, c - b),
            (c - b, d - c),
            (d - c, a - d),
            (a - d, b - a),
        ];
        let turn = (b - a).perp_dot(c - b);
        if turns.iter().any(|&(u, v)| u.perp_dot(v) * turn <= 0.) {
            let corners = [a, b, c, d];
            o.quad(
                corners.map(|p| [p.x, y, p.y]),
                [0., 1., 0.],
                corners.map(|p| p.to_array()),
                BuildingMat::Flags,
                PAVING,
            );
            run += length;
            continue;
        }
        let count = if detail { 8 } else { 2 };
        let column = |k: usize| {
            let t = k as f64 / count as f64;
            let front = a.lerp(b, t);
            let back = d.lerp(c, t);
            let depth = front.distance(back);
            ROWS.map(|r| {
                let p = front.lerp(back, r);
                Sample {
                    p,
                    uv: [run + length * t, depth * r],
                    tint: weather(&noise, p, r),
                }
            })
        };
        let mut left = column(0);
        for k in 1..=count {
            let right = column(k);
            for j in 0..ROWS.len() - 1 {
                let corners = [left[j], right[j], right[j + 1], left[j + 1]];
                let course = match j {
                    // A change of bond and stone at the margins, with
                    // a shadowed joint down the middle of the gutter.
                    3 | 16 | 18 => Some(COPING),
                    4 => Some([121, 115, 98]),
                    17 => Some([65, 65, 59]),
                    _ => None,
                };
                let uv = corners.map(|s| {
                    let [u, v] = s.uv;
                    if course.is_some() {
                        [v * 0.8, -u]
                    } else if !(3..=18).contains(&j) {
                        [u * 0.8, v * 0.8]
                    } else {
                        [u, v]
                    }
                });
                let start = o.m.tint.len();
                o.quad(
                    corners.map(|s| [s.p.x, y, s.p.y]),
                    [0., 1., 0.],
                    uv,
                    BuildingMat::Flags,
                    PAVING,
                );
                // Out writes the four vertices in corner order, correcting
                // winding only in its indices.
                for (dst, s) in o.m.tint[start..].iter_mut().zip(corners) {
                    *dst = course.map_or(s.tint, |stone| mix(s.tint, stone, 0.79));
                }
            }
            left = right;
        }
        run += length;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::harbour::harbour_mesh;

    #[test]
    #[ignore = "full"]
    fn paving_covers_a_bend_once_and_keeps_the_same_seams_at_both_distances() {
        let plan = HarbourPlan {
            edge: vec![0., 0., 4., 0., 8., 1.],
            back: vec![0., 12., 3., 12., 6., 13.],
            out: vec![0., -1., 0., -1., 0., -1.],
            quay: vec![0., 0., 4., 0., 8., 1., 6., 13., 3., 12., 0., 12.],
            quay_y: 2.,
            piers: vec![],
            berths: vec![],
            mole: vec![],
            light: None,
            landing_y: 2.,
        };
        let draw = |detail| {
            let m = harbour_mesh(&plan, &|_, _| 0., [0., 0., 0.], detail);
            let strip = (ROWS.len() - 1) * 4;
            let panel = strip * if detail { 8 } else { 2 };
            let n = 2 * panel;
            assert!(m.position[..n].iter().all(|p| p[1] == 2.));
            assert!(m.mat[..n].iter().all(|&mat| mat == BuildingMat::Flags));
            assert!(m.tint[..n].iter().any(|c| c[0] < 110));
            let mut area = 0.;
            for t in m.index[..n / 4 * 6].chunks_exact(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| {
                    let [x, _, z] = m.position[i as usize];
                    DVec2::new(x as f64, z as f64)
                });
                let up = (c - a).perp_dot(b - a);
                assert!(up > 0.);
                area += up * 0.5;
            }
            // Two trapezoids of area 42 and 43.5 square metres.
            assert!((area - 85.5).abs() < 0.001, "{area}");
            let vertex = |i: usize| (m.position[i], m.tint[i], m.uv[i]);
            (0..strip)
                .step_by(4)
                .map(|k| {
                    let seam = vertex(panel + k);
                    assert_eq!(vertex(panel - strip + k + 1), seam);
                    seam
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(true), draw(false));
    }
}
