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

// A flush iron grille occupies the cover itself. The slots are dark
// insets, so there is no hole at the surface and nothing to trip over.
fn grille(o: &mut Out, y: f64, corners: [Sample; 4]) {
    let [a, b, c, d] = corners.map(|s| s.p);
    let at = |u, v| a.lerp(b, u).lerp(d.lerp(c, u), v);
    let mut inset = |u0, u1, v0, v1, tint| {
        let p = [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)];
        o.quad(
            p.map(|q| [q.x, y, q.y]),
            [0., 1., 0.],
            p.map(|q| q.to_array()),
            BuildingMat::Iron,
            tint,
        );
    };
    // Hammered iron already has a dark albedo. A second dark tint
    // flattens the bars and openings into a black rectangle in shade.
    let rim = [255, 207, 135];
    inset(0., 1., 0., 0.12, rim);
    inset(0., 1., 0.88, 1., rim);
    for j in 0..11 {
        let colour = if j % 2 == 1 {
            [20, 23, 21]
        } else {
            [255, 251, 233]
        };
        inset(j as f64 / 11., (j + 1) as f64 / 11., 0.12, 0.88, colour);
    }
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
            // Vary individual coping blocks inside a section. Keep
            // the end samples identical on either side of every join.
            let stone = if detail && k > 1 && k < count {
                super::wobble((i * 8 + k) as u32, 0x7ab5)
            } else {
                0.
            };

            for j in 0..ROWS.len() - 1 {
                let corners = [left[j], right[j], right[j + 1], left[j + 1]];
                let grate = i % 3 == 2 && (4..=5).contains(&k);
                if detail && j == 17 && grate {
                    grille(o, y, corners);
                    continue;
                }
                let course = match j {
                    // A change of bond and stone at the margins, with
                    // a shadowed joint down the middle of the gutter.
                    3 | 16 | 18 => Some(shade(COPING, 0.94 + stone * 0.22)),
                    4 => Some(shade([142, 135, 117], 1. - stone * 0.1)),
                    17 => Some(shade([121, 106, 92], 1. + stone * 0.43)),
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
                    *dst = course.map_or(s.tint, |stone| mix(s.tint, stone, 0.65));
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
    fn grille_replaces_exactly_one_cover_without_overlap() {
        use crate::settlement::building::{BuildingMesh, Frame};
        let mut out = Out {
            t: Frame {
                cx: 0.,
                cz: 0.,
                ux: 1.,
                uz: 0.,
                vx: 0.,
                vz: 1.,
                y: 0.,
                o: [0.; 3],
            },
            m: BuildingMesh::default(),
            dress: false,
            open: false,
        };
        let corners = [[0., 0.], [1., 0.], [0.9, 0.5], [0.1, 0.5]];
        grille(
            &mut out,
            2.,
            corners.map(|uv| Sample {
                p: DVec2::from_array(uv),
                uv,
                tint: PAVING,
            }),
        );
        let mesh = out.m;
        assert!(mesh.mat.iter().all(|m| *m == BuildingMat::Iron));
        assert!(mesh.position.iter().all(|p| p[1] == 2.));
        assert!(mesh.tint.iter().any(|c| c[1] >= 230));
        assert!(mesh.tint.iter().any(|c| c[1] < 30));
        let area: f32 = mesh
            .index
            .chunks_exact(3)
            .map(|indices| {
                let [a, b, c] = [indices[0], indices[1], indices[2]]
                    .map(|i| glam::Vec3::from_array(mesh.position[i as usize]));
                (b - a).cross(c - a).y * 0.5
            })
            .sum();
        assert!((area - 0.45).abs() < 0.00001);
    }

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
