//! Each high path is a single unbroken sweep, from the inside of one
//! promenade to the next. The top tangents leave both trunks on the same
//! side so there is no landing seam, even when the trees differ in size.
use super::{rail, rib, Works};
use crate::pavilion::lantern;
use engine::{architecture::Walkway, prelude::*};
use std::f32::consts::{PI, TAU};

const STEPS: usize = 144;
const SPAN: usize = 48;
const Y: Vec3 = Vec3::Y;

pub(super) fn high_walk(
    deck: &mut Mesh,
    works: Option<&mut Works>,
    from: (Vec3, f32),
    to: (Vec3, f32),
    rise: f32,
    side: f32,
) -> EngineResult<Vec<Vec3>> {
    let dir = (to.0 - from.0).with_y(0.).normalize();
    let across = Y.cross(dir) * side;
    let coil = |(center, r): (Vec3, f32), sign: f32| {
        (0..=STEPS).map(move |i| {
            let t = i as f32 / STEPS as f32;
            let (s, c) = (TAU * t).sin_cos();
            let radial = across * c + dir * (s * sign);
            (center + radial * r + Y * (rise * t), 3.4)
        })
    };
    let mut path: Vec<_> = coil(from, 1.).collect();
    let end = coil(to, -1.).rev().collect::<Vec<_>>();
    let a = path[STEPS].0;
    for i in 1..SPAN {
        let t = i as f32 / SPAN as f32;
        let bow = (PI * t).sin().powi(2);
        let p = a.lerp(end[0].0, t) + (Y * 4.2 + across * 8.) * bow;
        path.push((p, 3.4 + 0.7 * bow.powi(4)));
    }
    path.extend(end);
    let sweep = Walkway::new(&path)?;
    deck.append_translated(&sweep.mesh(0.42, rgb(161, 133, 87))?, Vec3::ZERO)?;
    if let Some(w) = works {
        let edges: Vec<_> = sweep.edges().collect();
        dress(w, &edges, from.0, to.0)?;
    }
    Ok(path.into_iter().map(|(p, _)| p).collect())
}

fn dress(w: &mut Works, edges: &[[Vec3; 2]], from: Vec3, to: Vec3) -> EngineResult<()> {
    for k in 0..2 {
        // The chord error at three treads per rail section is under 4 cm.
        let edge: Vec<_> = edges.iter().step_by(3).map(|p| p[k]).collect();
        rail(w, &edge)?;
        for (i, p) in edge.iter().enumerate().step_by(8) {
            let tip = *p + Y * 1.65;
            rib(&mut w.frame, &[(*p, 0.15), (tip, 0.08)], rgb(126, 77, 41))?;
            lantern(w, tip, 0.38)?;
            if i % 16 == 0 && k == 0 {
                w.lamps.push(tip + Y * 0.22);
            }
        }
        let span = &edges[STEPS..=STEPS + SPAN];
        let arch: Vec<_> = span
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let t = (2. * i as f32 / SPAN as f32 - 1.).abs();
                (e[k] - Y * (0.54 + 8. * t.powi(4)), 0.31 + t * t * 0.73)
            })
            .collect();
        rib(&mut w.frame, &arch, rgb(118, 76, 43))?;
        for i in (0..=SPAN).step_by(4) {
            let j = if i < SPAN / 2 { i + 3 } else { i - 3 };
            rib(
                &mut w.frame,
                &[(arch[i].0, 0.21), (span[j][k], 0.11)],
                rgb(149, 98, 56),
            )?;
        }
        // Tie the springing of the arch into the trunk below the stairs.
        for (center, i) in [(from, 0), (to, SPAN)] {
            let tip = arch[i].0;
            let root = center.with_y(tip.y - 5.);
            rib(
                &mut w.frame,
                &[
                    (root, 1.55),
                    (root.lerp(tip, 0.45) + Y * 1.6, 1.15),
                    (tip, 1.02),
                ],
                rgb(118, 76, 43),
            )?;
        }
        for i in (STEPS..STEPS + SPAN).step_by(12) {
            let run: Vec<_> = edges[i..=i + 6].iter().map(|e| e[k]).collect();
            w.ivy
                .hang(&run, (edges[i][k] - edges[i][1 - k]).normalize());
        }
    }
    for (center, reverse) in [(from, false), (to, true)] {
        let edge = |i| edges[if reverse { edges.len() - 1 - i } else { i }];
        for i in 0..STEPS {
            tread(&mut w.decor, edge(i), edge(i + 1), reverse, i)?;
        }
        // Growing brackets stay above the lower promenade.
        for i in (60..=STEPS).step_by(12) {
            let [a, b] = edge(i);
            let foot = center + Y * (a.y - center.y - 5.);
            let tip = a.lerp(b, 0.5) - Y * 0.28;
            rib(
                &mut w.frame,
                &[
                    (foot, 1.2),
                    (foot.lerp(tip, 0.55) + Y * 1.46, 0.62),
                    (tip, 0.33),
                ],
                rgb(135, 85, 46),
            )?;
        }
    }
    Ok(())
}

// The physical mesh stays a smooth incline. Each visible tread is at
// most one riser (16 cm) above it, including on the inside of the curve.
fn tread(
    out: &mut Mesh,
    low: [Vec3; 2],
    high: [Vec3; 2],
    reverse: bool,
    i: usize,
) -> EngineResult<()> {
    let [a, b] = low;
    let [c, d] = high;
    let lip = high[0].y + 0.008;
    let top = if i.is_multiple_of(9) {
        rgb(223, 175, 89)
    } else {
        rgb(174, 127, 74)
    };
    for (face, color) in [
        (
            [a.with_y(lip), c.with_y(lip), d.with_y(lip), b.with_y(lip)],
            top,
        ),
        ([a, a.with_y(lip), b.with_y(lip), b], rgb(106, 69, 39)),
    ] {
        let mut ids = Vec::new();
        for p in face {
            let id = out.add_point(p)?;
            out.set_point_color(id, color)?;
            ids.push(id);
        }
        if reverse {
            ids.reverse();
        }
        out.add_face(&ids)?;
    }
    Ok(())
}

#[test]
#[ignore = "full"]
fn stair_heads_clear_the_growing_trees() -> EngineResult<()> {
    let sites = crate::city::sites()?;
    let layout = super::layout(
        &sites,
        crate::Design {
            style: crate::Style::Arbor,
            ..Default::default()
        },
        crate::city::STREETS,
        None,
    )?;
    let high = &layout.paths[crate::city::STREETS.len()..];
    assert_eq!(high.len(), 3);
    for route in high {
        assert!(route[STEPS].y - route[0].y >= 19.);
        for p in route {
            let head = *p + Y * 1.95;
            for site in &sites {
                let local = head - site.base.position;
                if local.with_y(0.).length() > 70. {
                    continue;
                }
                for limb in site.tree.limbs() {
                    if limb.joints[0].center.y > local.y + 24. {
                        continue;
                    }
                    for pair in limb.joints.windows(2) {
                        let delta = pair[1].center - pair[0].center;
                        let t = ((local - pair[0].center).dot(delta) / delta.length_squared())
                            .clamp(0., 1.);
                        let radius = pair[0].radius * (1. - t) + pair[1].radius * t;
                        let gap = local.distance(pair[0].center + delta * t) - 1.15 * radius;
                        assert!(
                            gap > 0.55,
                            "{head:?} meets {:?}, clearance {gap}",
                            limb.kind
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
