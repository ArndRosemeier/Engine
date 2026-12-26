//! Sweeps, rails and ornaments follow the same measured path as the deck.
use super::Works;
use crate::wood;
use engine::flat;
use engine::{
    architecture::{sweep, Section, Walkway},
    prelude::*,
};
use std::f32::consts::{PI, TAU};
pub(crate) fn rib(out: &mut Mesh, path: &[(Vec3, f32)], color: Color) -> EngineResult<()> {
    // Spend sides on silhouettes. The narrow jewellery and foliage
    // account for most of the individual sweeps in a city.
    let sides = if path.iter().all(|&(_, r)| r <= 0.11) {
        4
    } else if path.iter().all(|&(_, r)| r < 0.27) {
        6
    } else if path.iter().all(|&(_, r)| r < 1.) {
        8
    } else {
        12
    };
    let shape: [_; 12] = std::array::from_fn(|i| Vec2::from_angle(TAU * i as f32 / sides as f32));
    let samples: Vec<_> = path
        .iter()
        .map(|&(center, r)| Section {
            center,
            scale: Vec2::splat(r),
        })
        .collect();
    out.append_translated(
        &sweep(&shape[..sides], &samples, Vec3::Y, color)?,
        Vec3::ZERO,
    )
}

pub(crate) fn lancet(
    out: &mut Mesh,
    a: Vec3,
    b: Vec3,
    height: f32,
    width: f32,
) -> EngineResult<()> {
    let tip = (a + b) * 0.5 + Vec3::Y * height;
    for p in [a, b] {
        let control = p + Vec3::Y * (height * 0.68);
        let path: [_; 7] = std::array::from_fn(|i| {
            let t = i as f32 / 6.;
            (
                p.lerp(control, t).lerp(control.lerp(tip, t), t),
                width * (1.1 - t * 0.71),
            )
        });
        rib(out, &path, rgb(223, 225, 222))?;
    }
    Ok(())
}

pub fn rail(w: &mut Works, edge: &[Vec3]) -> EngineResult<()> {
    for pair in edge.windows(2) {
        let v = (pair[1] - pair[0]).with_y(0.);
        w.solids.push(Solid::cuboid(
            pair[0].lerp(pair[1], 0.5) + Vec3::Y * 0.56,
            Vec3::new(
                0.10,
                0.72 + (pair[0].y - pair[1].y).abs() * 0.5,
                v.length() * 0.5 + 0.025,
            ),
            flat::yaw_of(v),
        ));
    }
    if w.design.style == crate::Style::Arbor {
        return crate::wood::rail(&mut w.timber, edge);
    }
    w.panes.push(rail_glass(edge)?);
    let out = &mut w.frame;
    let gold = rgb(214, 186, 128);
    for (height, r, col) in [
        (-0.49, 0.12, gold),
        (-0.11, 0.19, rgb(172, 199, 210)),
        (1.13, 0.085, gold),
    ] {
        let path: Vec<_> = edge.iter().map(|p| (*p + Vec3::Y * height, r)).collect();
        rib(out, &path, col)?;
    }
    for pair in edge.windows(3).step_by(2) {
        lancet(out, pair[0], pair[2], 1.13, 0.083)?;
    }
    Ok(())
}

/// How far below the deck's edge the braces of a span begin, and how thick.
const BRACE_DROP_M: f32 = 2.98;
const BRACE_R: f32 = 0.24;

/// A drop hangs from the deck wherever braces begin and holds their feet:
/// without it they would end in the open air as if sawn off.
fn pendants(out: &mut Mesh, edge: &[Vec3], color: Color) -> EngineResult<()> {
    for i in [4, 12, 20, 28, 36] {
        let p = edge[i];
        rib(
            out,
            // Its top ends inside the deck, never in the plane one walks on.
            &[
                (p - Vec3::Y * 0.25, 0.22),
                (p - Vec3::Y, 0.47),
                (p - Vec3::Y * (BRACE_DROP_M - 0.25), BRACE_R * 1.35),
                (p - Vec3::Y * (BRACE_DROP_M + 0.2), BRACE_R * 1.6),
                (p - Vec3::Y * (BRACE_DROP_M + 1.6), 0.022),
            ],
            color,
        )?;
    }
    Ok(())
}

fn brace(out: &mut Mesh, foot: Vec3, span: Vec3, color: Color) -> EngineResult<()> {
    let path: [_; 13] = std::array::from_fn(|i| {
        let t = i as f32 / 12.;
        let lift = (1. - t).powi(3) * (BRACE_DROP_M - 0.53) + 0.53;
        (foot.lerp(span, t * t) - Vec3::Y * lift, BRACE_R - 0.15 * t)
    });
    rib(out, &path, color)
}

pub(super) fn span(
    w: Option<&mut Works>,
    deck: &mut Mesh,
    start: Vec3,
    end: Vec3,
    gate: bool,
) -> EngineResult<Vec<[Vec3; 2]>> {
    let run = (end - start).with_y(0.);
    let lateral = Vec3::Y.cross(run.normalize());
    let path: [_; 41] = std::array::from_fn(|i| {
        let t = i as f32 / 40.;
        let u = ((t - 0.1) / 0.8).clamp(0., 1.);
        let arch = (PI * u).sin().powi(2);
        let width = 4.4 + (if gate { 7.8 } else { 4. }) * ((1. - 2. * t).powi(6));
        let lift = (run.length() * 0.045).min(5.2);
        (
            start.lerp(end, t) + (Vec3::Y + lateral * 1.18) * lift * arch,
            width,
        )
    });
    let route = Walkway::new(&path)?;
    deck.append_translated(&route.mesh(0.61, rgb(194, 205, 217))?, Vec3::ZERO)?;
    let edges: Vec<_> = route.edges().collect();
    let Some(w) = w else { return Ok(edges) };
    for side in 0..2 {
        let edge: Vec<_> = edges.iter().map(|v| v[side]).collect();
        rail(w, &edge)?;
        let (out, drop, arm) = match w.design.style {
            crate::Style::Crystal => (&mut w.frame, rgb(158, 194, 228), rgb(184, 206, 214)),
            crate::Style::Arbor => (&mut w.timber, wood::old(), wood::fresh()),
        };
        pendants(out, &edge, drop)?;
        for triple in edge[4..=36].windows(9).step_by(8) {
            for i in [0, 8] {
                brace(out, triple[i], triple[4], arm)?;
            }
        }
        let normal = (edge[0] - start).normalize();
        for i in [0, 10, 26, 36] {
            w.ivy.hang(&edge[i..=i + 4], normal);
        }
    }
    if gate && w.design.style == crate::Style::Crystal {
        for (back, entry) in [(0, 4), (40, 36)] {
            crate::gate::vault(
                &mut w.frame,
                &mut w.glow,
                &mut w.panes,
                edges[back],
                edges[entry],
            )?;
            for p in edges[back].into_iter().chain(edges[entry]) {
                w.solids.push(Solid::post(p, 0.46, 4.));
            }
            w.lamps.push(path[back].0 + Vec3::Y * 5.);
        }
    }
    inlay(&mut w.frame, &edges)?;
    Ok(edges)
}

fn inlay(out: &mut Mesh, edges: &[[Vec3; 2]]) -> EngineResult<()> {
    for s in [-1., 1.] {
        for (off, radius, col) in [
            (0.076, 0.052, rgb(81, 117, 127)),
            (0.105, 0.021, rgb(215, 159, 67)),
        ] {
            let path: Vec<_> = edges
                .iter()
                .map(|[a, b]| {
                    let p = a.lerp(*b, 0.5 + s * (0.5 - off));
                    (p + Vec3::Y * 0.006, radius)
                })
                .collect();
            rib(out, &path, col)?;
        }
    }
    Ok(())
}

fn rail_glass(edge: &[Vec3]) -> EngineResult<PreparedMesh> {
    let mut pane = Mesh::new();
    for pair in edge.windows(2) {
        let n = (pair[1] - pair[0]).cross(Vec3::Y).normalize();
        let mut ids = Vec::new();
        for (i, t) in [(0, 0.), (1, 0.), (1, 1.), (0, 1.)] {
            let id = pane.add_point(pair[i] + Vec3::Y * (0.04 + t * 1.03))?;
            pane.set_point_color(id, rgba(62, 132, 194, 31))?;
            pane.set_point_normal(id, n)?;
            pane.set_point_uv(id, [2. + t, i as f32])?;
            ids.push(id);
        }
        pane.add_face(&ids)?;
        ids.reverse();
        pane.add_face(&ids)?;
    }
    Ok(pane.prepare())
}
