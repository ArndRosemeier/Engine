//! An open vault marks each landing. Keep the centre free to pass under.
use crate::crossing::{lancet, rib};
use engine::prelude::*;

/// Per-face vertices retain the sharp change of reflection across each cut.
/// The shader reconstructs the third barycentric coordinate for the bevel.
pub(super) fn facet(glass: &mut Mesh, [a, b, c]: [Vec3; 3], color: Color) -> EngineResult<()> {
    let n = (b - a).cross(c - a).normalize();
    let mut ids = Vec::new();
    for (p, uv) in [(a, [0., 0.]), (b, [1., 0.]), (c, [0., 1.])] {
        let id = glass.add_point(p)?;
        glass.set_point_normal(id, n)?;
        glass.set_point_color(id, color)?;
        glass.set_point_uv(id, uv)?;
        ids.push(id);
    }
    glass.add_face(&ids)?;
    ids.reverse();
    glass.add_face(&ids)
}

pub(super) fn petal(
    out: &mut Mesh,
    glass: &mut Mesh,
    a: Vec3,
    tip: Vec3,
    across: Vec3,
    width: f32,
) -> EngineResult<()> {
    let front = (tip - a).cross(across).normalize();
    let axis = front.cross(tip - a).normalize();
    let ridge = [
        a,
        a.lerp(tip, 0.28) + front * width * 0.52,
        a.lerp(tip, 0.57) + front * width * 0.82,
        a.lerp(tip, 0.79) + front * width * 0.32,
        tip,
    ];
    let tones = [
        rgba(37, 84, 150, 122),
        rgba(99, 167, 213, 88),
        rgba(183, 225, 249, 115),
        rgba(61, 131, 170, 76),
    ];
    for (side, sign) in [-1., 1.].into_iter().enumerate() {
        let d = axis * width * sign;
        let rim = [
            a,
            a.lerp(tip, 0.20) + d * 0.67,
            a.lerp(tip, 0.44) + d,
            a.lerp(tip, 0.67) + d * 0.76,
            tip,
        ];
        for i in 0..4 {
            if i != 3 {
                facet(
                    glass,
                    [rim[i], rim[i + 1], ridge[i + 1]],
                    tones[(i + side * 2) % 4],
                )?;
            }
            if i != 0 {
                facet(
                    glass,
                    [rim[i], ridge[i + 1], ridge[i]],
                    tones[(i + 1 + side) % 4],
                )?;
            }
        }
        rib(out, &rim.map(|p| (p, 0.056)), rgb(197, 218, 236))?;
    }

    rib(out, &ridge.map(|p| (p, 0.029)), rgb(235, 202, 137))
}

pub fn vault(
    out: &mut Mesh,
    glow: &mut Mesh,
    panes: &mut Vec<PreparedMesh>,
    back: [Vec3; 2],
    entry: [Vec3; 2],
) -> EngineResult<()> {
    let mut glass = Mesh::new();
    let y = Vec3::Y;
    let across = (back[1] - back[0]).normalize();
    let center = back[0].lerp(back[1], 0.5);
    let front = entry[0].lerp(entry[1], 0.5);
    let apex = center.lerp(front, 0.42) + y * 18.;
    for i in 0..2 {
        let a = back[i];
        let b = entry[i];
        let d = (b - a).normalize();
        lancet(out, a, b, 9., 0.38)?;
        lancet(out, a, b, 12., 0.19)?;
        petal(out, &mut glass, a, a + y * 16. - d * 1.6, d, 1.35)?;
        petal(out, &mut glass, b, b + y * 12. + d * 2.2, d, 1.04)?;
        let sill = a.lerp(b, 0.5);
        petal(out, &mut glass, sill + y * 6., apex, d, 2.15)?;
        for p in [a, b] {
            let control = p + y * 9.5;
            let path: [_; 17] = std::array::from_fn(|j| {
                let t = j as f32 / 16.;
                (
                    p.lerp(control, t).lerp(control.lerp(apex, t), t),
                    0.32 - 0.24 * t,
                )
            });
            rib(out, &path, rgb(194, 214, 228))?;
        }
    }
    lancet(out, back[0], back[1], 13., 0.44)?;
    lancet(out, entry[0], entry[1], 9.5, 0.32)?;
    petal(
        out,
        &mut glass,
        center + y * 12.9,
        apex + y * 3.,
        across,
        2.18,
    )?;
    petal(out, &mut glass, front + y * 9.4, apex, across, 1.86)?;
    panes.push(glass.prepare());
    let hook = front.lerp(center, 0.48);
    rib(
        out,
        &[(hook + y * 17., 0.07), (hook + y * 8., 0.095)],
        rgb(214, 171, 89),
    )?;
    rib(
        glow,
        &[
            (hook + y * 8.6, 0.03),
            (hook + y * 6.7, 0.52),
            (hook + y * 4.8, 0.027),
        ],
        rgb(255, 176, 68),
    )?;
    Ok(())
}
