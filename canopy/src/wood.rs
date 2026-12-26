//! Branches divide into the next storey. Orchard crowns shade the bays
//! and the crown hall opens onto the river through a woven basket of roots.
use crate::{
    crossing::{rib, Works},
    pavilion::{hoop, lantern},
};
use engine::prelude::*;
use std::f32::consts::{PI, TAU};

const Y: Vec3 = Vec3::Y;

/// Tints over the oak of `Works::timber`, which is dark by itself.
pub fn fresh() -> Color {
    rgb(255, 228, 184)
}
pub fn old() -> Color {
    rgb(226, 190, 146)
}

fn branch(
    out: &mut Mesh,
    base: Vec3,
    tip: Vec3,
    bend: Vec3,
    r: f32,
    tip_r: f32,
) -> EngineResult<()> {
    let path: [_; 11] = std::array::from_fn(|i| {
        let t = i as f32 / 10.;
        let k = (PI * t).sin();
        (
            base.lerp(tip, t) + bend * k,
            tip_r + (r - tip_r) * (1. - t).powi(2),
        )
    });
    rib(out, &path, fresh())
}

pub fn bough(out: &mut Mesh, c: Vec3, root: Vec3, rim: Vec3, d: Vec3) -> EngineResult<()> {
    let joint = c.lerp(rim, 0.62) - Y * 3.;
    branch(out, root, joint, Y * 4. - d * 3., 2.6, 0.98)?;
    for sign in [-1., 1.] {
        branch(
            out,
            joint,
            rim - Y * 0.45,
            Y.cross(d) * sign * 1.4,
            1.,
            0.24,
        )?;
    }
    Ok(())
}

pub fn rail(out: &mut Mesh, edge: &[Vec3]) -> EngineResult<()> {
    for (height, thick) in [(-0.27, 0.34), (1.13, 0.09)] {
        let path: Vec<_> = edge.iter().map(|p| (*p + Y * height, thick)).collect();
        rib(out, &path, old())?;
    }
    // Weave a pair of stems under the rail. Subdivide long bridge sections.
    for pair in edge.windows(2) {
        let n = (pair[0].distance(pair[1]) / 2.4).ceil().max(1.) as usize;
        for j in 0..n {
            let pt = |k| pair[0].lerp(pair[1], k as f32 / n as f32);
            let (a, b) = (pt(j), pt(j + 1));
            for (start, end) in [(a, b), (b, a)] {
                branch(out, start, end + Y * 1.13, Y * 0.26, 0.09, 0.038)?;
            }
        }
    }
    Ok(())
}

pub fn bower(w: &mut Works, c: Vec3, d: Vec3, style: usize) -> EngineResult<()> {
    let side = Y.cross(d);
    let h = [8.4, 12., 9., 16., 10.][style % 5];
    let top = c + Y * h + d * 1.1;
    for sign in [-1., 1.] {
        let foot = c + side * sign * 4.45;
        w.solids.push(Solid::post(foot, 0.92, h));
        let fork = foot + Y * (h * 0.57) + side * sign * 0.83;
        branch(&mut w.timber, foot - Y * 0.3, fork, d * 0.63, 1.02, 0.43)?;
        for offset in [-3.7, 0., 3.7] {
            // The outer branches carry the hoop of the roof.
            let tip = top + d * offset * 1.15;
            branch(
                &mut w.timber,
                fork,
                tip,
                Y * 1.2 + side * sign * 0.88,
                0.53,
                0.15,
            )?;
            let root = foot + d * offset;
            if offset != 0. {
                w.solids.push(Solid::post(root, 0.5, 4.));
                // It leans, so its cut foot has to end inside the floor.
                branch(
                    &mut w.timber,
                    root - Y * 0.32,
                    fork,
                    side * sign * 0.64,
                    0.55,
                    0.19,
                )?;
            }
            lantern(w, tip - Y * 0.58, 0.62)?;
        }
        let crown = top + side * sign * 2.4;
        branch(&mut w.timber, fork, crown, d * 0.72, 0.68, 0.5)?;
        w.orchard.push(crown - Y * 0.48);
    }
    hoop(&mut w.timber, top, 4.38, 0.26, old())?;
    for i in 0..8 {
        let points: [_; 6] = std::array::from_fn(|j| {
            let a = TAU * (i as f32 + j as f32 / 5.) / 8.;
            top + (side * a.sin() + d * a.cos()) * 4.38
        });
        w.ivy.hang(&points, (points[2] - top).normalize());
    }
    if style.is_multiple_of(3) {
        crate::gardens::orchard(w, c, d)
    } else {
        crate::life::market(w, c, d, style)
    }
}

pub fn heart(w: &mut Works, c: Vec3) -> EngineResult<()> {
    for i in 0..12 {
        let angle = i as f32 * TAU / 12.;
        let axis = |a: f32| Vec3::new(a.sin(), 0., a.cos());
        let d = axis(angle);
        let low = c - Y * (12. + 2. * (3. * angle).cos()) + d * 3.;
        let base = c + d * 8.5;
        branch(&mut w.timber, low, base, -d * 3., 1.4, 1.05)?;
        for sign in [-1., 1.] {
            let knee = c + axis(angle + sign * 0.76) * 6. + Y * 17.;
            let tip = c + axis(angle + sign * 1.4) * 13. + Y * (30. + (angle * 3.).sin() * 4.);
            branch(&mut w.timber, base, knee, d * 1.25, 1.03, 0.77)?;
            branch(&mut w.timber, knee, tip, Y * 3.7, 0.78, 0.32)?;
            w.orchard.push(tip - Y * 0.4);
            lantern(w, tip - Y * 1.3, 1.14)?;
        }
        lantern(w, base + Y * 5., 1.)?;
    }
    for i in 0..4 {
        hoop(
            &mut w.frame,
            c + Y * (11. + i as f32 * 1.55),
            5.4,
            0.2,
            rgb(218, 164, 64),
        )?;
    }
    // Golden rods join the hoops and hang them from the boughs' knees.
    for i in (0..12).step_by(2) {
        let a = i as f32 * TAU / 12. + 0.76;
        let out = Vec3::new(a.sin(), 0., a.cos());
        rib(
            &mut w.frame,
            &[
                (c + out * 5.4 + Y * 10.7, 0.05),
                (c + out * 5.4 + Y * 15.65, 0.07),
                (c + out * 6. + Y * 17., 0.09),
            ],
            rgb(218, 164, 64),
        )?;
    }
    lantern(w, c + Y * 10., 4.2)?;
    Ok(())
}
