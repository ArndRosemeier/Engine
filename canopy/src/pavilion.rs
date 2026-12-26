//! A ring of open arches under a folded crystal roof.
use crate::{
    crossing::{lancet, rib, Works},
    gate::{facet, petal},
};
use engine::prelude::*;
use std::f32::consts::TAU;

const BAYS: usize = 8;
const UP: Vec3 = Vec3::Y;

pub fn hoop(out: &mut Mesh, center: Vec3, r: f32, gauge: f32, color: Color) -> EngineResult<()> {
    let steps = if r < 0.7 {
        10
    } else if r < 2. {
        16
    } else {
        32
    };
    let path: Vec<_> = (0..=steps)
        .map(|i| {
            let (s, c) = (i as f32 * TAU / steps as f32).sin_cos();
            (center + Vec3::new(s, 0., c) * r, gauge)
        })
        .collect();
    rib(out, &path, color)
}

pub fn grow(w: &mut Works, c: Vec3, d: Vec3, style: usize) -> EngineResult<()> {
    let h = [22., 14.8, 17.5, 25.][style % 4];
    let ivory = rgb(227, 228, 217);
    let gold = rgb(213, 169, 94);
    let dir = |i: usize| {
        let (s, cos) = ((i as f32 + 0.5) * TAU / BAYS as f32).sin_cos();
        d * cos + UP.cross(d) * s
    };
    let peak = c + UP * h;
    for i in 0..BAYS {
        let axis = dir(i);
        let next = dir((i + 1) % BAYS);
        let a = c + axis * 5.45;
        let b = c + next * 5.45;
        w.solids.push(Solid::post(a, 0.37, 5.));
        lancet(&mut w.frame, a, b, 5.75, 0.205)?;
        lancet(&mut w.frame, a + UP * 1.12, b + UP * 1.12, 5.2, 0.077)?;
        rib(
            &mut w.frame,
            &[
                (a, 0.37),
                (a + UP * 0.55, 0.23),
                (a + UP * 2.9, 0.166),
                (a + UP * 5.82, 0.34),
                (a + axis + UP * 9.5, 0.026),
            ],
            ivory,
        )?;
        for y in [0.35, 2.1, 4.96] {
            hoop(
                &mut w.frame,
                a + UP * y,
                if y < 1. {
                    0.30
                } else if y > 4. {
                    0.31
                } else {
                    0.184
                },
                0.049,
                gold,
            )?;
        }
        let flare = if i % 2 == 0 { 3.1 } else { 0.65 };
        let mut pane = Mesh::new();
        petal(
            &mut w.frame,
            &mut pane,
            a + UP * 3.1,
            a + axis * 1.94 + UP * (h * 0.61 + flare),
            UP.cross(axis),
            1.07,
        )?;
        let p = a + UP * 5.8;
        let q = b + UP * 5.8;
        let ridge = c + axis * 4.2 + UP * (h * 0.59);
        rib(
            &mut w.frame,
            &[(p, 0.25), (ridge, 0.145), (peak, 0.05)],
            ivory,
        )?;
        let fold = c + (axis + next).normalize() * 3.26 + UP * (h * 0.54);

        for (start, normal, col) in [
            (p, axis, rgba(63, 121, 172, 140)),
            (q, next, rgba(130, 197, 225, 96)),
        ] {
            let knee = c + normal * 4.2 + UP * (h * 0.59);
            facet(&mut pane, [start, knee, fold], col)?;
            facet(&mut pane, [knee, peak, fold], rgba(115, 170, 219, 115))?;
        }
        facet(&mut pane, [p, fold, q], rgba(178, 208, 235, 104))?;
        w.panes.push(pane.prepare());
        rib(&mut w.frame, &[(p, 0.103), (q, 0.103)], gold)?;
        rib(
            &mut w.frame,
            &[(p.lerp(q, 0.5), 0.065), (fold, 0.044), (peak, 0.024)],
            gold,
        )?;
        lantern(w, a + UP * 3.1 - axis * 0.18, 0.33)?;
    }
    hoop(&mut w.frame, c + UP * 5.46, 5.07, 0.12, gold)?;
    hoop(&mut w.frame, c + UP * 5.16, 4.97, 0.058, gold)?;
    rib(
        &mut w.frame,
        &[
            (peak - UP * 0.6, 0.37),
            (peak + UP * 0.42, 0.32),
            (peak + UP * 3., 0.018),
        ],
        gold,
    )?;
    rib(&mut w.frame, &[(c + UP * 5.2, 0.065), (peak, 0.055)], gold)?;
    for (height, radius) in [(4.75, 1.42), (4.3, 1.04)] {
        hoop(&mut w.frame, c + UP * height, radius, 0.053, gold)?;
    }
    for i in 0..6 {
        let (s, cos) = (TAU * i as f32 / 6.).sin_cos();
        let p = c + Vec3::new(s * 1.42, 4.75, cos * 1.42);
        rib(&mut w.frame, &[(p, 0.032), (c + UP * 6.86, 0.036)], gold)?;
        rib(&mut w.frame, &[(p, 0.029), (p - UP * 0.49, 0.022)], gold)?;
        // The lower hoop hangs from the upper one.
        let low = c + Vec3::new(s * 1.04, 4.3, cos * 1.04);
        rib(&mut w.frame, &[(p, 0.024), (low, 0.024)], gold)?;
        lantern(w, p - UP * 0.65, 0.24)?;
    }
    lantern(w, c + UP * 4.27, 0.98)?;
    if style.is_multiple_of(3) {
        w.lamps.push(c + UP * 3.55);
    }
    Ok(())
}

pub fn lantern(w: &mut Works, p: Vec3, size: f32) -> EngineResult<()> {
    rib(
        &mut w.glow,
        &[
            (p - UP * size, 0.011),
            (p - UP * size * 0.23, size * 0.38),
            (p + UP * size, 0.014),
        ],
        rgb(255, 154, 49),
    )
}
