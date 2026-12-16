//! An open lantern suspended over the river. Its smaller satellites carry
//! the silhouette of the court into the residential districts.
use crate::{
    crossing::{rib, Works},
    gate::petal,
    pavilion::{hoop, lantern},
};
use engine::prelude::*;
use std::f32::consts::TAU;

const Y: Vec3 = Vec3::Y;

pub fn grow(w: &mut Works, c: Vec3) -> EngineResult<()> {
    let gold = rgb(238, 192, 103);
    for (h, r) in [
        (-12., 5.6),
        (0., 10.4),
        (12., 7.1),
        (26., 8.8),
        (28., 9.1),
        (44., 5.3),
    ] {
        hoop(&mut w.frame, c + Y * h, r, 0.26, gold)?;
    }
    for i in 0..12 {
        let mut pane = Mesh::new();
        let (s, cos) = (TAU * i as f32 / 12.).sin_cos();
        let d = Vec3::new(s, 0., cos);
        let side = Y.cross(d);
        let p = c + d * 10.4;
        let knee = c + Y * 27. + d * 9.;
        let tip = c + Y * 78.;
        rib(
            &mut w.frame,
            &[
                (c - Y * 29., 0.07),
                (c - Y * 12. + d * 5.6, 0.62),
                (p, 0.74),
                (c + Y * 12. + d * 7., 0.49),
                (knee, 0.71),
                (c + Y * 44. + d * 5.3, 0.31),
                (tip, 0.09),
            ],
            rgb(225, 234, 248),
        )?;
        petal(&mut w.frame, &mut pane, c - Y * 30., p, side, 2.1)?;
        petal(&mut w.frame, &mut pane, p, knee, side, 2.55)?;
        petal(&mut w.frame, &mut pane, knee, tip, side, 2.24)?;
        if i % 2 == 0 {
            let outer = c + d * 14. + Y * 45.;
            petal(
                &mut w.frame,
                &mut pane,
                c + d * 7. + Y * 12.,
                outer,
                side,
                3.2,
            )?;
            rib(
                &mut w.frame,
                &[(knee, 0.27), (outer, 0.13), (outer + Y * 6., 0.018)],
                gold,
            )?;
        }
        w.panes.push(pane.prepare());
        lantern(w, knee, 1.3)?;
    }
    rib(
        &mut w.frame,
        &[
            (c - Y * 27., 0.1),
            (c + Y * 15., 0.21),
            (c + Y * 84., 0.027),
        ],
        gold,
    )?;
    for (h, s) in [(-9., 4.), (7., 8.1), (26., 5.3), (46., 4.1), (77., 1.4)] {
        lantern(w, c + Y * h, s)?;
    }
    Ok(())
}

pub fn needle(w: &mut Works, c: Vec3, d: Vec3, h: f32) -> EngineResult<()> {
    let gold = rgb(218, 169, 88);
    w.solids.push(Solid::post(c, 3.4, h));
    let tip = c + Y * h;
    let mut pane = Mesh::new();
    for i in 0..8 {
        let (s, cos) = (TAU * i as f32 / 8.).sin_cos();
        let axis = d * cos + Y.cross(d) * s;
        let foot = c + axis * 3.1;
        let knee = c + axis * 2.7 + Y * h * 0.43;
        rib(
            &mut w.frame,
            &[(foot, 0.42), (knee, 0.21), (tip, 0.05)],
            rgb(211, 224, 230),
        )?;
        petal(&mut w.frame, &mut pane, foot, tip, Y.cross(axis), 1.53)?;
        if i % 2 == 0 {
            petal(
                &mut w.frame,
                &mut pane,
                foot,
                foot + axis * 1.6 + Y * h * 0.63,
                Y.cross(axis),
                1.2,
            )?;
        }
    }
    w.panes.push(pane.prepare());
    for y in [0.35, h * 0.43] {
        hoop(
            &mut w.frame,
            c + Y * y,
            if y < 1. { 3.22 } else { 2.71 },
            0.16,
            gold,
        )?;
    }
    rib(
        &mut w.frame,
        &[(c, 0.28), (tip, 0.19), (tip + Y * 3., 0.022)],
        gold,
    )?;
    lantern(w, c + Y * h * 0.35, h * 0.16)
}
