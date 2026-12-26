//! Open tea tables and fruit sellers along the outer arcade.
use crate::{
    crossing::{rib, Works},
    pavilion::{hoop, lantern},
    terrace::Ring,
};
use engine::{prelude::*, rng::SplitMix64};
use std::f32::consts::TAU;

const Y: Vec3 = Vec3::Y;

pub fn market(w: &mut Works, c: Vec3, d: Vec3, id: usize) -> EngineResult<()> {
    let gold = rgb(214, 157, 83);
    let wood = rgb(96, 50, 37);
    let side = Y.cross(d);
    let mut rng = SplitMix64(id as u64 + 33);
    // Keep an open aisle through the market, even between seated groups.
    for sign in [-1., 1.] {
        let p = c + side * 2.35 * sign;
        let shop = (id.is_multiple_of(2)) == (sign > 0.);
        let h = if shop { 0.95 } else { 0.75 };
        let r = if shop { 1.35 } else { 0.95 };
        w.solids.push(Solid::post(p, r, h));
        rib(
            &mut w.decor,
            &[
                (p, 0.66),
                (p + Y * 0.16, 0.32),
                (p + Y * 0.49, 0.24),
                (p + Y * (h - 0.09), r),
                (p + Y * h, r),
            ],
            wood,
        )?;
        hoop(&mut w.frame, p + Y * (h - 0.066), r * 0.953, 0.045, gold)?;
        let top = p + Y * h;
        for i in 0..4 {
            let (s, cos) = (TAU * i as f32 / 4.).sin_cos();
            let at = d * cos + side * s;
            let q = top + at * r * 0.58;
            rib(
                &mut w.decor,
                &[(q, 0.11), (q + Y * 0.057, if shop { 0.38 } else { 0.19 })],
                rgb(231, 208, 157),
            )?;
            if shop {
                let fruit = [
                    rgb(179, 49, 32),
                    rgb(160, 194, 61),
                    rgb(236, 156, 43),
                    rgb(103, 45, 92),
                ][i];
                for j in 0..16 {
                    let t = j as f32;
                    let a = t * 2.399963;
                    let u = 0.072 * t.sqrt();
                    let f = q + Y * (0.24 - 0.54 * u) + Vec3::new(u * a.cos(), 0., u * a.sin());
                    bud(&mut w.decor, f, 0.094, fruit)?;
                }
            } else {
                let stool = p + at * 1.52;
                w.solids.push(Solid::post(stool, 0.38, 0.54));
                rib(
                    &mut w.decor,
                    &[
                        (stool, 0.36),
                        (stool + Y * 0.31, 0.17),
                        (stool + Y * 0.46, 0.39),
                    ],
                    wood,
                )?;
                rib(
                    &mut w.decor,
                    &[(stool + Y * 0.46, 0.38), (stool + Y * 0.54, 0.34)],
                    rgb(42, 95, 98),
                )?;
                let cup = q + Y * 0.058;
                rib(&mut w.frame, &[(cup, 0.048), (cup + Y * 0.143, 0.09)], gold)?;
            }
        }
        let vase = top;
        rib(
            &mut w.decor,
            &[
                (vase, 0.12),
                (vase + Y * 0.23, 0.24),
                (vase + Y * 0.42, 0.08),
            ],
            rgb(47, 108, 124),
        )?;
        flowers(&mut w.decor, vase + Y * 0.37, &mut rng, 0.57)?;
        if shop && w.design.figures {
            for (j, a) in [p + d * 1.92, p - d * 1.98, p + side * 1.87 * sign]
                .into_iter()
                .enumerate()
            {
                w.solids.push(Solid::post(a, 0.32, 1.9));
                crate::resident::keeper(&mut w.decor, a, (p - a).normalize(), (id + j) % 4)?;
            }
        }
    }
    Ok(())
}

pub fn border(w: &mut Works, center: Vec3, rim: &[Vec3]) -> EngineResult<()> {
    let mut rng = SplitMix64(209);
    for chunk in rim.windows(7).step_by(12) {
        for &edge in &chunk[1..6] {
            let dir = (edge - center).normalize();
            let p = edge - dir * 0.81;
            // Keep the outer opening of each furnished bay clear, including
            // large trunks which push the whole bay close to the rim.
            if w.aisles
                .iter()
                .any(|&(_, end)| p.distance_squared(end) < 1.4 * 1.4)
            {
                continue;
            }
            planter(w, p, &mut rng)?;
        }
    }
    Ok(())
}

pub fn gardens(w: &mut Works, ring: &Ring) -> EngineResult<()> {
    let mut rng = SplitMix64(87);
    for i in 0..16 {
        let a = i as f32 * TAU / 16.;
        let dir = (ring.lane(a) - ring.center).normalize();
        let p = ring.lane(a) - dir * 2.84;
        planter(w, p, &mut rng)?;
        if i % 2 == 0 {
            rib(
                &mut w.frame,
                // It rises out of the planter's soil.
                &[
                    (p + Y * 0.3, 0.2),
                    (p + Y * 2.14, 0.085),
                    (p + Y * 3.55, 0.015),
                ],
                rgb(205, 179, 128),
            )?;
            lantern(w, p + Y * 2.65, 0.62)?;
        }
    }
    Ok(())
}

fn planter(w: &mut Works, p: Vec3, rng: &mut SplitMix64) -> EngineResult<()> {
    w.solids.push(Solid::post(p, 0.68, 0.72));
    rib(
        &mut w.frame,
        &[(p, 0.35), (p + Y * 0.58, 0.71), (p + Y * 0.69, 0.68)],
        rgb(141, 179, 179),
    )?;
    flowers(&mut w.decor, p + Y * 0.66, rng, 1.)
}

fn bud(mesh: &mut Mesh, p: Vec3, r: f32, color: Color) -> EngineResult<()> {
    rib(
        mesh,
        &[(p - Y * r, r * 0.26), (p, r), (p + Y * r, r * 0.27)],
        color,
    )
}

fn flowers(mesh: &mut Mesh, p: Vec3, rng: &mut SplitMix64, h: f32) -> EngineResult<()> {
    let tones = [
        rgb(243, 206, 191),
        rgb(174, 100, 188),
        rgb(238, 175, 63),
        rgb(224, 233, 250),
    ];
    let col = tones[(rng.next_u64() % 4) as usize];
    for _ in 0..15 {
        let (s, c) = rng.range(0., TAU).sin_cos();
        let dir = Vec3::new(s, 0., c);
        let q = p + dir * rng.range(0.19, 0.83) * h + Y * rng.range(0.13, 0.66) * h;
        let leaf = rgb(28, 78, 50).lerp(rgb(119, 155, 60), rng.unit());
        rib(
            mesh,
            &[
                (p, 0.052 * h),
                (p.lerp(q, 0.6) + Y * 0.11 * h, 0.18 * h),
                (q, 0.013 * h),
            ],
            leaf,
        )?;
        if rng.chance(0.64) {
            bud(mesh, q, 0.072 * h, col)?;
        }
    }
    Ok(())
}
