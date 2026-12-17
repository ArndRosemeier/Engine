//! Sky orchards alternate with high open observatories. Leave a passage
//! across each bay, including under the hanging armillary spheres.
use crate::{
    crossing::{rib, Works},
    pavilion::{hoop, lantern},
};
use engine::prelude::*;
use std::f32::consts::TAU;

const Y: Vec3 = Vec3::Y;

pub fn observatory(w: &mut Works, c: Vec3, d: Vec3) -> EngineResult<()> {
    let gold = rgb(213, 152, 64);
    let silver = rgb(205, 226, 240);
    let side = Y.cross(d);
    let sun = c + Y * 8.;
    for s in [-1., 1.] {
        let p = c + side * s * 4.85;
        w.solids.push(Solid::post(p, 0.68, 9.));
        rib(
            &mut w.frame,
            &[
                (p, 0.68),
                (p + Y * 3., 0.27),
                (p + Y * 8., 0.51),
                (p + Y * 15.3, 0.034),
            ],
            silver,
        )?;
        rib(&mut w.frame, &[(p + Y * 8., 0.22), (sun, 0.11)], gold)?;
        lantern(w, p + Y * 10., 0.85)?;
        if !w.design.figures {
            continue;
        }
        let q = c + side * 2.7 * s;
        w.solids.push(Solid::post(q, 0.4, 1.9));
        crate::resident::keeper(&mut w.decor, q, -s * side, 2)?;
    }
    for i in 0..5 {
        let spin = i as f32 * 0.84;
        let v = d * spin.cos() + Y * spin.sin();
        let r = 4.62 - i as f32 * 0.63;
        let path: [_; 49] = std::array::from_fn(|j| {
            let (s, cos) = (TAU * j as f32 / 48.).sin_cos();
            (
                sun + (side * s + v * cos) * r,
                if i == 0 { 0.15 } else { 0.081 },
            )
        });
        rib(&mut w.frame, &path, if i % 2 == 0 { gold } else { silver })?;
        lantern(w, path[3 + 7 * i].0, 0.47)?;
    }
    hoop(&mut w.frame, c, 5.48, 0.05, gold)?;
    lantern(w, sun, 1.63)
}

pub fn orchard(w: &mut Works, c: Vec3, d: Vec3) -> EngineResult<()> {
    let side = Y.cross(d);
    for sign in [-1., 1.] {
        let p = c + side * sign * 3.35;
        w.solids.push(Solid::post(p, 2.1, 1.3));
        rib(
            &mut w.frame,
            &[(p, 1.88), (p + Y * 0.42, 1.62), (p + Y * 1.14, 2.1)],
            rgb(108, 158, 153),
        )?;
        hoop(&mut w.frame, p + Y * 1.05, 2., 0.12, rgb(214, 157, 83))?;
        rib(
            &mut w.decor,
            &[(p + Y * 1.14, 2.04), (p + Y * 1.25, 1.76)],
            rgb(67, 102, 57),
        )?;
        w.orchard.push(p + Y * 1.15);
        for i in 0..12 {
            let (s, cos) = (TAU * i as f32 / 12.).sin_cos();
            let q = p + (d * cos + side * s) * 1.68;
            lantern(w, q + Y * 1.45, 0.29)?;
        }
    }
    Ok(())
}

pub struct Trees {
    pub(crate) levels: Vec<(PreparedMesh, f32)>,
    pub(crate) places: Vec<Place>,
}

impl Trees {
    pub fn prepare(points: Vec<Vec3>) -> EngineResult<Self> {
        let tree = tree_model(TreeSpecies::Linden, 75)?;
        let places = points
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                Place::new(p.x, p.y, p.z)
                    .scale((9. + (i % 4) as f32) / tree.height)?
                    .yaw_deg(i as f32 * 137.5)
            })
            .collect::<EngineResult<_>>()?;
        Ok(Self {
            places,
            levels: vec![(tree.mid.prepare(), 98.), (tree.far.prepare(), 700.)],
        })
    }
    pub fn install(self, world: &mut World) -> EngineResult<()> {
        let id = world.spawn_lod_prepared(self.levels)?;
        world.set_lod_places(id, &self.places)
    }
}
