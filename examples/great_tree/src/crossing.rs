//! Join the tree sites with one continuous floor and locally culled architecture.
use crate::{
    city::{Site, COURT, HEART, STREETS},
    terrace::Ring,
};
use engine::{architecture::FloorIndex, prelude::*, vegetation::great_tree::TerraceSite};
mod street;
pub(super) use street::{lancet, rail, rib};

/// Shared materials and batched geometry for bridges and districts.
pub struct Works {
    pub frame: Mesh,
    pub glow: Mesh,
    pub decor: Mesh,
    pub panes: Vec<PreparedMesh>,
    pub lamps: Vec<Vec3>,
    pub ivy: IvyGrowth,
    pub orchard: Vec<Vec3>,
    pub solids: Vec<Solid>,
    pub aisles: Vec<(Vec3, Vec3)>,
    opaque: Vec<PreparedMesh>,
}

impl Works {
    // Split opaque geometry by district for culling. Never bake the whole
    // city into one static object or spawn each arch as a separate entity.
    fn finish_section(&mut self) {
        self.frame.set_surface_material(SurfaceMaterial {
            metallic: 0.36,
            roughness: 0.32,
            ..Default::default()
        });
        self.glow.set_surface_material(SurfaceMaterial {
            emission: 6.,
            ..Default::default()
        });
        for m in [&mut self.frame, &mut self.decor, &mut self.glow] {
            if m.face_count() > 0 {
                self.opaque.push(std::mem::take(m).prepare());
            }
        }
    }
}

/// Eye positions derived from the same cross-section as the rails.
#[derive(Clone, Copy)]
pub struct Crossing {
    pub middle: Vec3,
    pub overlook: Vec3,
}

impl Crossing {
    fn new([a, b]: [Vec3; 2]) -> Self {
        let middle = a.lerp(b, 0.5) + Vec3::Y * 1.72;
        let edge = if a.z > b.z { a } else { b };
        let rail = edge + Vec3::Y * 1.72;
        let overlook = rail + (middle - rail).normalize() * 0.43;
        Self { middle, overlook }
    }
}

pub struct City {
    pub crossing: Crossing,
    orchard: crate::gardens::Trees,
    deck: PreparedMesh,
    floor: FloorIndex,
    solids: Vec<Solid>,
    opaque: Vec<PreparedMesh>,
    panes: Vec<PreparedMesh>,
    lamps: Vec<Vec3>,
    rings: Vec<Ring>,
    aisles: Vec<(Vec3, Vec3)>,
    paths: Vec<Vec<Vec3>>,
}

impl City {
    fn checks(&self, world: &World) -> Vec<(String, bool)> {
        let clear = |p: Vec3| {
            self.floor
                .height_at(p.x, p.z, p.y - 0.035, p.y + 0.035)
                .is_some()
                && !world.solid_blocks(p, 0.30)
        };
        let pass = |a: Vec3, b: Vec3| {
            let count = (a.distance(b) * 5.).ceil().max(1.) as usize;
            (0..=count).all(|i| clear(a.lerp(b, i as f32 / count as f32)))
        };
        let rings: Vec<_> = self.rings.iter().map(|r| r.check(&clear)).collect();
        let bridges: Vec<_> = self
            .paths
            .iter()
            .map(|path| path.windows(2).all(|p| pass(p[0], p[1])))
            .collect();
        let aisles = self.aisles.iter().all(|&(a, b)| pass(a, b));
        let mut results = vec![("clear aisles through the pavilions".to_owned(), aisles)];
        for (i, ok) in rings.into_iter().enumerate() {
            results.push((format!("terrace {i} and entrances"), ok));
        }
        for (i, ok) in bridges.into_iter().enumerate() {
            results.push((format!("bridge {i}"), ok));
        }
        results
    }

    pub fn install(mut self, world: &mut World) -> EngineResult<FloorIndex> {
        world.add_solids(std::mem::take(&mut self.solids))?;
        if world.is_verifying() {
            for (name, ok) in self.checks(world) {
                world.check(name, ok);
            }
            world.report("walk-through bays", self.aisles.len());
            world.report("glass batches", self.panes.len());
            world.report(
                "bridge metres",
                self.paths
                    .iter()
                    .flat_map(|p| p.windows(2))
                    .map(|p| p[0].distance(p[1]))
                    .sum::<f32>(),
            );
            world.report(
                "architecture triangles",
                self.opaque
                    .iter()
                    .chain(&self.panes)
                    .map(|p| p.triangle_count())
                    .sum::<usize>(),
            );
        }
        self.orchard.install(world)?;
        for section in self.opaque {
            world.spawn_prepared(section);
        }
        for p in self.lamps {
            world.add_lamp(Lamp::point(p, rgb(255, 164, 72), 5.2, 10.))?;
        }
        let floor = world.spawn_prepared(self.deck);
        world.add_body(floor, Body::fixed())?;
        let glass = world.add_material(
            CustomMaterial::new("Crown glass", include_str!("crystal.wgsl")).see_through(),
        )?;
        for pane in self.panes {
            let id = world.spawn_prepared(pane);
            world.set_custom_material(id, glass)?;
            world.set_casts_shadow(id, false)?;
        }
        Ok(self.floor)
    }
}

pub fn build(sites: &[Site]) -> EngineResult<City> {
    let mut rings: Vec<_> = sites.iter().map(|site| Ring::new(site.terrace)).collect();
    rings.push(Ring::new(TerraceSite {
        center: HEART,
        opening_radius: 10.,
    }));
    let mut w = Works {
        orchard: vec![],
        frame: Mesh::new(),
        decor: Mesh::new(),
        glow: Mesh::new(),
        ivy: IvyGrowth::new(
            Ivy {
                hang: 6.,
                density: 7.,
                strands_per_m: 1.55,
                sprig: 0.51,
                ..Default::default()
            },
            13,
        ),
        lamps: vec![],
        panes: vec![],
        solids: vec![],
        opaque: vec![],
        aisles: vec![],
    };
    let mut paths = Vec::new();
    let mut crossing = None;
    let mut deck = Mesh::new();
    for (i, &(a, b)) in STREETS.iter().enumerate() {
        let ca = rings[a].center;
        let cb = rings[b].center;
        let dir = (cb - ca).with_y(0.).normalize();
        let (start, end) = if i == 0 {
            (sites[a].landing() - dir * 4., sites[b].landing() + dir * 4.)
        } else {
            (ca + dir * 32., cb - dir * 32.)
        };
        let route = street::span(&mut w, &mut deck, start, end, i == 0)?;
        if i == 0 {
            crossing = Some(Crossing::new(route[route.len() / 2]));
        }
        rings[a].connect(route[0]);
        rings[b].connect(route[40]);
        paths.push(route.iter().map(|p| p[0].lerp(p[1], 0.5)).collect());
        w.finish_section();
    }
    for (i, ring) in rings.iter_mut().enumerate() {
        ring.build(&mut deck, &mut w, i)?;
        if i == COURT {
            crate::spire::grow(&mut w, HEART)?;
        }
        w.finish_section();
    }
    w.opaque.push(w.ivy.build()?.near.prepare());
    deck.set_surface_material(SurfaceMaterial {
        metallic: 0.35,
        roughness: 0.16,
        ..Default::default()
    });
    let deck = deck.prepare();
    let floor =
        FloorIndex::new(&deck).ok_or_else(|| EngineError::InvalidMesh("city deck".into()))?;
    Ok(City {
        crossing: crossing.ok_or_else(|| EngineError::InvalidMesh("no entrance span".into()))?,
        orchard: crate::gardens::Trees::prepare(w.orchard)?,
        rings,
        paths,
        deck,
        floor,
        solids: w.solids,
        opaque: w.opaque,
        panes: w.panes,
        lamps: w.lamps,
        aisles: w.aisles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn every_bridge_terrace_and_pavilion_is_walkable() -> EngineResult<()> {
        let sites = crate::city::sites()?;
        let mut scene = build(&sites)?;
        let mut world = World::new();
        world.add_solids(std::mem::take(&mut scene.solids))?;
        let failed: Vec<_> = scene
            .checks(&world)
            .into_iter()
            .filter(|(_, ok)| !*ok)
            .collect();
        assert!(failed.is_empty(), "{failed:?}");
        for view in ["walk", "market", "overlook"] {
            let eye = crate::camera(view, scene.crossing).position;
            let y = scene
                .floor
                .height_at(eye.x, eye.z, eye.y - 2., eye.y - 1.)
                .unwrap_or_else(|| panic!("{view} should start on deck at {eye:?}"));
            assert!(!world.solid_blocks(eye.with_y(y), 0.3));
        }
        // Try walking across each side rail at the middle of every span.
        for path in &scene.paths {
            let i = path.len() / 2;
            let p = path[i];
            let across = Vec3::Y.cross(path[i + 1] - path[i - 1]).normalize();
            for sign in [-1., 1.] {
                let mut feet = p;
                for _ in 0..15 {
                    feet = world.slide(feet, feet + across * sign * 0.25, 0.3);
                }
                assert!(feet.distance(p) < 2.2);
            }
        }
        Ok(())
    }
}
