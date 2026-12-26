//! Join the tree sites with one continuous floor and locally culled architecture.
use crate::{
    city::{Site, COURT, HEART, STREETS},
    terrace::Ring,
};
use engine::{
    architecture::FloorIndex,
    prelude::*,
    texgen::{layer, FacadeLayer, MedievalLayer},
    vegetation::great_tree::TerraceSite,
};
mod lanes;
pub use lanes::StreetPlan;
mod stairs;
mod street;
pub(super) use street::{lancet, rail, rib};

/// Shared materials and batched geometry for bridges and districts.
pub struct Works {
    pub design: crate::Design,
    pub frame: Mesh,
    /// Grown wood: swept along its grain, which the texture follows.
    pub timber: Mesh,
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
    fn finish_section(&mut self) -> EngineResult<()> {
        if self.timber.face_count() > 0 {
            let mut wood = std::mem::take(&mut self.timber);
            // Boughs are round: only cut ends and square sticks keep edges.
            wood.smooth_normals(65.);
            let oak = layer(MedievalLayer::Oak);
            wood.map_uvs(|[round, along]| [along / oak.tile_metres, round / oak.tile_metres]);
            wood.set_surface_material(SurfaceMaterial {
                roughness: 0.9,
                ..Default::default()
            });
            oak.apply_uv(&mut wood)?;
            self.opaque.push(wood.prepare());
        }
        if self.design.style == crate::Style::Arbor {
            self.frame.set_surface_material(SurfaceMaterial {
                roughness: 0.77,
                ..Default::default()
            });
        } else {
            self.frame.set_surface_material(SurfaceMaterial {
                metallic: 0.36,
                roughness: 0.32,
                ..Default::default()
            });
        }
        self.glow.set_surface_material(SurfaceMaterial {
            emission: 6.,
            ..Default::default()
        });
        for m in [&mut self.frame, &mut self.decor, &mut self.glow] {
            if m.face_count() > 0 {
                self.opaque.push(std::mem::take(m).prepare());
            }
        }
        Ok(())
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
    ends: Vec<lanes::Ends>,
}

impl City {
    /// Walk the spans, terraces and aisles after installing the city solids.
    pub fn checks(&self, world: &World) -> Vec<(String, bool)> {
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
        #[cfg(test)]
        for &(a, b) in &self.aisles {
            if !pass(a, b) {
                eprintln!(
                    "blocked aisle {a:?} to {b:?}, {:?}",
                    (0..=100)
                        .map(|j| a.lerp(b, j as f32 / 100.))
                        .find(|p| !clear(*p))
                );
            }
        }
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

    /// Connected promenades, bridges and stairs in the same frame as the deck.
    pub fn walking_lanes(&self) -> Vec<Vec<Vec3>> {
        lanes::lanes(&self.rings, &self.paths, &self.ends)
    }

    pub fn into_batches(self) -> crate::Batches {
        crate::Batches {
            floor: self.floor,
            deck: self.deck,
            solids: self.solids,
            opaque: self.opaque,
            panes: self.panes,
            lamps: self.lamps,
            orchard: self.orchard.levels,
            plants: self.orchard.places,
        }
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
        if self.panes.is_empty() {
            return Ok(self.floor);
        }
        let glass = world.add_material(crate::glass())?;
        for pane in self.panes {
            let id = world.spawn_prepared(pane);
            world.set_custom_material(id, glass)?;
            world.set_casts_shadow(id, false)?;
        }
        Ok(self.floor)
    }
}

struct Layout {
    deck: Mesh,
    crossing: Crossing,
    rings: Vec<Ring>,
    paths: Vec<Vec<Vec3>>,
    ends: Vec<lanes::Ends>,
}

/// A cold save or server needs only the measured walking surfaces. Use the
/// identical spans, bridge openings and ring triangulation without dressing.
pub fn walk_plan(sites: &[Site], design: crate::Design) -> EngineResult<(Crossing, FloorIndex)> {
    walk_streets(sites, design, STREETS)
}

/// Headless equivalent of `build_streets`, including custom bridge mouths.
pub fn walk_streets(
    sites: &[Site],
    design: crate::Design,
    streets: &[(usize, usize)],
) -> EngineResult<(Crossing, FloorIndex)> {
    let plan = street_plan(sites, design, streets)?;
    Ok((plan.crossing, plan.floor))
}

/// The same lanes and floors as a rendered city, without its artwork.
pub fn street_plan(
    sites: &[Site],
    design: crate::Design,
    streets: &[(usize, usize)],
) -> EngineResult<StreetPlan> {
    let layout = layout(sites, design, streets, None)?;
    let floor = FloorIndex::new(&layout.deck.prepare())
        .ok_or_else(|| EngineError::InvalidMesh("city deck".into()))?;
    Ok(StreetPlan {
        crossing: layout.crossing,
        lanes: lanes::lanes(&layout.rings, &layout.paths, &layout.ends),
        floor,
    })
}

fn layout(
    sites: &[Site],
    design: crate::Design,
    streets: &[(usize, usize)],
    mut works: Option<&mut Works>,
) -> EngineResult<Layout> {
    if sites.len() != COURT || design.approach.is_some_and(|p| !p.is_finite()) {
        return Err(EngineError::InvalidValue(
            "invalid tree sites or street entrance".into(),
        ));
    }
    validate_streets(streets)?;
    let mut rings: Vec<_> = sites
        .iter()
        .map(|site| Ring::on_tree(site, design.style))
        .collect();
    rings.push(Ring::new(TerraceSite {
        center: HEART,
        opening_radius: 10.,
    }));
    let mut paths = Vec::new();
    let mut ends = Vec::new();
    let mut crossing = None;
    let mut deck = Mesh::new();
    for (i, &(a, b)) in streets.iter().enumerate() {
        let ca = rings[a].center;
        let cb = rings[b].center;
        let dir = (cb - ca).with_y(0.).normalize();
        let (start, end) = if i == 0 {
            (sites[a].landing() - dir * 4., sites[b].landing() + dir * 4.)
        } else {
            (ca + dir * 32., cb - dir * 32.)
        };
        let route = street::span(works.as_deref_mut(), &mut deck, start, end, i == 0)?;
        if i == 0 {
            crossing = Some(Crossing::new(route[route.len() / 2]));
        }
        ends.push((Some(a), b));
        rings[a].connect(route[0]);
        rings[b].connect(route[40]);
        paths.push(route.iter().map(|p| p[0].lerp(p[1], 0.5)).collect());
        if let Some(w) = works.as_deref_mut() {
            w.finish_section()?;
        }
    }
    if let Some(start) = design.approach {
        let center = rings[0].center;
        let dir = (start - center).with_y(0.).normalize();
        let route = street::span(
            works.as_deref_mut(),
            &mut deck,
            start,
            center + dir * 32.,
            false,
        )?;
        ends.push((None, 0));
        rings[0].connect(*route.last().unwrap());
        paths.push(route.iter().map(|p| p[0].lerp(p[1], 0.5)).collect());
        if let Some(w) = works.as_deref_mut() {
            w.finish_section()?;
        }
    }
    if design.style == crate::Style::Arbor {
        for (a, b, rise, side) in [(0, 1, 21., 1.), (8, 9, 19., -1.), (12, 13, 23., 1.)] {
            let from = rings[a].reserve_stair();
            let to = rings[b].reserve_stair();
            ends.push((Some(a), b));
            paths.push(stairs::high_walk(
                &mut deck,
                works.as_deref_mut(),
                from,
                to,
                rise,
                side,
            )?);
            if let Some(w) = works.as_deref_mut() {
                w.finish_section()?;
            }
        }
    }
    for (i, ring) in rings.iter_mut().enumerate() {
        ring.build(&mut deck, works.as_deref_mut(), i)?;
        let Some(w) = works.as_deref_mut() else {
            continue;
        };
        if i == COURT {
            match design.style {
                crate::Style::Crystal => crate::spire::grow(w, HEART)?,
                crate::Style::Arbor => crate::wood::heart(w, HEART)?,
            }
        }
        w.finish_section()?;
    }
    Ok(Layout {
        deck,
        rings,
        paths,
        ends,
        crossing: crossing.ok_or_else(|| EngineError::InvalidMesh("no entrance span".into()))?,
    })
}

pub fn build(sites: &[Site], design: crate::Design) -> EngineResult<City> {
    build_streets(sites, design, STREETS)
}

fn validate_streets(streets: &[(usize, usize)]) -> EngineResult<()> {
    let mut degree = [0; COURT + 1];
    let invalid = || EngineError::InvalidValue("invalid canopy street plan".into());
    if streets.first() != Some(&(0, 1)) {
        return Err(invalid());
    }
    for &(a, b) in streets {
        if a == b || a > COURT || b > COURT {
            return Err(invalid());
        }
        degree[a] += 1;
        degree[b] += 1;
    }
    if degree.iter().any(|&n| n < 2) {
        return Err(invalid());
    }
    let mut seen = [false; COURT + 1];
    seen[0] = true;
    for _ in 0..COURT {
        for &(a, b) in streets {
            seen[a] |= seen[b];
            seen[b] |= seen[a];
        }
    }
    if !seen.into_iter().all(|v| v) {
        return Err(invalid());
    }
    Ok(())
}

/// Connect a custom street plan. Begin at (0,1), and give each site,
/// including COURT, at least two non-overlapping ways in.
pub fn build_streets(
    sites: &[Site],
    design: crate::Design,
    streets: &[(usize, usize)],
) -> EngineResult<City> {
    let mut w = Works {
        design,
        orchard: vec![],
        frame: Mesh::new(),
        timber: Mesh::new(),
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
    let Layout {
        mut deck,
        rings,
        paths,
        ends,
        crossing,
    } = layout(sites, design, streets, Some(&mut w))?;
    w.opaque.push(w.ivy.build()?.near.prepare());
    if design.style == crate::Style::Arbor {
        layer(FacadeLayer::WoodSiding).apply_scaled(&mut deck, 3.5)?;
    } else {
        deck.set_surface_material(SurfaceMaterial {
            metallic: 0.35,
            roughness: 0.16,
            ..Default::default()
        });
    }
    let deck = deck.prepare();
    let floor =
        FloorIndex::new(&deck).ok_or_else(|| EngineError::InvalidMesh("city deck".into()))?;
    Ok(City {
        crossing,
        orchard: crate::gardens::Trees::prepare(w.orchard)?,
        rings,
        paths,
        ends,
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
        for style in [crate::Style::Arbor, crate::Style::Crystal] {
            let mut scene = build(
                &sites,
                crate::Design {
                    style,
                    approach: Some(Vec3::new(-290., -37., -120.)),
                    figures: false,
                },
            )?;
            assert_eq!(scene.panes.is_empty(), style == crate::Style::Arbor);
            let cold = street_plan(
                &sites,
                crate::Design {
                    style,
                    approach: Some(Vec3::new(-290., -37., -120.)),
                    figures: false,
                },
                STREETS,
            )?;
            assert_eq!(cold.lanes, scene.walking_lanes());
            for p in cold.lanes.iter().flatten() {
                assert!(cold
                    .floor
                    .height_at(p.x, p.z, p.y - 0.04, p.y + 0.04)
                    .is_some());
            }
            let mut world = World::new();
            world.add_solids(std::mem::take(&mut scene.solids))?;
            let failed: Vec<_> = scene
                .checks(&world)
                .into_iter()
                .filter(|(_, ok)| !*ok)
                .collect();
            assert!(failed.is_empty(), "{failed:?}");
            for eye in [
                scene.crossing.middle,
                scene.crossing.overlook,
                Vec3::new(43., 51., -5.),
            ] {
                let y = scene
                    .floor
                    .height_at(eye.x, eye.z, eye.y - 2., eye.y - 1.)
                    .unwrap_or_else(|| panic!("should start on deck at {eye:?}"));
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
        }
        Ok(())
    }
}
