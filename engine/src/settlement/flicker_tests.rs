//! No face of a town flickers: every building of every people, its rooms,
//! the street furniture and the wall through the z-fighting check. Slow
//! ("full"): run them after changing what a town is built of.
//!
//! `cargo test -p engine --release --lib -- --ignored flicker --nocapture`
//! prints what fights, grouped by the two materials and how they face, each
//! group with a place in the house's own axes (along, up, out).

use super::building::{building_mesh_with, open_building_mesh, BuildingMesh};
use super::camp::{camp_mesh, plan_bivouac, plan_camp, BivouacSite, CampSite};
use super::draw::town_pieces_with;
use super::fixtures::fixture_mesh_with;
use super::harbour::HarbourSite;
use super::interior::{enterable, interior_mesh, plan_interior, InteriorUse};
use super::town::{
    plan_town, BuildingForm, BuildingKind, Culture, TownBuilding, TownPlan, TownSite, WallRules,
};
use crate::zfight::{find, Clash, Options, Tri};
use glam::DVec3;
use std::collections::BTreeMap;

/// Triangles, and the line of code that drew each.
type Drawn = (Vec<Tri>, Vec<String>);

/// A mesh's triangles, each surface its material.
fn tris(m: &BuildingMesh, source: u32) -> Drawn {
    let lines = (m.index.chunks_exact(3))
        .map(|t| match m.drawn_at.get(t[0] as usize) {
            Some(l) => format!("{}:{}", l.file().rsplit('/').next().unwrap_or(""), l.line()),
            None => "?".into(),
        })
        .collect();
    let tris = (m.index.chunks_exact(3))
        .map(|t| Tri {
            p: [0, 1, 2].map(|k| glam::Vec3::from_array(m.position[t[k] as usize]).as_dvec3()),
            color: m.tint[t[0] as usize],
            surface: m.mat[t[0] as usize] as u64 + 1,
            source,
        })
        .collect();
    (tris, lines)
}

/// Clashes smaller than this, m² (a straw over a straw), nobody sees.
const SPECK: f64 = 0.0025;

/// Hundreds of houses rolled from a seed hold a few things that meet flush by
/// chance: a cause with no more pairs and square metres than this is let be.
const CHANCE: (usize, f64) = (12, 0.2);

/// What fights, by a name that repeats from house to house.
#[derive(Default)]
struct Found(BTreeMap<String, (usize, f64, f64, String)>);

impl Found {
    fn add(
        &mut self,
        clashes: &[Clash],
        (all, lines): &Drawn,
        what: &str,
        place: impl Fn(DVec3) -> String,
    ) {
        for c in clashes.iter().filter(|c| !c.same_look && c.area > SPECK) {
            let mut mats = c.tris.map(|t| {
                let mat = super::building::BuildingMat::ALL[all[t].surface as usize - 1];
                format!("{mat:?} {}", lines[t])
            });
            mats.sort();
            let facing = match c.normal.y {
                y if y > 0.95 => "up",
                y if y < -0.95 => "down",
                y if y.abs() < 0.05 => "side",
                _ => "slant",
            };
            let e = self
                .0
                .entry(format!("{what}: {} / {} {facing}", mats[0], mats[1]))
                .or_default();
            e.0 += 1;
            e.1 += c.area;
            if c.area > e.2 {
                e.2 = c.area;
                e.3 = format!(
                    "{} gap {:.1} mm, {:.3} m²",
                    place(c.at),
                    c.gap * 1000.0,
                    c.area
                );
            }
        }
    }

    /// Prints what fights and returns how many causes are no chance.
    fn print(&self, name: &str) -> usize {
        let mut rows: Vec<_> = self.0.iter().collect();
        rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        let n: usize = rows.iter().map(|r| r.1 .0).sum();
        println!("== {name}: {n} fighting pairs");
        for (k, (n, area, _, at)) in rows.iter().take(60) {
            println!("{n:5} {area:8.2} m²  {k}  e.g. {at}");
        }
        (rows.iter())
            .filter(|r| r.1 .0 > CHANCE.0 || r.1 .1 > CHANCE.1)
            .count()
    }
}

fn local(b: &TownBuilding, at: DVec3) -> String {
    let (c, s) = (b.angle.cos(), b.angle.sin());
    format!(
        "house {} ({:?} {:?} {}x{}) at ({:.2}, {:.2}, {:.2})",
        b.id,
        b.kind,
        b.wall,
        (b.hu * 20.0).round() / 10.0,
        (b.hv * 20.0).round() / 10.0,
        at.x * c + at.z * s,
        at.y,
        at.x * b.vx + at.z * b.vz
    )
}

/// Every house alone, and with its rooms.
fn houses(plan: &TownPlan) -> Found {
    let mut found = Found::default();
    let opt = Options::default();
    for b in &plan.buildings {
        let centre = [b.cx, b.floor_y, b.cz];
        let open = b.form == BuildingForm::Framed && enterable(b);
        let shell = if open {
            open_building_mesh(b, centre, true, true)
        } else {
            building_mesh_with(b, centre, true, true)
        };
        let (mut all, mut lines) = tris(&shell, 0);
        if open {
            let rooms = interior_mesh(&plan_interior(b, InteriorUse::Own), b, centre, true);
            let (more, at) = tris(&rooms, 1);
            all.extend(more);
            lines.extend(at);
        }
        let all = (all, lines);
        let clashes = find(&all.0, &opt);
        for (what, pick) in [
            ("shell", [0, 0]),
            ("shell on room", [0, 1]),
            ("room", [1, 1]),
        ] {
            let of: Vec<Clash> = (clashes.iter())
                .filter(|c| {
                    let mut s = c.sources;
                    s.sort();
                    s == pick
                })
                .copied()
                .collect();
            found.add(&of, &all, what, |at| local(b, at));
        }
    }
    found
}

/// Everything that stands in the streets, each thing alone.
fn furniture(plan: &TownPlan, height: &dyn Fn(f64, f64) -> f64) -> Found {
    let mut found = Found::default();
    for f in &plan.fixtures {
        let m = fixture_mesh_with(
            &[*f],
            height,
            [f.x, height(f.x, f.z), f.z],
            true,
            true,
            &|_, _| true,
        );
        let all = tris(&m, 0);
        let clashes = find(&all.0, &Options::ground_at(0.0));
        found.add(&clashes, &all, &format!("{:?}", f.kind), |at| {
            format!("{at:.2}")
        });
    }
    found
}

/// The whole town as the game draws it: houses beside each other, the wall,
/// the war town's dressing, the harbour, the farms.
fn together(plan: &TownPlan, height: &(dyn Fn(f64, f64) -> f64 + Sync)) -> Found {
    let mut found = Found::default();
    let (mut tris_all, mut lines): Drawn = Default::default();
    let origin = DVec3::from_array(plan_origin(plan, height));
    for (i, p) in town_pieces_with(plan, height, 64.0, true, true, false)
        .iter()
        .enumerate()
    {
        let by = DVec3::from_array(p.origin) - origin;
        let (mut more, at) = tris(&p.near, i as u32);
        for t in &mut more {
            t.p = t.p.map(|q| q + by);
        }
        tris_all.extend(more);
        lines.extend(at);
    }
    let all = (tris_all, lines);
    // (Undersides at the ground's height are hidden, wherever that is on a slope.)
    let clashes: Vec<Clash> = (find(&all.0, &Options::default()).into_iter())
        .filter(|c| {
            let at = c.at + origin;
            c.normal.y > -0.95 || at.y > height(at.x, at.z) + 0.05
        })
        .collect();
    found.add(&clashes, &all, "town", |at| {
        let at = at + origin;
        format!(
            "({:.2}, {:.2}, {:.2}), {:.2} over the ground",
            at.x,
            at.y,
            at.z,
            at.y - height(at.x, at.z)
        )
    });
    found
}

fn plan_origin(plan: &TownPlan, height: &dyn Fn(f64, f64) -> f64) -> [f64; 3] {
    let b = &plan.buildings[0];
    [b.cx, height(b.cx, b.cz), b.cz]
}

fn cultures() -> Vec<(&'static str, Culture)> {
    vec![
        ("human", Culture::human()),
        ("orc", Culture::orc_fortress()),
        ("dwarf", Culture::dwarf()),
        ("elf", Culture::elf()),
        ("halfling", Culture::halfling()),
        ("frontier", Culture::frontier()),
        ("coastal", Culture::coastal()),
        // Its houses swept along curved streets, crested, over arcades.
        (
            "curved",
            Culture {
                crested: true,
                arcades: 0.8,
                ..Culture::coastal()
            },
        ),
    ]
}

#[test]
#[ignore = "full"]
fn no_face_of_a_town_flickers() {
    let only = std::env::var("FLICKER_CULTURE").ok(); // seam-ok: a test's own switch
    let height = |x: f64, z: f64| 0.03 * x + 0.02 * z;
    // The sea south of z = 95, for the harbour.
    let shore = |x: f64, z: f64| {
        if z < 95.0 {
            height(x, z).max(0.6)
        } else {
            -(z - 95.0) * 0.12
        }
    };
    let sea = |x: f64, z: f64| -shore(x, z);
    let mut n = 0;
    for (name, culture) in cultures() {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let mut site = TownSite::new(7, 0.0, 0.0, 3.0, &height);
        site.culture = culture;
        site.farmland = true;
        site.wall = Some(WallRules {
            out: 10.0,
            height: 8.0,
            every: 55.0,
        });
        if name == "coastal" {
            site.wall = None;
            site.height = &shore;
            site.water = Some(&sea);
            site.harbour = Some(HarbourSite {
                x: 0.0,
                z: 95.0,
                dx: 0.0,
                dz: 1.0,
            });
        }
        let mut plan = plan_town(&site);
        if name == "curved" {
            for b in &mut plan.buildings {
                if b.form == BuildingForm::Framed && b.kind != BuildingKind::Temple {
                    b.bend((0.63 * b.hu).min(0.73 * b.hv).min(4.2));
                }
            }
        }
        n += houses(&plan).print(&format!("{name}: {} houses", plan.buildings.len()));
        let ground: &(dyn Fn(f64, f64) -> f64 + Sync) =
            if name == "coastal" { &shore } else { &height };
        n += together(&plan, ground).print(&format!("{name}: together"));
        n += furniture(&plan, &height).print(&format!("{name}: {} fixtures", plan.fixtures.len()));
    }
    for seed in 1..=6 {
        let camp = plan_camp(&CampSite::new(seed, 0.0, 0.0, 26.0, &height));
        let all = tris(&camp_mesh(&camp, &height, [0.0; 3], true), 0);
        let mut found = Found::default();
        found.add(
            &find(&all.0, &Options::ground_at(0.0)),
            &all,
            "camp",
            |at| format!("{at:.2}"),
        );
        n += found.print(&format!("camp: {seed}"));
        let camp = plan_bivouac(&BivouacSite::new(seed, 0.0, 0.0, 3, &height));
        let all = tris(&camp_mesh(&camp, &height, [0.0; 3], true), 0);
        let mut found = Found::default();
        found.add(
            &find(&all.0, &Options::ground_at(0.0)),
            &all,
            "bivouac",
            |at| format!("{at:.2}"),
        );
        n += found.print(&format!("bivouac: {seed}"));
    }
    assert_eq!(
        n, 0,
        "causes of faces that fight over the same place (printed above)"
    );
}
