use super::plan::{CityPlan, CitySpec, Zone};
use super::shape;
use glam::Vec2;

fn small() -> CityPlan {
    CityPlan::new(CitySpec {
        seed: 3,
        radius_m: 700.0,
        core_m: 260.0,
        old_m: 150.0,
        river_m: 60.0,
        coast_m: None,
        ..CitySpec::default()
    })
}

#[test]
fn a_city_is_laid_out_with_every_kind_of_quarter_and_dry_feet() {
    let plan = small();
    assert!(plan.blocks().len() > 40, "{} blocks", plan.blocks().len());
    for zone in [Zone::Core, Zone::Old, Zone::Homes, Zone::Gardens] {
        assert!(plan.blocks().iter().any(|b| b.zone == zone), "no {zone:?}");
    }
    for m in &plan.masses {
        assert!(shape::area(&m.ring) > 5.0, "a footprint the wrong way round");
        assert!(plan.height(m.middle) > 2.0, "a house in the river");
    }
}

#[test]
fn bending_and_straightening_undo_each_other() {
    let plan = small();
    for p in [Vec2::new(310.0, -120.0), Vec2::new(-650.0, 400.0)] {
        assert!(plan.straighten(plan.bend(p)).distance(p) < 0.01);
    }
}

#[test]
fn vehicles_show_their_outsides() {
    for kind in super::VehicleKind::ALL {
        for fine in 0..3 {
            let built = kind.mesh(crate::color::rgb(200, 200, 200), fine).unwrap();
            let (lo, hi) = built.bounds().unwrap();
            let c = (lo + hi) * 0.5;
            let built = built.build();
            let (mut out, mut all) = (0, 0);
            for t in built.indices.chunks_exact(3) {
                let [a, b, d] = [t[0], t[1], t[2]].map(|i| glam::Vec3::from(built.vertices[i as usize].position));
                all += 1;
                // Its parts are round about the middle line.
                let m = (a + b + d) / 3.0;
                let from = glam::Vec3::new(c.x * 0.0, c.y, m.z * 0.6);
                out += usize::from((b - a).cross(d - a).dot(m - from) >= 0.0);
            }
            assert!(out * 10 > all * 8, "{kind:?} {fine}: {out} of {all} look outwards");
        }
    }
}

#[test]
fn people_keep_to_the_pavements() {
    let plan = small();
    let all = plan.walkers_near(Vec2::new(200.0, 60.0), 150.0, 77.0, 1.0);
    assert!(all.len() > 20, "{} people", all.len());
    for w in &all {
        assert!(!plan.built_at(Vec2::new(w.at.x, w.at.z), 0.0), "somebody in a wall");
    }
}
