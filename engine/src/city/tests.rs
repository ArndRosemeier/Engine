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
        assert!(
            shape::area(&m.ring) > 5.0,
            "a footprint the wrong way round"
        );
        assert!(plan.height(m.middle) > 2.0, "a house in the river");
        let out_there = m.ring.iter().filter(|p| {
            !plan
                .block_at(**p)
                .is_some_and(|b| shape::holds(&b.kerb, plan.straighten(**p)))
        });
        assert_eq!(
            out_there.count(),
            0,
            "a house in the street at {}",
            m.middle
        );
    }
}

#[test]
fn nothing_is_built_where_something_else_stands() {
    let mine = vec![
        Vec2::new(300.0, -900.0),
        Vec2::new(900.0, -900.0),
        Vec2::new(900.0, 900.0),
        Vec2::new(300.0, 900.0),
    ];
    for ring in [mine.clone(), mine.into_iter().rev().collect()] {
        let plan = CityPlan::new(CitySpec {
            keep_out: vec![ring],
            ..small().spec().clone()
        });
        assert!(plan.masses.iter().all(|m| m.middle.x < 302.0));
        assert!(plan
            .streets()
            .iter()
            .flat_map(|s| &s.path)
            .all(|p| p.x < 300.0));
        assert!(plan.blocks().len() > 25);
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
            let built = built.build();
            let (mut out, mut all) = (0, 0);
            for t in built.indices.chunks_exact(3) {
                let [a, b, d] = [t[0], t[1], t[2]].map(|i| built.positions[i as usize]);
                all += 1;
                // Its parts are round about the middle line.
                let m = (a + b + d) / 3.0;
                let from = glam::Vec3::new(0.0, lo.y + 0.3 * (hi.y - lo.y), m.z * 0.6);
                out += usize::from((b - a).cross(d - a).dot(m - from) >= 0.0);
            }
            assert!(
                out * 10 > all * 8,
                "{kind:?} {fine}: {out} of {all} look outwards"
            );
        }
    }
}

#[test]
fn people_keep_to_the_pavements() {
    let plan = small();
    let all = plan.walkers_near(Vec2::new(200.0, 60.0), 150.0, 77.0, 1.0);
    assert!(all.len() > 20, "{} people", all.len());
    for w in &all {
        let p = Vec2::new(w.at.x, w.at.z);
        let b = plan.block_at(p).expect("a walker on a block");
        assert!(
            !plan.built_at(p, 0.0),
            "somebody in a wall at {p} in {:?}",
            b.zone
        );
    }
}

#[test]
fn an_avenue_leaves_the_city_on_level_ground() {
    let roads = vec![vec![Vec2::new(0.0, 400.0), Vec2::new(200.0, 2000.0)]];
    let plan = CityPlan::new(CitySpec {
        roads,
        ..small().spec().clone()
    });
    let end = plan.avenues[0].last().unwrap();
    assert!(end.distance(Vec2::new(200.0, 2000.0)) < 0.1);
    assert!(plan.share(*end) >= 1.0 && plan.share(*end + Vec2::X * 400.0) < 0.1);
    assert!(plan.avenues[0].iter().all(|p| plan.block_at(*p).is_none()));
}

#[test]
fn a_city_set_down_elsewhere_takes_along_what_moves_in_it() {
    use super::stand::Stand;
    use crate::place::Place;
    use glam::{Quat, Vec3};
    let there = Place::new(900.0, 60.0, -40.0).with_rotation(Quat::from_rotation_y(2.1));
    let stand = Stand::from(there);
    let car = Vec3::new(12.0, 9.0, -310.0);
    let out = stand.out(car);
    assert!(out.distance(there.to_matrix().transform_point3(car)) < 1e-3);
    assert!(stand.on_plan(out).distance(Vec2::new(12.0, -310.0)) < 1e-3);
    // It looks along the same street as before.
    let ahead = stand
        .place(car, 30.0)
        .to_matrix()
        .transform_vector3(Vec3::Z);
    let street = Quat::from_rotation_y(30f32.to_radians()) * Vec3::Z;
    assert!(ahead.distance(there.to_matrix().transform_vector3(street)) < 1e-3);
}
