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
