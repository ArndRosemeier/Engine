use super::*;

#[test]
#[ignore = "full"]
fn detail_changes_cost_but_keeps_the_landing_and_bark_strip() {
    let plan = GreatTree {
        seed: 73,
        height: 154.,
        heading_deg: 90.,
    }
    .plan()
    .unwrap();
    let landing = plan.landing();
    let mut previous = usize::MAX;
    for (level, budget) in [
        (TreeLod::Hero, 115_000),
        (TreeLod::Mid, 44_000),
        (TreeLod::Far, 16_000),
    ] {
        let mut wood = Part::default();
        wood::build(&mut wood, plan.limbs(), wood::alone(level));
        let mut leaves = Part::default();
        let mut core = Part::default();
        crown::build(&mut leaves, &mut core, &plan, &crown::Leafage::alone(level));
        let moss = crown::undergrowth(&mut leaves, &plan, level);
        let mut count = 0;
        for part in [&wood, &leaves, &core, &moss] {
            for v in &part.verts {
                assert!(v.p.is_finite() && v.n.is_normalized());
                assert!(v.uv.iter().all(|u| u.is_finite()));
            }
            for tri in &part.tris {
                let [a, b, c] = tri.map(|i| part.verts[i as usize].p);
                assert!((b - a).cross(c - a).length_squared() > 0.);
            }
            count += part.tris.len();
        }
        assert!(wood
            .verts
            .iter()
            .all(|v| v.wind == 0. && (0.0..16.0).contains(&v.uv[0])));
        assert!(wood.verts.iter().any(|v| v.p.distance(landing.deck) < 0.65));
        assert_eq!(core.tris.len(), plan.crowns().len() * 20);
        eprintln!("{level:?} {count} triangles");
        assert!(count < previous && count <= budget);
        previous = count;
    }
}

#[test]
#[ignore = "full"]
fn a_forest_giant_is_cheaper_than_the_trees_it_stands_for() {
    use crate::{
        vegetation::{tree_model, TreeSpecies},
        Color,
    };
    let gold = Bloom::new(Color::rgb(226, 164, 48), 0.9);
    let maple = tree_model(TreeSpecies::Oak, 1).unwrap();
    for seed in 0..4 {
        let plan = GreatTree {
            seed,
            height: 75.,
            heading_deg: 0.,
        }
        .plan_in_forest(1.3)
        .unwrap();
        let giant = forest_model(&plan, Some(gold)).unwrap();
        let common = [&maple.near, &maple.mid, &maple.far].map(|m| m.build().triangle_count());
        let count = [&giant.near, &giant.mid, &giant.far].map(|m| m.build().triangle_count());
        eprintln!(
            "{seed}: {count:?}, a common tree {common:?}, {:.0} m wide",
            2. * giant.crown_radius
        );
        assert!(count[0] < 80_000 && count[1] < 20_000 && count[2] < 1_400);
        for mesh in [&giant.near, &giant.mid, &giant.far] {
            assert!(crate::inside_out::find(&mesh.build()).is_empty());
        }
        let far = giant.far_foliage().unwrap();
        assert!(!far.deciduous && far.height > 60.);
        // (The ring of a thick, leaning trunk stands askew.)
        let foot = foot(&plan, 12.).unwrap();
        let top = foot.point_places().iter().fold(0f32, |y, p| y.max(p.y));
        assert!(top < 18., "{top}");
    }
}
