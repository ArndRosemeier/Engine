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
        wood::build(&mut wood, plan.limbs(), level);
        let mut leaves = Part::default();
        let mut core = Part::default();
        crown::build(&mut leaves, &mut core, &plan, level);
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
