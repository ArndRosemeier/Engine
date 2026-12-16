use super::*;

fn spec(seed: u64) -> GreatTree {
    GreatTree {
        seed,
        height: 160.,
        heading_deg: 90.,
    }
}

#[test]
#[ignore = "full"]
fn deterministic_and_connected() {
    let plan = spec(19).plan().unwrap();
    assert_eq!(plan, spec(19).plan().unwrap());
    assert_ne!(plan.limbs(), spec(18).plan().unwrap().limbs());
    for (i, limb) in plan.limbs().iter().enumerate() {
        for p in &limb.joints {
            assert!(p.center.is_finite() && p.radius > 0.);
        }
        if let Some(parent) = limb.parent {
            assert!(parent < i);
            assert!(plan.limbs()[parent]
                .joints
                .iter()
                .any(|j| j.center == limb.joints[0].center));
        } else {
            assert_eq!(i, 0);
        }
    }
}

#[test]
#[ignore = "full"]
fn terrace_opens_onto_the_approach() {
    for seed in 0..64 {
        let plan = GreatTree {
            heading_deg: seed as f32 * 137.5,
            ..spec(seed)
        }
        .plan()
        .unwrap();
        let a = plan.landing();
        let tip = plan.limbs()[a.limb].joints.last().unwrap();
        assert!(tip.center.distance(a.deck) < 0.5);
        // A square around the deck continued outwards along the approach.
        // Include the bark relief and the nominal envelopes at branch tips.
        let clear = |center: Vec3, horizontal: f32, vertical: f32| {
            let d = center - a.deck;
            let pad = a.radius + horizontal;
            d.dot(a.out.cross(Vec3::Y)).abs() >= pad
                || d.dot(a.out) <= -pad
                || d.y + vertical < 0.
                || d.y - vertical > 4.
        };
        for limb in plan.limbs() {
            for j in &limb.joints {
                let r = j.radius * 1.25;
                assert!(clear(j.center, r, r), "{seed} {:?} {j:?}", limb.kind);
            }
        }
        for crown in plan.crowns() {
            let tip = plan.limbs()[crown.limb].joints.last().unwrap();
            let r = crown.radii;
            assert!(clear(tip.center, r.x.max(r.z), r.y), "{seed} {crown:?}");
        }
    }
}

#[test]
#[ignore = "full"]
fn invalid_dimensions_are_rejected() {
    for h in [0., f32::NAN, f32::INFINITY, -1.] {
        assert!(GreatTree {
            height: h,
            ..spec(1)
        }
        .plan()
        .is_err());
    }
    assert!(GreatTree {
        heading_deg: f32::NAN,
        ..spec(1)
    }
    .plan()
    .is_err());
}

#[test]
#[ignore = "full"]
fn terraces_follow_the_lean_and_leave_a_full_circuit() {
    for seed in 0..128 {
        let tree = GreatTree {
            heading_deg: seed as f32 * 137.5,
            ..spec(seed)
        };
        let (p, site) = tree.plan_for_terrace().unwrap();
        let original = tree.plan().unwrap();
        assert_eq!(p.landing(), original.landing());
        assert_eq!(p.limbs()[0], original.limbs()[0]);
        let deck = p.landing().deck;
        assert_eq!(site.center.y, deck.y);
        assert!(site.opening_radius + 6. < deck.distance(site.center));
        for limb in &p.limbs()[1..] {
            for j in &limb.joints {
                let d = j.center - site.center;
                let r = j.radius * 1.25;
                assert!(
                    d.y + r < 0. || d.y - r > 4. || d.with_y(0.).length() + r < site.opening_radius,
                    "{seed} {j:?}"
                );
            }
        }
        for c in p.crowns() {
            let tip = p.limbs()[c.limb].joints.last().unwrap();
            assert!(tip.center.y - c.radii.y > deck.y + 4.);
        }
    }
}
