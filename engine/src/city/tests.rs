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
fn no_shrub_or_lawn_tree_stands_on_paving() {
    use super::plan::{CityGround, PlantKind};
    let plan = small();
    let (mut green, mut pits) = (0, 0);
    for p in plan.plants_in(Vec2::splat(-900.0), Vec2::splat(900.0)) {
        let at = Vec2::new(p.at.x, p.at.z);
        let up = p.at.y - plan.height(at);
        // Above the street they stand in raised beds, on terraces and on roofs.
        if up > 0.3 {
            continue;
        }
        match p.kind {
            PlantKind::StreetTree => pits += 1,
            _ => {
                assert_eq!(plan.ground(at), CityGround::Green, "{:?} at {at}", p.kind);
                assert!(!plan.built_at(at, 1.0), "{:?} in a house at {at}", p.kind);
                green += 1;
            }
        }
    }
    assert!(
        green > 200 && pits > 200,
        "{green} on lawns, {pits} in pits"
    );
}

#[test]
fn bending_and_straightening_undo_each_other() {
    let plan = small();
    for p in [Vec2::new(310.0, -120.0), Vec2::new(-650.0, 400.0)] {
        assert!(plan.straighten(plan.bend(p)).distance(p) < 0.01);
    }
}

#[test]
#[ignore = "full"]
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

/// Streets, yards, avenues and landmarks, looked through for faces that lie
/// in one plane and flicker.
#[test]
#[ignore = "full"]
fn no_ground_of_a_city_flickers() {
    use super::source::CityPieces;
    use crate::pieces::{PieceCube, PieceSource};
    use crate::zfight::{Options, ZFightCheck};
    use glam::Vec3;
    let mut world = crate::world::World::new();
    let look = super::CityLook::add(&mut world).unwrap();
    let out = CitySpec {
        roads: vec![vec![Vec2::new(0.0, 660.0), Vec2::new(0.0, 1100.0)]],
        ..small().spec().clone()
    };
    let by_the_sea = CitySpec {
        seed: 11,
        coast_m: Some(900.0),
        ..CitySpec::default()
    };
    for (spec, works) in [(out, 0), (by_the_sea, 3)] {
        let plan = std::sync::Arc::new(CityPlan::new(spec));
        assert!(plan.works.len() >= works, "{} works", plan.works.len());
        let pieces = CityPieces::new(plan.clone(), look.clone());
        let mut boxes: Vec<(Vec3, Vec3)> = plan.works.iter().map(|w| (w.lo, w.hi)).collect();
        boxes.truncate(6);
        boxes.push((Vec3::new(-220.0, 0.0, 420.0), Vec3::new(220.0, 20.0, 900.0)));
        for (lo, hi) in boxes {
            let (a, b) = (
                (lo / 32.0).floor().as_ivec3(),
                (hi / 32.0).ceil().as_ivec3(),
            );
            let mut check = ZFightCheck::new().options(Options::ground_at(2.5));
            for x in a.x..b.x {
                for y in a.y.max(-1)..b.y {
                    for z in a.z..b.z {
                        let at = glam::IVec3::new(x, y, z);
                        let min = at.as_vec3() * 32.0;
                        let cube = PieceCube {
                            at,
                            min,
                            size: 32.0,
                            level: 0,
                        };
                        if !pieces.holds(&cube) {
                            continue;
                        }
                        let p = pieces.parts(&cube).unwrap();
                        for (name, m) in [
                            ("ceramic", &p.ceramic),
                            ("stone", &p.stone),
                            ("metal", &p.metal),
                            ("green", &p.green),
                            ("tiles", &p.tiles),
                            ("paving", &p.paving),
                            ("street", &p.street),
                        ] {
                            if m.point_count() > 0 {
                                check.add(name, m, crate::place::Place::new(min.x, min.y, min.z));
                            }
                        }
                    }
                }
            }
            let report = check.run();
            // Slivers are left where trim meets trim; nothing one would see.
            let worst = (report.clashes.iter())
                .filter(|c| !c.same_look)
                .fold(0.0, |w: f64, c| w.max(c.area));
            assert!(worst < 1.0, "{}", report.summary(12));
        }
    }
}

/// On a planet the eye goes from city to city: who is far below is left out,
/// and a street near by has its cars.
#[test]
fn only_what_can_be_seen_is_on_the_streets() {
    use super::stand::Stand;
    use super::traffic::{Fleet, Routes};
    use glam::Vec3;
    let plan = small();
    let routes = Routes::new(&plan, 1.0);
    let many = |high: f32| {
        let mut all = Fleet::nobody();
        let eye = Vec3::new(40.0, high, 30.0);
        let stands = Stand::default();
        routes.gather(&stands, eye, (50.0, f32::INFINITY), &mut all);
        all.iter().map(Vec::len).sum::<usize>()
    };
    let (low, over, orbit) = (many(10.0), many(3000.0), many(40_000.0));
    assert!(
        low > 40 && over > 0 && over < low && orbit == 0,
        "{low} {over} {orbit}"
    );
}

/// Nobody shrinks, vanishes, jumps or drives through somebody else, at junctions neither.
#[test]
#[ignore = "full"]
fn cars_drive_on_for_ever() {
    use super::stand::Stand;
    use super::traffic::{Fleet, Routes};
    use super::vehicle::VehicleKind;
    use glam::Vec3;
    let plan = small();
    let routes = Routes::new(&plan, 1.0);
    let now = |time: f32| {
        let mut all = Fleet::nobody();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        routes.gather(&Stand::default(), eye, (time, 50.0), &mut all);
        all
    };
    const STEP: f32 = 0.1;
    let mut was = now(100.0);
    let (mut met, mut waits, mut seen, mut sharp, mut jumps) = (0, 0, 0, 0, 0);
    for i in 1..1200 {
        let is = now(100.0 + i as f32 * STEP);
        for (a, b) in was.iter().zip(&is) {
            assert_eq!(a.len(), b.len(), "somebody came or went");
            for (p, q) in a.iter().zip(b) {
                let far = p.position.distance(q.position);
                if far > 12.5 * STEP {
                    jumps += 1;
                    println!("jumped {far} m at {}", p.position);
                }
                let turned = crate::angle::turn_deg(p.yaw_degrees, q.yaw_degrees).abs();
                // Round the bend of a dead end it is a quick turn.
                if turned > 20.0 {
                    sharp += 1;
                    println!("turned by {turned} at {} {far}", p.position);
                }
                assert_eq!(q.scale, was[0].first().map_or(q.scale, |x| x.scale));
                waits += usize::from(far < 0.01);
                seen += 1;
            }
        }
        if i % 5 == 0 {
            let all: Vec<Vec3> = is.iter().flatten().map(|p| p.position).collect();
            for (k, p) in all.iter().enumerate() {
                let near = all[k + 1..].iter().filter(|q| q.distance(*p) < 2.0);
                for q in near {
                    met += 1;
                    println!("{p} and {q} at {i}");
                }
            }
        }
        was = is;
    }
    println!("{seen} ways of looking, {waits} at a halt, {met} met, {sharp} sharp, {jumps} jumps");
    assert!(VehicleKind::ALL.len() > 1 && seen > 100_000);
    assert_eq!(jumps, 0);
    assert!(sharp * 500 < seen, "{sharp} sharp turns");
    assert!(waits * 4 < seen, "{waits} of {seen} stand");
    assert!(met < 10, "{met} times two in one place");
}
/// Somebody on foot goes round the block for ever, too, and never into a wall.
#[test]
#[ignore = "full"]
fn nobody_on_foot_vanishes_near_by() {
    let plan = small();
    let eye = Vec2::new(40.0, 60.0);
    let now = |t: f32| plan.walkers_near(eye, 120.0, t, 1.0);
    let (mut was, mut gone, mut seen) = (now(0.0), 0, 0);
    for i in 1..600 {
        let is = now(i as f32 * 0.5);
        for w in &was {
            let far = Vec2::new(w.at.x, w.at.z).distance(eye);
            let there = is.iter().find(|q| q.id == w.id);
            seen += 1;
            if far < 118.0 && there.is_none_or(|q| q.at.distance(w.at) > 1.5) {
                gone += 1;
                println!("vanished {far} m off: {:?}", w.at);
            }
        }
        was = is;
    }
    println!("{seen} looked at, {gone} gone, {} at once", was.len());
    // One goes out of reach behind a corner.
    assert!(seen > 10_000 && gone < 3, "{gone} gone");
}

/// However bold a city is, its bodies keep to what the facades count on: rings that bend one way
/// only, and no wall that turns inside out on its way up.
#[test]
fn bold_bodies_stay_whole() {
    let plan = CityPlan::new(CitySpec {
        bold: 1.0,
        ..small().spec().clone()
    });
    let mut warped = 0;
    for m in &plan.masses {
        let n = m.ring.len();
        let side = |i: usize| m.ring[(i + 1) % n] - m.ring[i % n];
        let turn = -super::shape::area(&m.ring).signum();
        assert!(n <= 64, "its edges have a bit each: {n}");
        for i in 0..n {
            let (a, b) = (side(i), side(i + 1));
            let bend = a.perp_dot(b) * turn / (a.length() * b.length()).max(1e-3);
            assert!(
                bend > -0.02,
                "a dent of {bend} at {} in {:?}",
                m.ring[i],
                m.ring
            );
        }
        if let Some((warp, unit)) = m.warp {
            warped += 1;
            for y in [m.base, m.top()] {
                let wide = warp.width(y) / unit;
                assert!((0.5..1.9).contains(&wide), "{wide} times as wide");
            }
        }
    }
    assert!(warped > 20, "{warped} warped bodies");
}

/// What the streets leave over between them is paved like they are, not bare land.
#[test]
#[ignore = "full"]
fn what_streets_leave_over_is_paved() {
    use super::source::CityPieces;
    use crate::pieces::PieceCube;
    let mut world = crate::world::World::new();
    let look = super::CityLook::add(&mut world).unwrap();
    let far = 2000.0;
    let plan = std::sync::Arc::new(CityPlan::new(CitySpec {
        keep_out: vec![[(-far, -far), (far, -far), (far, -230.0), (-far, -230.0)]
            .map(Vec2::from)
            .to_vec()],
        ..small().spec().clone()
    }));
    let pieces = CityPieces::new(plan.clone(), look);
    let (mut want, mut got, mut beyond) = (0.0, 0.0, 0);
    for (x, z) in (-10..10).flat_map(|x| (-9..4).map(move |z| (x, z))) {
        for y in -1..2 {
            let at = glam::IVec3::new(x, y, z);
            let cube = PieceCube {
                at,
                min: at.as_vec3() * 32.0,
                size: 32.0,
                level: 0,
            };
            let mut parts = super::facade::Parts::default();
            pieces.squares(&cube, &mut parts).unwrap();
            for t in parts.paving.triangles() {
                let t = t.map(|p| p + cube.min);
                let n = (t[1] - t[0]).cross(t[2] - t[0]);
                assert!(n.y > 0.0, "it faces down");
                got += n.y * 0.5;
                let c = (t[0] + t[1] + t[2]) / 3.0;
                beyond += u32::from(c.z < -230.5);
            }
        }
        for i in 0..64 {
            let p = Vec2::new(x as f32, z as f32) * 32.0;
            let p = p + Vec2::new((i % 8) as f32 + 0.5, (i / 8) as f32 + 0.5) * 4.0;
            want += 16.0 * f32::from(u8::from(plan.is_left_over(p)));
        }
    }
    assert_eq!(beyond, 0, "paving on somebody else's ground");
    assert!(
        want > 3000.0 && (got / want - 1.0).abs() < 0.1,
        "{got} of {want} m²"
    );
}

/// Nobody drives into anybody or turns on the spot, in a small town and in a great city.
#[test]
#[ignore = "full"]
fn cars_keep_apart_and_turn_in_bends() {
    use super::traffic::Routes;
    use crate::fast_map::HashMap;
    // Every place on the ways taken, for one beat: it goes on like that for ever.
    let look = |name: &str, plan: &CityPlan| {
        let routes = Routes::new(plan, 2.0);
        let cell = |p: Vec2| (p / 12.0).floor().as_ivec2();
        let (mut met, mut sharp) = (0, 0);
        let mut was = routes.everybody(50.0);
        for tick in 1..=180 {
            let is = routes.everybody(50.0 + tick as f32 * 0.1);
            let mut by_cell: HashMap<glam::IVec2, Vec<usize>> = HashMap::default();
            for (i, (a, b)) in was.iter().zip(&is).enumerate() {
                let turned = a.way.angle_to(b.way).abs().to_degrees();
                if turned > 25.0 {
                    sharp += 1;
                    println!("{name}: turned by {turned} at {}", b.at);
                }
                by_cell.entry(cell(b.at)).or_default().push(i);
            }
            for (i, a) in is.iter().enumerate() {
                let near = (-1..=1).flat_map(|x| (-1..=1).map(move |z| glam::IVec2::new(x, z)));
                let near = near
                    .filter_map(|o| by_cell.get(&(cell(a.at) + o)))
                    .flatten();
                for b in near.filter(|b| **b > i).map(|b| is[*b]) {
                    if a.apart(b) < 0.0 {
                        met += 1;
                        println!("{name}: {} in {} at {}", a.at, b.at, tick);
                    }
                }
            }
            was = is;
        }
        println!("{name}: {} on the way, {met} met, {sharp} sharp", was.len());
        (met, sharp)
    };
    let mut all = vec![look("small", &small())];
    for seed in [3, 4] {
        let great = CityPlan::new(CitySpec {
            seed,
            radius_m: 5000.0,
            core_m: 950.0,
            old_m: 0.0,
            river_m: 0.0,
            coast_m: None,
            ..CitySpec::default()
        });
        all.push(look("great", &great));
    }
    assert!(all.iter().all(|a| *a == (0, 0)), "{all:?}");
}
