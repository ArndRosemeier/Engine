//! Interiors in a world without graphics.
use crate::prelude::*;

/// A row of cabins 4 m long along x, a doorway between neighbours, and every
/// tenth doorway shut.
fn row(n: usize) -> InteriorPlan {
    let mut plan = InteriorPlan::new();
    for i in 0..n {
        let at = Vec3::new(i as f32 * 4.0, 1.5, 0.0);
        plan.add_room(Room::new(at, (2.0, 1.5, 2.0)));
    }
    for i in 1..n {
        let sill = Vec3::new(i as f32 * 4.0 - 2.0, 0.0, 0.0);
        let way = Doorway::rect(i - 1, Some(i), sill, Vec3::X, 1.2, 2.1);
        plan.add_doorway(if i % 10 == 0 { way.shut() } else { way });
    }
    plan
}

fn cabin(_: usize, detail: RoomDetail) -> EngineResult<RoomContent> {
    let floor = Shape::box_at((0.0, -1.55, 0.0), (4.0, 0.1, 4.0), rgb(90, 92, 96))?;
    let content = RoomContent::default().with_solid(floor);
    let lamp = Lamp::point((0.0, 1.0, 0.0), rgb(255, 236, 210), 3.0, 7.0);
    Ok(match detail {
        RoomDetail::Full => content.lamp(lamp),
        RoomDetail::Far => content,
    })
}

/// Cabins whose floor is drawn, by the number of their place along x.
fn floors(world: &World, ship: EntityId) -> Vec<i32> {
    let mut all = Vec::new();
    for room in world.children(ship) {
        for part in world.children(*room) {
            let drawn = world.room_of(*part).is_some() && !world.is_unseen(*part);
            if drawn && !world.room_hidden(*part) {
                let at = world.world_transform(*room).unwrap().w_axis;
                all.push((at.x / 4.0).round() as i32);
            }
        }
    }
    all.sort_unstable();
    all
}

#[test]
fn a_walk_loads_what_is_near_and_lets_the_rest_go() {
    let mut world = World::new();
    let settings = InteriorSettings::default()
        .ahead_m(20.0)
        .full_within_m(12.0)
        .solid_within_m(6.0);
    let ship = world.spawn_interior(row(400), cabin, settings).unwrap();
    world.look_first_person((20.0, 1.7, 0.0), 90.0, 0.0); // in cabin 5, facing +x
    assert!(world.prepare_interior(ship, 20.0));
    // Seen up to the shut door, loaded past it, and no more than that.
    assert_eq!(floors(&world, ship), vec![5, 6, 7, 8, 9]);
    assert!(world.interior_ready(ship, 7) && !world.interior_ready(ship, 12));
    let state = world.interior_state(ship).unwrap();
    assert_eq!((state.rooms, state.missing, state.seen), (400, 0, 5));
    assert!(state.full + state.far <= 12, "{state:?}");
    assert_eq!(world.interior_lamps(ship, 5).len(), 1);
    assert_eq!(world.interior_room_at(ship, (20.0, 1.0, 0.0)), Some(5));
    world.set_doorway_open(ship, 9, true).unwrap();
    assert!(world.prepare_interior(ship, 20.0));
    assert!(floors(&world, ship).len() > 10);
    // Solid under one's feet and not far off.
    let down = |w: &World, x: f32| w.cast_ray((x, 1.0, 0.0), Vec3::NEG_Y, 3.0);
    world.tick_physics(1.0 / 60.0);
    assert!(down(&world, 20.0).is_some_and(|h| h.entity.is_some() && h.point.y.abs() < 0.01));
    assert!(down(&world, 60.0).is_none_or(|h| h.entity.is_none()));
    // A lift ride to the other end: what was here goes.
    world.look_first_person((1400.0, 1.7, 0.0), 90.0, 0.0);
    assert!(world.prepare_interior(ship, 20.0));
    for _ in 0..302 {
        world.update_room_visibility(1.6);
        world.tick_interiors();
    }
    assert!(!world.interior_ready(ship, 5) && world.interior_ready(ship, 350));
    world.despawn(ship);
    assert_eq!((world.entity_count(), world.room_count()), (0, (0, 0, 0)));
    assert!(world.interior_state(ship).is_none() && world.lamps().next().is_none());
}

/// The ship flies and turns; what one sees in it stays the same.
#[test]
fn an_interior_goes_with_its_ship() {
    let mut world = World::new();
    let crate_ = world
        .spawn_lod(vec![LodLevel::new(
            Shape::box_at(Vec3::ZERO, Vec3::ONE, rgb(150, 110, 70)).unwrap(),
            200.0,
        )])
        .unwrap();
    let room = move |i: usize, detail| {
        Ok(cabin(i, detail)?.place(crate_, vec![Place::new(1.0, -1.0, 1.0)]))
    };
    let ship = (world.spawn_interior(row(30), room, InteriorSettings::default())).unwrap();
    let eye = Vec3::new(20.0, 1.7, 0.0);
    for turn in [0.0, 75.0, 200.0] {
        let at = Place::new(300.0 * turn, -40.0, 9.0)
            .with_yaw_deg(turn)
            .with_roll_deg(turn * 0.5);
        world.set_place(ship, at).unwrap();
        let m = at.to_matrix();
        world.look_at_up(
            m.transform_point3(eye),
            m.transform_point3(eye + Vec3::X),
            m.transform_vector3(Vec3::Y),
        );
        assert!(world.prepare_interior(ship, 20.0));
        world.tick_hierarchy();
        world.tick_lods();
        let seen = world.visible_rooms();
        let inside: Vec<usize> = (0..30)
            .filter(|i| seen.contains(&world.interior_room(ship, *i).unwrap()))
            .collect();
        assert_eq!(inside, vec![5, 6, 7, 8, 9], "turned by {turn}");
        // The crate of cabin 6 stands where the ship has taken it.
        let want = m.transform_point3(Vec3::new(25.0, 0.5, 1.0));
        let stands = (world.lods.values())
            .flat_map(|s| &s.places)
            .any(|p| p.transform.w_axis.truncate().distance(want) < 0.01);
        assert!(stands, "turned by {turn}");
    }
}

#[test]
fn a_bad_plan_is_refused_and_a_room_that_fails_says_so() {
    let mut world = World::new();
    let settings = InteriorSettings::default();
    let mut plan = row(3);
    let sill = Vec3::new(30.0, 0.0, 0.0);
    plan.add_doorway(Doorway::rect(0, Some(2), sill, Vec3::X, 1.0, 2.0));
    let error = world.spawn_interior(plan, cabin, settings).unwrap_err();
    assert!(error.to_string().contains("away from its room"), "{error}");
    let broken = |_: usize, _: RoomDetail| Err(EngineError::InvalidValue("no plan".into()));
    let ship = world.spawn_interior(row(3), broken, settings).unwrap();
    world.look_first_person((4.0, 1.7, 0.0), 90.0, 0.0);
    assert!(world.prepare_interior(ship, 10.0));
    let state = world.interior_state(ship).unwrap();
    assert!(state.problem.unwrap().contains("no plan"));
}

/// Ten thousand rooms: what a frame does for them on the main thread.
#[test]
#[ignore = "full"]
fn ten_thousand_rooms_cost_a_frame_next_to_nothing() {
    let mut world = World::new();
    let settings = InteriorSettings::default();
    let ship = (world.spawn_interior(row(10_000), cabin, settings)).unwrap();
    world.look_first_person((20_000.0, 1.7, 0.0), 90.0, 0.0);
    assert!(world.prepare_interior(ship, 20.0));
    let start = crate::platform::time::Instant::now();
    for i in 0..200 {
        world.look_first_person((20_000.0 + i as f32 * 0.02, 1.7, 0.0), 90.0, 0.0);
        world.update_room_visibility(1.6);
        world.tick_interiors();
    }
    let ms = start.elapsed().as_secs_f32() * 1000.0 / 200.0;
    println!("{ms:.3} ms a frame");
    assert!(ms < 1.0, "{ms} ms a frame");
}

/// Every room brings its own floor. Whoever walks over the joint between two
/// of them must not catch on it, at whatever speed and wherever a step lands.
#[test]
fn nobody_stumbles_where_two_rooms_meet() {
    for (run, speed) in [2.6f32, 3.3, 4.1, 5.0, 5.7, 6.4, 7.0]
        .into_iter()
        .enumerate()
    {
        let mut world = World::new();
        let room = |_: usize, _| {
            let floor = Shape::box_at((0.0, -1.6, 0.0), (4.0, 0.2, 4.0), rgb(90, 90, 90))?;
            Ok(RoomContent::default().solid(floor))
        };
        let ship = (world.spawn_interior(row(12), room, InteriorSettings::default())).unwrap();
        world.look_first_person((0.0, 1.7, 0.0), 90.0, 0.0);
        assert!(world.prepare_interior(ship, 20.0));
        let start = run as f32 * 0.013;
        let walker = world.spawn_pivot(Place::new(start, 0.02, 0.0));
        world.add_character(walker, Character::default()).unwrap();
        let steps = (22.0 / speed * 60.0) as usize;
        for _ in 0..steps {
            world.walk(walker, Vec3::X * speed).unwrap();
            world.tick_physics(1.0 / 60.0);
        }
        let feet = world.world_transform(walker).unwrap().w_axis;
        println!("{speed} {feet}");
        assert!(feet.x > start + 21.5, "{speed} m/s: stuck at {feet}");
        assert!(feet.y.abs() < 0.05, "{speed} m/s: {feet}");
    }
}
