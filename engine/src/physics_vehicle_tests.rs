//! Vehicles driven in a world without a picture.

use crate::prelude::*;
use std::sync::Arc;

const DT: f32 = 1.0 / 60.0;

fn block(half: Vec3) -> Mesh {
    Shape::box_at(Vec3::ZERO, half * 2.0, rgb(200, 200, 200)).unwrap()
}

/// Six wheels, two and a half tonnes, its origin on the ground between them.
fn rover() -> Vehicle {
    let hub = |x: f32, z: f32| Wheel::new((x, 0.45, z), 0.45);
    let pair = |z: f32| [hub(-0.95, z), hub(0.95, z)];
    let steered = [pair(1.7), pair(-1.7)]
        .concat()
        .into_iter()
        .map(Wheel::steers);
    Vehicle::wheeled(steered.chain(pair(0.0)).collect())
        .mass(2500.0)
        .top_speed(15.0)
        .seats(vec![Place::new(0.4, 0.8, 0.6), Place::new(-0.4, 0.8, 0.6)])
}

fn hull() -> Mesh {
    Shape::box_at((0.0, 1.3, 0.0), (1.8, 1.4, 4.4), rgb(220, 220, 210)).unwrap()
}

fn put(world: &mut World, vehicle: Vehicle, place: Place) -> EntityId {
    let id = world.spawn(hull());
    world.set_place(id, place).unwrap();
    world.add_vehicle(id, vehicle).unwrap();
    id
}

fn fixed(world: &mut World, half: Vec3, place: Place) -> EntityId {
    let id = world.spawn(block(half));
    world.set_place(id, place).unwrap();
    world
        .add_body(id, Body::fixed().shape(BodyShape::Box(half)))
        .unwrap();
    id
}

fn run(world: &mut World, seconds: f32) {
    for _ in 0..(seconds / DT).round() as usize {
        world.tick_physics(DT);
    }
}

fn at(world: &World, id: EntityId) -> Vec3 {
    world.world_transform(id).unwrap().w_axis.truncate()
}

#[test]
fn a_rover_stands_as_modelled_drives_turns_right_and_stops() {
    let mut world = World::default();
    let car = put(&mut world, rover(), Place::new(0.0, 0.1, 0.0));
    run(&mut world, 1.5);
    let p = at(&world, car);
    assert!(p.length() < 0.02, "stands at {p}");
    assert_eq!(world.vehicle(car).unwrap().touching(), 6);

    world.drive(car, Drive::new(1.0, 0.0)).unwrap();
    run(&mut world, 2.0);
    let v = world.vehicle(car).unwrap();
    assert!((6.0..9.0).contains(&v.speed), "4 m/s² for 2 s: {}", v.speed);
    assert!(at(&world, car).x.abs() < 0.05);
    run(&mut world, 6.0);
    let v = world.vehicle(car).unwrap().speed;
    assert!((13.0..15.1).contains(&v), "top speed {v}");

    // To the right is -X for who looks along +Z.
    world.drive(car, Drive::new(0.3, 1.0)).unwrap();
    run(&mut world, 1.5);
    let m = world.world_transform(car).unwrap();
    assert!(m.transform_vector3(Vec3::Z).x < -0.3, "turned right");
    assert!(
        world.vehicle(car).unwrap().upright > 0.98,
        "and did not tip"
    );

    world.drive(car, Drive::default()).unwrap();
    run(&mut world, 3.0);
    assert!(world.vehicle(car).unwrap().speed.abs() < 0.01);
}

#[test]
fn a_parked_rover_holds_on_a_slope_sleeps_and_climbs_it() {
    let mut world = World::default();
    fixed(
        &mut world,
        Vec3::new(20.0, 1.0, 60.0),
        Place::new(0.0, 0.0, 0.0).with_pitch_deg(25.0),
    );
    let turn = world
        .world_transform(EntityId::from_raw(1))
        .map(|m| m.to_scale_rotation_translation().1);
    let turn = turn.unwrap_or_else(|_| {
        Place::default()
            .with_pitch_deg(25.0)
            .to_matrix()
            .to_scale_rotation_translation()
            .1
    });
    let top = turn * Vec3::Y * 1.05;
    let car = put(
        &mut world,
        rover(),
        Place::new(top.x, top.y, top.z).with_rotation(turn),
    );
    run(&mut world, 2.0);
    let rest = at(&world, car);
    run(&mut world, 3.0);
    let p = at(&world, car);
    assert!(p.distance(rest) < 0.005, "crept from {rest} to {p}");
    assert_eq!(world.body_count().1, 0, "asleep");

    let uphill = if (turn * Vec3::Z).y > 0.0 { 1.0 } else { -1.0 };
    world.drive(car, Drive::new(uphill, 0.0)).unwrap();
    run(&mut world, 3.0);
    let p = at(&world, car);
    assert!(p.y > rest.y + 2.0, "climbed from {rest} to {p}");
}

#[test]
fn a_rover_rides_a_lift_down_and_back() {
    let mut world = World::default();
    let half = Vec3::new(2.2, 0.1, 3.0);
    let lift = world.spawn(block(half));
    world.set_place(lift, Place::new(0.0, 4.0, 0.0)).unwrap();
    world
        .add_body(lift, Body::kinematic().shape(BodyShape::Box(half)))
        .unwrap();
    let car = put(&mut world, rover(), Place::new(0.0, 4.15, 0.0));
    run(&mut world, 4.0);
    assert_eq!(world.body_count().1, 0, "asleep");
    let mut y = 4.0;
    let mut worst: f32 = 0.0;
    for to in [1.0f32, 4.0] {
        while (to - y).abs() > 1e-3 {
            y += (to - y).clamp(-0.6 * DT, 0.6 * DT);
            world.set_place(lift, Place::new(0.0, y, 0.0)).unwrap();
            world.tick_physics(DT);
            worst = worst.max((at(&world, car).y - y - 0.1).abs());
        }
    }
    assert!(worst < 0.1, "it left the lift by {worst} m");
    let p = at(&world, car);
    assert!(p.x.hypot(p.z) < 0.02, "slid to {p}");
}

#[test]
fn a_rover_drives_round_a_small_moon() {
    let mut world = World::default();
    world
        .set_physics_settings(PhysicsSettings {
            ground: PhysicsGround::None,
            ..Default::default()
        })
        .unwrap();
    let radius = 40.0;
    let moon = world.spawn(Shape::ball(Vec3::ZERO, 1.0, rgb(150, 150, 150)).unwrap());
    world
        .add_body(moon, Body::fixed().shape(BodyShape::Ball(radius)))
        .unwrap();
    // A fiftieth of the earth's pull.
    world.set_gravity_field(Some(Arc::new(|p: &FieldProbe| {
        -p.position.normalize_or_zero() * 0.2
    })));
    let car = put(
        &mut world,
        rover().clings(4.0).top_speed(8.0),
        Place::new(0.0, radius + 0.05, 0.0),
    );
    world.drive(car, Drive::new(1.0, 0.0)).unwrap();
    let mut lowest: f32 = 1.0;
    let mut far: f32 = 0.0;
    for _ in 0..(20.0 / DT) as usize {
        world.tick_physics(DT);
        let p = at(&world, car);
        lowest = lowest.min(p.y / p.length());
        far = far.max(p.length() - radius);
    }
    assert!(lowest < -0.9, "never came to the other side: {lowest}");
    assert!(far < 0.6, "left the ground by {far}");
    assert!(world.vehicle(car).unwrap().upright > 0.95);
}

#[test]
fn one_gets_in_rides_along_and_out_beside_the_wall() {
    let mut world = World::default();
    let car = put(&mut world, rover(), Place::new(0.0, 0.0, 0.0));
    let player = world.spawn_pivot(Place::new(3.0, 0.0, 0.0));
    world.add_character(player, Character::default()).unwrap();
    run(&mut world, 0.5);
    world.board(player, car, 0).unwrap();
    assert!(world.board(player, car, 1).is_err(), "sits already");
    assert!(!world.is_character(player));
    world.drive(car, Drive::new(1.0, 0.0)).unwrap();
    run(&mut world, 2.0);
    world.tick_hierarchy();
    let seat = at(&world, player) - at(&world, car);
    assert!((seat - Vec3::new(0.4, 0.8, 0.6)).length() < 0.1, "{seat}");
    world.drive(car, Drive::default()).unwrap();
    run(&mut world, 2.0);
    // A wall on the driver's own side: out on the other.
    let p = at(&world, car);
    fixed(
        &mut world,
        Vec3::new(0.2, 2.0, 5.0),
        Place::new(p.x + 1.5, 2.0, p.z),
    );
    run(&mut world, 0.1);
    assert!(world.leave(player).unwrap());
    run(&mut world, 0.5);
    let p = at(&world, player) - at(&world, car);
    assert!(p.x < -1.2 && p.y.abs() < 0.1, "got out at {p}");
    assert!(world.character(player).unwrap().grounded);
    // Who sits in a vehicle that is none any more, or goes, is left standing.
    world.board(player, car, 1).unwrap();
    world.remove_body(car);
    assert!(world.is_character(player) && world.riding(player).is_none());
    world.add_vehicle(car, rover()).unwrap();
    world.board(player, car, 1).unwrap();
    world.despawn(car);
    assert!(world.is_character(player) && world.riding(player).is_none());
}

#[test]
fn a_hovering_car_floats_goes_turns_and_settles() {
    let mut world = World::default();
    let pads = [(-0.9, -2.0), (0.9, -2.0), (-0.9, 2.0), (0.9, 2.0)];
    let pads = pads.iter().map(|(x, z)| Vec3::new(*x, 0.6, *z)).collect();
    let car = put(
        &mut world,
        Vehicle::hovering(pads, 0.5),
        Place::new(0.0, 0.0, 0.0),
    );
    world.drive(car, Drive::new(0.0, 0.0)).unwrap();
    run(&mut world, 4.0);
    let high = at(&world, car).y + 0.6;
    assert!((high - 0.5).abs() < 0.05, "floats at {high}");
    world.drive(car, Drive::new(1.0, 0.0)).unwrap();
    run(&mut world, 3.0);
    let v = world.vehicle(car).unwrap().speed;
    assert!((15.0..30.0).contains(&v), "{v}");
    world.drive(car, Drive::new(0.3, 1.0)).unwrap();
    run(&mut world, 1.5);
    let nose = world
        .world_transform(car)
        .unwrap()
        .transform_vector3(Vec3::Z);
    assert!(nose.x < -0.3, "turned right: {nose}");
    world.drive(car, Drive::default()).unwrap();
    run(&mut world, 8.0);
    let high = at(&world, car).y + 0.6;
    assert!(high < 0.2, "came down to {high}");
    assert!(world.vehicle(car).unwrap().speed.abs() < 0.05);
}

#[test]
fn a_rover_on_its_roof_is_helped_up() {
    let mut world = World::default();
    let car = put(
        &mut world,
        rover(),
        Place::new(0.0, 2.2, 0.0).with_roll_deg(180.0),
    );
    run(&mut world, 2.0);
    assert!(world.vehicle(car).unwrap().upright < -0.9);
    world.right_vehicle(car).unwrap();
    run(&mut world, 6.0);
    let v = world.vehicle(car).unwrap();
    assert!(v.upright > 0.99 && v.touching() == 6, "{v:?}");
}

#[test]
fn a_rover_takes_a_kerb_and_is_stopped_by_a_wall() {
    let mut world = World::default();
    fixed(
        &mut world,
        Vec3::new(5.0, 0.15, 4.0),
        Place::new(0.0, 0.0, 8.0),
    );
    fixed(
        &mut world,
        Vec3::new(5.0, 1.0, 0.5),
        Place::new(0.0, 1.0, 24.0),
    );
    let car = put(&mut world, rover(), Place::new(0.0, 0.0, 0.0));
    world.drive(car, Drive::new(0.5, 0.0)).unwrap();
    let mut highest: f32 = 0.0;
    for _ in 0..(8.0 / DT) as usize {
        world.tick_physics(DT);
        highest = highest.max(at(&world, car).y);
    }
    let p = at(&world, car);
    assert!((0.1..0.5).contains(&highest), "over the kerb at {highest}");
    assert!(
        (20.5..23.0).contains(&p.z) && p.y.abs() < 0.3,
        "stopped at {p}"
    );
    assert!(world.vehicle(car).unwrap().upright > 0.95);
}

#[test]
fn a_rover_carried_to_another_place_goes_on_as_it_went() {
    let mut world = World::default();
    let car = put(&mut world, rover(), Place::new(0.0, 0.0, 0.0));
    world.drive(car, Drive::new(0.7, 0.0)).unwrap();
    run(&mut world, 2.0);
    let before = world.vehicle(car).unwrap().speed;
    let high = at(&world, car).y;
    let there = Place::new(300.0, high, -50.0).with_yaw_deg(90.0);
    world.carry_body(car, there).unwrap();
    assert!((at(&world, car) - there.position).length() < 1e-3);
    run(&mut world, 0.1);
    let (now, p) = (world.vehicle(car).unwrap().speed, at(&world, car));
    assert!((now - before).abs() < 0.6, "{before} then {now}");
    assert!(
        p.x > 300.3 && (p.z + 50.0).abs() < 0.05,
        "along +X now: {p}"
    );
}

#[test]
fn the_camera_finds_room_and_never_stands_in_the_body() {
    let mut world = World::default();
    let car = put(&mut world, rover(), Place::new(0.0, 0.1, 0.0));
    run(&mut world, 1.0);
    let wall = |world: &mut World, at: Vec3, half: Vec3| {
        let id = world.spawn(block(half));
        world.set_place(id, Place::new(at.x, at.y, at.z)).unwrap();
        let body = Body::fixed().shape(BodyShape::Box(half));
        world.add_body(id, body).unwrap();
    };
    let (lo, hi) = world.vehicle_bounds(car).unwrap();
    let outside = |world: &World| {
        let eye = world.world_transform(car).unwrap().inverse();
        let eye = eye.transform_point3(world.camera().eye());
        (eye.cmplt(lo - 0.3) | eye.cmpgt(hi + 0.3)).any()
    };
    let far = |world: &World| world.camera().eye().distance(at(world, car));
    // A wall close behind it: the camera looks from the side from the start.
    wall(
        &mut world,
        Vec3::new(0.0, 3.0, lo.z - 0.8),
        Vec3::new(4.0, 3.0, 0.2),
    );
    let mut view = VehicleView::new(8.0, 3.2);
    view.follow(&mut world, car, DT).unwrap();
    assert!(outside(&world) && far(&world) > 4.0, "{} m", far(&world));
    // Boxed in on all sides it is still not in the body.
    for (x, z) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)] {
        let at = Vec3::new(x * (hi.x + 0.6), 3.0, z * (hi.z + 0.6));
        wall(
            &mut world,
            at,
            Vec3::new(0.2 + 4.0 * z, 3.0, 0.2 + 4.0 * x * x),
        );
    }
    for _ in 0..120 {
        view.look((3.0, 0.0));
        view.follow(&mut world, car, DT).unwrap();
        assert!(outside(&world), "in the body at {}", world.camera().eye());
    }
}

#[test]
fn a_late_frame_does_not_shake_what_the_camera_follows() {
    let mut world = World::default();
    let car = put(&mut world, rover(), Place::new(0.0, 0.1, 0.0));
    let mut view = VehicleView::new(8.0, 3.2);
    let mut seen = Vec::new();
    for i in 0..420 {
        // As in a game: the game's frame first, then physics, then the picture.
        world.drive(car, Drive::new(1.0, 0.0)).unwrap();
        let dt = if i % 7 == 0 { 3.0 * DT } else { DT };
        if i < 360 {
            view.follow(&mut world, car, dt).unwrap();
        } else {
            let eye = Vec3::new(0.4, 1.7, 0.5);
            view.ride(&mut world, car, eye).unwrap();
        }
        world.tick_physics(dt);
        let eye = world.world_transform(car).unwrap().inverse();
        seen.push(eye.transform_point3(world.camera().eye()));
    }
    for part in [&seen[240..360], &seen[361..]] {
        let most = |k: fn(Vec3, Vec3) -> Vec3| part.iter().copied().reduce(k).unwrap();
        let moved = (most(Vec3::max) - most(Vec3::min)).length();
        assert!(
            moved < 0.03,
            "the car shakes by {moved} m before the camera"
        );
    }
}

#[test]
fn a_kerb_never_holds_a_fast_rover_back_for_a_step() {
    let mut world = World::default();
    for z in [30.0, 70.0, 110.0, 150.0, 190.0] {
        // A pavement to cross, as a town has it: its triangles, a hand high.
        let half = Vec3::new(20.0, 0.11, 8.0);
        let id = world.spawn(block(half));
        world.set_place(id, Place::new(0.0, 0.11, z)).unwrap();
        world
            .add_body(id, Body::fixed().shape(BodyShape::Mesh))
            .unwrap();
    }
    let car = put(
        &mut world,
        rover().top_speed(36.0),
        Place::new(0.0, 0.1, 0.0),
    );
    world
        .set_body_velocity(car, Vec3::new(0.0, 0.0, 20.0))
        .unwrap();
    world.drive(car, Drive::new(1.0, 0.0)).unwrap();
    let mut was = at(&world, car);
    let mut high = 0.0f32;
    for i in 0..480 {
        world.tick_physics(DT);
        let now = at(&world, car);
        high = high.max(now.y);
        let (went, told) = ((now.z - was.z) / DT, world.vehicle(car).unwrap().speed);
        was = now;
        assert!(
            i < 2 || went > told * 0.8 - 1.0,
            "at {now} it goes {told} m/s and came on by {went}"
        );
    }
    assert!(was.z > 190.0, "{was}");
    assert!(high < 0.5, "a kerb threw it {high} m up");
}

#[test]
fn a_held_speed_stays_uphill_downhill_and_backwards() {
    for (pitch, want) in [(-9.0, 9.0), (9.0, 9.0), (0.0, 4.0), (0.0, -3.0)] {
        let mut world = World::default();
        let slope = Place::new(0.0, 0.0, 0.0).with_pitch_deg(pitch);
        fixed(&mut world, Vec3::new(10.0, 1.0, 90.0), slope);
        let start = slope.to_matrix().transform_point3(Vec3::new(0.0, 1.1, 0.0));
        let start = Place::new(start.x, start.y, start.z).with_pitch_deg(pitch);
        let car = put(&mut world, rover(), start);
        for i in 0..420 {
            let now = world.vehicle(car).unwrap().speed;
            world.drive(car, Drive::at_speed(want, now, 0.0)).unwrap();
            world.tick_physics(DT);
            assert!(
                i < 240 || (now - want).abs() < 0.5,
                "{now} m/s and not {want} on {pitch} degrees"
            );
        }
    }
}

#[test]
fn a_rover_waits_for_land_that_is_not_loaded() {
    struct Plain;
    impl crate::stream::WorldGenerator for Plain {
        fn height(&self, _: f32, _: f32) -> f32 {
            0.0
        }
    }
    let mut world = World::default();
    let settings = crate::stream::StreamSettings {
        threads: 1,
        ..Default::default()
    };
    let car = put(&mut world, rover(), Place::new(0.0, 1.0, 0.0));
    let going = Vec3::new(0.0, 0.0, 35.0);
    world.set_body_velocity(car, going).unwrap();
    // At this speed physics sweeps it when the land goes missing under it.
    run(&mut world, 0.1);
    let land = crate::stream::WorldStream::new(Plain, settings);
    world.set_stream(Some(land)).unwrap();
    // Nobody lets the land load, so there is nothing to stand on.
    run(&mut world, 0.1);
    let was = at(&world, car);
    assert!(was.z < 5.0, "{was}");
    run(&mut world, 1.0);
    assert_eq!(at(&world, car), was);
    // And it goes on as it went.
    world.set_stream(None).unwrap();
    run(&mut world, 0.5);
    let far = at(&world, car).z - was.z;
    assert!(far > 15.0, "{far}");
}

#[test]
fn land_that_loads_before_a_waiting_rover_is_solid_at_once() {
    struct Plain;
    impl crate::stream::WorldGenerator for Plain {
        fn height(&self, _: f32, _: f32) -> f32 {
            0.3
        }
    }
    let mut world = World::default();
    let settings = crate::stream::StreamSettings {
        voxel_blocks: 0,
        threads: 1,
        ..Default::default()
    };
    let edge = settings.block_size();
    let land = crate::stream::WorldStream::new(Plain, settings);
    world.set_stream(Some(land)).unwrap();
    let look = |world: &mut World, z: f32| {
        world.look_first_person((20.0, 5.0, z), 0.0, 0.0);
        world.prepare_stream(20.0);
    };
    look(&mut world, edge - 30.0);
    let car = put(&mut world, rover(), Place::new(20.0, 0.5, edge - 30.0));
    let going = Vec3::new(0.0, 0.0, 35.0);
    world.set_body_velocity(car, going).unwrap();
    run(&mut world, 2.0);
    let was = at(&world, car);
    assert!((edge - 8.0..edge).contains(&was.z), "no wait: {was}");
    look(&mut world, edge + 10.0);
    run(&mut world, 0.8);
    let now = at(&world, car);
    assert!(now.z > edge + 10.0 && now.y > 0.2, "{now}");
}
