//! Exercise the game-facing API, including interpolation and frames with zero or several steps.
use crate::color::rgb;
use crate::mesh::Mesh;
use crate::physics::{Body, BodyShape, Character};
use crate::place::Place;
use crate::world::{EntityId, World};
use glam::Vec3;

const STEP: f32 = 1.0 / 60.0;
const START: Vec3 = Vec3::new(0., 4., 0.);

fn platform(world: &mut World, top: Vec3, kind: Body) -> EntityId {
    let half = Vec3::new(1.5, 0.15, 1.5);
    let id = world.spawn(Mesh::box_at(Vec3::ZERO, half * 2., rgb(100, 100, 100)).unwrap());
    position(world, id, top);
    world
        .add_body(id, kind.shape(BodyShape::Box(half)))
        .unwrap();
    id
}

fn position(world: &mut World, id: EntityId, top: Vec3) {
    world
        .set_place(id, Place::new(top.x, top.y - 0.15, top.z))
        .unwrap();
}

fn fixture() -> (World, EntityId, EntityId) {
    let mut world = World::new();
    let deck = platform(&mut world, START, Body::kinematic());
    let rider = world.spawn_pivot(Place::new(0., START.y + 0.1, 0.));
    world.add_character(rider, Character::default()).unwrap();
    for _ in 0..40 {
        world.tick_physics(STEP);
    }
    assert!(world.character(rider).unwrap().grounded);
    (world, deck, rider)
}

fn drawn(world: &World, id: EntityId) -> Vec3 {
    world.world_transform(id).unwrap().w_axis.truncate()
}

#[test]
#[ignore = "full"]
fn standing_rider_starts_brakes_and_reverses() {
    let mut error = 0_f32;
    for dir in [Vec3::X, Vec3::Y, Vec3::NEG_Y] {
        let (mut world, deck, rider) = fixture();
        let initial = world.character(rider).unwrap().feet;
        let mut worst = 0_f32;
        let mut airborne = 0;
        for i in 1..=120 {
            let at = (i.min(50).min(120 - i) as f32) * 0.035;
            position(&mut world, deck, START + dir * at);
            world.tick_physics(STEP);
            let state = world.character(rider).unwrap();
            worst = worst.max((state.feet - initial - dir * at).length());
            airborne += u32::from(!state.grounded);
        }
        eprintln!("{dir:?} peak displacement error {worst:.6} m, {airborne} airborne steps");
        error = error.max(worst).max(airborne as f32);
    }
    assert!(error < 0.02);
}

// A level deck moving around two sprockets with a straight run on each side.
fn circuit(turns: f32) -> Vec3 {
    let u = (turns.fract() * 4.).rem_euclid(4.);
    let theta = u.fract() * std::f32::consts::PI;
    let height = std::f32::consts::TAU;
    START
        + match u as u32 {
            0 => Vec3::Y * (u * height),
            1 => Vec3::new(2. - 2. * theta.cos(), height + 2. * theta.sin(), 0.),
            2 => Vec3::new(4., (3. - u) * height, 0.),
            _ => Vec3::new(2. + 2. * theta.cos(), -2. * theta.sin(), 0.),
        }
}

#[test]
#[ignore = "full"]
fn ten_upright_loops_at_multiple_render_rates() {
    for hz in [30, 60, 120] {
        let (mut world, deck, rider) = fixture();
        let offset = drawn(&world, rider) - drawn(&world, deck);
        let mut peak = 0_f32;
        let mut airborne = 0;
        for frame in 1..=10 * 10 * hz {
            position(&mut world, deck, circuit(frame as f32 / (10 * hz) as f32));
            world.tick_physics(1. / hz as f32);
            peak = peak.max((drawn(&world, rider) - drawn(&world, deck) - offset).length());
            airborne += u32::from(!world.character(rider).unwrap().grounded);
        }
        eprintln!("{hz} Hz, 10 loops: peak relative drift {peak:.6} m, {airborne} airborne frames");
        assert!(peak < 0.02 && airborne == 0);
    }
}

#[test]
#[ignore = "full"]
fn walk_against_motion_and_jump_with_takeoff_velocity_once() {
    let (mut world, deck, rider) = fixture();
    assert_eq!(world.character_platform(rider), Some(deck));
    world.walk(rider, Vec3::NEG_X).unwrap();
    for frame in 1..=15 {
        position(&mut world, deck, START + Vec3::X * (frame as f32 * 0.05));
        world.tick_physics(2. * STEP);
        let state = world.character(rider).unwrap();
        assert!((state.velocity.x - 0.5).abs() < 0.01, "{state:?}");
        assert!((world.character_platform_velocity(rider).x - 1.5).abs() < 0.001);
        assert_eq!(world.character_platform(rider), Some(deck));
    }
    let from = world.character(rider).unwrap().feet;
    assert!((from.x - 0.25).abs() < 0.01);
    world.walk(rider, Vec3::ZERO).unwrap();
    assert!(world.jump(rider, 5.).unwrap());
    for _ in 0..10 {
        world.tick_physics(STEP);
        assert_eq!(world.character_platform(rider), None);
    }
    let to = world.character(rider).unwrap().feet;
    assert!(
        (to.x - from.x - 0.25).abs() < 0.01 && to.y > from.y + 0.5,
        "{from} -> {to}"
    );
}

#[test]
#[ignore = "full"]
fn walk_off_onto_either_landing() {
    for dir in [Vec3::X, Vec3::NEG_X] {
        let (mut world, deck, rider) = fixture();
        platform(&mut world, START + dir * 3., Body::fixed());
        world.walk(rider, dir * 3.).unwrap();
        for _ in 0..60 {
            world.tick_physics(STEP);
            assert!(world.character(rider).unwrap().grounded);
        }
        world.walk(rider, Vec3::ZERO).unwrap();
        assert_eq!(world.character_platform(rider), None);
        position(&mut world, deck, START - Vec3::Y);
        world.tick_physics(STEP);
        let state = world.character(rider).unwrap();
        assert!(
            state.grounded && (state.feet.x - dir.x * 3.).abs() < 0.05,
            "{state:?}"
        );
    }
}

#[test]
#[ignore = "full"]
fn removal_reuse_and_teleport_detach() {
    let (mut world, deck, rider) = fixture();
    world.remove_body(deck);
    assert_eq!(world.character_platform(rider), None);
    platform(&mut world, START + Vec3::X * 10., Body::kinematic());
    for _ in 0..10 {
        world.tick_physics(STEP);
    }
    assert_eq!(world.character_platform(rider), None);
    assert!(world.character(rider).unwrap().feet.y < START.y - 0.05);

    let (mut world, deck, rider) = fixture();
    world.set_place(rider, Place::new(8., 4., 0.)).unwrap();
    position(&mut world, deck, START + Vec3::X);
    world.tick_physics(STEP);
    assert_eq!(world.character_platform(rider), None);
    assert!((world.character(rider).unwrap().feet.x - 8.).abs() < 0.001);
}

#[test]
#[ignore = "full"]
fn one_low_ceiling_stops_the_whole_load() {
    let (mut world, deck, rider) = fixture();
    let other = world.spawn_pivot(Place::new(1., START.y + 0.1, 0.));
    world.add_character(other, Character::default()).unwrap();
    world
        .add_collider_box(Place::new(1., 6.35, 0.), Vec3::new(0.45, 0.1, 1.))
        .unwrap();
    for _ in 0..40 {
        world.tick_physics(STEP);
    }
    for frame in 1..=20 {
        position(&mut world, deck, START + Vec3::Y * (0.05 * frame as f32));
        world.tick_physics(2. * STEP);
        for id in [rider, other] {
            assert_eq!(world.character_platform(id), Some(deck));
            assert!(world.character(id).unwrap().feet.y + 1.8 <= 6.25);
        }
    }
    let height = drawn(&world, deck).y + 0.15;
    assert!((4.3..4.45).contains(&height), "{height}");
    for id in [rider, other] {
        assert!((world.character(id).unwrap().feet.y - height).abs() < 0.04);
    }
}

#[test]
#[ignore = "full"]
fn yaw_moves_an_off_centre_rider_around_the_axis() {
    let (mut world, deck, rider) = fixture();
    world.set_place(rider, Place::new(1., 4.02, 0.)).unwrap();
    for i in 1..=30 {
        world
            .set_place(
                deck,
                Place::new(0., 3.85, 0.).yaw_deg(3. * i as f32).unwrap(),
            )
            .unwrap();
        world.tick_physics(STEP);
    }
    let feet = world.character(rider).unwrap().feet;
    assert!(
        feet.x.abs() < 0.01 && (feet.z.abs() - 1.).abs() < 0.01,
        "{feet}"
    );
}

#[test]
#[ignore = "full"]
fn close_passengers_move_together_and_a_wall_stops_them() {
    let (mut world, deck, rider) = fixture();
    let other = world.spawn_pivot(Place::new(0.75, 4.1, 0.));
    world.add_character(other, Character::default()).unwrap();
    world
        .add_collider_box(Place::new(2., 5., 0.), Vec3::new(0.1, 1., 1.))
        .unwrap();
    for _ in 0..40 {
        world.tick_physics(STEP);
    }
    for i in 1..=16 {
        position(&mut world, deck, START + Vec3::X * (0.1 * i as f32));
        world.tick_physics(STEP);
    }
    let a = world.character(rider).unwrap().feet.x;
    let b = world.character(other).unwrap().feet.x;
    assert!(
        (0.68..0.81).contains(&a) && b + 0.35 <= 1.9 && (b - a - 0.75).abs() < 0.01,
        "{a}, {b}"
    );
}

#[test]
#[ignore = "full"]
fn free_edge_releases_and_a_moving_side_is_never_a_floor() {
    let (mut world, deck, rider) = fixture();
    world.walk(rider, Vec3::X * 3.).unwrap();
    for _ in 0..45 {
        world.tick_physics(STEP);
    }
    assert_eq!(world.character_platform(rider), None);
    assert!(!world.character(rider).unwrap().grounded);

    // Beside the vertical face with feet below its top.
    world.walk(rider, Vec3::ZERO).unwrap();
    world.set_place(rider, Place::new(1.87, 3.8, 0.)).unwrap();
    for i in 1..=12 {
        position(&mut world, deck, START + Vec3::Y * (0.01 * i as f32));
        world.tick_physics(STEP);
        assert_eq!(world.character_platform(rider), None);
    }
    assert!(world.character(rider).unwrap().feet.y < 3.7);
}
