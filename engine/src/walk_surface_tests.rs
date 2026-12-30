use super::*;
use crate::physics::{Body, BodyShape, Character, PhysicsGround, PhysicsSettings};
use crate::rng::SplitMix64;
use crate::world::{EntityId, World};

const DT: f32 = 1.0 / 60.0;

fn room() -> RoundedRoom {
    RoundedRoom::new((3.0, 20.0, -5.0), (22.0, 16.0, 26.0), 4.0).unwrap()
}

/// A world whose only ground is this mesh.
fn over(mesh: Mesh, at: Vec3) -> World {
    let mut world = World::new();
    let ground = PhysicsGround::None;
    let settings = PhysicsSettings {
        ground,
        ..Default::default()
    };
    world.set_physics_settings(settings).unwrap();
    let id = world.spawn(mesh);
    world.set_place(id, Place::new(at.x, at.y, at.z)).unwrap();
    world
        .add_body(id, Body::fixed().shape(BodyShape::Mesh))
        .unwrap();
    world
}

fn furnished(room: RoundedRoom) -> World {
    let mut world = over(room.ground(5.0, |_| false).unwrap(), room.middle);
    world.add_walk_surface(room);
    world
}

fn somebody(world: &mut World, at: Vec3) -> EntityId {
    let id = world.spawn_pivot(Place::new(at.x, at.y, at.z));
    world
        .add_character(id, Character::default().climbs().swims())
        .unwrap();
    id
}

/// Straight on for so long, as a game does it: the heading goes with the up.
fn walks(world: &mut World, id: EntityId, view: &mut Upright, yaw: &mut f32, seconds: f32) {
    for _ in 0..(seconds / DT) as usize {
        let feet = world.world_transform(id).unwrap().w_axis.truncate();
        *yaw += view.follow(world.walk_up_at(feet), DT);
        let ahead = standing(view.up(), *yaw) * Vec3::Z;
        world.walk(id, ahead * 5.0).unwrap();
        world.tick_physics(DT);
    }
}

#[test]
fn a_heading_is_carried_and_never_turned() {
    let mut rng = SplitMix64::new(4);
    let mut dir = || {
        let mut n = || rng.range(-1.0, 1.0);
        Vec3::new(n(), n(), n()).normalize()
    };
    assert_eq!(walking_frame(Vec3::Y).angle_between(Quat::IDENTITY), 0.0);
    for _ in 0..300 {
        let (up, side) = (dir(), dir());
        // Away from the one place where the frame breaks.
        if up.dot(BREAKS.normalize()) > 0.9 {
            continue;
        }
        let to = (up + side * 0.05).normalize();
        let ahead = standing(up, 70.0) * Vec3::Z;
        assert!(ahead.dot(up).abs() < 1e-4 && (heading_of(up, ahead) - 70.0).abs() < 0.05);
        let on = standing(to, 70.0 + carried(up, to)) * Vec3::Z;
        assert!(on.dot(ahead) > 0.99, "{up} to {to}: {ahead} became {on}");
    }
}

#[test]
fn a_rounded_room_knows_its_ground() {
    let room = room();
    for side in RoomSide::ALL {
        let (u, v) = room.reach(side);
        for (a, b) in [(0.0, 0.0), (0.7, -0.4), (1.0, 0.3), (-1.0, 1.0)] {
            let (at, up) = room.at(side, u * a, v * b);
            let under = room.underfoot(at + up * 0.8).unwrap();
            assert!(
                under.up.dot(up) > 0.9999,
                "{side:?} {a} {b}: {under:?} {up}"
            );
            assert!((under.high - 0.8).abs() < 1e-3);
            let stands = room.place(side, u * a, v * b, 30.0).to_matrix();
            assert!(stands.transform_vector3(Vec3::Y).dot(up) > 0.9999);
        }
    }
    assert!(room.underfoot(room.middle + Vec3::Y * 9.0).is_none());
    // Its skin is closed and looks inward.
    let skin = room.ground(3.0, |_| false).unwrap().build();
    for t in skin.triangle_indices() {
        let [a, b, c] = t.map(|i| skin.positions[i as usize]);
        assert!(
            (b - a).cross(c - a).dot(a) < 0.0,
            "a piece at {a} looks out"
        );
    }
    let whole: f32 = (skin.triangle_indices().iter())
        .map(|t| t.map(|i| skin.positions[i as usize]))
        .map(|[a, b, c]| a.dot(b.cross(c)) / -6.0)
        .sum();
    let full = 22.0 * 16.0 * 26.0;
    assert!(whole > full * 0.8 && whole < full, "holds {whole} m3");
}

/// The ordinary character of a game, with nothing said about walls.
#[test]
#[ignore = "full"]
fn straight_on_leads_round_a_room_and_a_friend_stands_on_the_ceiling() {
    let room = room();
    let mut world = furnished(room);
    let me = somebody(&mut world, room.at(RoomSide::FLOOR, 1.0, 0.0).0);
    // Made on the ceiling, as a game makes a body anew where somebody is.
    let friend = somebody(&mut world, room.at(RoomSide::CEILING, -4.0, 2.0).0);
    let (mut view, mut yaw) = (Upright::default(), 0.0);
    let mut seen = [false; 6];
    let start = room.at(RoomSide::FLOOR, 1.0, 0.0).0;
    let mut home = false;
    for step in 0..170 {
        walks(&mut world, me, &mut view, &mut yaw, 0.1);
        let c = world.character(me).unwrap();
        assert!(c.grounded, "step {step}: {c:?}");
        for (s, side) in seen.iter_mut().zip(RoomSide::ALL) {
            *s |= c.up.dot(side.up) > 0.999;
        }
        home |= step > 60 && c.feet.distance(start) < 1.0;
    }
    assert_eq!(seen.iter().filter(|s| **s).count(), 4, "round and round");
    assert!(home, "straight on leads back");
    let c = world.character(friend).unwrap();
    assert!(c.grounded && c.up.dot(Vec3::NEG_Y) > 0.999, "{c:?}");
    assert_eq!((c.put_back, world.character(me).unwrap().put_back), (0, 0));
}

/// Jumped, put down, made anew, sent home: always weight, always ground.
#[test]
#[ignore = "full"]
fn whatever_a_game_does_to_somebody_on_a_wall_they_stand_there() {
    let room = room();
    let mut world = furnished(room);
    let floor =
        world.spawn(Mesh::box_at(Vec3::ZERO, (9.0, 1.0, 9.0), crate::rgb(9, 9, 9)).unwrap());
    world.set_place(floor, Place::new(60.0, 0.0, 0.0)).unwrap();
    world.add_body(floor, Body::fixed()).unwrap();
    let me = somebody(&mut world, room.at(RoomSide::WEST, 0.0, 1.0).0);
    let stands = |world: &World, up: Vec3, what: &str| {
        let c = world.character(me).unwrap();
        assert!(c.grounded && c.up.dot(up) > 0.999, "{what}: {c:?}");
        c.feet
    };
    let wait = |world: &mut World| (0..90).for_each(|_| world.tick_physics(DT));
    wait(&mut world);
    let at = stands(&world, Vec3::X, "on the wall");
    assert!(world.jump(me, 5.0).unwrap());
    (0..20).for_each(|_| world.tick_physics(DT));
    let c = world.character(me).unwrap();
    assert!((c.feet - at).dot(Vec3::X) > 0.8, "off the wall: {c:?}");
    // Made anew in the air.
    world.remove_character(me);
    world.add_character(me, Character::default()).unwrap();
    wait(&mut world);
    assert!(stands(&world, Vec3::X, "made anew").distance(at) < 0.3);
    // Out of the room to the level world, and back onto the ceiling.
    world.set_place(me, Place::new(60.0, 0.6, 0.0)).unwrap();
    wait(&mut world);
    stands(&world, Vec3::Y, "sent out");
    let (p, up) = room.at(RoomSide::CEILING, 3.0, 3.0);
    world.set_place(me, Place::new(p.x, p.y, p.z)).unwrap();
    wait(&mut world);
    let feet = stands(&world, up, "put on the ceiling");
    assert!(feet.distance(p) < 0.1);
    // Solids stand upright in the world: they set nobody aside here.
    let half = Vec3::new(0.4, 3.0, 0.4);
    let post = crate::solids::Solid::cuboid(feet - Vec3::Y * 1.5, half, 0.0);
    world.add_solids(vec![post]).unwrap();
    assert!(!world.solid_blocks(feet, 0.05));
    assert!(world.free_place(feet, 0.4).distance(feet) < 0.1);
    // The room is gone: they fall as anybody does.
    let id = WalkSurfaceId(0);
    world.remove_walk_surface(id).unwrap();
    assert!(world.remove_walk_surface(id).is_err());
    (0..30).for_each(|_| world.tick_physics(DT));
    let c = world.character(me).unwrap();
    assert!(c.up.dot(Vec3::Y) > 0.999 && c.velocity.y < -2.0, "{c:?}");
}

#[test]
fn whoever_hangs_in_the_air_is_put_back() {
    let room = room();
    let mut world = furnished(room);
    let side = RoomSide::EAST;
    let (at, up) = room.at(side, 0.0, 0.0);
    let me = somebody(&mut world, at + up * 3.0);
    let settings = PhysicsSettings {
        gravity: Vec3::ZERO,
        ground: PhysicsGround::None,
        ..Default::default()
    };
    world.set_physics_settings(settings).unwrap();
    (0..80).for_each(|_| world.tick_physics(DT));
    assert_eq!(world.character(me).unwrap().put_back, 0);
    (0..20).for_each(|_| world.tick_physics(DT));
    let c = world.character(me).unwrap();
    assert!(
        c.put_back == 1 && room.underfoot(c.feet).unwrap().high < 0.1,
        "{c:?}"
    );
}

/// The inside of a pipe that turns a full circle: the mesh alone says it all.
#[test]
#[ignore = "full"]
fn any_mesh_can_be_walked_on() {
    use std::f32::consts::TAU;
    let (r, n) = (6.0, 64);
    let mut pipe = Mesh::new();
    let ring = |pipe: &mut Mesh, z: f32| -> Vec<crate::mesh::PointId> {
        (0..n)
            .map(|i| {
                let (s, c) = (i as f32 / n as f32 * TAU).sin_cos();
                let id = pipe.add_point((s * r, -c * r, z)).unwrap();
                pipe.set_point_normal(id, (-s, c, 0.0)).unwrap();
                id
            })
            .collect()
    };
    let (a, b) = (ring(&mut pipe, -8.0), ring(&mut pipe, 8.0));
    for i in 0..n {
        let j = (i + 1) % n;
        pipe.add_quad(a[i], b[i], b[j], a[j]).unwrap();
    }
    let at = Vec3::new(40.0, 30.0, 0.0);
    let ground = pipe.clone().prepare();
    let mut world = over(pipe, at);
    let place = Place::new(at.x, at.y, at.z);
    let surface = WalkMesh::new(&ground, &place, 5.0).unwrap();
    assert!(
        surface.underfoot(at + Vec3::Y * -7.0).is_none(),
        "outside the pipe"
    );
    let there = surface
        .along(at - Vec3::Y * r, 90.0, r * TAU * 0.5)
        .unwrap();
    assert!(
        there.0.distance(at + Vec3::Y * r) < 0.2,
        "half round: {there:?}"
    );
    world.add_walk_surface(surface);
    let me = somebody(&mut world, at - Vec3::Y * r);
    let (mut view, mut yaw) = (Upright::default(), 90.0);
    let mut lowest = 1.0_f32;
    for _ in 0..80 {
        walks(&mut world, me, &mut view, &mut yaw, 0.1);
        let c = world.character(me).unwrap();
        assert!(c.grounded, "{c:?}");
        lowest = lowest.min(c.up.y);
    }
    assert!(lowest < -0.99, "over the top");
    assert!(
        world.character(me).unwrap().feet.z.abs() < 1.0,
        "and straight"
    );
}

/// In at an opening on a wall, out of one on level ground, and back.
#[test]
fn an_opening_on_a_wall_leads_out_upright() {
    let mut world = World::new();
    let room = room();
    let (at, up) = room.at(RoomSide::WEST, 0.0, 0.0);
    let door = |world: &mut World, at: Vec3, turn: Quat| {
        let id = world.spawn(Mesh::opening(2.0, 3.0).unwrap());
        let mid = at + turn * Vec3::Y * 1.5;
        let place = Place::new(mid.x, mid.y, mid.z).with_rotation(turn);
        world.set_place(id, place).unwrap();
        id
    };
    let near = door(&mut world, at, standing(up, 40.0));
    let far = door(
        &mut world,
        Vec3::new(90.0, 0.0, 0.0),
        standing(Vec3::Y, 200.0),
    );
    let id = world.create_portal(near, far, crate::PortalSettings::TELEPORTING);
    id.unwrap();
    // Before it, going in: it faces them.
    let (mut p, mut u, mut yaw) = (at + standing(up, 40.0) * Vec3::Z, up, 220.0);
    assert!(world.travel_upright(&mut p, &mut u, &mut yaw).is_none());
    p = at - standing(up, 40.0) * Vec3::Z * 0.02;
    assert!(world.travel_upright(&mut p, &mut u, &mut yaw).is_some());
    assert!(u.dot(Vec3::Y) > 0.9999, "comes out standing: {u}");
    assert!(p.y.abs() < 1e-3, "on the ground: {p}");
    let out = standing(Vec3::Y, 200.0) * Vec3::Z;
    assert!((standing(u, yaw) * Vec3::Z).dot(out) > 0.999, "{yaw}");
    // The ground there leans back: they tip over it and stay out.
    u = (u - out * 0.3).normalize();
    assert!(world.travel_upright(&mut p, &mut u, &mut yaw).is_none());
    // And back in.
    (p, u) = (p + out, Vec3::Y);
    assert!(world.travel_upright(&mut p, &mut u, &mut yaw).is_none());
    p -= out * 1.2;
    assert!(world.travel_upright(&mut p, &mut u, &mut yaw).is_some());
    assert!(u.dot(up) > 0.9999 && p.distance(at) < 0.2, "{u} {p}");
}
