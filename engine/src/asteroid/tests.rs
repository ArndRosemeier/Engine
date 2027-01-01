use super::*;
use crate::pieces::{PieceCube, PieceSource};

#[test]
fn the_ground_is_where_a_ray_and_the_altitude_say() {
    for body in [
        Asteroid::stony(1, 300.0),
        Asteroid::comet(2, 900.0),
        Asteroid::rubble(3, 40.0),
    ] {
        for way in [Vec3::X, Vec3::NEG_Y, Vec3::new(0.4, 0.7, -0.5)] {
            let p = body.ground(way);
            assert!(body.altitude(p).abs() < body.reach_m() * 1e-4, "{p}");
            assert!(p.length() < body.reach_m());
            let (_, up) = body.stand(way);
            assert!(body.altitude(p + up * 20.0) > 1.0 && body.altitude(p - up * 20.0) < -1.0);
        }
    }
}

#[test]
fn a_field_pulls_towards_the_ground_however_the_body_is_turned() {
    let body = Asteroid::stony(5, 200.0);
    let at = Place::new(1000.0, 0.0, 50.0).with_yaw_deg(70.0);
    let field = body.gravity(2.0, at);
    let (p, up) = body.stand(Vec3::new(0.2, 1.0, 0.1));
    let m = at.to_matrix();
    let probe = FieldProbe {
        id: 0,
        kind: crate::physics::FieldBody::Character,
        position: m.transform_point3(p),
        velocity: Vec3::ZERO,
        mass: 80.0,
    };
    let pull = field.acceleration(&probe);
    assert!((pull.length() - 2.0).abs() < 0.4, "{pull}");
    assert!(pull.normalize().dot(m.transform_vector3(up)) < -0.99);
}

/// The ground's edge of a cube lies on the next one's ground: no holes.
#[test]
#[ignore = "full"]
fn cubes_overlap_and_their_ground_is_the_same() {
    let body = Asteroid::stony(9, 120.0);
    let pieces = mesh::AsteroidPieces::new(body.clone(), CustomMaterialId(0));
    let p = body.ground(Vec3::Y);
    let at = (p / 4.0).floor().as_ivec3();
    let cube = PieceCube {
        level: 0,
        at,
        min: at.as_vec3() * 4.0,
        size: 4.0,
    };
    assert!(pieces.holds(&cube));
    let mut far = 0.0f32;
    let mesh = pieces.piece(&cube).unwrap().unwrap();
    let ground = mesh.first_mesh();
    assert!(ground.point_count() > 500, "{}", ground.point_count());
    let (lo, hi) = ground.bounds().unwrap();
    assert!(lo.min_element() < 0.0 && hi.max_element() > 4.0);
    for p in ground.points_where(|uv| uv[1].fract() < 0.4) {
        far = far.max(body.altitude(p + cube.min).abs());
    }
    // The hem hangs a cell and a half below.
    assert!(far < 0.35, "{far}");
}

#[test]
fn a_block_lies_in_one_cube_only_and_stays_the_same() {
    let body = Asteroid::rubble(4, 60.0);
    let count = |min: Vec3, max: Vec3| mesh::blocks_in(&body, min, max, 4.0, 0.3);
    let p = body.ground(Vec3::Z);
    let whole = count(p - 8.0, p + 8.0);
    let mut parts = Vec::new();
    for i in 0..8 {
        let o = Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32) * 8.0;
        parts.extend(count(p - 8.0 + o, p + o));
    }
    assert!(whole.len() > 10, "{}", whole.len());
    assert_eq!(whole.len(), parts.len());
    assert!(whole.iter().all(|b| parts.contains(b)));
}

// Over budget: 20 to 40 ms; a shader that does not build stops every game that draws with it.
#[test]
fn its_look_is_valid_code() {
    Asteroid::material().check().unwrap();
}
