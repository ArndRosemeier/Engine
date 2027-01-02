use super::*;

const H: f32 = 1.0 / 60.0;

struct Space {
    p: Physics,
    id: EntityId,
    feet: Vec3,
    /// Where everything else was put.
    others: Mat4,
}

impl Space {
    fn new(spec: Character, feet: Vec3) -> Self {
        let mut p = Physics::new();
        p.set_settings(PhysicsSettings {
            ground: PhysicsGround::None,
            gravity: Vec3::ZERO,
            ..PhysicsSettings::default()
        });
        let id = EntityId::from_raw(9);
        p.add_character(id, &spec, feet).unwrap();
        let others = Mat4::IDENTITY;
        Self {
            p,
            id,
            feet,
            others,
        }
    }

    fn suit(feet: Vec3) -> Self {
        Self::new(Character::default().floats(), feet)
    }

    fn block(&mut self, key: u64, center: Vec3, half: Vec3) {
        self.p.add_static_box(key, 0, center, Quat::IDENTITY, half);
    }

    fn run(&mut self, seconds: f32) -> CharacterState {
        self.run_with(seconds, |_, _| {})
    }

    fn run_with(
        &mut self,
        seconds: f32,
        mut each: impl FnMut(&mut Physics, EntityId),
    ) -> CharacterState {
        let around = Surroundings {
            voxels: None,
            lands: &[],
            heights: None,
            water: None,
            fluids: &[],
            solids: None,
            water_level: None,
            water_current: None,
        };
        for _ in 0..(seconds / H).round() as usize {
            each(&mut self.p, self.id);
            let (me, others) = (self.id, self.others);
            let f = Mat4::from_translation(self.feet);
            let r = self
                .p
                .tick(H, &around, |id| Some(if id == me { f } else { others }));
            if let Some((_, m)) = r.moved.first() {
                self.others = *m;
            }
            if let Some((_, f)) = r.characters.into_iter().find(|(c, _)| *c == self.id) {
                self.feet = f;
            }
        }
        self.state()
    }

    fn state(&self) -> CharacterState {
        self.p.character_state(self.id).unwrap()
    }
    fn wish(&mut self, w: FloatMove) {
        self.p.float_move(self.id, w).unwrap();
    }
    fn middle(&self) -> Vec3 {
        let s = self.state();
        s.feet + s.up * (0.9 - SKIN)
    }
}

#[test]
fn thrust_drifts_on_and_steady_stops() {
    let mut s = Space::suit(Vec3::ZERO);
    s.wish(FloatMove::thrust(Vec3::X));
    let v = s.run(1.0).velocity;
    assert!((v - Vec3::X * 3.0).length() < 0.05, "{v}");
    s.wish(FloatMove::default());
    let v = s.run(1.0).velocity;
    assert!((v - Vec3::X * 3.0).length() < 0.05, "drifts on: {v}");
    // Beside a ship that flies along +z at 5.
    s.wish(FloatMove::default().steady(Vec3::Z * 5.0));
    let v = s.run(3.0).velocity;
    assert!((v - Vec3::Z * 5.0).length() < 1e-3, "{v}");
    s.wish(FloatMove::thrust(Vec3::Y * 9.0));
    let v = s.run(9.0).velocity;
    assert!(v.length() < 8.01, "no faster than its top speed: {v}");
}

#[test]
fn it_turns_about_its_middle_any_way_and_stops_there() {
    let mut s = Space::suit(Vec3::ZERO);
    let before = s.middle();
    let want = Quat::from_rotation_x(2.6) * Quat::from_rotation_z(1.0);
    s.wish(FloatMove::default().facing(want));
    let half = s.run(0.5).attitude;
    assert!(half.angle_between(Quat::IDENTITY).to_degrees() < 56.0);
    let a = s.run(4.0);
    assert!(a.attitude.angle_between(want) < 0.01, "{:?}", a.attitude);
    assert!((a.up - want * Vec3::Y).length() < 0.01);
    assert!(s.middle().distance(before) < 0.01, "{}", s.middle());
}

#[test]
fn it_pushes_off_a_wall_and_a_crate_flies_back() {
    let mut s = Space::suit(Vec3::ZERO);
    assert!(!s.p.push_off(s.id, Vec3::X, 2.0).unwrap(), "nothing there");
    s.block(1, Vec3::new(-1.6, 0.9, 0.0), Vec3::new(1.0, 5.0, 5.0));
    let near = s.run(0.1).in_reach.expect("the wall is in reach");
    assert!((near - Vec3::X).length() < 0.01, "{near}");
    assert!(!s.p.push_off(s.id, Vec3::NEG_X, 2.0).unwrap(), "into it");
    assert!(s.p.push_off(s.id, Vec3::X, 2.0).unwrap());
    let v = s.run(1.0).velocity;
    assert!((v - Vec3::X * 2.0).length() < 0.01, "{v}");

    let mut s = Space::suit(Vec3::ZERO);
    let crate_id = EntityId::from_raw(4);
    let body = Body::dynamic()
        .shape(BodyShape::Box(Vec3::splat(0.5)))
        .density(0.08)
        .damping(0.0);
    let at = Mat4::from_translation(Vec3::new(0.0, 0.9, -1.0));
    s.p.add(crate_id, &[], at, &body, None, Vec::new).unwrap();
    s.others = at;
    s.run(0.05);
    assert!(s.p.push_off(s.id, Vec3::Z, 2.0).unwrap());
    let v = s.run(0.05).velocity.z;
    let back = s.p.velocity(crate_id).unwrap().z;
    // 80 kg each: they part at 2 m/s, half each.
    assert!(
        (v - 1.0).abs() < 0.05 && (back + 1.0).abs() < 0.05,
        "{v} {back}"
    );
}

#[test]
fn it_holds_on_and_walls_stop_it() {
    let mut s = Space::suit(Vec3::ZERO);
    s.block(1, Vec3::new(3.0, 0.9, 0.0), Vec3::new(1.0, 5.0, 5.0));
    s.p.push_character(s.id, Vec3::new(2.0, 0.5, 0.0)).unwrap();
    let hit = s.run(2.0);
    assert!(hit.velocity.x.abs() < 0.01, "{}", hit.velocity);
    assert!((hit.velocity.y - 0.5).abs() < 0.05, "slides along it");
    assert!(s.feet.x < 1.66);
    s.wish(FloatMove::default().hold(true));
    let held = s.run(2.0);
    assert!(held.holding && held.velocity.length() < 0.02, "{held:?}");
}

#[test]
fn a_turn_beside_a_wall_leaves_the_wall() {
    let mut s = Space::suit(Vec3::ZERO);
    s.block(1, Vec3::new(1.4, 0.9, 0.0), Vec3::new(1.0, 5.0, 5.0));
    s.wish(FloatMove::default().facing(Quat::from_rotation_z(1.57)));
    let st = s.run(3.0);
    assert!(st.up.x < -0.99, "turned: {}", st.up);
    // Lying level the capsule reaches 0.9 to each side.
    assert!(s.middle().x < 0.4 - 0.88, "{}", s.middle());
}

// Over budget: 11 to 20 ms; fourteen seconds of walking over three faces and up a wall, all of what boots are for.
#[test]
fn boots_walk_a_hull_over_its_edges_and_up_a_wall() {
    let mut s = Space::suit(Vec3::new(0.0, 0.5, 0.0));
    // The hull: 4 m either way along x, 2 m thick, top at 0.
    s.block(1, Vec3::new(0.0, -2.0, 0.0), Vec3::new(4.0, 2.0, 6.0));
    let boots = FloatMove::default().boots(true);
    s.wish(boots);
    let st = s.run(2.0);
    assert!(st.boots && st.grounded, "{st:?}");
    assert!(st.feet.y.abs() < 0.05);
    // Always ahead, round +x: top, side, underside.
    let mut seen = [false; 3];
    let mut ahead = Vec3::X;
    let mut last = st.up;
    for _ in 0..(8.0 / H) as usize {
        let st = s.run_with(H, |p, id| p.walk(id, ahead * 2.0).unwrap());
        assert!(st.boots, "lost the hull at {}", st.feet);
        ahead = Quat::from_rotation_arc(last, st.up) * ahead;
        last = st.up;
        for (i, n) in [Vec3::Y, Vec3::X, Vec3::NEG_Y].into_iter().enumerate() {
            seen[i] |= st.up.dot(n) > 0.99 && st.grounded;
        }
    }
    assert_eq!(seen, [true; 3], "{:?}", s.state());

    let mut s = Space::suit(Vec3::ZERO);
    s.block(1, Vec3::new(0.0, -1.0, 0.0), Vec3::new(6.0, 1.0, 6.0));
    s.block(2, Vec3::new(4.0, 3.0, 0.0), Vec3::new(1.0, 5.0, 6.0));
    s.wish(boots);
    s.run(0.5);
    let mut ahead = Vec3::X;
    let mut last = Vec3::Y;
    for _ in 0..(4.0 / H) as usize {
        let st = s.run_with(H, |p, id| p.walk(id, ahead * 2.0).unwrap());
        ahead = Quat::from_rotation_arc(last, st.up) * ahead;
        last = st.up;
    }
    let st = s.state();
    assert!(st.up.x < -0.99 && st.feet.y > 1.0, "on the wall: {st:?}");
    // A jump leaves it, and the boots do not pull it straight back.
    assert!(s.p.jump(s.id, 2.0).unwrap());
    let st = s.run(0.8);
    assert!(st.floating && st.velocity.x < -1.5, "{st:?}");
}

#[test]
fn it_lands_on_its_feet_where_a_ship_pulls() {
    let mut s = Space::suit(Vec3::new(0.0, 8.0, 0.0));
    s.block(1, Vec3::new(0.0, -1.0, 0.0), Vec3::new(6.0, 1.0, 6.0));
    // Gravity only below 4 m: the ship's own.
    s.p.set_gravity_field(Some(std::sync::Arc::new(|p: &FieldProbe| {
        if p.position.y < 4.0 {
            Vec3::NEG_Y * 9.81
        } else {
            Vec3::ZERO
        }
    })));
    s.p.set_attitude(s.id, Quat::from_rotation_x(2.8)).unwrap();
    s.wish(FloatMove::thrust(Vec3::NEG_Y * 0.5));
    let st = s.run(5.0);
    assert!(st.grounded && !st.floating, "{st:?}");
    assert!((st.attitude * Vec3::Y).y > 0.999, "{:?}", st.attitude);
    assert!(st.feet.y.abs() < 0.05);
    // On its feet the heading follows the walk.
    s.p.walk(s.id, Vec3::X * 2.0).unwrap();
    let st = s.run(1.0);
    assert!((st.attitude * Vec3::Z).x > 0.99);
    assert!((st.velocity.x - 2.0).abs() < 0.05);
}

#[test]
fn others_cannot_float_and_bad_wishes_are_refused() {
    let mut s = Space::new(Character::default(), Vec3::ZERO);
    assert!(s.p.float_move(s.id, FloatMove::default()).is_err());
    let mut s = Space::suit(Vec3::ZERO);
    assert!(s.p.float_move(s.id, FloatMove::thrust(Vec3::NAN)).is_err());
    let upright = Character {
        up: CharacterUp::Y,
        ..Character::default().floats()
    };
    assert!(upright.validate().is_err());
}

#[test]
fn physics_turns_the_entity_a_mesh_or_a_pivot() {
    use crate::place::Place;
    let mut w = crate::world::World::new();
    w.set_physics_settings(PhysicsSettings {
        ground: PhysicsGround::None,
        gravity: Vec3::ZERO,
        ..PhysicsSettings::default()
    })
    .unwrap();
    let cube = crate::mesh::Mesh::box_at(Vec3::ZERO, Vec3::ONE, crate::color::rgb(9, 9, 9));
    let mesh = w.spawn(cube.unwrap());
    w.set_place(mesh, Place::new(9.0, 0.0, 0.0).with_scale(2.0))
        .unwrap();
    let pivot = w.spawn_pivot(Place::new(0.0, 0.0, 0.0));
    let want = Quat::from_rotation_x(2.0);
    for id in [mesh, pivot] {
        w.add_character(id, Character::default().floats()).unwrap();
        w.float_move(id, FloatMove::default().facing(want)).unwrap();
    }
    for _ in 0..240 {
        w.tick_physics(H);
    }
    for (id, scale) in [(mesh, 2.0), (pivot, 1.0)] {
        let (s, q, _) = w
            .world_transform(id)
            .unwrap()
            .to_scale_rotation_translation();
        assert!(q.angle_between(want) < 0.02, "{q}");
        assert!((s - Vec3::splat(scale)).length() < 1e-3, "{s}");
    }
}

/// A box that comes at somebody and spins, and how fast both are after they met.
fn bump(spec: Character, density: f32, layer: u8) -> (Vec3, Vec3) {
    let mut s = Space::new(spec.floats(), Vec3::ZERO);
    let id = EntityId::from_raw(4);
    let body = Body::dynamic()
        .shape(BodyShape::Box(Vec3::splat(0.2)))
        .density(density)
        .layer(layer)
        .velocity((0.0, 0.0, -0.5))
        .spin((9.0, 7.0, 0.0))
        .damping(0.0);
    let at = Mat4::from_translation(Vec3::new(0.1, 1.2, 1.5));
    s.p.add(id, &[], at, &body, None, Vec::new).unwrap();
    s.others = at;
    s.p.push_character(s.id, Vec3::Z * 2.4).unwrap();
    let v = s.run(1.5).velocity;
    (v, s.p.velocity(id).unwrap())
}

#[test]
fn a_light_box_neither_throws_nor_stops_it() {
    // 1.3 kg against 80: it goes on nearly as it was, and the box flies ahead.
    let (v, flung) = bump(Character::default(), 0.02, 0);
    assert!((2.1..2.45).contains(&v.z) && v.length() < 2.5, "{v}");
    assert!(flung.z > 1.0, "{flung}");
    // Half a ton stops it, and comes on.
    let (v, _) = bump(Character::default(), 8.0, 0);
    assert!(v.z < 0.3 && v.length() < 2.5, "{v}");
}

#[test]
fn it_passes_through_layers_it_does_not_meet() {
    let spec = Character {
        collides_with: 1,
        ..Character::default()
    };
    let (v, flung) = bump(spec, 8.0, 1);
    assert!(
        (v.z - 2.4).abs() < 0.01 && (flung.z + 0.5).abs() < 0.01,
        "{v} {flung}"
    );
}
