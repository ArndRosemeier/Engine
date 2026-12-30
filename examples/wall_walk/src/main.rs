//! Walking on walls and ceilings: a room with rounded corners that is lived
//! in on all six sides, and a path among the stars that twists over until one
//! walks under it. Two gates join them, at any angle. Nothing in here tells
//! the character that it is on a wall: the ground does (`add_walk_surface`).
//!
//! WASD or the arrows walk, Q and E turn, Space jumps. Until then it walks by
//! itself: `WALL_WALK_AT=<seconds>` starts that later.
use engine::prelude::*;

mod things;
use things::Thing;

#[path = "../../zero_g/src/suit.rs"]
mod suit;
use suit::Suit;

const SIZE: Vec3 = Vec3::new(18.0, 13.0, 18.0);
const GATE: (f32, f32) = (2.2, 2.9);
const PACE: f32 = 4.0;

// ---------------------------------------------------------------- the path

const LONG: f32 = 46.0;
const HALF_WIDE: f32 = 2.9;
const PATH_AT: Vec3 = Vec3::new(0.0, 90.0, 0.0);

/// The middle of the path at `t` 0 to 1, its up and the way along it. Half a
/// turn over its length: at the end one walks on what was its underside.
fn path(t: f32) -> (Vec3, Vec3, Vec3) {
    let at = |t: f32| Vec3::new((t * 5.0).sin() * 5.0, (t * 3.1).sin() * 6.0, t * LONG);
    let ahead = (at(t + 0.004) - at(t - 0.004)).normalize();
    let level = (Vec3::Y - ahead * ahead.y).normalize();
    // Level where the gates stand.
    let turn = engine::rng::smoothstep(0.1, 0.9, t) * std::f32::consts::PI;
    (at(t), Quat::from_axis_angle(ahead, turn) * level, ahead)
}

/// A place on the path: how far along (0 to 1) and how far to its left (m).
fn on_path(t: f32, left: f32) -> (Vec3, Vec3, Vec3) {
    let (at, up, ahead) = path(t);
    (PATH_AT + at + up.cross(ahead) * left, up, ahead)
}

/// A place with its feet at `at` that looks along `ahead`.
fn standing_at(at: Vec3, up: Vec3, ahead: Vec3) -> Place {
    Place::new(at.x, at.y, at.z).with_rotation(standing(up, heading_of(up, ahead)))
}

/// A skin over the path's length along these points across it (left, up).
fn along_path(across: &[(f32, f32)]) -> EngineResult<Mesh> {
    const N: usize = 120;
    let mut mesh = Mesh::new();
    let mut last: Vec<PointId> = Vec::new();
    for i in 0..=N {
        let (at, up, ahead) = path(i as f32 / N as f32);
        let left = up.cross(ahead);
        let row = across
            .iter()
            .map(|&(x, y)| mesh.add_point(at + left * x + up * y));
        let row = row.collect::<EngineResult<Vec<_>>>()?;
        for (k, &p) in row.iter().enumerate() {
            mesh.set_point_uv(p, [across[k].0 / 2.0, i as f32 / N as f32 * LONG / 2.0])?;
            mesh.set_point_color(p, rgb(214, 204, 190))?;
            if across[k].1 == 0.0 {
                // What `WalkMesh` reads the up from.
                mesh.set_point_normal(p, up)?;
            }
        }
        for k in 1..row.len().min(last.len()) {
            mesh.add_quad(last[k - 1], row[k - 1], row[k], last[k])?;
        }
        last = row;
    }
    Ok(mesh)
}

// --------------------------------------------------------------- the world

fn set(world: &mut World, thing: Thing, place: Place) -> EngineResult<()> {
    for part in thing.parts {
        let id = world.place(part, place)?;
        if thing.solid {
            world.add_body(id, Body::fixed().shape(BodyShape::Mesh))?;
        }
    }
    Ok(())
}

/// The same place so far over its feet, along its own up.
fn over(place: Place, high: f32) -> Place {
    let m = place.to_matrix();
    let at = m.transform_point3(Vec3::Y * high);
    Place::new(at.x, at.y, at.z).with_rotation(Quat::from_mat4(&m))
}

/// A gate one can go through, and its opening.
fn gate(world: &mut World, place: Place) -> EngineResult<EntityId> {
    set(world, things::gate(GATE)?, place)?;
    world.place(Mesh::opening(GATE.0, GATE.1)?, over(place, GATE.1 * 0.5))
}

/// A lamp's light, at the shade of the one that stands there.
fn shine(world: &mut World, place: Place, shadows: bool) -> EngineResult<()> {
    let at = place.to_matrix().transform_point3(Vec3::Y * things::SHADE);
    world.add_lamp(Lamp::point(at, rgb(255, 190, 120), 7.0, 10.0).shadows(shadows))?;
    Ok(())
}

/// What stands in the four quarters of each floor, clear of the cross of
/// paths through its middle.
fn furnish(world: &mut World, room: &RoundedRoom) -> EngineResult<()> {
    let plants = [WildPlant::Monstera, WildPlant::Banana].map(|kind| wild_plant_model(kind, 1));
    let mut grows: [Vec<Place>; 2] = Default::default();
    let quarters = [
        (-1.0, -1.0, 45.0),
        (1.0, -1.0, -45.0),
        (1.0, 1.0, -135.0),
        (-1.0, 1.0, 135.0),
    ];
    for (s, side) in RoomSide::ALL.into_iter().enumerate() {
        let wall = s > 1;
        let out = if wall { (4.6, 3.5) } else { (4.6, 4.6) };
        let color = [
            rgb(134, 44, 38),
            rgb(38, 70, 86),
            rgb(96, 62, 40),
            rgb(60, 82, 58),
            rgb(120, 70, 34),
            rgb(74, 48, 78),
        ][s];
        let size = if wall { (4.4, 3.4) } else { (5.0, 5.0) };
        set(
            world,
            things::rug(size, color, rgb(48, 34, 32))?,
            room.place(side, 0.0, 0.0, 0.0),
        )?;
        for (q, (x, z, yaw)) in quarters.into_iter().enumerate() {
            let place = room.place(side, x * out.0, z * out.1, yaw);
            match (q + s) % 4 {
                0 => {
                    set(world, things::lamp()?, place)?;
                    shine(world, place, s < 2)?;
                }
                1 => set(world, things::shelf(s as u64 + 3)?, place)?,
                2 if s % 2 == 0 => set(world, things::table()?, place)?,
                2 => set(world, things::bed()?, place)?,
                _ => {
                    set(world, things::pot()?, place)?;
                    let there = over(place, 0.45);
                    grows[s % 2].push(there.with_scale(if s % 2 == 0 { 1.3 } else { 0.6 }));
                }
            }
        }
    }
    for (plant, places) in plants.into_iter().zip(grows) {
        world.spawn_lod_at(plant?.lod_levels(), &places)?;
    }
    Ok(())
}

fn build_path(world: &mut World) -> EngineResult<()> {
    let w = HALF_WIDE;
    let at = Place::new(PATH_AT.x, PATH_AT.y, PATH_AT.z);
    // The ground alone says what is underfoot; the kerbs are only in the way.
    let deck = along_path(&[(w, 0.0), (w * 0.33, 0.0), (-w * 0.33, 0.0), (-w, 0.0)])?;
    world.add_walk_surface(WalkMesh::new(&deck.clone().prepare(), &at, 5.0)?);
    let kerb = |s: f32| [(s * (w + 0.3), 0.5), (s * w, 0.5), (s * w, -0.02)];
    let [a, b, c] = kerb(1.0);
    let [d, e, f] = kerb(-1.0);
    let under = [
        (-w - 0.3, 0.5),
        (-w - 0.3, -0.4),
        (w + 0.3, -0.4),
        (w + 0.3, 0.5),
    ];
    let parts = [
        (deck, MedievalLayer::Cobbles),
        (along_path(&[a, b, c])?, MedievalLayer::Blockwork),
        (along_path(&[f, e, d])?, MedievalLayer::Blockwork),
        (along_path(&under)?, MedievalLayer::Blockwork),
    ];
    for (mut part, stuff) in parts {
        texture_layer(stuff).apply_uv(&mut part)?;
        let id = world.place(part, at)?;
        world.add_body(id, Body::fixed().shape(BodyShape::Mesh))?;
    }
    for i in 0..7 {
        let t = 0.08 + 0.14 * i as f32;
        let (at, up, ahead) = on_path(t, if i % 2 == 0 { 2.45 } else { -2.45 });
        let place = standing_at(at, up, ahead);
        set(world, things::lamp()?, place)?;
        shine(world, place, false)?;
    }
    Ok(())
}

fn space() -> EngineResult<SpaceSky> {
    let band = GalaxyGlow::new(21);
    let glow = SkyGlow::from_fn(384, |d| band.light(d))?;
    let home = Planet::new(
        (3.4e7, -2.0e7, 9.0e7),
        2.6e7,
        PlanetFace::living(3).cities(0.5),
    );
    let stars = scattered_stars(5, 45_000, Some(&glow));
    Ok(SpaceSky::new(stars)
        .glow(glow)
        .sun(SkySun::new((0.7, 0.5, -0.3), 5800.0))
        .planet(home.air(PlanetAir::default())))
}

struct Game {
    room: RoundedRoom,
    player: EntityId,
    suit: Suit,
    /// Where it walks by itself: over all six floors and the path.
    way: Vec<Vec3>,
}

fn build(world: &mut World) -> EngineResult<Game> {
    world.set_sky(None);
    world.set_haze(None);
    world.set_space_sky(Some(space()?))?;
    world.set_ambient_occlusion(Some(AmbientOcclusion::default()));
    world.set_weathering(Weathering::new(0.5, 0.6)?.edge_width(0.04)?);
    world.set_physics_settings(PhysicsSettings {
        ground: PhysicsGround::None,
        ..PhysicsSettings::default()
    })?;

    let room = RoundedRoom::new((0.0, 6.5, 0.0), SIZE, 3.5)?;
    let mut ground = room.ground(3.0, |_| false)?;
    texture_layer(MedievalLayer::Boards).apply_scaled(&mut ground, 1.8)?;
    let middle =
        Place::new(room.middle.x, room.middle.y, room.middle.z).with_tint(rgb(255, 224, 184));
    let ground = world.place(ground, middle)?;
    world.add_body(ground, Body::fixed().shape(BodyShape::Mesh))?;
    // The house it is in keeps the sun out, and is there to be seen from the path.
    let mut house = Shape::box_at((0.0, 0.0, 0.0), SIZE + 0.8, rgb(150, 112, 84))?;
    texture_layer(MedievalLayer::Shingle).apply_triplanar(&mut house)?;
    world.place(house, over(middle, 0.0).with_tint(rgb(255, 236, 214)))?;
    // This is all it takes: whoever is in the room stands on its ground.
    world.add_walk_surface(room);
    furnish(world, &room)?;
    // A paper moon in the middle, as far from every floor.
    let mut paper = Shape::ball((0.0, 0.0, 0.0), 0.7, rgb(255, 226, 180))?;
    paper.set_surface_material(SurfaceMaterial {
        emission: 2.2,
        ..SurfaceMaterial::DEFAULT
    });
    let paper = world.place(paper, over(middle, 0.0))?;
    world.set_casts_shadow(paper, false)?;
    world.add_lamp(Lamp::point(room.middle, rgb(255, 214, 164), 150.0, 30.0).shadows(true))?;
    build_path(world)?;

    // Out through a gate on the west wall, back in through one on the ceiling.
    let (near, far) = (RoomSide::WEST, RoomSide::CEILING);
    let on_wall = gate(world, room.place(near, 0.0, 0.6, 90.0))?;
    let (at, up, ahead) = on_path(0.03, 0.0);
    let begins = gate(world, standing_at(at, up, ahead))?;
    world.create_portal(on_wall, begins, PortalSettings::TELEPORTING)?;
    let (at, up, ahead) = on_path(0.97, 0.0);
    let ends = gate(world, standing_at(at, up, -ahead))?;
    let on_ceiling = gate(world, room.place(far, 0.0, -3.6, 0.0))?;
    world.create_portal(ends, on_ceiling, PortalSettings::TELEPORTING)?;

    let on = |side: RoomSide, right: f32, ahead: f32| room.at(side, right, ahead).0;
    let mut way = vec![on(RoomSide::FLOOR, 0.0, 0.0)];
    way.extend(
        [
            RoomSide::NORTH,
            RoomSide::CEILING,
            RoomSide::EAST,
            RoomSide::SOUTH,
        ]
        .map(|s| on(s, 0.0, 0.0)),
    );
    // Up to the gate and a step behind it.
    way.push(on(near, 2.0, 0.6));
    way.push(on(near, -1.0, 0.6));
    way.extend((1..=20).map(|i| on_path(0.03 + 0.047 * i as f32, 0.0).0));
    way.push(on_path(1.0, 0.0).0);
    way.push(on(far, 0.0, 2.5));

    let start = on(RoomSide::FLOOR, 0.0, -5.0);
    let player = world.spawn_pivot(Place::new(start.x, start.y, start.z));
    world.add_character(player, Character::default())?;
    let suit = Suit::new(world, player)?;
    Ok(Game {
        room,
        player,
        suit,
        way,
    })
}

/// Whoever plays: how they look, and what the round has shown.
#[derive(Default)]
struct Walk {
    view: Upright,
    yaw: f32,
    hand: bool,
    next: usize,
    /// Metres since the last gate: the camera comes out of it after them.
    since_gate: f32,
    gates: u32,
    sides: [bool; 6],
    under_path: bool,
}

fn main() -> EngineResult<()> {
    let start = engine::env::number::<f32>("WALL_WALK_AT").unwrap_or(0.0);
    let mut game: Option<Game> = None;
    let mut me = Walk {
        since_gate: 9.0,
        ..Walk::default()
    };
    let mut clock = 0.0f32;
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("wall walk", settings, move |world, frame| {
        if frame.first {
            game = Some(build(world)?);
            me.yaw = heading_of(Vec3::Y, Vec3::NEG_Z);
        }
        let Some(game) = &mut game else { return Ok(()) };
        // The start of the round goes by unseen.
        let unseen = if frame.first {
            (start * 60.0) as u32
        } else {
            0
        };
        for step in 0..=unseen {
            let dt = if unseen > 0 { 1.0 / 60.0 } else { frame.dt };
            clock += dt;
            me.step(world, game, &frame.input, clock, dt)?;
            if step < unseen {
                world.tick_physics(dt);
            }
        }
        let ahead = standing(me.view.up(), me.yaw) * Vec3::Z;
        let far = (0.5 + me.since_gate).min(4.6);
        world.look_follow_entity_up(game.player, me.view.up(), ahead, far, 2.3)?;

        let state = world.character(game.player).unwrap_or_default();
        frame
            .ui
            .text(Anchor::TopLeft, "WASD walk, Q/E turn, Space jump");
        world.check("never hangs in the air", state.put_back == 0);
        world.check(
            "always over some ground",
            world.underfoot(state.feet).is_some(),
        );
        world.check(
            "walks on every side in time",
            clock < 24.0 || me.hand || me.sides.iter().all(|s| *s),
        );
        world.check(
            "walks under the path in time",
            clock < 36.0 || me.hand || me.under_path,
        );
        world.check(
            "goes through both gates in time",
            clock < 42.0 || me.hand || me.gates >= 2,
        );
        world.report("sides", me.sides.iter().filter(|s| **s).count());
        world.report("gates", me.gates);
        world.report("clock", clock);
        world.report("feet", state.feet.to_array());
        world.report("up", state.up.to_array());
        Ok(())
    })
}

impl Walk {
    fn step(
        &mut self,
        world: &mut World,
        game: &mut Game,
        input: &Input,
        clock: f32,
        dt: f32,
    ) -> EngineResult<()> {
        let player = game.player;
        let feet = world.world_transform(player)?.w_axis.truncate();

        // Through a gate: it says where one comes out, how upright, and which
        // way one looks. The view is upright there at once.
        let (mut to, mut up, mut yaw) = (feet, self.view.up(), self.yaw);
        if world.travel_upright(&mut to, &mut up, &mut yaw).is_some() {
            self.yaw = yaw;
            self.view.put(up);
            (self.since_gate, self.gates) = (0.0, self.gates + 1);
            // The round goes on from the nearest place on this side of it.
            let far = |i: &usize| game.way[*i].distance(to);
            let near = (self.next..game.way.len()).min_by(|a, b| far(a).total_cmp(&far(b)));
            self.next = near.unwrap_or(self.next);
            world.set_place(player, standing_at(to, up, standing(up, yaw) * Vec3::Z))?;
        }
        let feet = world.world_transform(player)?.w_axis.truncate();

        // The view tips over with the ground, and straight on stays straight on.
        self.yaw += self.view.follow(world.walk_up_at(feet), dt);
        let up = self.view.up();

        self.hand |= input.move_xz().length() > 0.0 || input.yaw_sign() != 0.0;
        let wish = if self.hand {
            self.yaw += input.yaw_sign() * 100.0 * dt;
            walking_frame(up) * input.move_dir_xz(self.yaw)
        } else {
            self.by_itself(&game.way, feet, up, dt)
        };
        world.walk(player, wish * PACE)?;
        if input.pressed(Key::Space) {
            world.jump(player, 5.0)?;
        }
        // The body looks where it goes.
        let ahead = if wish.length() > 0.1 {
            wish
        } else {
            standing(up, self.yaw) * Vec3::Z
        };
        let body =
            Place::new(feet.x, feet.y, feet.z).with_rotation(standing(up, heading_of(up, ahead)));
        world.set_place(player, body)?;

        let state = world.character(player).unwrap_or_default();
        self.since_gate += state.velocity.length() * dt;
        game.suit.animate(world, &state, clock, dt)?;
        if game.room.underfoot(feet).is_some() {
            for (seen, side) in self.sides.iter_mut().zip(RoomSide::ALL) {
                *seen |= state.grounded && state.up.dot(side.up) > 0.99;
            }
        } else {
            self.under_path |= state.grounded && state.up.y < -0.9;
        }
        Ok(())
    }

    /// Toward the next place of the round, turning the view after it.
    fn by_itself(&mut self, way: &[Vec3], feet: Vec3, up: Vec3, dt: f32) -> Vec3 {
        let Some(to) = way.get(self.next) else {
            return Vec3::ZERO;
        };
        let flat = |v: Vec3| v - up * v.dot(up);
        if to.distance(feet) < 0.9 {
            self.next += 1;
        }
        let dir = flat(*to - feet).normalize_or(standing(up, self.yaw) * Vec3::Z);
        self.yaw +=
            engine::angle::turn_deg(self.yaw, heading_of(up, dir)).clamp(-160.0 * dt, 160.0 * dt);
        dir
    }
}
