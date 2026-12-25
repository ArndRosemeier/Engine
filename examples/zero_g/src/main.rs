//! Weightless movement: a suited figure steps out of a ship's gravity,
//! drifts and thrusts along the hull, turns any way, walks another hull in
//! magnetic boots, pushes off and flies back in, landing on its feet.
//!
//! It goes round by itself until a key is pressed. Then:
//! - Mouse (right button) looks, Q and E roll; the body follows the view.
//! - WASD, Space and C thrust; Shift takes the drift out; on a floor WASD
//!   walks and Space jumps.
//! - F holds on to what is in reach, R pushes off it, B is the boots.
//!
//! `ZERO_G_AT=<seconds>` starts that far into the round, for a picture;
//! `ZERO_G_VIEW=suit` looks at the figure from the front.
// Some of it only ship_drives uses.
#[allow(dead_code)]
mod hull;
mod suit;

use engine::glam::{Mat3, Quat, Vec3};
use engine::prelude::*;
use std::sync::Arc;
use suit::Suit;

/// The lock on the long hull: the middle of its floor, and its inside.
const LOCK: Vec3 = Vec3::new(0.0, 6.4, -34.0);
const LOCK_SIZE: Vec3 = Vec3::new(5.0, 3.4, 9.0);
/// The hull that hangs overhead, and how it is turned.
const OVER: Vec3 = Vec3::new(-9.0, 31.0, 22.0);

fn over_turn() -> Quat {
    Quat::from_rotation_y(0.42) * Quat::from_rotation_x(0.10) * Quat::from_rotation_z(0.35)
}

/// An attitude that looks along `ahead` with the head towards `up`.
fn facing(ahead: Vec3, up: Vec3) -> Quat {
    let z = ahead.normalize_or(Vec3::Z);
    let x = up.cross(z).try_normalize();
    let x = x.unwrap_or_else(|| z.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z))
}

fn space() -> EngineResult<SpaceSky> {
    let mut g = GalaxyGlow::new(77);
    g.pole = Vec3::new(0.7, 0.5, -0.5);
    g.centre = Vec3::new(0.6, -0.3, 0.7);
    let glow = SkyGlow::from_fn(384, |d| g.light(d))?;
    let stars = scattered_stars(12, 45_000, Some(&glow));
    let giant = Planet::new((-1.45e8, 0.62e8, 3.4e8), 7.4e7, PlanetFace::gas(9))
        .rings(PlanetRings {
            inner: 1.35,
            outer: 2.4,
            color: rgb(178, 156, 132),
            density: 0.9,
        })
        .turn(Quat::from_rotation_z(-0.42) * Quat::from_rotation_x(-0.2));
    Ok(SpaceSky::new(stars)
        .glow(glow)
        .sun(SkySun::new((0.80, 0.42, 0.16), 5900.0))
        .planet(giant))
}

/// The lock: a floor, walls and a roof, open towards +z.
fn lock(world: &mut World) -> EngineResult<()> {
    let (w, h, l) = LOCK_SIZE.into();
    let t = 0.35;
    let skin = texture_layer(FacadeLayer::Plaster);
    let walls = [
        (
            Vec3::new(0.0, -t * 0.5, 0.0),
            Vec3::new(w + t * 2.0, t, l),
            112,
        ),
        (
            Vec3::new(0.0, h + t * 0.5, 0.0),
            Vec3::new(w + t * 2.0, t, l),
            126,
        ),
        (
            Vec3::new(-(w + t) * 0.5, h * 0.5, 0.0),
            Vec3::new(t, h, l),
            150,
        ),
        (
            Vec3::new((w + t) * 0.5, h * 0.5, 0.0),
            Vec3::new(t, h, l),
            150,
        ),
        (
            Vec3::new(0.0, h * 0.5, -(l + t) * 0.5),
            Vec3::new(w + t * 2.0, h + t * 2.0, t),
            140,
        ),
    ];
    let mut parts = walls.to_vec();
    for i in 0..5 {
        // Frames along the walls, with the light in them.
        let z = (i as f32 - 2.0) * 2.0;
        for x in [-1.0, 1.0] {
            let at = Vec3::new(x * (w * 0.5 - 0.09), h * 0.5, z);
            parts.push((at, Vec3::new(0.18, h, 0.22), 84));
        }
        parts.push((Vec3::new(0.0, h - 0.09, z), Vec3::new(w, 0.18, 0.22), 84));
    }
    for (at, size, shade) in parts {
        let c = rgb(
            shade,
            (shade as f32 * 0.96) as u8,
            (shade as f32 * 0.88) as u8,
        );
        let mut mesh = Mesh::box_at(Vec3::ZERO, size, c)?;
        skin.apply_scaled(&mut mesh, 1.7)?;
        let id = world.spawn(mesh);
        let p = LOCK + at;
        world.set_place(id, Place::new(p.x, p.y, p.z))?;
        world.add_body(id, Body::fixed())?;
    }
    for x in [-1.0, 1.0] {
        let at = LOCK + Vec3::new(x * (w * 0.5 - 0.2), h - 0.35, 0.0);
        let mut strip = Mesh::box_at(at, (0.06, 0.08, l - 0.6), rgb(255, 214, 160))?;
        strip.set_surface_material(SurfaceMaterial {
            emission: 5.0,
            ..SurfaceMaterial::DEFAULT
        });
        world.spawn(strip);
    }
    for z in [-2.6, 1.8] {
        let at = LOCK + Vec3::new(0.0, h - 0.6, z);
        world.add_lamp(Lamp::point(at, rgb(255, 206, 150), 5.0, 9.0).shadows(true))?;
    }
    // The ship pulls inside the lock and nowhere else.
    let (min, max) = (
        LOCK - Vec3::new(w * 0.5, 0.2, l * 0.5),
        LOCK + Vec3::new(w * 0.5, h, l * 0.5),
    );
    world.set_gravity_field(Some(Arc::new(move |p: &FieldProbe| {
        let inside = p.position.cmpge(min).all() && p.position.cmple(max).all();
        if inside {
            Vec3::NEG_Y * 9.81
        } else {
            Vec3::ZERO
        }
    })));
    Ok(())
}

/// What somebody does this frame, whoever decides it.
#[derive(Default)]
struct Deed {
    walk: Vec3,
    jump: bool,
    push: Option<Vec3>,
    wish: FloatMove,
}

/// The round the figure makes by itself.
#[derive(Default)]
struct Round {
    leg: usize,
    since: f32,
    ahead: Vec3,
    up: Vec3,
    laps: u32,
}

impl Round {
    fn next(&mut self) {
        self.leg += 1;
        self.since = 0.0;
    }

    /// Thrust for a place, slowing down before it.
    fn fly(state: &CharacterState, to: Vec3, speed: f32) -> (Vec3, f32) {
        let way = to - (state.feet + state.up * 0.9);
        let want = (way * 0.6).clamp_length_max(speed);
        ((want - state.velocity) * 0.8, way.length())
    }

    fn step(&mut self, state: &CharacterState, dt: f32) -> Deed {
        self.since += dt;
        let door = LOCK + Vec3::new(0.0, 1.5, 9.5);
        let under = OVER + over_turn() * Vec3::new(1.5, -8.0, -14.0);
        // Each leg of the flight: where to, how fast, which way the body
        // looks and where its head points.
        let legs = [
            (
                Vec3::new(-2.6, 9.6, -8.0),
                3.2,
                Vec3::new(-0.35, 0.10, 1.0),
                Vec3::new(0.55, 0.8, 0.0),
            ),
            (
                Vec3::new(-6.5, 12.5, 9.0),
                3.2,
                Vec3::new(-0.5, 0.35, 1.0),
                Vec3::new(-0.9, 0.5, 0.2),
            ),
            (under, 3.0, over_turn() * Vec3::Z, over_turn() * Vec3::NEG_Y),
        ];
        let mut deed = Deed::default();
        match self.leg {
            0 => {
                deed.walk = Vec3::Z * 1.7;
                deed.wish.facing = Some(facing(Vec3::Z, Vec3::Y));
                if state.floating && self.since > 1.0 {
                    self.next();
                }
            }
            1..=3 => {
                let (to, speed, ahead, up) = legs[self.leg - 1];
                let (thrust, left) = Self::fly(state, to, speed);
                deed.wish = FloatMove::thrust(thrust).facing(facing(ahead, up));
                if left < 1.2 {
                    self.next();
                    self.ahead = over_turn() * Vec3::new(1.0, 0.0, 0.35).normalize();
                    self.up = state.up;
                }
            }
            // Over the edge of the other hull and up its side, in boots.
            4 => {
                deed.wish = FloatMove::default().boots(true);
                self.ahead = Quat::from_rotation_arc(self.up, state.up) * self.ahead;
                self.up = state.up;
                deed.wish.facing = Some(facing(self.ahead, state.up));
                if state.boots {
                    deed.walk = self.ahead * 1.5;
                }
                if self.since > 13.0 {
                    deed.push = Some(state.up);
                    self.next();
                }
            }
            5 | 6 => {
                let to = if self.leg == 5 {
                    door + Vec3::Z * 4.0
                } else {
                    door
                };
                let (thrust, left) = Self::fly(state, to, 4.5);
                let ahead = if left > 5.0 {
                    to - state.feet
                } else {
                    Vec3::NEG_Z
                };
                deed.wish = FloatMove::thrust(thrust).facing(facing(ahead, Vec3::Y));
                if left < 0.8 {
                    self.next();
                }
            }
            _ => {
                // In, and down on its feet.
                let to = LOCK + Vec3::new(0.0, 1.2, -2.0);
                let (thrust, _) = Self::fly(state, to, 1.8);
                deed.wish = FloatMove::thrust(thrust).facing(facing(Vec3::NEG_Z, Vec3::Y));
                deed.walk = Vec3::NEG_Z
                    * if state.feet.z > LOCK.z - 1.0 {
                        1.5
                    } else {
                        0.0
                    };
                if state.grounded && self.since > 9.0 {
                    self.laps += 1;
                    self.leg = 0;
                    self.since = 0.0;
                }
            }
        }
        deed
    }
}

/// The same by hand.
fn by_hand(input: &Input, look: &FreeLook, state: &CharacterState, boots: bool) -> Deed {
    let rise = input.axis(Key::C, Key::Space);
    let flat = input.move_xz();
    let mut wish = FloatMove::thrust(look.direction(flat, rise))
        .facing(look.rotation())
        .hold(input.down(Key::F))
        .boots(boots);
    if input.down(Key::Shift) {
        wish.steady = Some(Vec3::ZERO);
    }
    let ahead = look.forward() - state.up * look.forward().dot(state.up);
    let ahead = ahead.normalize_or_zero();
    let right = ahead.cross(state.up);
    Deed {
        walk: (ahead * flat.y + right * flat.x) * 2.2,
        jump: input.pressed(Key::Space),
        push: input.pressed(Key::R).then(|| look.forward()),
        wish,
    }
}

/// What the round must have shown by its end.
#[derive(Default)]
struct Seen {
    floated: bool,
    boots: bool,
    turned_under: bool,
    landed: bool,
}

struct Game {
    player: EntityId,
    suit: Suit,
    lamp: LampId,
}

fn beam(at: Vec3, to: Vec3) -> Lamp {
    Lamp::spot(at, to, 62.0, rgb(255, 236, 206), 7.0, 16.0)
}

fn build(world: &mut World) -> EngineResult<Game> {
    world.set_sky(None);
    world.set_haze(None);
    world.set_space_sky(Some(space()?))?;
    world.set_ambient_occlusion(Some(AmbientOcclusion::default()));
    world.set_weathering(Weathering::new(0.8, 0.9)?.edge_width(0.05)?);
    world.set_view_distance(900.0)?;
    let hulls = build_all(
        &[(13usize, 5u64, vec![1usize]), (8, 23, vec![5, 4, 3, 6])],
        |(bays, seed, calm)| hull::hull(*bays, *seed, calm),
    )?;
    let mut hulls = hulls.into_iter();
    let turns = [(Vec3::ZERO, Quat::IDENTITY), (OVER, over_turn())];
    for (hull, (at, turn)) in hulls.by_ref().zip(turns) {
        hull::place(world, hull, at, turn)?;
    }
    lock(world)?;
    let player = world.spawn_pivot(Place::new(LOCK.x, LOCK.y, LOCK.z - 2.0));
    world.add_character(player, Character::default().floats())?;
    let suit = Suit::new(world, player)?;
    // The lamps on its helmet.
    let lamp = world.add_lamp(beam(LOCK, Vec3::Z).carried_by(player))?;
    Ok(Game { player, suit, lamp })
}

fn main() -> EngineResult<()> {
    let start = engine::env::number::<f32>("ZERO_G_AT").unwrap_or(0.0);
    let front = engine::env::text("ZERO_G_VIEW").is_some_and(|v| v == "suit");
    let mut game: Option<Game> = None;
    let mut round = Round::default();
    let mut look = FreeLook::new(0.0, -6.0);
    let (mut hand, mut boots, mut clock) = (false, false, 0.0f32);
    let mut seen = Seen::default();
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("zero g", settings, move |world, frame| {
        if frame.first {
            game = Some(build(world)?);
        }
        let Some(Game { player, suit, lamp }) = &mut game else {
            return Ok(());
        };
        let player = *player;
        let input = &frame.input;
        hand |= input.move_xz().length() > 0.0 || input.pressed(Key::Space);
        if input.pressed(Key::B) {
            boots = !boots;
        }
        // The start of the round goes by unseen.
        let ahead = if frame.first {
            (start * 60.0) as u32
        } else {
            0
        };
        for _ in 0..=ahead {
            let dt = if ahead > 0 { 1.0 / 60.0 } else { frame.dt };
            clock += dt;
            let state = world.character(player).unwrap_or_default();
            let deed = if hand {
                by_hand(input, &look, &state, boots)
            } else {
                round.step(&state, dt)
            };
            world.walk(player, deed.walk)?;
            world.float_move(player, deed.wish)?;
            if deed.jump && !state.floating {
                world.jump(player, 2.5)?;
            }
            if let Some(way) = deed.push {
                world.push_off(player, way, 2.5)?;
            }
            suit.animate(world, &state, clock, dt)?;
            seen.floated |= state.floating;
            seen.boots |= state.boots && state.grounded;
            seen.turned_under |= state.boots && state.up.y < -0.8;
            seen.landed |= seen.boots && state.grounded && !state.boots;
            if hand {
                let turn = if input.mouse_down(MouseButton::Right) {
                    input.look_delta(0.12)
                } else {
                    (0.0, 0.0)
                };
                look.turn(turn.0, turn.1, input.yaw_sign() * 60.0 * dt);
            } else {
                // The camera leans after the body, a little late.
                // Higher and closer behind it on a floor, to see over edges.
                let (tip, rate) = if state.boots {
                    (0.42, 4.0)
                } else {
                    (0.12, 1.6)
                };
                let roll = if state.floating { -0.38 } else { 0.0 };
                let to = state.attitude
                    * Quat::from_rotation_y(0.32)
                    * Quat::from_rotation_x(tip)
                    * Quat::from_rotation_z(roll);
                let share = 1.0 - (-rate * dt).exp();
                look = FreeLook::from_rotation(look.rotation().slerp(to, share));
            }
            if !state.floating && state.up.length() > 0.5 && hand {
                look.settle(state.up, dt);
            }
            if ahead > 0 {
                world.tick_physics(dt);
            }
        }
        let state = world.character(player).unwrap_or_default();
        // Down a little, at what the hands are doing.
        let at = state.feet + state.attitude * Vec3::new(0.0, 1.72, 0.2);
        let to = state.attitude * Vec3::new(0.0, -0.45, 1.0);
        world.set_lamp(*lamp, beam(at, to).carried_by(player))?;
        if front {
            let middle = state.feet + state.up * 0.95;
            let eye = middle + state.attitude * Vec3::new(1.3, 0.35, 2.3);
            world.look_at_up(eye, middle, state.up);
        } else {
            look.follow(world, player, 4.2)?;
        }
        hud(frame, &state, hand);
        world.report("speed", state.velocity.length());
        world.report("leg", round.leg);
        world.report("boots", state.boots);
        world.report("feet", format!("{:.1}", state.feet));
        world.report("up", format!("{:.2}", state.up));
        world.check(
            "the figure stays with the ship",
            state.feet.length() < 120.0,
        );
        if round.laps > 0 {
            world.check("it floated", seen.floated);
            world.check("it walked on its boots", seen.boots && seen.turned_under);
            world.check("it came down on its feet", seen.landed);
        }
        world.report("laps", round.laps);
        Ok(())
    })
}

fn hud(frame: &Frame, state: &CharacterState, hand: bool) {
    let how = match state {
        s if s.holding => "holding on",
        s if s.floating && s.in_reach.is_some() => "floating, something in reach",
        s if s.floating => "floating",
        s if s.boots => "magnetic boots",
        _ => "on its feet",
    };
    let line = format!("{how}   {:.1} m/s", state.velocity.length());
    frame
        .ui
        .text_styled(Anchor::TopLeft, line, 16.0, rgb(214, 208, 196));
    let keys = if hand {
        "WASD, Space, C: thrust   Shift: stop   Q E: roll   F: hold   R: push off   B: boots"
    } else {
        "WASD to take over"
    };
    frame
        .ui
        .text_styled(Anchor::Bottom, keys, 14.0, rgb(150, 156, 168));
}
