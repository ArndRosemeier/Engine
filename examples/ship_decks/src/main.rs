//! Walk through a ship of 24 decks and some 16,000 rooms that are loaded as
//! one goes (`World::spawn_interior`): corridors 720 m long, cabins with a
//! view, holds, stairs, and a hall ten decks high with balconies all round.
//!
//! WASD walks, the mouse looks with the right button held, Shift runs, Q and
//! E turn. Doors open by themselves. T rides to another place in the ship.
//!
//! `SHIP_DECKS_VIEW=<name>` stands still somewhere: `corridor`, `hall`,
//! `floor`, `cabin`, `hold` or `stairs`. `SHIP_DECKS_TOUR=1` (and every verify
//! run without a view) walks by itself: along a corridor, through a crossing,
//! up the stairs. `SHIP_DECKS_FLIES=<m/s>` lets the ship fly and turn round
//! the view that stands still; with `SHIP_DECKS_SHADOWS=1` the lamps nearest
//! to the eye cast shadows.
mod kit;
mod plan;
mod surfaces;

use engine::fast_map::HashMap;
use engine::prelude::*;
use kit::{Kit, DOOR};
use plan::{floor, mid, Door, Ship, LANE, SIZES};
use std::collections::hash_map::Entry;
use std::sync::Arc;

const EYES: f32 = 1.66;
/// A leaf slides for doors nearer than this; farther off it is a picture.
const LEAVES_M: f32 = 45.0;

/// A sliding leaf near the player.
struct Leaf {
    parts: Vec<LodId>,
    body: EntityId,
    /// 0 shut to 1 open.
    open: f32,
    seen_through: bool,
}

impl Leaf {
    fn hang(world: &mut World, kit: &Kit, at: Place) -> EngineResult<Self> {
        let parts = kit.leaf.lods().iter();
        let parts = parts.map(|id| world.spawn_lod_like(*id, &[at]));
        let parts = parts.collect::<EngineResult<Vec<_>>>()?;
        let size = Vec3::new(0.1, DOOR.1, DOOR.0 * 2.0);
        let solid = Shape::box_at(Vec3::Y * DOOR.1 * 0.5, size, Color::WHITE)?;
        let body = world.place(solid, at)?;
        world.set_unseen(body, true)?;
        world.add_body(body, Body::kinematic())?;
        Ok(Self {
            parts,
            body,
            open: 0.0,
            seen_through: false,
        })
    }
}

struct Doors {
    all: Vec<Door>,
    near: HashMap<usize, Leaf>,
}

impl Doors {
    fn place(door: &Door, open: f32) -> Place {
        let slide = open * (DOOR.0 * 2.0 + 0.04);
        Place::new(door.at.x, door.at.y, door.at.z + slide).with_yaw_deg(door.yaw)
    }

    /// Doors open for whoever comes near, once the room behind is there.
    fn step(
        &mut self,
        world: &mut World,
        ship: EntityId,
        kit: &Kit,
        feet: Vec3,
        dt: f32,
    ) -> EngineResult<()> {
        for (i, door) in self.all.iter().enumerate() {
            let off = door.at.distance(feet);
            if off > LEAVES_M {
                if let Some(leaf) = self.near.remove(&i) {
                    leaf.parts.into_iter().for_each(|id| world.despawn_lod(id));
                    world.despawn(leaf.body);
                    world.set_doorway_open(ship, door.doorway, false)?;
                }
                continue;
            }
            let leaf = match self.near.entry(i) {
                Entry::Occupied(leaf) => leaf.into_mut(),
                Entry::Vacant(free) => free.insert(Leaf::hang(world, kit, Self::place(door, 0.0))?),
            };
            let ready =
                world.interior_ready(ship, door.room) && world.interior_ready(ship, door.lane);
            let wish = if off < 2.3 && ready { 1.0 } else { 0.0 };
            if leaf.open == wish {
                continue;
            }
            leaf.open += (wish - leaf.open).clamp(-dt * 1.8, dt * 1.8);
            let at = Self::place(door, leaf.open);
            leaf.parts
                .iter()
                .try_for_each(|id| world.set_lod_places(*id, &[at]))?;
            world.set_place(leaf.body, at)?;
            let through = leaf.open > 0.0;
            if leaf.seen_through != through {
                leaf.seen_through = through;
                world.set_doorway_open(ship, door.doorway, through)?;
            }
        }
        Ok(())
    }
}

/// Where a view stands and which way it looks (yaw, pitch).
fn view(name: &str) -> Option<(Vec3, f32, f32)> {
    let at = |x: f32, deck: usize, z: f32| Vec3::new(x, floor(deck), z);
    Some(match name {
        "corridor" => (at(LANE, 4, mid(20) + 1.0), 0.0, -2.0),
        "hall" => (at(-LANE + 1.5, 13, mid(47) - 2.6), 47.0, -13.0),
        "floor" => (at(4.6, 7, mid(46) - 2.0), -14.0, 15.0),
        "cabin" => (at(LANE + 2.6, 4, mid(22) - 2.0), 62.0, -6.0),
        "hold" => (at(LANE - 2.6, 4, mid(23) + 1.9), -118.0, -6.0),
        "stairs" => (at(-7.5, 4, mid(25) - 1.9), 62.0, 6.0),
        _ => return None,
    })
}

/// The walk of a tour: along the corridor, over a crossing, up a deck.
fn tour() -> Vec<Vec3> {
    let at = |x: f32, deck: usize, z: f32| Vec3::new(x, floor(deck), z);
    let (here, next) = (mid(25), mid(28));
    vec![
        at(LANE, 4, here - 1.5),
        at(-6.5, 4, here - 1.5),
        at(-6.5, 4, here + 1.5),
        at(-4.2, 4, here + 1.5),
        at(5.5, 5, here + 1.5),
        at(7.5, 5, here - 1.5),
        at(LANE, 5, here - 1.5),
        at(LANE, 5, next),
    ]
}

struct Game {
    ship: EntityId,
    kit: Kit,
    doors: Doors,
    player: EntityId,
    yaw: f32,
    pitch: f32,
    way: Vec<Vec3>,
    next: usize,
    rides: u64,
}

fn light(world: &mut World) -> EngineResult<()> {
    // Nothing of the sun gets in: only the lamps and what shines by itself.
    world.set_sun((0.3, 0.8, 0.2), 0.012);
    world.set_sun_color(Vec3::ZERO);
    world.set_sky(None);
    // A little dust in the air: a corridor's far end goes soft.
    world.set_haze(Some(Haze::new(rgb(92, 72, 50), 900.0)));
    let mut band = GalaxyGlow::new(5);
    band.pole = Vec3::new(0.3, 0.6, -0.7);
    let glow = SkyGlow::from_fn(256, |d| band.light(d) * 0.6)?;
    let stars = scattered_stars(8, 30_000, Some(&glow));
    world.set_space_sky(Some(SpaceSky::new(stars).glow(glow)))?;
    world.set_eye_adaptation(Some(EyeAdaptation::default()));
    world.set_weathering(Weathering::new(0.25, 0.8)?.edge_width(0.02)?);
    world.set_view_distance(900.0)
}

fn build(world: &mut World, still: Option<(Vec3, f32, f32)>) -> EngineResult<Game> {
    light(world)?;
    let kit = Kit::new(world, &SIZES)?;
    let Ship { plan, units, doors } = Ship::new();
    let (parts, units) = (kit.clone(), Arc::new(units));
    let settings = InteriorSettings::default()
        .ahead_m(36.0)
        .full_within_m(36.0)
        .solid_within_m(14.0);
    let room = move |room, detail| plan::furnish(&parts, &units, room, detail);
    let ship = world.spawn_interior(plan, room, settings)?;
    let (at, yaw, pitch) = still.unwrap_or((Vec3::new(LANE, floor(4), mid(23)), 0.0, 0.0));
    let player = world.spawn_pivot(Place::new(at.x, at.y + 0.02, at.z));
    world.add_character(player, Character::default())?;
    world.look_first_person(at + Vec3::Y * EYES, yaw, pitch);
    world.prepare_interior(ship, 60.0); // the rooms here first
    Ok(Game {
        ship,
        kit,
        doors: Doors {
            all: doors,
            near: HashMap::default(),
        },
        player,
        yaw,
        pitch,
        way: tour(),
        next: 0,
        rides: 0,
    })
}

fn main() -> EngineResult<()> {
    let still = view(&engine::env::text("SHIP_DECKS_VIEW").unwrap_or_default());
    let flies: f32 = engine::env::number("SHIP_DECKS_FLIES").unwrap_or(0.0);
    let touring = still.is_none()
        && (engine::env::flag("SHIP_DECKS_TOUR", false) || engine::env::verify_run());
    let mut game: Option<Game> = None;
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("ship decks", settings, move |world, frame| {
        if frame.first {
            game = Some(build(world, still)?);
        }
        let Some(g) = &mut game else { return Ok(()) };
        let input = &frame.input;
        if input.mouse_down(MouseButton::Right) {
            let (yaw, pitch) = input.look_delta(0.12);
            g.yaw += yaw;
            g.pitch = (g.pitch + pitch).clamp(-85.0, 85.0);
        }
        g.yaw += input.yaw_sign() * 90.0 * frame.dt;
        let feet = world.world_transform(g.player)?.w_axis.truncate();
        let mut go = input.move_dir_xz(g.yaw) * if input.down(Key::Shift) { 7.0 } else { 2.6 };
        if touring {
            if let Some(to) = g.way.get(g.next) {
                let way = Vec3::new(to.x - feet.x, 0.0, to.z - feet.z);
                if way.length() < 0.5 {
                    g.next += 1;
                }
                go = way.normalize_or_zero() * 7.0;
                let turn = engine::angle::turn_deg(g.yaw, go.x.atan2(go.z).to_degrees());
                g.yaw += turn * (frame.dt * 4.0).min(1.0);
            }
        }
        if flies > 0.0 {
            let (at, yaw, pitch) = still.unwrap_or_default();
            let ship = Place::new(frame.time * flies, 0.0, 0.0).with_yaw_deg(frame.time * 12.0);
            world.set_place(g.ship, ship)?;
            let eye = ship.to_matrix().transform_point3(at + Vec3::Y * EYES);
            world.look_first_person(eye, yaw + frame.time * 12.0, pitch);
            return Ok(());
        }
        world.walk(g.player, go)?;
        if input.pressed(Key::T) {
            // A lift: the rooms at the other end first, then the ride.
            g.rides += 1;
            let mut rng = engine::rng::SplitMix64::new(g.rides);
            let deck = rng.int(0, plan::DECKS as u32 - 1) as usize;
            let to = Vec3::new(
                LANE,
                floor(deck),
                mid(rng.int(0, plan::BAYS as u32 - 1) as usize),
            );
            world.look_first_person(to + Vec3::Y * EYES, g.yaw, g.pitch);
            world.prepare_interior(g.ship, 5.0);
            world.remove_character(g.player);
            world.set_place(g.player, Place::new(to.x, to.y + 0.02, to.z))?;
            world.add_character(g.player, Character::default())?;
        }
        let feet = world.world_transform(g.player)?.w_axis.truncate();
        world.look_first_person(feet + Vec3::Y * EYES, g.yaw, g.pitch);
        g.doors.step(world, g.ship, &g.kit, feet, frame.dt)?;

        let Some(s) = world.interior_state(g.ship) else {
            return Ok(());
        };
        world.check("nobody falls through a deck", feet.y > floor(0) - 0.5);
        world.check("every room could be made", s.problem.is_none());
        world.check("no hole in the picture", s.missing == 0);
        if touring && frame.time > 9.0 {
            world.check("the walk gets to the next deck", g.next >= 6);
        }
        world.report("rooms", s.rooms);
        world.report("rooms_seen", s.seen);
        world.report("rooms_full", s.full);
        world.report("rooms_far", s.far);
        world.report("feet", format!("{feet:.1}"));
        world.report("waypoint", g.next);
        let line = format!(
            "{} rooms, {} seen, {} in full and {} plain in memory, {:.0} FPS",
            s.rooms, s.seen, s.full, s.far, frame.fps
        );
        frame
            .ui
            .text_styled(Anchor::BottomLeft, line, 14.0, rgb(200, 196, 186));
        Ok(())
    })
}
