//! A ship six kilometres long loaded in pieces (`World::spawn_in_pieces`,
//! `PieceSource`): from a splinter of light 40 km off down to vents and lit
//! windows under one's feet, with nothing missing on the way.
//!
//! It flies the approach by itself. WASD takes over (mouse with the right
//! button, Q and E roll, Space and C), Shift is fast.
//!
//! `LONG_SHIP_VIEW=<name>` looks from a fixed place: `flank`, `deck`,
//! `whole`, `far` or `stern`. `LONG_SHIP_AT=<seconds>` starts that far into
//! the approach.
mod hull;

use engine::glam::Vec3;
use engine::prelude::*;
use engine::rng::smoothstep;
use hull::{LongShip, HALF_LONG};

/// Seconds the approach takes.
const APPROACH_S: f32 = 24.0;

fn space() -> EngineResult<SpaceSky> {
    let mut band = GalaxyGlow::new(23);
    band.pole = Vec3::new(0.2, 0.75, -0.6);
    band.centre = Vec3::new(-0.8, 0.4, 0.3);
    let glow = SkyGlow::from_fn(384, |d| band.light(d) * 0.35)?;
    let stars = scattered_stars(31, 40_000, Some(&glow));
    Ok(SpaceSky::new(stars)
        .glow(glow)
        .sun(SkySun::new((0.78, 0.30, 0.42), 5500.0)))
}

/// Where the eye is `t` seconds into the approach, and what it looks at:
/// from 40 km off, along the flank, to a man's height over a roof.
fn approach(ship: &LongShip, t: f32) -> (Vec3, Vec3) {
    let s = (t / APPROACH_S).clamp(0.0, 1.0);
    let land = Vec3::new(92.0, 0.0, -1180.0);
    let floor = land + Vec3::Y * (ship.roof(land.x, land.z) + 9.0);
    let from = Vec3::new(0.80, 0.42, -0.42).normalize();
    // The way left shrinks by the same share every second.
    let far = 40_000.0 * (2.0f32 / 40_000.0).powf(smoothstep(0.0, 1.0, s));
    let eye = floor + from * far;
    let ahead = floor + Vec3::new(-60.0, -6.0, 420.0);
    let near = smoothstep(4_000.0, 200.0, far);
    (eye, (floor * 0.2).lerp(ahead, near))
}

fn view(name: &str, ship: &LongShip) -> Option<(Vec3, Vec3)> {
    let on = |x: f32, z: f32, up: f32| Vec3::new(x, ship.roof(x, z) + up, z);
    Some(match name {
        "flank" => (
            Vec3::new(330.0, 300.0, -1700.0),
            Vec3::new(60.0, 60.0, -700.0),
        ),
        "deck" => (on(92.0, -1180.0, 11.0), on(40.0, -1080.0, 14.0)),
        "whole" => (
            Vec3::new(4200.0, 2300.0, -5200.0),
            Vec3::new(0.0, 0.0, -400.0),
        ),
        "far" => (Vec3::new(26_000.0, 11_000.0, -21_000.0), Vec3::ZERO),
        "stern" => (
            Vec3::new(520.0, 330.0, -HALF_LONG - 760.0),
            Vec3::new(0.0, 20.0, -HALF_LONG),
        ),
        _ => return None,
    })
}

/// A view along `way`.
fn towards(way: Vec3) -> FreeLook {
    let w = way.normalize_or(Vec3::Z);
    FreeLook::new(w.x.atan2(w.z).to_degrees(), w.y.asin().to_degrees())
}

/// The drives at the stern, as large as houses.
fn drives(world: &mut World, ship: EntityId) -> EngineResult<()> {
    for (i, (x, y)) in [(-110.0, 0.0), (0.0, 0.0), (110.0, 0.0)]
        .into_iter()
        .enumerate()
    {
        let mouth = Vec3::new(x, y, -HALF_LONG - 2.0);
        let jet = Plume::drive(mouth, Vec3::NEG_Z, 34.0)
            .length(1500.0)
            .seed(i as u32);
        world.plumes_mut().spawn_on(ship, jet)?;
    }
    Ok(())
}

fn main() -> EngineResult<()> {
    let name = std::env::var("LONG_SHIP_VIEW").unwrap_or_default();
    let number = |name: &str| std::env::var(name).ok()?.parse::<f32>().ok();
    let skip = number("LONG_SHIP_AT").unwrap_or(0.0);
    // One to look things up in, one for the pieces: both from the same seed.
    let plan = LongShip::new(4);
    let mut ship = None;
    let mut look: Option<(FreeLook, Vec3)> = None;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("long ship", settings, move |world, frame| {
        if frame.first {
            world.set_sky(None);
            world.set_haze(None);
            world.set_space_sky(Some(space()?))?;
            world.set_ambient_occlusion(Some(AmbientOcclusion::default()));
            world.set_weathering(Weathering::new(0.8, 0.9)?.edge_width(0.06)?);
            world.set_view_distance(80_000.0)?;
        }
        let (eye, at) = view(&name, &plan).unwrap_or_else(|| approach(&plan, frame.time + skip));
        if look.is_none() && frame.input.move_xz() != engine::glam::Vec2::ZERO {
            look = Some((towards(at - eye), eye));
        }
        if let Some((free, eye)) = &mut look {
            if frame.input.mouse_down(MouseButton::Right) {
                let (yaw, pitch) = frame.input.look_delta(0.12);
                free.turn(yaw, pitch, 0.0);
            }
            free.turn(0.0, 0.0, frame.input.yaw_sign() * 60.0 * frame.dt);
            let rise = frame.input.axis(Key::C, Key::Space);
            let fast = if frame.input.down(Key::Shift) {
                400.0
            } else {
                30.0
            };
            *eye += free.direction(frame.input.move_xz(), rise) * fast * frame.dt;
            world.look_at_up(*eye, *eye + free.forward(), free.up());
        } else {
            world.look_at_up(eye, at, Vec3::Y);
        }
        if frame.first {
            let settings = PieceSettings::default().solid_within_m(60.0);
            let id = world.spawn_in_pieces(LongShip::new(4), settings)?;
            drives(world, id)?;
            world.prepare_pieces(id, 60.0);
            ship = Some(id);
        }
        let Some(state) = ship.and_then(|id| world.pieces_state(id)) else {
            return Ok(());
        };
        world.check("something of the ship is always there", state.shown > 0);
        world.check("every piece could be made", state.problem.is_none());
        world.report("pieces_shown", state.shown);
        world.report("pieces_loaded", state.loaded);
        world.report("pieces_waiting", state.waiting);
        let line = format!(
            "{} pieces drawn, {} on their way, the finest of level {}",
            state.shown,
            state.waiting,
            state.finest.unwrap_or(0)
        );
        let grey = rgb(190, 196, 206);
        frame.ui.text_styled(Anchor::BottomLeft, line, 14.0, grey);
        Ok(())
    })
}
