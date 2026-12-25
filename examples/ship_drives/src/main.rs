//! Exhaust plumes (`Plume`, `World::plumes_mut`): a ship's drives with
//! shock diamonds, the side thrusters that turn it, the same ship as a
//! spark far off, and a rocket climbing through air.
//!
//! Keys 1 to 4 choose the view, `SHIP_DRIVES_VIEW=<name>` starts there:
//!
//! 1. `stern`: close behind four drives; Up and Down set the throttle
//! 2. `far`: the ship flies off until only its drives can be seen
//! 3. `rocket`: a rocket leaves the ground by day
//! 4. `chase`: from right behind, looking up the jets
//!
//! `SHIP_DRIVES_THROTTLE=<0 to 1>` holds the throttle and
//! `SHIP_DRIVES_AT=<seconds>` starts that far in, for a picture.
// The hull of the zero_g example, which also uses the rest of it.
#[path = "../../zero_g/src/hull.rs"]
#[allow(dead_code)]
mod hull;
mod stern;

use engine::glam::Vec3;
use engine::prelude::*;
use engine::rng::smoothstep;

const VIEWS: [&str; 4] = ["stern", "far", "rocket", "chase"];
const BAYS: usize = 7;
/// Seconds until the ship is as far off as it gets.
const LEAVING_S: f32 = 14.0;

/// What moves or burns.
struct Scene {
    ship: EntityId,
    drives: Vec<PlumeId>,
    thrusters: Vec<PlumeId>,
    /// The dust a rocket raises from the ground.
    rocket: Option<EmitterId>,
}

fn space() -> EngineResult<SpaceSky> {
    let mut band = GalaxyGlow::new(41);
    band.pole = Vec3::new(0.3, 0.9, 0.35);
    band.centre = Vec3::new(0.9, 0.1, 0.4);
    let glow = SkyGlow::from_fn(384, |d| band.light(d) * 0.3)?;
    let stars = scattered_stars(5, 40_000, Some(&glow));
    Ok(SpaceSky::new(stars)
        .glow(glow)
        .sun(SkySun::new((-0.75, 0.55, 0.55), 5600.0)))
}

/// The ship and a jet at every nozzle, all riding on one pivot. Its bow
/// points to +z.
fn ship(world: &mut World) -> EngineResult<Scene> {
    let ship = world.spawn_pivot(Place::new(0.0, 0.0, 0.0));
    let made = stern::build(BAYS)?;
    for mesh in made.meshes {
        let id = world.spawn(mesh);
        world.attach(id, ship, Place::new(0.0, 0.0, 0.0))?;
    }
    let mut drives = Vec::new();
    for (i, mouth) in made.mouths.iter().enumerate() {
        let jet = Plume::drive(*mouth, Vec3::NEG_Z, stern::MOUTH).seed(i as u32);
        drives.push(world.plumes_mut().spawn_on(ship, jet)?);
    }
    let mut thrusters = Vec::new();
    for (i, (at, way)) in made.thrusters.into_iter().enumerate() {
        let jet = Plume::thruster(at, way, 0.24).seed(i as u32 + 9);
        thrusters.push(world.plumes_mut().spawn_on(ship, jet)?);
    }
    Ok(Scene {
        ship,
        drives,
        thrusters,
        rocket: None,
    })
}

/// A rocket on a bare plain by day.
fn rocket(world: &mut World) -> EngineResult<Scene> {
    world.set_physical_sky(Some(PhysicalSky::at_hour(17.6)));
    world.set_atmosphere(Some(Atmosphere::earth().haze(4.0)))?;
    let mut plain = Mesh::box_at((0.0, -0.5, 0.0), (6000.0, 1.0, 6000.0), rgb(196, 176, 150))?;
    texture_layer(GroundLayer::Dirt).apply_scaled(&mut plain, 6.0)?;
    world.spawn(plain);
    let rocket = world.spawn_pivot(Place::new(0.0, 0.0, 0.0));
    for mesh in stern::rocket()? {
        let id = world.spawn(mesh);
        world.attach(id, rocket, Place::new(0.0, 0.0, 0.0))?;
    }
    let jet = Plume::rocket(Vec3::ZERO, Vec3::NEG_Y, stern::ROCKET_MOUTH).shadows(true);
    let jet = world.plumes_mut().spawn_on(rocket, jet)?;
    let dust = ParticleEmitter::smoke(Vec3::Y, 9.0);
    let dust = world.particles_mut().start(dust)?;
    Ok(Scene {
        ship: rocket,
        drives: vec![jet],
        thrusters: Vec::new(),
        rocket: Some(dust),
    })
}

/// Empty space with no air in it, and light from the sun and the stars.
fn emptiness(world: &mut World) -> EngineResult<()> {
    world.set_sky(None);
    world.set_haze(None);
    world.set_view_distance(90_000.0)?;
    world.set_space_sky(Some(space()?))?;
    world.set_ambient_occlusion(Some(AmbientOcclusion::default()));
    world.set_weathering(Weathering::new(0.9, 0.9)?.edge_width(0.05)?);
    Ok(())
}

fn main() -> EngineResult<()> {
    let start = std::env::var("SHIP_DRIVES_VIEW").unwrap_or_default();
    let number = |name: &str| std::env::var(name).ok()?.parse::<f32>().ok();
    let held = number("SHIP_DRIVES_THROTTLE");
    let mut skip = number("SHIP_DRIVES_AT").unwrap_or(0.0);
    let mut view = VIEWS.iter().position(|v| *v == start).unwrap_or(0);
    let mut hand: f32 = 1.0;
    let mut scene: Option<Scene> = None;
    let mut began = 0.0;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("ship drives", settings, move |world, frame| {
        for (i, key) in [Key::Digit1, Key::Digit2, Key::Digit3, Key::Digit4]
            .into_iter()
            .enumerate()
        {
            if frame.input.pressed(key) {
                view = i;
                skip = 0.0;
                scene = None;
            }
        }
        if scene.is_none() {
            world.reset();
            scene = Some(if VIEWS[view] == "rocket" {
                rocket(world)?
            } else {
                emptiness(world)?;
                ship(world)?
            });
            began = frame.time;
        }
        let Some(s) = &scene else { return Ok(()) };
        let t = frame.time - began + skip;
        hand = (hand + frame.input.axis(Key::Down, Key::Up) * frame.dt * 0.6).clamp(0.0, 1.0);
        let burn = held.unwrap_or(hand * smoothstep(0.2, 2.0, t));
        for id in &s.drives {
            if let Some(p) = world.plumes_mut().get_mut(*id) {
                p.throttle = burn;
            }
        }
        // The thrusters fire in turns, as if to hold the ship's course.
        for (i, id) in s.thrusters.iter().enumerate() {
            if let Some(p) = world.plumes_mut().get_mut(*id) {
                let beat = (t * 0.7 + (i / 2) as f32 * 0.5).fract();
                p.throttle = smoothstep(0.45, 0.5, beat) * smoothstep(1.0, 0.92, beat);
                if held.is_some() {
                    p.throttle = 1.0;
                }
            }
        }
        let back = Vec3::new(0.0, 0.0, -hull::length(BAYS) * 0.5);
        match VIEWS[view] {
            "stern" => {
                let eye = back + Vec3::new(-19.0, 6.5, -24.0);
                let at = back + Vec3::new(-1.5, 0.4, -9.0);
                world.look_at_up(eye, at, Vec3::Y);
            }
            "chase" => {
                let eye = back + Vec3::new(3.0, 16.0, -62.0);
                world.look_at_up(eye, back + Vec3::Y * 3.0, Vec3::Y);
            }
            "far" => {
                let gone = (t / LEAVING_S).min(1.0);
                let away = 90.0 * 700.0f32.powf(gone);
                let way = Vec3::new(0.55, 0.12, 1.0).normalize() * away;
                world.set_place(s.ship, Place::new(way.x, way.y, way.z).with_yaw_deg(-24.0))?;
                world.look_at_up(Vec3::ZERO, way, Vec3::Y);
                world.report("metres_off", away);
            }
            _ => {
                let up = 3.0 + 5.0 * (t - 1.5).max(0.0).powi(2);
                world.set_place(s.ship, Place::new(0.0, up, 0.0))?;
                let eye = Vec3::new(-46.0, 3.0, -62.0);
                world.look_at_up(eye, Vec3::Y * (up * 0.75 + 6.0), Vec3::Y);
                if let Some(dust) = s.rocket.filter(|_| up > 60.0) {
                    world.particles_mut().stop(dust).ok();
                }
            }
        }
        frame.ui.text_styled(
            Anchor::BottomLeft,
            format!("throttle {:.0} %", burn * 100.0),
            15.0,
            rgb(190, 200, 220),
        );
        world.check(
            "every jet is lit",
            world.plumes().len() == s.drives.len() + s.thrusters.len(),
        );
        Ok(())
    })
}
