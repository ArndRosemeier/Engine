//! Sun shadows near and far: contact shadows under small things, towers and
//! an aqueduct casting a kilometre away.
//!
//! Three near cascades cover the first 120 m; a fourth, far one holds what
//! stands taller than the land (towers, an aqueduct, big trees) out to
//! `ShadowSettings::far_end_m` (1.5 km at `Quality::High`). Contact shadows
//! come with ambient occlusion: a short march toward the sun through the
//! depth buffer finds the small casters the maps are too coarse for (stones
//! on the ground, pickets, the gap under a bench).
//!
//! `SHADOWS_VIEW=far` (default) looks out over the towers; `near` looks down
//! at stones and a fence; `giant` follows a man of four metres who strides
//! away from the sun, and `lamplit` a runner between lamps at night: a
//! shadow map is kept for a few frames, and neither may flicker in the old
//! shadow of its own (compare with `ENGINE_SHADOW_REFRESH=1`).
//! `SHADOWS_HOUR` sets the time of day (17 by default). Compare with `ENGINE_FAR_SHADOWS=0`, `ENGINE_CONTACT_SHADOWS=0`
//! and `ENGINE_SHADOW_MAP=1024`.
use engine::prelude::*;

fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// A box standing on the ground: `at` is the middle of its foot.
fn block(world: &mut World, at: Vec3, size: Vec3, color: Color) -> EngineResult<EntityId> {
    let id = world.spawn(Shape::box_at((0.0, size.y * 0.5, 0.0), size, color)?);
    world.set_place(id, Place::new(at.x, at.y, at.z))?;
    Ok(id)
}

fn build(world: &mut World) -> EngineResult<()> {
    let stone = rgb(176, 168, 150);
    // The plain: wide and pale, so every shadow on it shows.
    let ground = world.spawn(Shape::box_at(
        (0.0, -0.5, -900.0),
        (4000.0, 1.0, 4000.0),
        rgb(150, 156, 128),
    )?);
    world.add_body(ground, Body::fixed())?;

    // Towers at 150 m to 1.2 km: past the near cascades (120 m) only the
    // far one gives them shadows.
    for (x, z, h) in [
        (-40.0, -150.0, 30.0),
        (-80.0, -420.0, 40.0),
        (-130.0, -800.0, 45.0),
        (-200.0, -1200.0, 50.0),
    ] {
        block(world, Vec3::new(x, 0.0, z), Vec3::new(9.0, h, 9.0), stone)?;
        block(world, Vec3::new(x, h, z), Vec3::new(11.0, 1.5, 11.0), stone)?;
    }
    // An aqueduct running away from the eye: piers and a channel on top,
    // whose shadow is a row of light and dark on the plain.
    let (ax, top) = (-60.0, 18.0);
    let mut z = -180.0;
    while z > -560.0 {
        block(
            world,
            Vec3::new(ax, 0.0, z),
            Vec3::new(3.0, top, 3.0),
            stone,
        )?;
        z -= 12.0;
    }
    block(
        world,
        Vec3::new(ax, top, -370.0),
        Vec3::new(4.0, 2.5, 384.0),
        stone,
    )?;

    // Close by: stones on the ground, a picket fence and a bench, smaller
    // than one texel of the middle cascade.
    let pebble = rgb(120, 112, 100);
    for (i, (x, z, r)) in [
        (0.0, -4.5, 0.22),
        (0.5, -4.2, 0.1),
        (-0.4, -4.0, 0.07),
        (0.25, -5.1, 0.14),
        (-0.6, -4.8, 0.05),
        (0.8, -4.9, 0.06),
    ]
    .into_iter()
    .enumerate()
    {
        let s = world.spawn(Shape::ball((0.0, 0.0, 0.0), r, pebble)?);
        // Sunk a third, as stones lie.
        world.set_place(s, Place::new(x, r * 0.6, z).with_yaw_deg(i as f32 * 40.0))?;
    }
    for k in 0..12 {
        let x = -1.6 + k as f32 * 0.14;
        block(
            world,
            Vec3::new(x, 0.0, -6.2),
            Vec3::new(0.05, 0.8, 0.05),
            rgb(140, 110, 80),
        )?;
    }
    block(
        world,
        Vec3::new(-0.85, 0.7, -6.2),
        Vec3::new(1.7, 0.06, 0.04),
        rgb(140, 110, 80),
    )?;
    // A bench: a seat on two legs, a hand's breadth of shade under it.
    block(
        world,
        Vec3::new(1.6, 0.42, -5.5),
        Vec3::new(1.4, 0.06, 0.4),
        rgb(130, 100, 70),
    )?;
    for dx in [-0.6, 0.6] {
        block(
            world,
            Vec3::new(1.6 + dx, 0.0, -5.5),
            Vec3::new(0.08, 0.42, 0.34),
            rgb(110, 85, 60),
        )?;
    }
    Ok(())
}

/// Someone who moves on and on in one direction: over the ground at `speed`
/// (m/s), `scale` times a man's size.
struct Strider {
    body: EntityId,
    speed: f32,
    scale: f32,
}

impl Strider {
    fn new(world: &mut World, speed: f32, scale: f32) -> EngineResult<Self> {
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        let model = AnimatedModel::load_with(
            format!("{examples}/model_viewer/assets/character.glb"),
            examples,
            &EngineLimits::default(),
        )?;
        let body = world.spawn_animated_shared(std::sync::Arc::new(model), Place::default())?;
        world.set_anim_graph(
            body,
            AnimGraph::new("jog")
                .state(AnimState::looped("jog", "jog").match_speed("speed", 3.2 * scale)),
        )?;
        world.set_anim_value(body, "speed", speed)?;
        Ok(Self { body, speed, scale })
    }

    /// Moves on along `way` and is seen from `back` metres behind.
    fn step(&self, world: &mut World, time: f32, way: Vec3, back: f32) -> EngineResult<()> {
        let at = way * (self.speed * time);
        let yaw = way.x.atan2(way.z).to_degrees();
        world.set_place(
            self.body,
            Place::new(at.x, 0.0, at.z)
                .with_yaw_deg(yaw)
                .with_scale(self.scale),
        )?;
        let eye = at - way * back + Vec3::Y * (1.1 * self.scale);
        world.look_first_person(eye, yaw, 0.0);
        Ok(())
    }
}

fn main() -> EngineResult<()> {
    let view = setting("SHADOWS_VIEW").unwrap_or_default();
    let near = view == "near";
    let lamplit = view == "lamplit";
    let walker = lamplit || view == "giant";
    let hour = setting("SHADOWS_HOUR")
        .and_then(|h| h.parse::<f32>().ok())
        .unwrap_or(if lamplit { 23.5 } else { 17.0 });
    let mut strider = None;
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("shadows", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(hour)));
            world.set_view_distance(3000.0)?;
            if walker {
                let ground =
                    Shape::box_at((0.0, -0.5, 0.0), (900.0, 1.0, 900.0), rgb(150, 156, 128))?;
                world.spawn(ground);
                strider = Some(if lamplit {
                    Strider::new(world, 5.0, 1.0)?
                } else {
                    // As far a frame as 5 m/s at 30 frames a second.
                    Strider::new(world, 10.0, 2.3)?
                });
            } else {
                build(world)?;
            }
            for k in 0..8 {
                if lamplit {
                    let at = Vec3::new(-2.5, 2.6, k as f32 * 7.0 - 7.0);
                    world.add_lamp(Lamp::street_lamp(at))?;
                }
            }
        }
        if let Some(strider) = &strider {
            // Away from the sun, so the eye behind sees the lit back.
            let sun = world.light().direction;
            let way = if lamplit {
                Vec3::Z
            } else {
                -Vec3::new(sun.x, 0.0, sun.z).normalize()
            };
            strider.step(world, frame.time, way, if lamplit { 5.0 } else { 18.0 })?;
            return Ok(());
        }
        let (eye, yaw, pitch) = if near {
            (Vec3::new(0.3, 1.3, -2.6), 180.0, -24.0)
        } else {
            (Vec3::new(90.0, 45.0, 60.0), 200.0, -9.0)
        };
        world.look_first_person(eye, yaw, pitch);
        let shadows = world.shadows();
        world.check("sun shadows are on", shadows.is_some());
        world.report("far cascade m", shadows.map_or(0.0, |s| s.far_reach()));
        Ok(())
    })
}
