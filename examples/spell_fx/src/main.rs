//! Spell effects: volumetric fire, smoke, mist, glow and heat shimmer.
//!
//! A row of volumes on a dusk meadow: a fireball with soot and heat haze,
//! billowing smoke, shadow mist with violet filaments, holy glow and cold
//! vapour. `SPELL_FX_VIEW=row|fire|mist|glow|frost` picks the view.
use engine::prelude::*;

fn view() -> String {
    std::env::var("SPELL_FX_VIEW").unwrap_or_else(|_| "row".into())
}

#[derive(Default)]
struct Game {
    fire: Option<FxVolumeId>,
}

fn setup(world: &mut World) -> EngineResult<Game> {
    world.set_vsync(false);
    world.set_physical_sky(Some(PhysicalSky::at_hour(17.6)));
    let ground = world.spawn(Shape::box_at(
        (0.0, -0.1, 0.0),
        (60.0, 0.2, 60.0),
        rgb(74, 82, 52),
    )?);
    world.add_body(
        ground,
        Body::fixed().shape(BodyShape::Box(Vec3::new(30.0, 0.1, 30.0))),
    )?;
    for (i, x) in [-6.0f32, -3.0, 0.0, 3.0, 6.0].iter().enumerate() {
        // A stone post behind each effect, to see light and haze against.
        let post = world.spawn(Shape::box_at(
            (0.0, 1.0, 0.0),
            (0.5, 2.0, 0.5),
            rgb(118, 112, 104),
        )?);
        world.set_place(post, Place::new(*x, 0.0, 1.8).with_yaw_deg(i as f32 * 17.0))?;
    }
    let mut game = Game::default();
    let fx = world.fx_volumes_mut();
    game.fire = Some(fx.spawn(FxVolume::fire((-6.0, 1.3, 0.0), 0.5))?);
    fx.spawn(FxVolume::smoke((-6.0, 2.3, 0.0), 0.7, rgb(42, 38, 36)).seed(3))?;
    fx.spawn(FxVolume::shimmer((-6.0, 2.0, 0.0), 0.7, 1.0).capsule(Vec3::Y, 1.0))?;
    fx.spawn(FxVolume::smoke((-3.0, 1.2, 0.0), 0.9, rgb(150, 146, 140)).seed(5))?;
    fx.spawn(FxVolume::mist((0.0, 1.0, 0.0), 0.8, rgb(111, 60, 196)).capsule(Vec3::Y, 0.8).seed(7))?;
    fx.spawn(FxVolume::glow((3.0, 1.2, 0.0), 0.7, rgb(255, 196, 110)).capsule(Vec3::Y, 1.0).seed(9))?;
    fx.spawn(FxVolume::frost((6.0, 1.0, 0.0), 0.8).seed(11))?;
    world.add_lamp(Lamp::point((-6.0, 1.3, -0.3), rgb(255, 150, 60), 6.0, 6.0))?;
    world.add_lamp(Lamp::point((3.0, 1.2, -0.3), rgb(255, 200, 120), 2.0, 4.0))?;
    Ok(game)
}

fn main() -> EngineResult<()> {
    let mut game = Game::default();
    let view = view();
    let settings = Settings::default().window(1600, 900);
    Engine::run_with_settings("spell_fx", settings, move |world, frame| {
        if frame.first {
            game = setup(world)?;
        }
        let (target, distance, yaw, pitch) = match view.as_str() {
            "fire" => (Vec3::new(-6.0, 1.5, 0.0), 3.5, -90.0, 6.0),
            "mist" => (Vec3::new(0.0, 1.2, 0.0), 3.5, -90.0, 6.0),
            "glow" => (Vec3::new(3.0, 1.3, 0.0), 3.5, -90.0, 6.0),
            "frost" => (Vec3::new(6.0, 1.1, 0.0), 3.5, -90.0, 6.0),
            _ => (Vec3::new(0.0, 1.2, 0.0), 13.0, -90.0, 10.0),
        };
        world.look_orbit(target, distance, yaw, pitch);
        if let Some(fire) = game.fire {
            world.check("the fireball exists", world.fx_volumes().get(fire).is_some());
        }
        world.report("fx_volumes", world.fx_volumes().len());
        Ok(())
    })
}
