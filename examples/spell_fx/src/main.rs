//! Spell effects: volumetric fire, smoke, mist, glow and heat shimmer.
//!
//! A caster on a meadow at dusk throws a spell at a deer every few
//! seconds. Each spell is a JSON file in `fx/` ([`Fx`]): its cast in the
//! hand, the flight, the impact and what stays on the target, with light
//! and sound. Edit a file and restart to see the change.
//!
//! - 1 to 9: pick a spell (the list prints at start), Space: cast now.
//! - P: power ×2 (up to 8), O: power ÷2.
//!
//! `SPELL_FX=fire_bolt` picks the spell, `SPELL_FX_POWER=2` its power,
//! `SPELL_FX_VIEW=caster|side|target` the camera, `SPELL_FX_ROW=1` shows
//! the plain volume looks side by side instead.
use engine::prelude::*;
use std::path::Path;
use std::sync::Arc;

const CHARACTER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../model_viewer/assets/character.glb"
);
const DEER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../animated_animal/assets/deer.gltf"
);
/// Seconds between casts in the demo loop.
const EVERY: f32 = 4.0;

fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// The spells in `fx/`, sorted by name.
fn spell_files() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir("fx")
        .map(|d| {
            d.filter_map(|e| e.ok())
                .filter_map(|e| {
                    let p = e.path();
                    if p.extension()? != "json" {
                        return None;
                    }
                    p.file_stem()?.to_str().map(String::from)
                })
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

struct Scene {
    caster: EntityId,
    target: EntityId,
    ground: HeightField,
}

fn populate(world: &mut World, ground: &HeightField, clearing: Vec3) -> EngineResult<()> {
    let dry = |x: f32, z: f32| {
        Vec3::new(x - clearing.x, 0.0, z - clearing.z).length() > 22.0 && !ground.sample(x, z).water
    };
    let height = |x: f32, z: f32| ground.height_at(x, z) - 0.15;
    let trees = Scatter::new(1)
        .disc(clearing.x, clearing.z, 160.0)
        .spacing(10.0)
        .density(0.5)
        .scale_range(0.8, 1.15)
        .on_ground(height)
        .only_where(dry)
        .places()?;
    let kinds = [TreeSpecies::Pine, TreeSpecies::Oak, TreeSpecies::Birch];
    let models = build_all(&[0usize, 1, 2], |&k| tree_model(kinds[k], k as u32))?;
    for (tree, places) in models.iter().zip(Scatter::split(&trees, 3, 1)) {
        world.spawn_lod_at(tree.lod_levels(), &places)?;
    }
    let rocks = Scatter::new(3)
        .disc(clearing.x, clearing.z, 120.0)
        .spacing(9.0)
        .density(0.4)
        .scale_range(0.4, 1.6)
        .on_ground(|x, z| ground.height_at(x, z) - 0.3)
        .only_where(|x, z| !ground.sample(x, z).water)
        .places()?;
    let models = build_all(&[0usize, 1, 2], |&k| {
        rock_model(RockShape::ALL[k], k as u32)
    })?;
    for (rock, places) in models.iter().zip(Scatter::split(&rocks, 3, 3)) {
        world.spawn_lod_at(rock.lod_levels_scaled(1.6), &places)?;
    }
    Ok(())
}

fn setup(world: &mut World) -> EngineResult<Scene> {
    world.set_vsync(false);
    let hour = setting("ENGINE_SKY_HOUR")
        .and_then(|h| h.parse::<f32>().ok())
        .unwrap_or(17.4);
    world.set_physical_sky(Some(PhysicalSky::at_hour(hour)));
    let rules = demo_terrain_rules();
    let ground = HeightField::new(rules.clone());
    let clearing = Vec3::new(-30.0, 0.0, -60.0);
    world.set_proc_terrain(
        ProcTerrain::gpu_clipmap(rules, ClipmapConfig::default()).with_focus(clearing),
    );
    populate(world, &ground, clearing)?;
    let at = |x: f32, z: f32| Vec3::new(x, ground.height_at(x, z), z);
    let caster_at = at(clearing.x, clearing.z);
    let target_at = at(clearing.x, clearing.z + 11.0);
    // The models live in other examples: allow loads from the examples folder.
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let limits = EngineLimits::default();
    let human = Arc::new(AnimatedModel::load_with(CHARACTER, &examples, &limits)?);
    let caster =
        world.spawn_animated_shared(human, Place::new(caster_at.x, caster_at.y, caster_at.z))?;
    world.play_animation(caster, "idle")?;
    let deer = AnimatedModel::load_with(DEER, &examples, &limits)?;
    let target = world.spawn_animated(
        deer,
        Place::new(target_at.x, target_at.y, target_at.z)
            .with_yaw_deg(180.0)
            .with_scale(0.55),
    )?;
    world.play_animation(target, "Idle")?;
    Ok(Scene {
        caster,
        target,
        ground,
    })
}

/// A still bolt to look at closely (`SPELL_FX_LAB=1`): head, flame trail,
/// soot trail, haze, as the fire bolt's flight builds them.
fn setup_lab(world: &mut World, at: Vec3) -> EngineResult<()> {
    let p = at + Vec3::new(0.0, 1.4, 4.0);
    let fwd = Vec3::X;
    let back = -fwd;
    let fx = world.fx_volumes_mut();
    fx.spawn(
        FxVolume::smoke(p + back * 1.8 + Vec3::Y * 0.25, 0.14, rgb(60, 56, 54))
            .capsule(fwd, 2.8)
            .taper(2.4)
            .density(0.35)
            .flow(back * 0.8 + Vec3::Y * 1.2)
            .detail(3.5)
            .turbulence(1.0)
            .erosion(0.9),
    )?;
    fx.spawn(
        FxVolume::fire(p + back * 0.8, 0.2)
            .capsule(fwd, 1.6)
            .taper(0.15)
            .heat(4.0)
            .flow(back * 5.0 + Vec3::Y * 0.5)
            .detail(3.5)
            .turbulence(1.3)
            .erosion(0.65),
    )?;
    // The head: a white-hot core in a rolling orange envelope.
    fx.spawn(
        FxVolume::fire(p + back * 0.05, 0.32)
            .heat(3.0)
            .flow(back * 2.5 + Vec3::Y * 0.8)
            .detail(3.5)
            .turbulence(1.4)
            .erosion(0.6)
            .seed(7),
    )?;
    fx.spawn(
        FxVolume::fire(p, 0.15)
            .heat(6.0)
            .flow(back * 1.5 + Vec3::Y * 0.4)
            .detail(3.0)
            .turbulence(0.9)
            .erosion(0.3),
    )?;
    let ring = shapes::polygon(p + Vec3::new(0.0, 0.6, 0.0), Vec3::Y, 0.4, 7, 0.0);
    world.fx_lines_mut().spawn(
        FxLine::closed(ring, rgb(255, 220, 150))
            .width(0.01)
            .glow(6.0),
    )?;
    if setting("SPELL_FX_LAB_DARK").is_none() {
        world.add_lamp(Lamp::point(p, rgb(255, 138, 60), 7.0, 7.0))?;
    }
    Ok(())
}

/// The plain looks side by side (`SPELL_FX_ROW=1`).
fn setup_row(world: &mut World, at: Vec3) -> EngineResult<()> {
    let fx = world.fx_volumes_mut();
    let p = |x: f32, y: f32| at + Vec3::new(x, y, 5.0);
    fx.spawn(FxVolume::fire(p(-6.0, 1.3), 0.5))?;
    fx.spawn(FxVolume::smoke(p(-6.0, 2.3), 0.7, rgb(42, 38, 36)).seed(3))?;
    fx.spawn(FxVolume::shimmer(p(-6.0, 2.0), 0.7, 1.0).capsule(Vec3::Y, 1.0))?;
    fx.spawn(FxVolume::smoke(p(-3.0, 1.2), 0.9, rgb(150, 146, 140)).seed(5))?;
    fx.spawn(
        FxVolume::mist(p(0.0, 1.0), 0.8, rgb(111, 60, 196))
            .capsule(Vec3::Y, 0.8)
            .seed(7),
    )?;
    fx.spawn(
        FxVolume::glow(p(3.0, 1.2), 0.7, rgb(255, 196, 110))
            .capsule(Vec3::Y, 1.0)
            .seed(9),
    )?;
    fx.spawn(FxVolume::frost(p(6.0, 1.0), 0.8).seed(11))?;
    Ok(())
}

fn main() -> EngineResult<()> {
    let names = spell_files();
    eprintln!("spells: {}", names.join(", "));
    let mut pick = setting("SPELL_FX")
        .and_then(|n| names.iter().position(|m| *m == n))
        .unwrap_or(0);
    let mut power: f32 = setting("SPELL_FX_POWER")
        .and_then(|p| p.parse().ok())
        .unwrap_or(1.0);
    let view = setting("SPELL_FX_VIEW").unwrap_or_else(|| "caster".into());
    let row = setting("SPELL_FX_ROW").is_some();
    let lab = setting("SPELL_FX_LAB").is_some();
    // A look growing on the deer alone (`SPELL_FX_BODY=frost|char|veins|holy|glow|veil|ghost`).
    let body_look = setting("SPELL_FX_BODY");
    let mut body_id: Option<BodyFxId> = None;
    let mut spells: Vec<Fx> = Vec::new();
    let mut scene: Option<Scene> = None;
    let mut next_cast = 0.5;
    let mut casts = 0u32;
    let keys = [
        Key::Digit1,
        Key::Digit2,
        Key::Digit3,
        Key::Digit4,
        Key::Digit5,
        Key::Digit6,
        Key::Digit7,
        Key::Digit8,
        Key::Digit9,
    ];
    let settings = Settings::default().window(1600, 900);
    Engine::run_with_settings("spell_fx", settings, move |world, frame| {
        if frame.first {
            for n in &names {
                spells.push(Fx::load(Path::new("fx").join(format!("{n}.json")))?);
            }
            let s = setup(world)?;
            let at = world.world_transform(s.caster)?.w_axis.truncate();
            if row {
                setup_row(world, at)?;
            }
            if lab {
                setup_lab(world, at)?;
            }
            if let Some(look) = body_look.as_deref() {
                let fx = match look {
                    "char" => BodyFx::char(s.target),
                    "veins" => BodyFx::veins(s.target, rgb(150, 70, 255)),
                    "holy" => BodyFx::holy(s.target),
                    "glow" => BodyFx::glow(s.target, rgb(120, 200, 255)),
                    "veil" => BodyFx::veil(s.target),
                    "ghost" => BodyFx::ghost(s.target, rgb(165, 200, 215)),
                    _ => BodyFx::frost(s.target),
                };
                body_id = Some(world.body_fx_mut().spawn(fx.amount(0.0))?);
            }
            scene = Some(s);
        }
        let Some(s) = scene.as_ref() else {
            return Ok(());
        };
        for (i, key) in keys.iter().enumerate() {
            if frame.input.pressed(*key) && i < spells.len() {
                pick = i;
                next_cast = frame.time;
            }
        }
        if frame.input.pressed(Key::P) {
            power = (power * 2.0).min(8.0);
        }
        if frame.input.pressed(Key::O) {
            power = (power * 0.5).max(0.25);
        }
        if frame.input.pressed(Key::Space) {
            next_cast = frame.time;
        }
        if let Some(id) = body_id {
            if let Some(f) = world.body_fx_mut().get_mut(id) {
                f.amount = (frame.time / 3.0).min(1.0);
            }
        }
        if !row && !lab && body_id.is_none() && !spells.is_empty() && frame.time >= next_cast {
            let play = FxPlay::between(s.caster, s.target)
                .cast_time(1.2)
                .power(power)
                .seed(casts + 1);
            world.play_fx(&spells[pick], play)?;
            casts += 1;
            next_cast = frame.time + EVERY;
        }
        let caster = world.world_transform(s.caster)?.w_axis.truncate();
        let target = world.world_transform(s.target)?.w_axis.truncate();
        let eye_at = |p: Vec3, up: f32| Vec3::new(p.x, s.ground.height_at(p.x, p.z) + up, p.z);
        match view.as_str() {
            "lab" => world.look_first_person(caster + Vec3::new(-0.4, 1.5, 1.2), 0.0, -1.0),
            "side" => world.look_first_person(
                eye_at((caster + target) * 0.5 + Vec3::new(-9.0, 0.0, 0.0), 1.6),
                90.0,
                -2.0,
            ),
            "target" => world.look_first_person(
                eye_at(target + Vec3::new(-2.2, 0.0, -4.0), 1.5),
                25.0,
                -6.0,
            ),
            _ => world.look_first_person(caster + Vec3::new(1.1, 2.3, -3.4), 0.0, -9.0),
        }
        let name = names.get(pick).map(String::as_str).unwrap_or("-");
        frame
            .ui
            .text(Anchor::TopLeft, format!("{name}  power {power}"));
        frame
            .ui
            .text(Anchor::Bottom, "1-9 spell, Space cast, P/O power");
        let feet = s.ground.height_at(caster.x, caster.z);
        world.check(
            "the caster stands on the ground",
            (caster.y - feet).abs() < 0.5,
        );
        world.check(
            "effects end by themselves",
            world.fx_player().playing() <= 4,
        );
        world.report("fx_playing", world.fx_player().playing());
        world.report("fx_volumes", world.fx_volumes().len());
        Ok(())
    })
}
