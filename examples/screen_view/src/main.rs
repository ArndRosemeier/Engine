//! A window in a dialog onto a small scene of its own: a figure casting on
//! a training post, drawn from its own camera while the world goes on
//! behind.
//!
//! The scene lives in a named space ([`World::space`]): a plank floor, two
//! walls, lamps, the figure and its post. [`World::set_screen_view`] shows it
//! in a rectangle of the screen; the dialog is a modal skinned window whose
//! pane ([`Window::pane`]) is that rectangle, so its glass and its dim leave
//! the view clear. The camera of the world circles the meadow the whole
//! time: the window holds still, because the engine glues its doorway to
//! the camera every frame. Every three seconds the figure swings at the
//! post and sparks fly there (particles of the scene's space); in between
//! it casts, in turn, a frost bolt at a second figure and a heal on itself
//! (`examples/spell_fx`'s effects, played in the scene's space with
//! [`FxPlay::in_space`]: volumes, glowing lines and body looks show in
//! the window). A label above the post follows it through
//! [`World::screen_view_point`].
//!
//! `SCREEN_VIEW_RECT=x,y,w,h` (shares of the window) moves the window.
use engine::egui;
use engine::prelude::*;
use engine::ui_skin::Window;
use std::sync::Arc;

const CHARACTER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../model_viewer/assets/character.glb"
);
/// Where the scene stands in its space: far from the meadow, so the
/// meadow's shadows and lamps never reach it.
const AT: Vec3 = Vec3::new(3000.0, 0.0, 0.0);
/// Seconds between swings.
const EVERY_S: f32 = 3.0;
/// The spells cast in the room, from `examples/spell_fx`.
const SPELLS: [&str; 2] = ["frost_bolt", "heal"];

#[derive(Default)]
struct Game {
    hero: Option<EntityId>,
    space: Option<SpaceId>,
    time: f32,
    next_swing: f32,
    swings: u32,
    sparks: Option<engine::particles::EmitterId>,
    target: Option<EntityId>,
    casts: u32,
    skin: Option<UiSkin>,
}

fn rect() -> [f32; 4] {
    std::env::var("SCREEN_VIEW_RECT")
        .ok()
        .and_then(|s| {
            let v: Vec<f32> = s.split(',').filter_map(|p| p.trim().parse().ok()).collect();
            (v.len() == 4).then(|| [v[0], v[1], v[2], v[3]])
        })
        .unwrap_or([0.5, 0.14, 0.44, 0.66])
}

/// The training room in `space`: floor, back and side wall, the post, lamps.
fn build_room(world: &mut World, space: SpaceId) -> EngineResult<()> {
    let planks = rgb(122, 86, 56);
    let plaster = rgb(196, 180, 150);
    let at = |x: f32, y: f32, z: f32| Place::new(AT.x + x, AT.y + y, AT.z + z);
    world.place_in(
        space,
        Mesh::box_at((0.0, 0.0, 0.0), (12.0, 0.2, 12.0), planks)?,
        at(0.0, -0.1, 0.0),
    )?;
    world.place_in(
        space,
        Mesh::box_at((0.0, 0.0, 0.0), (12.0, 6.0, 0.3), plaster)?,
        at(0.0, 3.0, 6.0),
    )?;
    world.place_in(
        space,
        Mesh::box_at((0.0, 0.0, 0.0), (0.3, 6.0, 12.0), plaster)?,
        at(-6.0, 3.0, 0.0),
    )?;
    world.place_in(
        space,
        Mesh::box_at((0.0, 0.0, 0.0), (0.3, 6.0, 12.0), plaster)?,
        at(6.0, 3.0, 0.0),
    )?;
    // A straw post on a stand.
    world.place_in(
        space,
        Mesh::cylinder((0.0, 0.0, 0.0), Vec3::Y, 0.28, 1.7, 14, rgb(200, 170, 90))?,
        at(0.0, 0.85, 2.0),
    )?;
    for x in [-3.0, 3.0] {
        world.add_lamp(Lamp::point(
            AT + Vec3::new(x, 4.0, -1.0),
            rgb(255, 214, 160),
            30.0,
            14.0,
        ))?;
    }
    Ok(())
}

fn main() -> EngineResult<()> {
    let model = Arc::new(AnimatedModel::load_with(
        CHARACTER,
        concat!(env!("CARGO_MANIFEST_DIR"), "/.."),
        &EngineLimits::default(),
    )?);
    let spells = SPELLS
        .iter()
        .map(|n| {
            Fx::load(format!(
                "{}/../spell_fx/fx/{n}.json",
                env!("CARGO_MANIFEST_DIR")
            ))
        })
        .collect::<EngineResult<Vec<_>>>()?;
    let mut game = Game::default();
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("screen view", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(16.0)));
            // The meadow, with a few stones to show the camera moving.
            world.spawn(Mesh::box_at(
                (0.0, -0.5, 0.0),
                (80.0, 1.0, 80.0),
                rgb(98, 120, 72),
            )?);
            for i in 0..8 {
                let a = i as f32 * 0.785;
                world.place(
                    Mesh::box_at((0.0, 0.0, 0.0), (1.2, 2.4, 1.2), rgb(130, 128, 120))?,
                    Place::new(a.sin() * 9.0, 1.2, a.cos() * 9.0),
                )?;
            }
            let space = world.space("training room")?;
            build_room(world, space)?;
            world.in_space(space)?;
            let hero =
                world.spawn_animated_shared(model.clone(), Place::new(AT.x, AT.y, AT.z + 0.9))?;
            let target = world.spawn_animated_shared(
                model.clone(),
                Place::new(AT.x + 2.6, AT.y, AT.z + 4.2).with_yaw_deg(200.0),
            )?;
            world.in_space(SpaceId::DEFAULT)?;
            world.set_anim_graph(
                target,
                AnimGraph::new("idle").state(AnimState::looped("idle", "idle")),
            )?;
            game.target = Some(target);
            world.set_anim_graph(
                hero,
                AnimGraph::new("idle")
                    .state(AnimState::looped("idle", "idle"))
                    .state(AnimState::once("attack", "sword attack").then("idle"))
                    .transition_any("attack", When::trigger("attack"))
                    .blend(0.15),
            )?;
            game.hero = Some(hero);
            game.space = Some(space);
            game.next_swing = 1.0;
        }
        let (Some(hero), Some(space)) = (game.hero, game.space) else {
            return Ok(());
        };
        game.time += frame.dt;

        // The world's camera circles the meadow all the while.
        let a = game.time * 0.25;
        world.look_orbit(Vec3::new(0.0, 1.0, 0.0), 16.0, a.to_degrees(), 18.0);

        // The window: the room seen from the door, the figure and its post in the middle.
        let r = rect();
        world.set_screen_view(Some(ScreenView {
            space,
            rect: r,
            eye: AT + Vec3::new(-3.2, 2.4, -5.5),
            target: AT + Vec3::new(0.0, 1.0, 1.4),
        }))?;

        // A swing every few seconds, sparks at the post as it lands.
        if game.time >= game.next_swing {
            world.anim_trigger(hero, "attack")?;
            game.next_swing += EVERY_S;
            game.swings += 1;
        }
        let since = EVERY_S - (game.next_swing - game.time);
        // Half way between swings, a spell.
        let half = game.swings > 0 && since >= EVERY_S * 0.5 && game.casts < game.swings;
        if let (true, Some(target)) = (half, game.target) {
            let i = game.casts as usize % spells.len();
            let play = if i == 0 {
                FxPlay::between(hero, target)
            } else {
                FxPlay::on(hero)
            };
            world.play_fx(
                &spells[i],
                play.cast_time(0.4).seed(game.casts).in_space(space),
            )?;
            game.casts += 1;
        }
        let spark_on = (0.45..0.75).contains(&since);
        match (spark_on, game.sparks) {
            (true, None) => {
                let e = ParticleEmitter::new(AT + Vec3::new(0.0, 1.3, 1.75))
                    .with_silhouette(ParticleSilhouette::SparkStreak)
                    .with_rate(160.0)
                    .in_space(space);
                game.sparks = Some(world.particles_mut().start(e)?);
            }
            (false, Some(id)) => {
                world.particles_mut().stop(id)?;
                game.sparks = None;
            }
            _ => {}
        }

        // The dialog: a modal window whose pane is the view (its glass and
        // the dim leave the pane clear), a line of text beside it, and a
        // label over the post.
        let skin = game.skin.get_or_insert_with(UiSkin::moon_glass);
        let ui = frame.ui.skin(skin, frame.time);
        let size = ui.size();
        let pane = egui::Rect::from_min_size(
            egui::pos2(r[0] * size.x, r[1] * size.y),
            egui::vec2(r[2] * size.x, r[3] * size.y),
        );
        let left = (pane.min.x - 300.0).max(8.0);
        let win = egui::Rect::from_min_max(
            egui::pos2(left, pane.min.y - 56.0),
            egui::pos2(pane.max.x + 18.0, pane.max.y + 18.0),
        );
        ui.window(
            Window::titled("dojo", win, "Training post")
                .modal()
                .pane(pane),
        );
        ui.paragraph(
            egui::pos2(win.min.x + 24.0, pane.min.y + 8.0),
            pane.min.x - win.min.x - 48.0,
            "A swing every three seconds; a frost bolt and a heal in between.",
            "body",
        );
        let post = world.screen_view_point(AT + Vec3::new(0.0, 2.1, 2.0), size.x, size.y);
        if let Some(p) = post {
            ui.label(
                egui::pos2(p.x, p.y),
                egui::Align2::CENTER_BOTTOM,
                "Training post",
                "quiet",
            );
        }
        drop(ui);
        let win = pane;

        // Self-checks: the view has its camera, and the post shows in the window.
        world.check(
            "the screen view has its camera",
            world.screen_view_camera().is_some() || frame.first,
        );
        if let Some(p) = post {
            world.check(
                "the post shows inside the window",
                win.contains(egui::pos2(p.x, p.y)),
            );
        }
        world.report("swings", game.swings);
        world.report("casts", game.casts);
        Ok(())
    })
}
