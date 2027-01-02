# Engine guide for coding agents

Read this before writing a game on the engine or changing the engine itself.
It is short on purpose: the [README](README.md) has every feature with a
recipe, and `examples/` has a runnable program for each. The code blocks
below are compiled by `python tools/test.py --full` (and `cargo test -p engine`),
so they match the real API.

**Before you design a scene, read
[docs/WHAT_ENGINE_CAN_DO.md](docs/WHAT_ENGINE_CAN_DO.md):** pictures of the
level to aim for, every feature with its call, what is off until you ask for
it, and what a full scene costs. A whole town with that light on takes 11.8 ms
of an RTX 5070's time a frame at 4K, so don't start plain to save time.

## The model in one minute

- A program is **one closure that runs every frame**:
  `Engine::run(title, |world, frame| { ...; Ok(()) })`. The engine owns the
  window, the GPU and the loop. There is no scene file, no editor and no
  system scheduler: game state lives in your own variables captured by the
  closure (`move |world, frame|`).
- `world: &mut World` is the whole scene: entities, camera, sky, terrain,
  physics, sound, lamps. `frame: &Frame` is this frame's `dt`, `time`,
  `first` (true once, for setup), `input`, `ui` (egui) and window size.
- `world.spawn(mesh)` returns an `EntityId`. Keep the ids you need in your
  own state; move things with `world.set_place(id, Place::new(x, y, z))`,
  remove them with `world.despawn(id)`.
- Game data that belongs to one entity (health, loot, "locked") goes on
  the entity as a component: `world.insert(orc, Health(100))?`,
  `world.get_mut::<Health>(orc)`, `world.query::<Health>()`. It is removed
  when the entity is despawned. No side `HashMap<EntityId, _>` needed.
- Startup choices (window size, vsync, quality, TAA, MSAA, audio, a fixed
  time step) go in one `Settings` value passed to
  `Engine::run_with_settings`; `World` setters change them while running.
  `ENGINE_*` environment variables are debug overrides on top: don't make a
  game depend on them. `world.env_overrides()` and verify reports show
  which were set.
- Every call that can fail returns `EngineResult`; use `?` inside the closure.
  Returning an error stops the game and prints `error: ...` to stderr at
  once. The window then shows the error until it is closed (Escape), and
  the program exits with code 1. A verify run stops right away.
- Units: metres, Y up, yaw in degrees (0 faces +Z, 90 faces +X), colours sRGB
  (`rgb(220, 160, 100)`). `use engine::prelude::*;` brings everything
  everyday into scope, including `glam` maths types (`Vec3`).

## A game skeleton

It starts at the level Engine draws: lit, on painted ground, with grass and
trees to the horizon. Copy it whole, then change what differs. Indoors or in
space leave out `Land` and the sky and keep the rest of `light`. For a richer
scene to copy from (a track, a crag, a wood over a lake) see
`examples/starter`.

```rust,no_run
use engine::ground_paint::MAX_GROUND_LAYERS;
use engine::prelude::*;
use engine::rng::smoothstep;
use engine::stream::{StreamSettings, Tile, WorldGenerator, WorldStream};

/// The land: its height, its paint, its grass and what stands on it. All of
/// it asks the same small functions, so paint, grass and trees agree.
struct Land {
    noise: Noise,
    /// Trees (with the radius of their trunks) and rocks to place.
    trees: Vec<(LodId, f32)>,
    rocks: Vec<LodId>,
}

impl Land {
    fn n(&self, x: f32, z: f32, size_m: f32) -> f32 {
        self.noise.fbm2(x / size_m, z / size_m, 4, 2.0, 0.5)
    }
    /// How much of a wood grows here, 0 to 1. The start is a clearing.
    fn wood(&self, x: f32, z: f32) -> f32 {
        smoothstep(-0.05, 0.2, self.n(x, z, 110.0)) * smoothstep(18.0, 40.0, x.hypot(z))
    }
    /// Bare, stony earth, 0 to 1.
    fn worn(&self, x: f32, z: f32) -> f32 {
        smoothstep(0.0, 0.3, self.n(x + 500.0, z, 14.0))
    }
}

impl WorldGenerator for Land {
    fn height(&self, x: f32, z: f32) -> f32 {
        let hills = smoothstep(150.0, 900.0, x.hypot(z)) * 160.0;
        self.n(x, z, 90.0) * 7.0 + (self.n(x, z, 700.0) + 0.3) * hills
    }
    /// Shares of the texture sets, in the order `ground` gives them.
    fn paint(&self, x: f32, z: f32) -> [f32; MAX_GROUND_LAYERS] {
        let mut w = [0.0; MAX_GROUND_LAYERS];
        let (wood, worn) = (self.wood(x, z), self.worn(x, z));
        w[2] = wood;
        w[1] = (1.0 - wood) * worn;
        w[0] = (1.0 - wood) * (1.0 - worn);
        w
    }
    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        let green = (0.9 - 0.8 * self.worn(x, z)) * (1.0 - 0.7 * self.wood(x, z));
        Some(GroundCover { green, snow_line: 1.0e4, soil: 0.5 })
    }
    /// Long grass with seed heads and flowers, in drifts.
    fn wild(&self, x: f32, z: f32) -> f32 {
        smoothstep(-0.2, 0.3, self.n(x, z - 500.0, 30.0)) * (1.0 - self.worn(x, z)) * 0.7
    }
    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        let (min, max) = (tile.min(), tile.max());
        let scatter = |salt: u32| {
            Scatter::new(tile.seed() ^ salt)
                .rect(min.x, min.y, max.x, max.y)
                .scale_range(0.6, 1.2)
                .on_ground(|x, z| self.height(x, z) - 0.2)
        };
        let trees = scatter(1).spacing(7.0).only_where(|x, z| self.wood(x, z) > 0.4).places()?;
        let rocks = scatter(2).spacing(9.0).only_where(|x, z| self.worn(x, z) > 0.6).places()?;
        for (i, place) in trees.into_iter().enumerate() {
            let (tree, trunk) = self.trees[i % self.trees.len()];
            tile.place(tree, place);
            tile.add_solid(Solid::trunk(&place, trunk, 5.0));
        }
        for (i, place) in rocks.into_iter().enumerate() {
            tile.place(self.rocks[i % self.rocks.len()], place);
            tile.add_solid(engine::rocks::rock_solid(0.9, 1.2, &place));
        }
        Ok(())
    }
}

/// Texture sets for the ground, with what lies on each.
fn ground() -> EngineResult<GroundLayers> {
    GroundLayers::new(vec![
        (*texture_layer(NaturalLayer::WildGrass)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
        (*texture_layer(NaturalLayer::ForestFloor)).clone(),
    ])?
    .with_stones(1, Stones::new(0.5, 0.15, rgb(140, 134, 124)))?
    .with_scatter_rules([ScatterKind::Leaf, ScatterKind::Twig, ScatterKind::Fern]
        .map(|kind| ScatterRule::new(kind).on_layer(2)))
}

/// Sky, air and light. Much of the best of Engine is off until you ask.
fn light(world: &mut World) -> EngineResult<()> {
    world.set_physical_sky(Some(PhysicalSky::at_hour(16.0)));
    world.set_atmosphere(Some(Atmosphere::earth().haze(8.0).distance_scale(6.0)))?;
    world.set_volumetric_clouds(Some(VolumetricClouds::cumulus()))?;
    world.set_eye_adaptation(Some(EyeAdaptation::default()));
    world.set_light_shafts(1.0)?;
    world.set_weathering(Weathering::new(0.6, 0.7)?.edge_width(0.05)?);
    Ok(())
}

/// The world round the start: once, before the first frame is drawn.
fn build(world: &mut World) -> EngineResult<()> {
    light(world)?;
    let kinds = [TreeSpecies::Oak, TreeSpecies::Birch, TreeSpecies::Pine];
    let trees = build_all(&[0usize, 1, 2], |&k| tree_model(kinds[k], k as u32))?;
    let rocks = build_all(&[0u32, 1], |&k| rock_model(RockShape::Block, k))?;
    let land = Land {
        noise: Noise::new(7),
        trees: trees.iter().map(|t| Ok((world.spawn_lod(t.lod_levels())?, t.trunk_radius))).collect::<EngineResult<_>>()?,
        rocks: rocks.iter().map(|r| world.spawn_lod(r.lod_levels())).collect::<EngineResult<_>>()?,
    };
    let layers = ground()?;
    world.set_stream(Some(WorldStream::new(land, StreamSettings::default()).with_terrain(move |t| {
        t.with_ground_layers(Some(layers.clone()))
            .with_flowers(0.1)
            .with_grass(Some(Grass { height: 0.3, density: 3.5, distance: 60.0 }))
    })))?;
    world.look_first_person((0.0, 10.0, 0.0), 0.0, 0.0);
    world.prepare_stream(60.0); // the ground here first, so nothing starts in the void
    Ok(())
}

/// How high the ground is.
fn ground_at(world: &World, x: f32, z: f32) -> f32 {
    world.stream().map_or(0.0, |s| s.height_at(x, z))
}

/// A component: data that lives on an entity.
struct Coin {
    value: u32,
}

/// Everything the game remembers between frames.
#[derive(Default)]
struct Game {
    player: Option<EntityId>,
    yaw: f32,
    score: u32,
}

fn main() -> EngineResult<()> {
    let mut game = Game::default();
    // Startup settings in one place (Engine::run uses the defaults).
    let settings = Settings::default().window(1280, 720).quality(Quality::High);
    Engine::run_with_settings("my game", settings, move |world, frame| {
        if frame.first {
            // Setup runs once. Spawning here, not every frame.
            build(world)?;
            // The player: a character controller walks it, slides along walls,
            // climbs steps and falls. Its place is its feet. The box is a
            // stand-in: see README "Load a model" and "Character animation".
            let player = world.spawn(Shape::box_at((0.0, 0.9, 0.0), (0.6, 1.8, 0.6), rgb(220, 160, 100))?);
            world.set_place(player, Place::new(0.0, ground_at(world, 0.0, 0.0) + 0.1, 0.0))?;
            world.add_character(player, Character::default())?;
            game.player = Some(player);
            // A coin: mesh made around the origin, then placed. A trigger on
            // it reports when something walks in; the Coin component is game data.
            let coin = world.spawn(Shape::cylinder((0.0, 0.0, 0.0), Vec3::Z, 0.25, 0.05, 24, rgb(240, 200, 40))?);
            world.set_place(coin, Place::new(3.0, ground_at(world, 3.0, 3.0) + 0.6, 3.0))?;
            world.add_trigger(coin, Trigger::ball(0.6))?;
            world.insert(coin, Coin { value: 10 })?;
        }
        let Some(player) = game.player else { return Ok(()) };

        // Input: Q/E turn, WASD walk (move_dir_xz matches the follow camera),
        // Space jumps. walk takes a speed in m/s; the engine applies frame.dt.
        game.yaw += frame.input.yaw_sign() * 90.0 * frame.dt;
        world.walk(player, frame.input.move_dir_xz(game.yaw) * 5.0)?;
        if frame.input.pressed(Key::Space) {
            world.jump(player, 5.0)?;
        }

        // Coins: picked up when the player enters their trigger.
        for e in world.take_trigger_events() {
            if e.entered && e.other == player {
                if let Some(coin) = world.get::<Coin>(e.trigger) {
                    game.score += coin.value;
                    world.despawn(e.trigger); // removes its Coin and trigger too
                }
            }
        }

        // Camera: behind the player, pulled in at walls; set every frame.
        world.look_follow_entity(player, game.yaw, 6.0, 3.0)?;
        let feet = world.world_transform(player)?.w_axis.truncate();

        // HUD: text, bars and menus in corners (README "Game UI"; full egui: frame.ui.ctx()).
        frame.ui.text(Anchor::TopLeft, format!("Score: {}", game.score));

        // Self-checks: a verify run fails if one is ever false (see below).
        world.check("player stays above the ground", feet.y > ground_at(world, feet.x, feet.z) - 1.0);
        world.report("score", game.score);
        Ok(())
    })
}
```

## Check your work: verify runs

Compiling is not enough; run the game and read what happened.

```bash
python tools/verify.py <package>                      # 120 frames, release build
python tools/verify.py <package> --frames 600 --shots 60,300
python tools/verify.py <package> --save-reference refs/<package>.png
python tools/verify.py <package> --reference refs/<package>.png
python <engine>/tools/verify.py <package> --manifest-path Cargo.toml  # a game in its own repo
```

- Exit code 0 means passed. Results are in `target/verify/<package>/` (in
  the game's own target folder, `CARGO_TARGET_DIR` included):
  `report.json` (start here), `screenshot.png` (the last frame, look at it)
  and `shot-<N>.png` for `--shots`.
- `report.json` has `passed`, `problems` (why it failed), the game's `checks`
  and `values`, entity, body and lamp counts, the camera, the real
  `window` size, `loading_seconds` (time until a loading screen went
  away), and panics or engine errors with their message.
- `rebuilds` in the report names every table the renderer made anew (draw
  sources, shadow rows, the instanced batches' layout, ...), with the frames
  it happened in: in all, and `of_last_60`. A steady scene makes none anew.
  The run fails when a table was made anew in 54 or more of its last 60
  frames: every frame then pays for something that did not change. Find
  out what tells the table that it changed; `ENGINE_VERIFY_REBUILDS` names
  tables only for a run that means to change them every frame.
- The run uses a fixed 1/60 s step, so the same program gives the same
  frames every time. Input is empty: drive the game for a check with a demo
  mode (see `ENGINE_PHYSICS_DEMO` in `examples/physics`) or by time.
- Put `world.check(name, ok)` on whatever must hold (the player is above
  the ground, the score never drops, the door opens by second 5) and
  `world.report(key, value)` on what you want to read back. Both are cheap
  in normal runs.
- No display (Linux CI, containers): `tools/verify.py` uses `xvfb-run`; a
  software Vulkan driver (Mesa lavapipe) is enough.

## The same program in a browser

`python tools/web.py <package>` builds a page from the same source (README, "In a browser", has
the details and what a page cannot do yet). The program keeps to four names, which are `std`'s
own in a native build:

```rust,no_run
use engine::platform::{files, time::Instant};
use engine::prelude::*;

fn load(world: &mut World) -> EngineResult<()> {
    let began = Instant::now(); // std::time's clock stops a program on a page
    let _level = files::read_to_string("assets/level.json")?; // built with --files assets
    let _seed = engine::env::text("GAME_SEED"); // on a page: ?GAME_SEED=7
    // Background work: engine::parallel, not std::thread. It is a real thread on a page too.
    let _town = engine::parallel::Job::start("town", || 6 * 7)?;
    world.report("loaded_in_s", began.elapsed().as_secs_f32());
    Ok(())
}
# fn main() {}
```

`engine::platform::WEB` says which of the two a build is, where a game must do one thing less.
A panic in any thread stops the program on a page, with its message on the page. Sound needs
nothing of its own, but a browser plays none before the player's first click or key.

## The API at a glance

The everyday calls, so you don't have to search the source. All are in
`engine::prelude`.

- **Shapes (meshes)**: `Shape::box_at(center, size, color)`,
  `Shape::ball(center, radius, color)`, `Shape::cylinder(center, axis,
  radius, length, sides, color)` (centred on `center`: a 2 m post standing
  on the ground has `center` y = 1). Your own: `Mesh::new()`, `add_point`,
  then `add_triangle` / `add_quad` with points counter-clockwise seen from
  the front (the back is not drawn); `add_box` and `append_translated`
  build up several parts. `Shape` and `Mesh` are the same type.
- **Places**: `Place::new(x, y, z)` then `.with_yaw_deg(a)`,
  `.with_pitch_deg(a)`, `.with_roll_deg(a)`, `.with_scale(s)`,
  `.with_stretch(Vec3)`, `.with_tint(color)`. Yaw 0 faces +Z, 90 faces +X.
  Where an entity is now: `world.world_transform(id)?.w_axis.truncate()`.
- **Cameras** (call one every frame): `look_follow_entity(player, yaw,
  distance, height)` (behind a player, pulled in at walls),
  `look_follow(target, yaw, distance, height)` (no wall check),
  `look_orbit(target, distance, yaw, pitch)`, `look_first_person(eye, yaw,
  pitch)`.
- **Rays**: `cast_ray(origin, dir, max)` and `cast_sphere(origin, dir,
  radius, max)` return `Option<RayHit>` with `entity: Option<EntityId>`
  (None for ground and for `add_collider_box` boxes), `point`, `normal` and `distance`. A ray that starts
  inside the player hits the player: use `cast_ray_ignoring(.., player)` /
  `cast_sphere_ignoring(.., player)`.
- **Bodies**: `Body::fixed()` (walls, floors), `Body::dynamic()` (physics
  moves it), `Body::kinematic()` (you move it with `set_place`; it pushes
  dynamic bodies and carries walkers standing on it). Use
  `world.character_platform(id)` for the current support. Supply walking speed
  relative to the deck. A jump inherits its last velocity once. A wall or low
  ceiling in a passenger's path holds the deck back, so drive the next target
  from actual progress. The collider defaults to the
  mesh's convex hull; `.shape(BodyShape::Box(half_extents))`, `Ball(r)`,
  `Capsule { half_height, radius }`, `BoundingBox` or `Mesh` (exact
  triangles, fixed and kinematic only) choose another.
- **HUD anchors**: `Anchor::TopLeft`, `Top`, `TopRight`, `Left`, `Center`,
  `Right`, `BottomLeft`, `Bottom`, `BottomRight`; lines at one anchor stack.
- **Input**: `frame.input.down(Key::W)` (held), `pressed(Key::Space)` (this
  frame), `move_dir_xz(yaw)` (WASD or arrows, W forward and A/D sideways,
  as a world direction for that yaw), `yaw_sign()` (Q/E turning: -1, 0
  or 1).
- **Glow**: emission (custom materials, lamps) is in linear light, and
  bloom starts to show around 1. For a clearly glowing gem or sign use 3
  to 5; 1.5 reads as a faint shine.

Not here? `grep -rn "pub fn <name>" engine/src`, and the README section
for the feature.

## Recipes for common game pieces

Each function is compiled with the guide, so the calls are right. Call the
`setup_*` ones inside `if frame.first`, the others every frame.

```rust,no_run
use engine::prelude::*;

/// HUD: lines stack in each corner; bars, a crosshair, a pause menu.
fn hud(frame: &Frame, health: f32, paused: &mut bool, world: &mut World) {
    frame.ui.text(Anchor::TopLeft, "Find the key");
    frame.ui.bar(Anchor::TopLeft, "Health", health, 100.0, rgb(200, 60, 60));
    frame.ui.text_styled(Anchor::Bottom, "WASD walk, Space jump", 16.0, rgb(230, 230, 230));
    frame.ui.crosshair();
    if frame.input.pressed(Key::P) {
        *paused = !*paused;
    }
    if *paused {
        match frame.ui.menu("Paused", &["Resume", "Quit"]) {
            Some(0) => *paused = false,
            Some(1) => world.request_exit(),
            _ => {}
        }
    }
}

/// Route a window close through the game's usual quit confirmation.
fn setup_close(world: &mut World) {
    world.set_handle_close(true);
    world.set_escape_quits(false);
}
fn check_close(world: &mut World, confirm_quit: &mut bool) {
    if world.take_close_requested() {
        *confirm_quit = true;
    }
    // Call world.request_exit() when the player confirms and the save finishes.
}

/// Text in the world: a name that follows an entity, a number that rises and fades.
fn setup_names(world: &mut World, orc: EntityId) -> EngineResult<()> {
    world.set_label(orc, Label::new("Orc").size(16.0).color(rgb(255, 120, 90)))
}
fn show_damage(world: &mut World, at: Vec3, damage: u32) {
    world.float_text(at + Vec3::Y * 2.0, format!("-{damage}"), rgb(255, 80, 60));
}

/// A zone: an invisible box that reports who walks in and out.
fn setup_zone(world: &mut World) -> EngineResult<EntityId> {
    world.spawn_trigger(Place::new(0.0, 1.0, 10.0), Trigger::cuboid((2.0, 1.0, 2.0)))
}
fn zone_events(world: &mut World, zone: EntityId, player: EntityId) -> bool {
    let mut entered = false;
    for e in world.take_trigger_events() {
        entered |= e.trigger == zone && e.other == player && e.entered;
    }
    entered
}

/// A door you swing by hand: build the mesh with its hinge edge at the
/// origin (the exception to "build around the centre"), so turning the
/// entity's yaw swings it. Kinematic: it blocks the player and pushes crates.
fn setup_door(world: &mut World) -> EngineResult<EntityId> {
    let door = world.spawn(Shape::box_at((0.5, 1.0, 0.0), (1.0, 2.0, 0.1), rgb(120, 80, 50))?);
    world.set_place(door, Place::new(4.5, 0.0, 0.0))?; // the hinge
    world.add_body(door, Body::kinematic())?;
    Ok(door)
}
fn swing_door(world: &mut World, door: EntityId, open: f32) -> EngineResult<()> {
    // open: 0 shut .. 1 open (raise it by frame.dt per second for a smooth swing).
    world.set_place(door, Place::new(4.5, 0.0, 0.0).with_yaw_deg(-100.0 * open))
}

/// A door on a hinge that a motor swings open, and a crate that physics owns.
fn setup_door_and_crate(world: &mut World) -> EngineResult<()> {
    let door = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (1.0, 2.0, 0.1), rgb(120, 80, 50))?);
    world.set_place(door, Place::new(5.0, 1.0, 0.0))?;
    world.add_body(door, Body::dynamic().shape(BodyShape::Box(Vec3::new(0.5, 1.0, 0.05))))?;
    world.pin(door, Joint::hinge(Vec3::Y).at((4.5, 1.0, 0.0)).limits(0.0, 100.0).motor(60.0, 50.0))?;

    let crate_box = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (0.8, 0.8, 0.8), rgb(150, 110, 70))?);
    world.set_place(crate_box, Place::new(0.0, 3.0, 2.0))?; // place first, then the body
    world.add_body(crate_box, Body::dynamic())?;
    world.push(crate_box, Vec3::new(0.0, 2.0, 1.0))?; // from now on, move it by pushing
    Ok(())
}

/// Trees one cannot walk through: a model placed on a streamed tile is
/// drawn only, so give it a solid (a shape, no body; cheap by the thousand).
fn plant(tile: &mut engine::stream::Tile, oak: LodId, model: &TreeModel, place: Place) {
    tile.place(oak, place);
    tile.add_solid(model.trunk_solid(&place));
}
/// A rock half in the ground is met where it shows, not where a post round
/// it would stand (`hull`: `rock.hull()?`, made once per model).
fn lay_rock(tile: &mut engine::stream::Tile, id: LodId, rock: &RockModel, hull: &SolidHull, place: Place) {
    tile.place(id, place);
    tile.add_hull(rock.solid(&place), hull, place);
}
/// A mob the game moves itself walks round those trunks, fences and walls.
fn step_mob(world: &mut World, mob: EntityId, feet: Vec3, step: Vec3) -> EngineResult<Vec3> {
    let next = world.slide(feet, feet + step, 0.4); // then put next.y on the ground
    world.set_place(mob, Place::new(next.x, next.y, next.z))?;
    Ok(next)
}

/// A sound where something happened.
fn bang(world: &mut World, at: Vec3) {
    world.play_sound(&Sound::stock(Stock::Explosion, 0), PlaySound::at(at));
}
# fn main() {}
```

A themed HUD from a skin file (README "Skinned game UI"): load the skin
once, draw every frame in design units.

```rust,no_run
use engine::egui::{pos2, vec2};
use engine::prelude::*;

fn setup_skin() -> EngineResult<UiSkin> {
    UiSkin::load("ui/skin.json") // only what differs from the built-in moon-glass skin
}

/// Returns the ability socket clicked this frame.
fn skinned_hud(frame: &Frame, skin: &UiSkin, hp: f32, cooldowns: &[f32; 3]) -> Option<usize> {
    let ui = frame.ui.skin(skin, frame.time).design_height(900.0);
    ui.portrait("me", pos2(118.0, 118.0), &Portrait {
        image: Some("img/me.png"),
        radius: 58.0,
        health: hp,
        power: Some(0.8),
        name: "Ysolde",
        subtitle: "Paladin",
        ..Default::default()
    });
    let slots: Vec<AbilitySlot> = (0..3)
        .map(|i| AbilitySlot { key: ["1", "2", "3"][i], cooldown_left: cooldowns[i], cooldown_total: 10.0, usable: true, ..Default::default() })
        .collect();
    let cx = ui.size().x * 0.5;
    let bar = ui.hotbar("abilities", &Hotbar { center: pos2(cx, 2280.0), radius: 1500.0, spread_deg: 4.0, slots: &slots, gcd: 0.0, cast: None });
    if let Some(i) = bar.hovered {
        ui.tooltip(("tip", i), bar.hovered_at + vec2(-115.0, -160.0), &Tooltip { title: "Smite", title_color: None, lines: &[("Instant", "quiet")], width: 240.0 });
    }
    bar.clicked
}
# fn main() {}
```

Spell effects are data (README "Spell effects"): load the JSON once,
play it per cast. Power scales size, light and particle counts.

```rust,no_run
use engine::prelude::*;

fn leaf_trail(at: Vec3) -> ParticleEmitter {
    ParticleEmitter::new(at)
        .with_silhouette(ParticleSilhouette::Animated(engine::particles::ParticleMask::Leaf))
        .with_rate(28.0)
        .with_trail(true)
}
fn setup_spells() -> EngineResult<Fx> {
    Fx::load("fx/fire_bolt.json") // layers: cast, travel, impact, status
}
fn cast(world: &mut World, fire: &Fx, caster: EntityId, target: EntityId) -> EngineResult<FxHandle> {
    world.play_fx(fire, FxPlay::between(caster, target).cast_time(1.0).power(2.0))
}
/// A look that grows on a body by itself, outside any effect file.
fn freeze(world: &mut World, target: EntityId, amount: f32) -> EngineResult<BodyFxId> {
    world.body_fx_mut().spawn(BodyFx::frost(target).amount(amount))
}
# fn main() {}
```

For animated characters (clips chosen by rules on speed, flags and
triggers, with footstep events) see `examples/anim_states`; for a swing
while running or a flinch on top (`world.play_layer`, `LayerPlay`) see
README "Animation layers"; for custom
shader looks see the next section.

## Canonical Spine

| Task | Use | Guard |
| --- | --- | --- |
| Turn a four-legged herd animal | `Herds::add_rigged_animal` with the prepared `LifeRig` → `Turning` for the heading and `LifeState` for the stance. Keep the simulation independent of the camera. | `a_turn_keeps_a_diagonal_down_and_a_glance_needs_no_step` |
| Simplify a prop or a crowd model for distance | `mesh::lod_indices` before sharing maps or packing vertices. Keep UV seams wherever a map uses them. | `far_props_and_skins_keep_separate_tiles_of_a_texture` |
| Keep one copy of something no type can guard | a `Seam` in the crate's `build.rs` → `engine_seams::guard`; a copy outside its home stops the build | `a_copy_is_found_however_it_is_spelled` |
| Read the shape or the noise of the generated land in a shader (the ground, its shadow, its grass) | `render::land_wgsl` (`land_field`, `land_lake`, `value_noise`, `fbm2`); its CPU twin is `proc_terrain::sample_field` | the build itself: `engine_seams::guard_shaders` reads raw strings and `.wgsl` files; `gpu_horizon_matches_cpu_march` |
| Let something airy or bright of its own (smoke, sparks, a volume of mist) fade with distance as the land does | `render::pipeline::AIR_PERSPECTIVE_WGSL`: `through_air` (the atmosphere, then the haze), `haze_share` for the haze alone; lit things get it from `haze` | the build itself: `engine/build.rs` refuses the haze's formula anywhere else |
| Measure a distance over the ground, the heading along a step, the place ahead of someone, or turn a thing's own points by its heading, find how far a place is from a line | `engine::flat::{dist, to_line, along_line, yaw_to, yaw_of, yaw_along_x, toward, ahead, Turn, Frame}` (takes `[x, y, z]`, `[x, z]`, `(x, z)`, `Vec3` and `Vec2`, mixed too) | `engine_seams::{FLAT_DISTANCE, ON_LINE, HEADING, TOWARD, TURNED}`: writing it out stops the build |
| Keep a new kind of light, mist or jet in the world by id | `impl Effect` for it and `effects::Effects<T>` as its store: ids, checks, the limit and what is drawn are the same for all | the build itself (`EFFECTS` in `engine/build.rs`) |
| Read bytes back from the card | `render::read_back::ReadBack` (asked now, taken frames later) or `read_back::now` (waits: captures, checks, tests) | the build itself (`READ_BACK`) |
| Use a number of the water's in a shader | `water::render_data::wgsl_numbers` writes the CPU's constants in front of every water shader; `surface::water_clearance!` for the land's | the build itself (`WATER`) |
| Ease, turn the short way, read or convert a colour, hash a name | `engine::ease`, `engine::angle`, `engine::srgb::Srgb`, `engine::rng::name_hash` (in `engine_procgen`, so a crate without graphics has them too) | `engine_seams::MATHS` in every crate's `build.rs` |
| Tell a place that is too far off for `f32`, or carry it from one planet's axes to another's | `SpaceMotion` in a `SpaceFrame` → `StarSystem::convert`; into the world only by `SpaceAnchor::place` | `a_motion_told_in_another_frame_and_back_is_the_same`, `a_station_in_a_far_orbit_keeps_its_millimetres` |
| Drive something, feel for the ground under it, seat somebody in it | `World::add_vehicle`, `drive`, `board`, `leave`; one solver for wheels and hovering (`physics_vehicle.rs`), one camera (`VehicleView`). Never move a vehicle with `push` or `set_place`: `carry_body` | `a_rover_drives_round_a_small_moon`, `a_rover_rides_a_lift_down_and_back` |
| Ride a moving floor | `Body::kinematic()` → `Physics::carry_riders` → `World::character_platform` | `ten_upright_loops_at_multiple_render_rates`, `one_low_ceiling_stops_the_whole_load` |
| Prepare collision under a walker | `Physics::update_ground` → `GroundAhead::resolve` on `Volume::collision_region` | `prepared_ground_rejects_changed_neighbours`, `prepared_ground_is_reused_and_an_edit_wins`, `collision_overlap_samples_each_missing_corner_once` |
| Spread first uploads under a loading screen, and open the view only when the ground is drawn | World::set_loading_upload_budget, World::loading_uploads_pending, World::land_pending | covered_uploads_always_advance_and_uncovered_frames_finish |
| Register a shader program | World::add_material | Exact source, valid code and finite values |
| Animate a material | World::set_material_param | Independent revisions |
| Assign a surface | World::set_entity_material via World::set_custom_material | Reject unknown IDs |
| Prepare GPU bindings | render::custom::Materials::sync | Four variants per source and separate bindings |
| Check readiness | World::material_ready | Per-ID readiness after worker completion |
| Share out a loop over all cores in code that a loading thread may run too | `parallel::shared_out` round the `par_iter`: on a background thread it runs on the low-priority loading threads, anywhere else on rayon's own pool, which the frame waits for | `a_loading_threads_loops_stay_off_the_frames_pool` |
| Bring something in while the game runs (the next house, the next person, new pictures) | `World::when_spare("<who>", \|world\| ...)` for one piece, `World::spare_ms` with `World::spend_spare` for a loop, `HandOver::spare` for a town: all of it shares the time a frame has left over, and a late frame gives none. Never a millisecond limit of your own | `work_that_can_wait_gets_what_a_frame_has_left_over`, `a_late_frame_puts_it_off_but_never_for_ever` |
| Handle window close in the game | World::set_handle_close and World::take_close_requested | window_close_is_immediate_unless_the_game_handles_it |
| Keep a high rock opening visible to the horizon | `WorldGenerator::density` plus `solid_above` | `distant_arch_preserves_the_window_across_tile_levels` |
| Show another rock on the exposed faces of a part of the world | `GroundLayers::with_exposed_rock` for the world, `with_exposed_rock_within` for the part | `a_part_of_the_world_takes_an_exposed_rock_of_its_own` |
| Line one underground room in its own stone | `GroundLayers::with_under_land_within` and `under_land_at` | `under_land_boxes_select_by_height_and_last_match` |
| Change generated land that is already loaded | the generator first, then `World::refresh_land` → `WorldStream::refresh` | `changed_land_is_made_again_under_a_standing_camera` (full) |
| Find floors and ceilings in generated land | `WorldGenerator::height_with` and `TerrainColumn::surfaces` | `old_generators_and_callers_keep_their_height`, `bridge_floor_and_roof_share_one_column_with_water` |
| Share a model's lists between its copies (points, key times) | `shared::Shared`: clone it, writing copies it first | `copies_share_until_one_is_written` |
| Raise or lower the streamed sea while the game runs | `World::set_tide` → `WorldStream::follow_tide` → `Water::move_sea`; the window is built anew on a worker after `TIDE_ANEW_M` | `the_sea_ebbs_off_its_beach_and_comes_back` (full) |
| Keep a map's texels small in RAM | `MapBytes::pack` when the map is finished, `MapBytes::texels` to read it without unpacking it for good | `packed_maps_read_the_same_take_less_and_are_shared_by_content` |
| Shape a breaking wave or ask how high the sea stands on a beach | `water/surf.rs` → `size` and its shader twin `surf_size` share the set across swimmers (`Water::sample`), crests, wakes, swash and distant foam. Keep the wave number through the handover. | `the_card_draws_the_waves_a_swimmer_rides`, `a_tall_breakers_wake_survives_the_handover` (full), `a_set_has_one_high_crest_and_room_for_both_shoulders`, `no_wave_stands_higher_than_its_water_lets_it` |
| Draw a breaking wave in motion | `surf_wave` in `water/surf.wgsl` gives the lip, toe and `vs_spray` one `Wave.impact`. Read it at launch for spray. Carry the mesh with `surf_gather` and the froth with `surf_heap` over `surf_ride`. | `a_breaker_spills_in_sections_and_changes_rows_continuously`, `a_front_takes_its_foam_and_its_vertices_along`, `white_water_tumbles_without_flicker` (full). Film `coast` with `ENGINE_COAST_VIEW=breakers` frame by frame. |
| Shade something that moves by itself from shadow maps kept for a few frames | set `shadow_lag` (from where the point is to where it was a frame ago) before asking for sun or lamp light, as `skinned.rs` does; `cascade_age` and `lamp_age` say how old a map is. Without it the body stands in its own old shadow and flickers | `every_layers_age_reaches_its_own_four_bits`; film `shadows` with `SHADOWS_VIEW=giant` and `lamplit`, frame by frame |
| Put a mesh's surfaces on the card | `PackedMesh::new` → `surface_rows::lease`; the vertex names its row, the lease keeps it | `rows_are_shared_counted_and_reused_and_the_card_gets_what_changed`, `packed_vertices_keep_what_the_shaders_read` |
| Keep what a close LOD level needs to come back to the card | `LevelCopies` (`world_level_copies.rs`), compressed by `StoredMesh` | `released_meshes_spare_the_levels_that_come_back`, `a_stored_mesh_comes_back_bit_for_bit_and_takes_less` |
| Keep something that is seldom read out of RAM | `Shared::put_away` and `Shared::read` for a list, `Spilled::keep` (`spill.rs`) inside the engine | `a_list_put_away_reads_the_same_and_comes_back_to_stay`, `spilled_bytes_come_back_and_take_no_memory` |
| Take what nothing draws off the card | `World::let_lod_leave` and `World::set_lod_detail_unload` → the residency pass (`world_lod_residency.rs`) | `a_world_that_releases_meshes_lets_every_big_far_set_leave`, `a_last_level_is_back_in_the_very_frame_that_needs_it` |
| Build stone rooms and stairs | Architecture constructors | arch_sight_and_motion_share_the_cut and private solids doctest |

### A passage under a walk-in building

Choose a clear rectangle in the local frame of a straight framed building
before planning the interior. Use this same building for the open shell and
the same plan for interior meshes and collision. The game cuts its terrain
and adds any hatch or stair.

```rust
use engine::settlement::{interior::{plan_interior, InteriorPlan, InteriorUse}, town::TownBuilding};

fn cellar(building: &mut TownBuilding) -> Option<InteriorPlan> {
    building.floor_opening = Some([0.5, 2.0, -2.0, -1.0]);
    building.ground_opening()?;
    Some(plan_interior(building, InteriorUse::Own))
}
```

### Query the ground at a particular level

```rust
use engine::stream::{HeightQuery, TerrainColumn, WorldGenerator};

struct Hill;
impl WorldGenerator for Hill {
    fn height(&self, x: f32, _: f32) -> f32 { 4.0 + x * 0.1 }
}

let land: &dyn WorldGenerator = &Hill;
assert_eq!(land.height(0., 0.), 4.);
let feet = HeightQuery::FloorBelow { y: 5., reach: 2. };
assert_eq!(land.height_with(0., 0., feet), Some(4.));
let here = TerrainColumn::new(land, 0., 0.);
assert_eq!(here.height_with(HeightQuery::CeilingAbove { y: 5., reach: 3. }), None);
```

See [the generator contract](docs/ARCHITECTURE.md#terrain-columns) for
overhangs, sample spacing and the difference from live collision.

### Woods to the horizon

Cache a tree's crown once. Reuse your planting mask in the worker callback.
See README “Distant foliage” for ranges and exclusions.

```rust
use engine::prelude::*;
use engine::stream::{FarFoliage, WorldGenerator};

struct Forest(FarFoliage);
impl WorldGenerator for Forest {
    fn height(&self, _: f32, _: f32) -> f32 { 10. }
    fn far_foliage(&self, x: f32, _: f32, h: f32, green: f32) -> Option<FarFoliage> {
        (h > 0. && x.abs() > 20.).then_some(FarFoliage { coverage: green, ..self.0 })
    }
}
let oak = tree_model(TreeSpecies::Oak, 0).unwrap();
let land = Forest(oak.far_foliage().unwrap());
assert!(land.far_foliage(0., 0., 10., 1.).is_none());
```

The low plants (flowers, bushes) end long before the trees. Say what they
look like together with `low_cover`, by the rules `populate` lays them by, and
the ground and flat tufts on it carry them on. See README "Huge streamed worlds".

```rust
use engine::prelude::*;
use engine::stream::{FarFoliage, WorldGenerator};

struct Heath(FarFoliage);
impl WorldGenerator for Heath {
    fn height(&self, _: f32, _: f32) -> f32 { 10. }
    fn low_cover(&self, x: f32, _: f32, _: f32, _: f32) -> Option<FarFoliage> {
        (x > 0.).then_some(FarFoliage { coverage: 0.3, ..self.0 })
    }
}
let bush = shrub_model(0).unwrap();
let land = Heath(bush.far_foliage().unwrap());
assert!(land.low_cover(5., 0., 10., 1.).is_some());
```

### Masonry underground

Give the lined room its own texture layers. Use world coordinates including
height. The last matching box wins, so a small room can override a whole complex.

```rust
use engine::prelude::*;
# fn lining(layers: GroundLayers) -> EngineResult<GroundLayers> {
let room = UnderLand { walls: 2, floors: 3 };
let layers = layers
    .with_under_land(UnderLand { walls: 0, floors: 1 })?
    .with_tiling(room.walls, Tiling::Plain)?
    .with_tiling(room.floors, Tiling::Plain)?
    .with_under_land_within(room, Vec3::new(-8., -16., -8.), Vec3::new(8., -4., 8.))?;
assert_eq!(layers.under_land_at(Vec3::new(0., -10., 0.)), Some(room));
assert_eq!(layers.under_land_at(Vec3::new(0., -20., 0.)), layers.under_land());
# Ok(layers)
# }
```

### Rock above ground

Add mass to the same signed density the near voxels use. Supply the
highest possible elevation over each intersecting rectangle, including
the middle of a span where neither pier touches the ground. Keep the
rectangle test cheap. Far tiles subdivide it on workers. A painted
world can use `GroundLayers::with_exposed_rock` to texture faces above
the road. Use the same rock layer for the whole terrain; a part of the
world with a rock of its own gets it by `with_exposed_rock_within`.
Turf on the level top of such rock: `with_rock_cap(rock, turf)`.

```rust
use engine::glam::{Vec2, Vec3};
use engine::stream::{WorldGenerator, HeightQuery};

struct Arch;
impl WorldGenerator for Arch {
    fn height(&self, _: f32, _: f32) -> f32 { 0. }
    fn density(&self, p: Vec3, ground: f32) -> f32 {
        let ridge = (64. - p.x.abs()).min(18. - p.z.abs()).min(90. - p.y);
        let opening = (30. - p.x.abs()).min(60. - p.y);
        (ground - p.y).max(ridge.min(-opening))
    }
    fn solid_above(&self, min: Vec2, max: Vec2) -> Option<f32> {
        (min.x < 64. && max.x > -64. && min.y < 18. && max.y > -18.).then_some(90.)
    }
}
assert_eq!(Arch.height_with(0., 0., HeightQuery::CeilingAbove { y: 1., reach: 80. }), Some(60.));
```

### A path above another path

```rust,no_run
# use engine::prelude::*;
# fn make() -> EngineResult<()> {
use engine::architecture::{FloorIndex, Walkway};
let span = Walkway::new(&[
    (Vec3::new(0., 4., 0.), 3.),
    (Vec3::new(2., 5., 8.), 4.),
    (Vec3::new(2., 5., 16.), 3.),
])?;
let deck = span.mesh(0.3, rgb(225, 220, 205))?.prepare();
if let Some(floors) = FloorIndex::new(&deck) {
    assert_eq!(floors.height_at(2., 8., 4.8, 5.2), Some(5.));
    assert_eq!(floors.height_at(2., 8., -0.2, 0.2), None);
}
# Ok(()) }
```

Build and index on the worker. On the owner thread use
`world.spawn_prepared(deck)` and attach a fixed body. See
`examples/high_walk` for rails and branching ribs attached to the edges.

### Trees carrying a terrace

Plan once on a worker. Use the same placement for the tree and its local
landing. Keep the floor collider on the deck. Swap only the visual tree.

```rust,no_run
use engine::{prelude::*, tree::TreeLod, vegetation::great_tree::{self, GreatTree}};
# fn build() -> EngineResult<()> {
let (plan, site) = GreatTree { seed: 73, height: 154., heading_deg: 90. }
    .plan_for_terrace().map_err(|why| EngineError::InvalidValue(why.into()))?;
let landing = plan.landing();
let approach = landing.deck + landing.out * 15.;
let inner_edge = site.center + landing.out * (site.opening_radius + 0.45);
let mesh = great_tree::mesh(&plan, TreeLod::Hero)?.prepare();
# Ok(()) }
```

Use `plan()` for an isolated landing. A full terrace uses `plan_for_terrace()`
to raise the low branches. Keep the deck outside the opening around the
leaning trunk. See `examples/great_tree` for the worker handoff, several
bridges per terrace and floor and collision checks through furnished bays.
Use `engine_procgen::great_tree` directly for layout tools without graphics.

### A wood of giants

A few huge trees 50 to 60 m apart roof the ground of a hundred common ones
each, for a small part of their triangles. Place them like any tree; the
boxes of `foot` stop a walker at the trunk and the roots. See README “A wood
of giants”.

```rust,no_run
use engine::{prelude::*, solids::fit, vegetation::great_tree::{self, GreatTree}};
# fn build(world: &mut World, places: &[Place]) -> EngineResult<()> {
let plan = GreatTree { seed: 7, height: 75., heading_deg: 0. }
    .plan_in_forest(1.3).map_err(|why| EngineError::InvalidValue(why.into()))?;
let gold = Bloom::new(rgb(226, 164, 48), 0.9);
let tree = great_tree::forest_model(&plan, Some(gold))?;
let _boxes = fit::fit(&great_tree::foot(&plan, 14.)?.build(), 1.3);
let id = world.spawn_lod(tree.lod_levels_at(75., 210., 1150.))?;
world.set_lod_places(id, places)?;
# Ok(()) }
```

### Walkable stone architecture

```rust,no_run
use engine::prelude::*;
# fn make() -> EngineResult<()> {
let m = Masonry::default();
let gate = Architecture::pointed(Vec3::new(7., 7., 1.), 4., 3., 3., &m, 1)?;
let roof = Architecture::vault(4., 3., 6., 0.5, &m, 2)?; // place at (0, 3, 3.5)
let stairs = Architecture::stair(1.8, 3., 6., 15, &m, 3)?; // at (0, 0, 0.5)
let landing = Architecture::slab(Vec3::new(2., 0.4, 2.), &m, 4)?; // at (0, 2.6, 7.5)
# Ok(()) }
```

Use the same placement for each mesh, its `solids()` and its `opening()`.
See README “Structural masonry” for room openings and rain.

## A custom material

A surface's look can be a small WGSL function. It runs inside the engine's
lit shader, so the result is still lit, shadowed and fogged. The code is
checked by `add_material`: a WGSL mistake is an error naming the line.

```rust,no_run
use engine::prelude::*;

const GLOW: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base; // what the mesh looks like without the material
    let pulse = 0.5 + 0.5 * sin(m.time * 3.0 + m.world_pos.y * 4.0);
    o.emission = vec3<f32>(0.2, 0.8, 1.0) * pulse * m.params[0].x;
    return o;
}
"#;

fn setup(world: &mut World) -> EngineResult<CustomMaterialId> {
    let glow = world.add_material(CustomMaterial::new("glow", GLOW).param(0, [1.0, 0.0, 0.0, 0.0]))?;
    let pillar = world.spawn(Shape::box_at((0.0, 1.0, 0.0), (0.5, 2.0, 0.5), rgb(40, 40, 50))?);
    world.set_custom_material(pillar, glow)?;
    Ok(glow)
}

fn every_frame(world: &mut World, glow: CustomMaterialId, power: f32) -> EngineResult<()> {
    // params[0..4] are four vec4s the game may change any frame.
    world.set_material_param(glow, 0, [power, 0.0, 0.0, 0.0])
}
# fn main() {}
```

`m` gives `world_pos`, `seen_pos` (from the camera: take `dpdx` and
`fwidth` of this one, never of `world_pos`), `object_pos`, `normal`, `view_dir`, `uv`, `time`
and `params`; return `color` (alpha used with `.see_through()`), `normal`,
`roughness`, `metallic` and `emission`. The full list is on
`engine::custom_material::MATERIAL_API`.

## An animated rectangle on a loading screen

Use the same `UiShader` on any egui painter. Keep its clone for the next screen.
The output is linear RGB and straight alpha. Pass time explicitly.

```rust,no_run
use engine::{egui, prelude::*};
fn show(world: &mut World) -> EngineResult<()> {
    let light = UiShader::new(r#"
        fn shade(uv: vec2<f32>, p: array<vec4<f32>,8>) -> vec4<f32> {
            return vec4<f32>(uv, 0.5 + 0.5 * sin(p[0].x), p[0].y);
        }
    "#)?;
    world.show_loading(LoadingScreen::new(move |ui, frame| {
        let mut p = [[0.; 4]; 8];
        p[0] = [frame.time, frame.alpha, 0., 0.];
        light.paint(&ui.ctx().layer_painter(egui::LayerId::background()), ui.ctx().screen_rect(), p);
    }));
    Ok(())
}
```

## Rules that save you a debugging session

1. **Spawn in `if frame.first`, not every frame.** Spawning in the frame
   body adds a new entity 60+ times a second. Keep ids and move them.
2. **Many copies of one thing: one spawn, many places.** Use
   `world.spawn_lod_at(model.lod_levels(), &places)` or
   `spawn_instanced` + `set_instances`, not thousands of `spawn` calls.
3. **Generate models once.** Tree, rock and texture generators are slow;
   build them in setup, with `build_all` to use every core.
4. **Use `frame.dt` for motion.** Never assume 60 FPS; examples run with
   vsync off.
5. **Run release builds** (`cargo run --release -p <name>`). Debug builds of
   the renderer and generators are very slow; a game crate should set
   `[profile.dev.package."*"] opt-level = 3`.
6. **Paths are relative to the working directory**, and asset loads refuse
   paths outside it. `tools/verify.py` runs examples from their own folder.
7. **Physics owns a dynamic body's place.** Set the place, then
   `world.add_body(id, Body::dynamic())?`. After that the simulation
   overwrites `set_place`: move it with `world.push(id, impulse)` or
   `set_body_velocity`, or use `Body::kinematic()` for things you move by
   hand (doors, platforms, a sweeper arm).
8. **Read the error.** `EngineError` messages say what was wrong (bad
   number, unknown entity, limit hit). Don't wrap them in `unwrap`.
9. **Loop over a list of ids when the loop changes the world.**
   `for id in world.ids_with::<Health>() { ... world.despawn(id); }`, not
   `for (id, h) in world.query::<Health>()` (that borrows the world).
10. **Build meshes around the origin and place the entity.** A mesh made
    at `(3, 0, 3)` (`Shape::box_at((3.0, 0.0, 3.0), ...)`) still has its
    entity at `(0, 0, 0)`: `transform()` and distance checks see the
    origin. Make it at `(0, 0, 0)`, then `set_place` it. The exception is
    a thing that turns about an edge (a door, a lid): put that edge at the
    origin, so yaw turns it there (see the door recipe).
11. **Ground height comes from the terrain you made.** Use your height
   function (`HeightField::height_at`, your own noise) or
   `world.cast_ray(...)` to place things on the ground.
12. **Never design a 3D scene without a reference picture.** First, before
    any code, have an image model draw a few views of the scene from its
    description alone: inspiration for composition, not a spec. Then block
    the scene out, shoot it with `tools/verify.py`, and have an image model
    repaint that same frame (same camera, every shape kept) into how it
    should look. Keep the picture beside the scene and compare after every
    pass: the difference is the work list, and what the engine cannot draw
    becomes an engine feature. Do this for everyday views (random player
    cameras), not only the hero shot.
13. **Almost nothing is smooth (Arnd, 2026-12-11).** Rock, earth,
    walls, floors, wood, bark, cloth and metal are broken up at every
    scale: chips, cracks, grain, joints, wear, stains, and small
    things lying about. A smooth surface or a bare floor is an exception,
    kept on purpose for things that really are smooth (polished stone,
    glass, still water, a magic surface). When a shot looks clean beside
    its reference, the missing detail is the work list: relief in the
    shape, a texture set with a normal map, and dressing and clutter
    placed by rules. A reference usually holds many times the detail of a
    first pass, so look for it, count it, and close the gap.
14. **One copy of the small things.** Seeded random numbers and hashes
    come from `engine::rng` (`SplitMix64`, `splitmix64`, `lowbias32`,
    `hash2i`, `smoothstep`), threads that build or load in the background
    from `engine::parallel::spawn_background` or `Job` (they mark the
    thread low priority, which a hand-made thread forgets), and `ENGINE_*`
    switches from `engine::env`. In the renderer, bind group layout
    entries, samplers and one-buffer bind groups come from
    `render::gpu_kit` (`kit::uniform`, `kit::storage`, `kit::texture`,
    `kit::sampler`, `kit::linear_sampler`, `kit::buffer_bind`); write an
    entry out in full only when it is unusual (dynamic offsets,
    multisampled). Don't write another copy into a module: copies drift,
    and a drifted constant changes every seed's look. Easing curves, short
    turns, sRGB, `#rrggbb`, name hashes, threads and switches are guarded:
    a second copy stops the build and names what to use (`engine/build.rs`).
    A game guards itself the same way: `engine_seams` as a build dependency
    and `guard(&[MATHS, PROGRAM].concat())` (`PROGRAM`: threads and
    switches), with its own seams beside them. First choice is
    still a private field or a type; a seam is for what those cannot catch.
    Where a second place is right, write `// seam-ok: <why>`.
15. **Rock is broken, not moulded (Arnd, 2026-12-18: "rounded rock
    disease").** Noise, smooth ramps and a voxel grid each round a shape
    off, so rock made of them looks like soap, whatever the scene asks
    for. Make rock from planes: beds, joints on fixed strikes, steps, flat
    faces a little out of true (`CliffFace` does; `CliffFace::worn` is the
    exception and has to be asked for). Put nothing finer than the grid
    into a density: it comes out as lumps. Finer breaks belong to the
    texture set and to flat-faced meshes laid on the wall. Steep voxel
    ground is shaded by the planes of its own triangles.

## Where to find things

| You want | Look at |
|---|---|
| The level to aim for, all features on one page, and what they cost at 4K | [docs/WHAT_ENGINE_CAN_DO.md](docs/WHAT_ENGINE_CAN_DO.md) |
| A new game or example in this repo | `python tools/new_example.py <name> "<what it shows>"` (makes the crate from the skeleton above and adds it everywhere it must be listed) |
| A finished scene to copy from: hillside, track, crag, wood and lake, with its reference pictures (`docs/starter`) | `examples/starter` |
| Terrain you can dig | README "Destruction", `examples/voxel_destruction` |
| An endless streamed world | README "Huge streamed worlds", `examples/open_world` |
| Far land that shows what grows on it, past where grass, flowers and bushes are drawn (`WorldGenerator::low_cover`, `far_foliage`) | README "Huge streamed worlds" (grass, "Distant foliage") |
| Loose stones, pebbles and grit lying on painted ground near the player: a desert floor, a scree, a stony track (`GroundLayers::with_stones`, `Stones`) | README "Huge streamed worlds" (painted ground), `examples/open_world` |
| GPU-driven biome ground clutter (pebbles, broken stone, twigs, leaves, mushrooms, ferns, reeds, fen tussocks) placed by painted layers, slope, altitude and clumping (`GroundLayers::with_scatter`, `ScatterRule`, `ScatterKind`) | README "Huge streamed worlds" (painted ground), `examples/open_world` (`ENGINE_OPEN_WORLD_SCATTER=1`) |
| Cave walls and floors in their own rock, not the paint of the land above (`GroundLayers::with_under_land`, `UnderLand`) | README "Huge streamed worlds" (painted ground) |
| Mesas, buttes and canyon country: flat tops, sheer banded cliffs, talus (`landform::Mesas`, `GroundLayers::with_strata`) | README "Mesas and buttes" (after painted ground) |
| Physics, throwing, explosions | README "Physics", `examples/physics` |
| Trigger zones, layers, overlap queries | README "Triggers, layers and shape queries", `examples/gameplay` |
| A player that walks, jumps, climbs stairs | README "Characters you walk", `examples/gameplay` |
| A player that swims, dives and wades out of water (`Character::swims`, `World::set_water_level`) | README "Swimming characters" (after "Characters you walk") |
| A player that climbs walls and cliffs, pulls itself onto ledges and boxes, climbs down (`Character::climbs`, `World::let_go`) | README "Climbing characters" (after "Swimming characters") |
| Trees, rocks and fences that stop the player and mobs (cheap solids on streamed land, `world.slide` for movers without physics) | README "Solid trees, rocks and fences", `examples/open_world`, and the recipe below |
| Doors, ropes, hinges, sliders | README "Joints", `examples/gameplay` |
| HUD text, health bars, menus, crosshair | README "Game UI (HUD)", `examples/gameplay` |
| A chevron over the name of the selected target, shown at any distance and kept clear in a crowd (`Label::mark`, `hud::chevron`) | README "Text in the world" |
| Screens, dials and displays in the world with live numbers: lines, arcs and lettering painted in code (`Canvas`, `World::update_texture_rgba`) | README "Screens with live numbers" |
| Names over things, damage numbers | README "Text in the world", `examples/gameplay` |
| Animation states (idle/walk/attack rules, footstep events) | README "Animation state machines", `examples/anim_states` |
| Gaits that change smoothly with speed, strafing and walking backwards (blend spaces) | README "Blend spaces", `examples/anim_states` |
| A swing while running, a flinch on any stance (upper-body and additive layers) | README "Animation layers", `examples/characters` |
| Creatures that stand and lie on a slope: every foot on the ground, a beast tipped with the hill, the dead along it (`World::set_footing`) | README "Any body on uneven ground" |
| Creatures that move stiffly, with nothing made per creature: weight, breath, swinging tails and a recoil from blows (`AnimGraph::lively`, `World::strike`) | README "Life on top of the clips" |
| Creatures that stand about: looks, scratches and shifts of weight between rounds of the idle clip (`AnimState::now_and_then`) | README "Moves and deaths for any body" |
| Attacks shared by every body of a kind, and deaths that fall away from the blow (`anim_moves::Move`, `anim_moves::lend`, `anim_fall::fall`, `AnimState::struck`) | README "Moves and deaths for any body" |
| A head that looks at things, a chest that aims, a hand on a door or on the other hand (look-at, aim, hand IK) | README "Look-at, aim and hand IK", `examples/characters` |
| Glass and other see-through things | README "See-through things", `examples/glass` |
| Lava, holograms, force fields: your own shader code | README "Custom materials", `examples/materials`, and below |
| Characters, animation, foot IK | README "Character animation", `examples/characters` |
| Garments and armour on a character (outfit changes) | README "Outfits" (`AnimatedModel::attach_meshes`, `World::set_animated_model`) |
| Garments that never clip through the skin or each other in any pose, and a test that proves it (`AnimatedModel::dress`, `dress::clipping`) | README "Outfits" (clothes that never clip) |
| Skirts, robes and hems that hang and swing as cloth and give way to the legs, for every garment with nothing per garment (`AnimatedModel::cloth`, `cloth::Cloth`) | README "Outfits" (loose cloth moves as cloth) |
| Skin, hair and cloth on characters | README "Materials in depth" (`SurfaceLook`, `AnimatedModel::set_look`) |
| AI walking around obstacles | README "Navigation", `examples/navigation` |
| Many people | README "Crowds", `examples/crowds` |
| People who step round the player and whom one cannot walk through (`CrowdProfile::making_way`, `World::set_crowds_make_way`) | README "Crowds" |
| Farm animals in paddocks, yards and pastures: herds that graze, wander and lie down (`Herds`, `plan_livestock`) | README "Herds", `examples/village` (`VILLAGE_VIEW=paddock`) |
| Wild herds on open land: they graze from pasture to pasture, mothers with young, watchers that call, and all flee a danger together (`Herd::wild`, `Herd::young`, `Herds::set_dangers`, `Herds::take_events`) | README "Herds" (wild herds) |
| House cats in a town that sit, groom, nap, hunt, climb barrels and fences, visit a still player and dart off when rushed (`Cats`, `settlement::perches`) | README "Cats", `examples/village` (`VILLAGE_CATS=<glb>`, `VILLAGE_VIEW=cats`) |
| Townsfolk going about their day: homes, trades, work at forges, stalls and wells, the inn of an evening, guards on watch (`TownLife`, `Townsfolk`) | README "Townsfolk", `examples/village` (`VILLAGE_PEOPLE=1`) |
| Lights at night | README "Lamps", `examples/lamps` |
| A lake of lava or a sea of light that lights cliffs, bridges and bodies from below and makes the air over it glow (`World::set_floor_glow`, `FloorGlow`) | README "A floor that glows" (under "Lamps") |
| Halls and caves under the land that stay readable between torches: a faint light from everywhere and a mist (`World::set_under_land_light`) | README "Faint light and mist in caves" (under "Lamps") |
| Particles, fire, sparks | README "Particles", `examples/particles` |
| Sound and music | README "Sound", `examples/audio` |
| Sound made while it plays: generated music, a synthesizer, a stream (`LiveSound`, `world.play_live`) | README "Sound" (live sounds) |
| What the player says into a microphone, for voice chat or a level meter (`Microphone`) | README "Sound" (a microphone) |
| Sounds aboard something that moves: on an entity in its own metres, through open and shut doors, silence in empty space, ears that stay aboard while the camera is outside (`PlaySound::offset`, `AudioScene::set_air`, `World::set_ears`) | README "Sound" (aboard a ship) |
| Recorded music and other long sound files, played while they are read (`SoundStream`, with a clock to go on from later) | README "Sound" (streamed sounds) |
| Save and load | README "Save and load" |
| A start that is slow because it makes the same things every time (towns, height maps, dressed people): made once, kept on disk, made anew by itself after an update (`engine_shelf`: `Shelf::fetch`, `#[derive(Keep)]`, `Print`; the ground round a place: `WorldStream::surroundings`) | README "Slow results kept on disk between runs" |
| Leave a session for the menu, or switch characters, without starting the program again: the scene goes, settings stay, old ids name nothing (`World::reset`) | README "Back to the menu without restarting" |
| Models from files (glTF, GLB) | README "Load a model", `examples/model_viewer` |
| Breakable buildings | README "Breakable buildings", `examples/buildings` |
| Waves that roll in, break and run up every open beach, and leave harbours calm (`Sea::with_surf`, `Surf`) | README "Waves that break on the beach", `examples/coast` (`ENGINE_COAST_VIEW=breakers`) |
| Kelp, sea grass and corals that swing with the waves; a mesh shaded round without losing its sharp edges (`Mesh::sway_in_current`, `Mesh::smooth_normals`) | README "Under water" |
| Still water in a cave, cistern or basin: a pool at one level that nothing drains, drawn like the lakes and swum in (`StillWater::fill`, `World::add_still_water`) | README "Still water in caves, cisterns and basins", `examples/glow_cave` |
| Water that pours, fills basins and follows a gravity field (3D) | `examples/fluids` |
| Stone and other surfaces that hold up from close by | `examples/materials_up_close` |
| Auto exposure: eyes that adjust to dark tunnels and bright sun | `examples/eye_adaptation` |
| Sunbeams and moonbeams: light shafts through trees and windows | `examples/light_shafts` |
| A real sky and air, like Unreal's Sky Atmosphere: sky colours, sun colour, sky light and aerial perspective from the air | README "A physically based atmosphere" (`World::set_atmosphere`) |
| Real clouds with depth (cumulus lit by the sun and sky) | README "Volumetric clouds" (`World::set_volumetric_clouds`) |
| A themed, animated game UI (HUD, inventory, journal, map) from a skin file | `examples/ui_skin` |
| Windows, books and modal questions that never collide (one page at a time, nothing shown or clicked under it), take clicks, the wheel and Escape in drawing order, with a close button, and never leak input to the HUD or the world (`ui.window(Window::titled(..))`, `frame.ui.escape_for_game()`, `ui.wheel_rect`) | README "Windows and input in the skinned UI" |
| A menu bar of small window buttons (inventory, map, journal, settings) with each window's key under it and in a tooltip (`ui.menu_bar`, `MenuIcon`, `MenuBarLayout`) | README "Skinned game UI", `examples/ui_skin` |
| Spell effects: fireballs, frost, shadow curses, heals, lightning, sigils, looks on bodies, sounds (effects as JSON) | README "Spell effects", `examples/spell_fx` |
| A painted magic circle on the ground under a caster or in the air before a hand, in twelve designs, following slopes and steps (sigil shape `seal`, `FxLine::seal`, `SealArt`) | README "Spell effects" (`sigil`), `examples/spell_fx` |
| Invisibility and hiding: a body turned to glass that bends the scene behind it, with no shadow; what it holds drawn in no pass (`BodyFx::veil`, body layer look `veil`, `World::set_unseen`) | README "Spell effects", `examples/spell_fx` (`SPELL_FX_BODY=veil`) |
| Ghosts, spirits and wraiths: a body of light or shade one sees through, with glowing edges and a torn, drifting hem, and no solid picture or shadow (`BodyFx::ghost`, `density`, `fray`) | README "Spell effects", `examples/spell_fx` (`SPELL_FX_BODY=ghost`) |
| Field walls of stacked stones (dry-stone walls with coping) | `examples/drystone_walls` |
| Towns and villages: streets, plots, houses, trades and fixtures from a seed; walls; the fields, farms and paddocks round them (`TownSite::farmland`) | `examples/village` |
| An orc war town (Grom-Vash): banded basalt blockwork under flat crenellated roofs, a stepped keep, a duelling arena in the market, braziers, banners, bone totems, litter of bones, fallen blocks and dry scrub down the streets, chained standing stones at the gates (`Culture::orc_fortress`, `settlement::fortress`, `TownPlan::fortress`: `fires()`, `solids()`) | `examples/village` (`VILLAGE_SEED=1 VILLAGE_CULTURE=orc_fortress VILLAGE_SIZE=3`, views `arena`, `keep`, `lane`, `aerial`) |
| A small open camp for mobs, bandits or hunters: cook fire, hide lean-tos, bone totem, and the spots where its people sit, sleep and keep watch (`camp::plan_bivouac`, `CampPlan::spots`, `solids`) | README "Towns" (`settlement`), `examples/village` (`VILLAGE_CULTURE=bivouac`) |
| Inside a town's inns, shops and temples: furnished rooms you walk into, at game size (`settlement::interior`, `TownLook::interiors`); a town's houses, walls and furniture as colliders (`draw::spawn_town_solids`); a town built in the background and handed over a few pieces a frame (`draw::prepare_town`, `PreparedTown::spawn_some`) | `examples/village` (`VILLAGE_VIEW` inn, hearth, kitchen, shop, temple or walkin) |
| Shadows near and far: contact shadows, towers casting a kilometre away | `examples/shadows` |
| The whole view as an oil painting whose strokes lift off (`World::set_painted`, `Painted`), and brushstrokes for your own shader (`brush::BRUSH_WGSL`) or over a picture on the screen (`UiShader::pictured`, `UiPicture`) | README "The view as a painting" |
| A soft background behind a character, streaks on fast movement (depth of field, motion blur) | README "Depth of field and motion blur", `examples/characters` |
| Sea fog that drifts over the land in banks with clear lanes, not as a filter (`LocalFog::banks`, `FogBanks`) | README "Fog that sits in places", `examples/local_fog` (`LOCAL_FOG_VIEW=banks`) |
| Fog that sits in places: ground mist, haze in a hall, smoke in a room, fog banks, lit by sun, sky and lamps | `examples/local_fog` |
| Clouds that cover the sun, drifting cloud shadows on the land, rays fanning from the gaps | `examples/cloud_shadows` |
| Eyes that live up close: blinks, darts, a gaze leading the head, wet eyes with depth | `examples/eyes` |
| A doorway to land kilometres away in a streamed world (portal far side loaded and drawn) | `examples/portal_world` |
| Stumps and fallen logs among the trees, in each species' own bark (`stump_model`, `log_model`) | README "Engine modules" (`vegetation`), `examples/open_world` |
| Wild plants by kind of land, 51 of them: jungle leaves and heliconias, fen sedge, cattail and mangrove, bluebells, foxgloves, toadstools and hollow logs, lavender, poppies, gorse and broom, cacti, agave, Joshua and dragon trees, heather, edelweiss and gentian (`wild_plant_model`, `WildPlant`); how to bring in another | README "Engine modules" (`vegetation`), `engine/assets/plants/README.md`, `examples/vegetation` (`ENGINE_VEG_STAND=Wild:Gorse,Heather` or `Jungle`) |
| Ferns (bracken) on forest floors and shady banks (`fern_model`) | README "Engine modules" (`vegetation`), `examples/vegetation` (`ENGINE_VEG_NEW=3`) |
| Reeds (bulrushes) in the shallows of lakes and ponds (`reed_model`) | README "Engine modules" (`vegetation`), `examples/vegetation` (`ENGINE_VEG_NEW=5`) |
| Hedgerows along fields and lanes: clipped or grown out, on an earth bank, in blossom, sections that join without a seam along a line, with solids (`hedge_model`, `Hedge`, `HedgeModel::places_along`) | README "Engine modules" (`vegetation`), `examples/vegetation` (`ENGINE_VEG_NEW=7`) |
| Fen and swamp trees the opposite of pristine: hung with moss, lichen-crusted, thin sickly crowns, dead snags, mossy logs; fire-charred trunks, stumps and logs (`tree_model_decayed`, `Decay::fen()`, `Decay::dead()`, `Decay::char_m`, `deadwood_model_mossy`, `deadwood_model_charred`) | README "Engine modules" (`vegetation`), `examples/vegetation` (`ENGINE_VEG_NEW=9`) |
| Weeping willows whose tresses hang to the ground, near and far (`TreeSpecies::Willow`) | `examples/vegetation` (`ENGINE_VEG_NEW=6`) |
| Mediterranean trees: umbrella-crowned stone pines and silver-green, twisted olives (`TreeSpecies::StonePine`, `TreeSpecies::Olive`) | `examples/vegetation` (`ENGINE_VEG_NEW=12`) |
| Swamp trees: bald cypresses on hugely flared, fluted feet, shrouded in curtains of grey Spanish moss that end above the water (`TreeSpecies::BaldCypress`, with `Decay::fen()`) | `examples/vegetation` (`ENGINE_VEG_NEW=13`) |
| Butterflies, songbirds that lift off, fireflies, midges, moths round lamps (small ambient life) | `examples/critters` |
| Birds as a sign from afar: crows, vultures or gulls circling over a carcass, a burst of birds out of a wood where somebody walks (`Critters::set_circles`, `Critters::flush`) | README "Small life", `examples/critters` (`ENGINE_CRITTERS_VIEW=circle` or `flush`) |
| A loading screen that never stutters, however long a loading step takes | `examples/loading_screen` |
| Seeded random numbers and hashes that are the same on every machine (`rng::SplitMix64`, `rng::hash2i`, `rng::smoothstep`) | `procgen/src/rng.rs` |
| A result built on a background thread and picked up later without a hitch (`parallel::Job`, `parallel::spawn_background`) | `engine/src/parallel.rs` |
| Reading a debug switch the engine's way: one meaning of on/off, typos stop the run (`env::flag`, `env::number`, `env::verify_run`) | README "Environment variables" |
| Gorges, road cuts and cliffs whose walls stand in rock beds and jointed blocks, not smooth (`WorldGenerator::cliff_face`, `CliffFace`) | `examples/cliff_faces` |
| Lava rock: molten rock glowing in the cracks of a painted ground layer, the heat crawling downhill and breathing (`GroundLayers::with_glow`, `Glow::lava`) | README "Huge streamed worlds" (painted ground), `examples/cliff_faces` (`CLIFF_GLOW=1`) |
| A follow camera that swings into a willow, a bush or a hedge and still shows the player: leaves on the line of sight dissolve (`World::set_leaf_clearance`) | README "Light and atmosphere", `examples/vegetation` (`ENGINE_VEG_STAND=Willow ENGINE_VEG_CLEAR=2`) |
| Tracks through a meadow and beds in the grass: blades laid flat the way somebody went (`World::set_trodden`, `Trodden`) | README "Trodden grass", `examples/open_world` (`ENGINE_OPEN_WORLD_TRODDEN=1`) |
| Snow lying on trees, rocks, roofs and props where the land is cold, bare under a roof (`World::set_snow_cover`, `SnowCover`) | README "Snow on what stands in the land", `examples/vegetation` (`ENGINE_VEG_SNOW=0.7`) |
| Doorways whose far side is drawn only up close, a coloured opening farther away (`World::set_portal_view_distance`, `Mesh::opening_colour`) | README "Doorways drawn only up close", `examples/portal_world` (`PORTAL_WORLD_VIEW_M=10`) |
| A rift at a caster that shows a pocket world of another plane: a small animated space behind a torn opening (Mesh::rift_opening, named spaces, view-only portals; shader materials and particles draw through it) | `examples/rift_planes` |
| Wonders under the ground: glow-jellies and wisps that carry their own light, glow-worm ceilings (`LivingLights`, `Swarm`, `GlowCeiling`); glowing branching veins over any rock, broken geodes, crystal clusters (`grow_veins`, `vein_material`, `geode`, `crystal_cluster`) | `examples/glow_cave` |
| Round stone towers, lighthouses, columns and spires: whole, sheared clean along a slanted plane, or snapped off (Architecture::tower, Tower, Shear) | `examples/masonry_towers` |
| Bodies of water that are not lakes: a water spirit, a jet, a wave, an ooze made of blobs that melt together, refracting and foaming (FxLiquid, LiquidBlob) | `examples/liquid_shapes` |
| Curved walkways, railings and branching supports | `examples/high_walk` |
| Monumental trees with permanent terrace anchors | `examples/great_tree` |
| A wood of giants: a few 75 m trees with wide crowns far apart, light enough to stand by the hundred (`GreatTree::plan_in_forest`, `great_tree::forest_model`) | README "A wood of giants", `examples/vegetation` (`ENGINE_VEG_STAND=Giants`) |
| Large waterfalls with moving curtains, foam and mist | `examples/waterfall` |
| Road signposts in the style of the people who live nearby: lettered boards with place names and distances that point down the real roads, ten looks (human, halfling, orc, goblin, drakeborn, elf, sylvan, dwarf, giantkin, umbral) (`settlement::signpost`, `SignStyle::preset`) | `examples/signposts` |
| A window in a dialog or a panel that shows a small scene of its own (a training ground, a character on a plinth), drawn from its own camera while the world goes on, spell effects included (`World::set_screen_view`, `ScreenView`, `World::screen_view_point`, `FxPlay::in_space`, `Window::pane`) | `examples/screen_view` |
| World text on plaques, pages, gates and curved walls (Inscription) | `examples/inscriptions` |
| Faces that flicker and things that hang in the air, found by a tool instead of by eye (`ENGINE_ZFIGHT=1`, `ENGINE_FLOATING=1`; in tests `ZFightCheck`, `FloatCheck`) | README "Finding z-fighting" and "Finding things that hang in the air", `examples/zfight` |
| Things that look solid and that one walks or swims through, found by a tool instead of by eye (`ENGINE_WALK_THROUGH=1`; in tests `World::find_walk_through_with`), and a body for any model taken from its own shape (`solids::fit::fit`; `solids::gaps::Gaps` where boxes laid by hand leave some open) | README "Finding what one walks through" |
| Bodies and open strips drawn from the wrong side, which vanish from where one stands (in tests: `World::find_inside_out`, and `World::find_turned_over` for open pieces such as moss, cloth and ledges) | README "Finding bodies drawn inside out" |
| Bodies that jump, shake or snap a joint as they move, found by a tool instead of by eye (`ENGINE_JITTER=1`; in tests `JitterCheck`, `jitter::Track`); clips with jerks in them made smooth (`AnimatedModel::smooth_clip`) | README "Finding bodies that jump or shake" and "Character animation" |
| Walls that go from dark to lit in one frame as one walks past, found by a test instead of by eye (`light_jumps::LightCheck`) | README "Finding lamplight that jumps" |
| Streamed land that changes while the game runs: a crater, a landslide, a raised wall (`World::refresh_land`) | README "Land that changes while the game runs" (under "Huge streamed worlds") |
| A tide: the sea of a streamed world draws back and returns (`World::set_tide`) | README "Tides in a streamed world" (under "Huge streamed worlds") |
| A road, a market and fields painted on streamed land, with the paint kept in video memory (`World::set_ground_store`) | `examples/painted_ground` |
| Rivers and brooks whose water shows its current, in a colour of their own beside the sea; narrow brooks left off far land (`Water::set_inland`, `WaterBody`, `WorldGenerator::water_width`) | `examples/running_water` |
| A giant of gas whose bands and storms flow and that a ship can dive into (`PlanetFace::gas`, `Planet::weather_s`); suns of every kind with spots, flames and a corona (`SunFace`); total eclipses | README "Open space", `examples/deep_space` (`DEEP_SPACE_VIEW=storm`, `dive`, `suns`, `totality`) |
| A planet of full size that shows its real continents, clouds and city lights from far off, from its moon and on the way in (`PlanetPicture::of`, `Planet::picture`, `World::globe_shown`) | README "Open space" |
| Nebulae with depth that stay crisp: nurseries of stars with pillars, burst stars, rings of dying stars, dark clouds (`Nebula`, `SpaceSky::nebula`); rings of a planet down to their ice, which one can fly through (`PlanetRings`, `PlanetRings::ice`) | README "Open space", `examples/deep_space` (`DEEP_SPACE_VIEW=nebula`, `relics`, `rings`) |
| Open space: your own stars, a galaxy's glow, suns, planets with air, clouds, cities and rings, eclipses, rushing stars, and leaving the air without a cut (`World::set_space_sky`, `SpaceSky`) | `examples/deep_space` |
| A ship that flies through a whole solar system: planets and moons on their orbits in exact numbers, steering by hand or by autopilot, orbits under real gravity, landing (`StarSystem`, `Ship`, `SpaceAnchor`) | README "Flying through a solar system", `examples/star_flight` |
| Land that curves: the inside of a ring that rises ahead and meets overhead, or a small planet that falls away (`World::set_land_curve`, `LandCurve`), with sun shadows, rays and flight that follow the bend (`LandCurve::gravity`, `World::set_keeps_shape`), and land that ends at an edge (`StreamSettings::land_within`) | `examples/ring_land` |
| A shadow far too large for the shadow maps, handed in as a picture of the land: a ring's walls, a mountain, a city in the sky (`World::set_land_shade`, `LandShade`) | README "Land that curves", `examples/ring_land` |
| Weightlessness: drifting, thrusters, pushing off walls, holding on, magnetic boots, and a camera with no up (`Character::floats`, `World::float_move`, `World::push_off`, `FreeLook`) | `examples/zero_g` |
| The exhaust of a ship's engines, thrusters and rockets, driven by one throttle, near and far (`Plume`, `World::plumes_mut`) | README "Exhaust plumes", `examples/ship_drives` |
| Very large things that are not land, loaded in pieces with a far version: ships kilometres long, stations, rings (`World::spawn_in_pieces`, `PieceSource`) | README "Very large things loaded in pieces", `examples/long_ship` |
| Ground that is truly round: a small moon, a hollow asteroid, the inside of a drum, with grass, paint, digging, climbing and swimming on every side (`WorldStream::round`, `RoundGenerator`, `Round`, `World::set_water_depth`) | `examples/small_worlds` |
| Several grounds in one world: moons beside each other, a garden on a tilted deck, each streamed, dug and walked on, with its own up (`World::add_land`, `World::land_gravity`) | `examples/many_worlds` |
| Ground that moves: a moon on its way round, a station that spins, a garden on a ship, with trees, grass, houses and people on it (`World::set_land_place`, `World::set_camera_land`) | README "Lands that move and spin", `examples/many_worlds` |
| Walking on walls and ceilings: a room with rounded corners lived in on all six sides, a path of any shape from its mesh, gates on a wall, and nobody ever stuck (`World::add_walk_surface`, `RoundedRoom`, `WalkMesh`, `Upright`, `World::travel_upright`) | README "Walls and ceilings to walk on" (after "Weightless characters"), `examples/wall_walk` |
| Modern and future cities from a seed: river, coast, streets, parks, old town, towers, with rooms behind the windows, from the air down to the pavement, with traffic and people, fitted round places of your own (`engine::city`, `City`, `CitySpec::keep_out`, `CityTraffic`, `CityPeople`); the same fronts on your own floor plans (`Buildings`) | README "Modern and future cities", `examples/city` |
| Hundreds of cities on a full-size planet, their lights seen from orbit, each walked in once one lands (`city::SettledGlobe`, `GlobeCities`, `find_sites`, `sites_at` for places of your choice), and any glow on a planet's night side (`GlobeGenerator::lights`) | README "Cities on a planet of full size", `examples/planetfall` (`PLANETFALL_CITIES=400`) |
| A planet of full size: from orbit to its ground and back up without a break (`World::set_globe`, `LivingGlobe`, `GlobeGround`, `Chart`) | README "A planet of full size", `examples/planetfall` |
| A planet with a map of your own: continents drawn in a few strokes, worn by rain and rivers, each river from its spring to the sea (`tools/planet/make_atlas.py`, `globe::Atlas`, `LivingGlobe::on_map` for a real one, `GlobeGenerator::water`, `globe::relief`) | README "A planet of full size" |
| The inside of something very large to walk through, loaded room by room: a ship with many decks, a station, a castle (`World::spawn_interior`, `InteriorPlan`, `Doorway`) | `examples/ship_decks` |
| Asteroids, belts of drifting rocks, moons without air and comets, from far away to under one's boots (`World::spawn_asteroid`, `World::add_drift`, `AirlessGlobe`, `Comet`) | README "Asteroids, drifting rocks, airless moons and comets", `examples/space_rocks` |
| A jump between star systems: a whole galaxy of stars with their places (`StarField`), space that bends round a ship (`SkyLens`), rings of bent space (`Ripple`), the sight and hearing of someone hurt (`Dazed`) | `examples/star_jump` |
| Things one drives: cars and rovers on sprung wheels, hovering cars, getting in and out, a driver of your own, a camera (`World::add_vehicle`, `drive`, `drive_to`, `board`, `leave`, `VehicleView`) | README "Vehicles one drives", `examples/vehicles` |
| A screen in the world that shows a live camera picture: what lies ahead of a ship, a door camera, a mirror, straight down for a landing (`World::create_feed_texture`, `World::set_camera_feed`, `CameraFeed`) | `examples/camera_feed` |
| Speed and quality settings | README "Quality and performance" |
| Debug switches (`ENGINE_*`) | README "Environment variables" |

The API docs are in the code: `cargo doc -p engine --open`, or read the
`///` comments in `engine/src/`. Search for a method with
`grep -rn "pub fn <name>" engine/src`.

### A creature that lives, and dies by the last blow

```rust,no_run
use engine::prelude::*;
use engine::anim_fall::fall;

/// On the loading thread, once per model. "Idle" and "Walk" are its clips.
fn alive(model: &mut AnimatedModel) -> EngineResult<AnimGraph> {
    let life = Liveliness::of(model);
    for (name, blow) in [("falls back", Vec3::NEG_Z), ("falls forward", Vec3::Z)] {
        model.clips.push(fall(model, &life.rig, name, "Idle", blow)?);
    }
    Ok(AnimGraph::new("idle")
        .state(AnimState::looped("idle", "Idle"))
        .state(AnimState::looped("walk", "Walk").match_speed("speed", 1.4))
        .state(AnimState::struck("death", [(Vec3::NEG_Z, "falls back"), (Vec3::Z, "falls forward")]).lifeless())
        .transition("idle", "walk", When::above("speed", 0.2))
        .transition("walk", "idle", When::below("speed", 0.15))
        .transition_any("death", When::flag("dead", true))
        .lively(life))
}
/// It stands on a slope as it is, near the camera (`life.rig` once per model).
fn stand(world: &mut World, wolf: EntityId, life: &Liveliness, near: bool) -> EngineResult<()> {
    world.set_footing(wolf, near.then(|| life.rig.clone()))
}
/// A blow lands. Strike first, then set the flag: the fall follows the blow.
fn hit(world: &mut World, wolf: EntityId, at: Vec3, toward: Vec3, dies: bool) -> EngineResult<()> {
    world.strike(wolf, at, toward, 0.6)?;
    world.set_anim_flag(wolf, "dead", dies)
}
# fn main() {}
```

### Out in space, and up to it

Bake the stars and the glow once on the loading thread. Then set the sky
again each frame with the planets where they are now. See README "Open space".

```rust,no_run
use engine::prelude::*;

fn galaxy(seed: u64) -> EngineResult<SpaceSky> {
    let band = GalaxyGlow::new(seed as u32);
    let glow = SkyGlow::from_fn(512, |d| band.light(d))?;
    let stars = scattered_stars(seed, 60_000, Some(&glow)); // or your own Vec<SkyStar>
    Ok(SpaceSky::new(stars).glow(glow))
}
/// `up`: metres above the ground at y = 0, from a meadow to orbit.
fn show(world: &mut World, galaxy: &SpaceSky, up: f32) -> EngineResult<()> {
    let home = Planet::new((0.0, -6.4e6, 0.0), 6.4e6, PlanetFace::living(3).cities(0.6))
        .air(PlanetAir::default());
    world.set_space_sky(Some(
        galaxy.clone() // shares the stars and the glow
            .sun(SkySun::new((0.8, 0.4, 0.2), 5800.0))
            .planet(home)
            .with_air(SpaceSky::air_above(up, 5500.0)),
    ))
}
# fn main() {}
```

### A jump to another star

Make the system ahead beside the game while the way between is on the screen.
See README "From star to star" and `examples/star_jump`.

```rust,no_run
use engine::parallel::Job;
use engine::prelude::*;
use std::sync::Arc;

/// The sky over `star` takes a moment: begin it before the jump.
fn aim(field: Arc<StarField>, star: FieldStar) -> std::io::Result<Job<SpaceSky>> {
    Job::start("next sky", move || SpaceSky::new(field.sky_from(star.at, 7.5)))
}
fn gone(world: &mut World, ship: Vec3) -> EngineResult<()> {
    world.send_ripple(Ripple::new(ship, 6.0).speed(105.0).bend_deg(5.0))?;
    world.set_dazed(Some(Dazed::by(1.0))) // and less each frame, then None
}
# fn main() {}
```

### From orbit to the ground of a planet

One rule makes the whole planet; `GlobeGround` lays land to walk on wherever
the eye comes down. Keep places in `f64` from the planet's middle. See README
"A planet of full size" and `examples/planetfall`.

```rust,no_run
use engine::glam::DVec3;
use engine::globe::{Chart, Globe, GlobeGround, LivingGlobe};
use engine::{prelude::*, stream::StreamSettings};

fn planet(world: &mut World) -> EngineResult<GlobeGround> {
    world.set_physical_sky(Some(PhysicalSky::at_hour(10.0)));
    world.set_atmosphere(Some(Atmosphere::earth()))?;
    world.set_globe(Some(Globe::new(LivingGlobe::new(11))))?;
    Ok(GlobeGround::new(StreamSettings::default())) // .terrain(..).dress(..)
}
/// Every frame: `high` metres above the sea over `spot`, looking along `yaw`.
fn fly(world: &mut World, ground: &mut GlobeGround, spot: DVec3, high: f64, yaw: f32) -> EngineResult<Chart> {
    let radius = world.globe().map_or(0.0, Globe::radius_m);
    let now = ground.follow(world, spot.normalize() * (radius + high))?;
    world.look_first_person(now.eye, yaw, -10.0);
    Ok(now.chart) // chart.from_planet(..) says where a thing of yours stands
}
# fn main() {}
```

### Rocks in space: an asteroid, a belt, a moon without air, a comet

See README "Asteroids, drifting rocks, airless moons and comets".

```rust,no_run
use engine::glam::{DQuat, DVec3};
use engine::globe::{AirlessGlobe, Globe, GlobeGround};
use engine::prelude::*;

/// Where the drifting rocks are, in metres from the belt's middle.
struct Belt;
impl DriftRule for Belt {
    fn amount(&self, at: DVec3) -> f32 {
        let (out, up) = ((at.x.hypot(at.z) - 8.0e5) / 6.0e4, at.y / 1.5e4);
        (1.0 - out.hypot(up) as f32).max(0.0)
    }
}
fn rocks(world: &mut World, sun: Vec3) -> EngineResult<DriftId> {
    let body = Asteroid::stony(7, 900.0); // rubble, metal, comet, ice
    let at = Place::new(0.0, -950.0, 0.0);
    let rock = world.spawn_asteroid(&body)?; // solid near the eye, to walk on
    world.set_place(rock, at)?;
    world.set_gravity_field(Some(body.gravity(0.4, at)));
    world.comets_mut().spawn(Comet::great(DVec3::new(0.0, 2.0e9, -7.0e9), sun, Vec3::X))?;
    world.add_drift(DriftField::stones(5, Belt)?.sizes(2.0, 400.0).per_km3(90.0))
}
/// Every frame: the belt's middle in the world, in `f64`.
fn drift(world: &mut World, belt: DriftId, middle: DVec3) -> EngineResult<()> {
    world.place_drift(belt, middle, DQuat::IDENTITY)
}
/// Instead of a `LivingGlobe`. No atmosphere: black sky, hard light.
fn moon(world: &mut World) -> EngineResult<GlobeGround> {
    let moon = AirlessGlobe::moon(7); // scorched, ice
    world.set_globe(Some(Globe::new(moon.clone())))?;
    moon.ground(world) // then ground.follow(world, eye)? each frame
}
# fn main() {}
```

### A small moon one walks right round

The ground is truly round, so physics, rays and digging hold on every side.
Never use `.y` or `Vec3::Y` there: ask `world.up_at(p)` and `Round::altitude`.
See README "Ground that is truly round" and `examples/small_worlds`.

```rust,no_run
use engine::prelude::*;
use engine::stream::{StreamSettings, WorldStream};

struct Moon(Round, Noise);
impl RoundGenerator for Moon {
    fn round(&self) -> Round { self.0 } // or Round::hollow, Round::drum
    fn height(&self, at: Vec3) -> f32 { self.1.fbm3(at / 40.0, 4, 2.0, 0.5) * 6.0 }
    fn relief_m(&self) -> f32 { 7.0 }
}
fn moon(world: &mut World, player: EntityId, tree: LodId) -> EngineResult<()> {
    let round = Round::moon(Vec3::ZERO, 75.0);
    let land = Moon(round, Noise::new(1));
    let side = round.ground_under(Vec3::X); // a tree on the moon's side
    world.set_lod_places(tree, &[round.stand(side, land.height(side), 30.0)])?;
    world.set_stream(Some(WorldStream::round(land, StreamSettings::default())))?;
    world.set_gravity_field(Some(round.gravity(9.81)));
    world.add_character(player, Character::default().up(CharacterUp::field()).climbs().swims())
}
# fn main() {}
```

### Several lands in one world

`set_stream` is the land that is the world; `add_land` sets more down, each
with its own ground, grass and up, at any tilt. A generator speaks its land's
own metres; `land.place(..)` brings a thing's place out into the world. See
README "Several lands in one world" and `examples/many_worlds`.

```rust,no_run
use engine::prelude::*;
use engine::stream::{StreamSettings, WorldStream};

fn moons(world: &mut World, near: impl RoundGenerator, far: impl RoundGenerator) -> EngineResult<()> {
    let settings = StreamSettings::default;
    world.add_land(WorldStream::round(near, settings()), Place::new(0.0, 0.0, 0.0))?;
    let far = world.add_land(WorldStream::round(far, settings()), Place::new(0.0, 90.0, 160.0))?;
    world.set_gravity_field(Some(world.land_gravity(9.81))); // down: to the nearest
    world.dig_land(far, Vec3::new(0.0, 60.0, 130.0), 2.0);
    Ok(())
}
# fn main() {}
```

A land moves when you set its place each frame, `world.set_land_place(far, at)?`,
and carries whoever stands on it. Put your own things on it in its own metres
with `spawn_lod_on_land`, `add_land_boxes` and `put_on_land`, not with
`land.place(..)`: what is set in world metres stays behind. See README "Lands
that move and spin".

### Land that rises ahead and closes overhead

Keep the game on a plane, x along the ring. The picture, sun shadows and
`cast_ray` bend; with `curve.gravity(9.8)` thrown things follow. A ship your
game moves high up needs `set_keeps_shape`. See
README "Land that curves" and `examples/ring_land`.

```rust,no_run
use engine::prelude::*;
use engine::stream::StreamSettings;

const RADIUS: f32 = 3000.0;
fn deck() -> StreamSettings {
    let edge = Vec2::new(f32::INFINITY, 640.0); // the walls, in whole voxel blocks
    StreamSettings {
        land_within: Some((-edge, edge)),
        view_distance: std::f32::consts::PI * RADIUS, // to where both ends meet
        ..StreamSettings::default()
    }
}
fn bend(world: &mut World, hub: EntityId) -> EngineResult<()> {
    world.set_land_curve(Some(LandCurve::ring(RADIUS)))?;
    world.set_view_distance(2.5 * RADIUS)?; // see that far, too
    world.set_outside_curve(hub, true)?; // round already: place it as it stands
    let x = world.camera().eye().x;
    world.set_place(hub, Place::new(x, RADIUS, 0.0))
}
# fn main() {}
```

### A rover to drive

The same on a planet, a small moon, a lift and a turning land. See README
"Vehicles one drives" and `examples/vehicles`.

```rust,no_run
use engine::prelude::*;

/// `tyres`: one model per wheel, its origin the hub and its axle along X.
fn rover(world: &mut World, hull: EntityId, tyres: [EntityId; 6]) -> EngineResult<()> {
    let hubs = [(1.0, 1.7), (-1.0, 1.7), (1.0, 0.0), (-1.0, 0.0), (1.0, -1.7), (-1.0, -1.7)];
    let wheels = hubs.iter().zip(tyres).map(|(&(x, z), tyre)| {
        let wheel = Wheel::new((x, 0.5, z), 0.5).model(tyre);
        if z == 0.0 { wheel } else { wheel.steers() }
    });
    let rover = Vehicle::wheeled(wheels.collect())
        .mass(2600.0)
        .springs(1.3, 0.24)
        .clings(4.0) // presses itself down where little pulls
        .seats(vec![Place::new(0.4, 0.9, 0.8)]);
    world.add_vehicle(hull, rover)
}
/// Every frame, with one `VehicleView::new(8.5, 3.4)` kept.
fn drive(world: &mut World, frame: &Frame, who: EntityId, rover: EntityId, view: &mut VehicleView) -> EngineResult<()> {
    if world.riding(who).is_none() {
        return if frame.input.pressed(Key::F) { world.board(who, rover, 0) } else { Ok(()) };
    }
    world.drive(rover, Drive::from_input(&frame.input))?;
    view.look(frame.input.look_delta(0.1));
    view.follow(world, rover, frame.dt)?;
    if frame.input.pressed(Key::F) {
        world.leave(who)?; // false: no room to get out
    }
    Ok(())
}
# fn main() {}
```

### Out of the lock, weightless

A character with `floats()` stands where the gravity field pulls and floats
where it does not. Physics turns its entity too. See README "Weightless
characters".

```rust,no_run
use engine::prelude::*;
use std::sync::Arc;

/// Gravity inside the ship's box, none outside.
fn setup(world: &mut World, inside: (Vec3, Vec3), at: Vec3) -> EngineResult<EntityId> {
    world.set_gravity_field(Some(Arc::new(move |p: &FieldProbe| {
        let aboard = p.position.cmpge(inside.0).all() && p.position.cmple(inside.1).all();
        if aboard { Vec3::NEG_Y * 9.81 } else { Vec3::ZERO }
    })));
    let player = world.spawn(Shape::box_at((0.0, 0.9, 0.0), (0.6, 1.8, 0.6), rgb(220, 160, 100))?);
    world.set_place(player, Place::new(at.x, at.y, at.z))?;
    world.add_character(player, Character::default().floats())?;
    Ok(player)
}
fn fly(world: &mut World, frame: &Frame, player: EntityId, look: &mut FreeLook) -> EngineResult<()> {
    let (input, state) = (&frame.input, world.character(player).unwrap_or_default());
    let (yaw, pitch) = input.look_delta(0.1);
    look.turn(yaw, pitch, input.yaw_sign() * 60.0 * frame.dt);
    if !state.floating {
        look.settle(state.up, frame.dt); // a floor again: upright on it
    }
    let wish = look.direction(input.move_xz(), input.axis(Key::C, Key::Space));
    world.walk(player, wish * 2.0)?; // counts on a floor
    world.float_move(player, FloatMove::thrust(wish).facing(look.rotation()).boots(true))?;
    if input.pressed(Key::R) {
        world.push_off(player, look.forward(), 2.5)?;
    }
    look.follow(world, player, 4.0)
}
# fn main() {}
```

### A room one lives in on all six sides

The ground says which way is up, and the ordinary character does the rest.
Keep the up beside every heading: never `.y`, `Vec3::Y` or a yaw alone on a
wall. See README "Walls and ceilings to walk on" and `examples/wall_walk`.

```rust,no_run
use engine::prelude::*;

fn setup(world: &mut World, player: EntityId, bed: Mesh) -> EngineResult<()> {
    let room = RoundedRoom::new((0.0, 6.5, 0.0), (18.0, 13.0, 18.0), 3.5)?;
    let ground = world.place(room.ground(3.0, |_| false)?, Place::new(0.0, 6.5, 0.0))?;
    world.add_body(ground, Body::fixed().shape(BodyShape::Mesh))?;
    world.add_walk_surface(room); // any other shape: WalkMesh::new, or your own WalkSurface
    let bed = world.place(bed, room.place(RoomSide::CEILING, 3.0, 2.0, 90.0))?;
    world.add_body(bed, Body::fixed().shape(BodyShape::Mesh))?;
    world.add_character(player, Character::default())
}
/// Every frame. `view` and `yaw` belong together: how one looks.
fn walk(world: &mut World, frame: &Frame, player: EntityId, view: &mut Upright, yaw: &mut f32) -> EngineResult<()> {
    let feet = world.world_transform(player)?.w_axis.truncate();
    *yaw += view.follow(world.walk_up_at(feet), frame.dt) + frame.input.yaw_sign() * 90.0 * frame.dt;
    let up = view.up();
    world.walk(player, walking_frame(up) * frame.input.move_dir_xz(*yaw) * 5.0)?;
    let body = Place::new(feet.x, feet.y, feet.z).with_rotation(standing(up, *yaw));
    world.set_place(player, body)?;
    world.look_follow_entity_up(player, up, standing(up, *yaw) * Vec3::Z, 5.0, 2.5)
}
# fn main() {}
```

### A ship with thousands of rooms

Say which rooms there are and what joins them; furnish one when asked. Keep the
copies of a model in one `LodId` and `place` it. See README "Interiors loaded
room by room" and `examples/ship_decks`.

```rust,no_run
use engine::prelude::*;

/// A corridor of 400 stretches of 6 m, on ship `panel`s spawned once.
fn corridor(world: &mut World, panel: LodId) -> EngineResult<EntityId> {
    let mut plan = InteriorPlan::new();
    for i in 0..400 {
        let z = i as f32 * 6.0;
        // Its light stops at the side walls and goes on along the corridor.
        plan.add_room(Room::new((0.0, 1.5, z), (1.8, 1.5, 3.0)).walled_past((0.0, 0.0, 9.0)));
        if i > 0 {
            plan.add_doorway(Doorway::rect(i - 1, Some(i), (0.0, 0.0, z - 3.0), Vec3::Z, 3.6, 3.0));
        }
    }
    // On a worker, in metres from the middle of the room: its floor is at -1.5.
    let furnish = move |_room: usize, detail: RoomDetail| {
        let floor = Shape::box_at((0.0, -1.6, 0.0), (3.6, 0.2, 6.0), rgb(90, 92, 96))?;
        let content = RoomContent::default().place(panel, vec![Place::new(0.0, -1.5, 0.0)]).with_solid(floor);
        Ok(match detail {
            RoomDetail::Full => content.lamp(Lamp::point((0.0, 1.0, 0.0), rgb(255, 236, 210), 1.5, 7.0)),
            RoomDetail::Far => content, // no lamps: give it light of its own
        })
    };
    let ship = world.spawn_interior(plan, furnish, InteriorSettings::default())?;
    world.prepare_interior(ship, 20.0); // after the camera is set
    Ok(ship) // moving or turning this entity takes all rooms along
}
# fn main() {}
```

### The jet of an engine

It rides on the ship, lights its stern and follows one throttle.

```rust,no_run
use engine::prelude::*;

/// Once: a jet out of a nozzle 3 m wide, at the ship's stern.
fn light_up(world: &mut World, ship: EntityId) -> EngineResult<PlumeId> {
    let jet = Plume::drive((0.0, 0.0, -40.0), Vec3::NEG_Z, 1.5).length(90.0);
    world.plumes_mut().spawn_on(ship, jet)
}
/// Every frame.
fn burn(world: &mut World, jet: PlumeId, throttle: f32) {
    if let Some(p) = world.plumes_mut().get_mut(jet) {
        p.throttle = throttle;
    }
}
# fn main() {}
```

### Paint: the view, a picture, your own surface

`amount` 1 is all paint, 0 the view itself; between them strokes lift off one
by one. See README "The view as a painting".

```rust,no_run
use engine::{brush::BRUSH_WGSL, egui, prelude::*};

/// A dream fades: `left` runs from 1 to 0.
fn wake(world: &mut World, left: f32) -> EngineResult<()> {
    world.set_painted((left > 0.0).then_some(Painted { amount: left, ..Painted::default() }))
}
/// Once: a picture on the screen, laid down in strokes that move.
fn painted_picture() -> EngineResult<UiShader> {
    UiShader::pictured(&[BRUSH_WGSL, "
        fn brush_source(p: vec2<f32>) -> vec3<f32> { return picture(p).rgb; }
        fn shade(uv: vec2<f32>, p: array<vec4<f32>,8>) -> vec4<f32> {
            return vec4<f32>(brush(uv, 0.03, p[0].x, 0.5).color, 1.0);
        }"].concat())
}
fn show(ui: &egui::Context, shader: &UiShader, picture: &UiPicture, time: f32) {
    let mut p = [[0.0; 4]; 8];
    p[0][0] = time;
    shader.paint_picture(&ui.layer_painter(egui::LayerId::background()), ui.screen_rect(), p, picture);
}
# fn main() {}
```

### Moving detail on a changing effect

Use `flow_scale_m` in a volume recipe or on a constructed volume or
liquid. See README “Flowing textures for spells and liquid”.

```rust
use engine::prelude::*;

let plume = FxVolume::fire(Vec3::Y, 0.35)
    .flow(Vec3::Y).density(0.7).flow_scale_m(0.14);
let jet = FxLiquid::water()
    .blob(LiquidBlob::capsule(Vec3::ZERO, Vec3::Y, 0.2, 0.08))
    .flow(Vec3::Y).flow_scale_m(0.18);
assert!(plume.validate().is_ok() && jet.validate().is_ok());
```

For a curling volume, use an orbit on the timeline. See README
“Curving spell layers around a moving anchor”.

```rust
use engine::prelude::*;
let spiral = Fx::from_json(r#"{"layers":[
  {"phase":"impact","at":"target_feet","duration":0.6,
   "kind":"volume","look":"mist","radius":[0.12,0.05],
   "orbit":{"axis":"up","radius":[0.55,0.2],"advance":1,"turns":0.8,"wake":0.1}}
]}"#, std::path::Path::new(".")).unwrap();
assert_eq!(spiral.layers.len(), 1);
```

### Lettering fixed to a surface

Use `Inscription` from the prelude. Build once on the scenery worker.
Place the meshes facing +Z with +Y up, the same way as other props.
Keep text in the game data. Use the existing signpost builder for roads.

```rust
use engine::prelude::*;
fn exhibit(title: &str, body: &str) -> EngineResult<(Mesh, Mesh)> {
    let gold = rgb(242, 192, 98);
    let name = Inscription::new(SignFont::Noble, 4.0, 0.48)
        .curved(12.0).raised(title, 0.045, gold)?;
    let page = Inscription::new(SignFont::Calligraphy, 1.4, 0.9)
        .curved(12.0).paragraph()
        .painted(body, rgb(43, 26, 17), rgb(247, 215, 164))?;
    Ok((name, page))
}
```

### Sizing textures before upload

Apply a chosen material budget once on the loading thread before sharing meshes.
For adaptive detail and telemetry see README “Adaptive memory and texture resolution”.

```rust,no_run
# use engine::prelude::*;
# fn load(world: &World, model: &mut AnimatedModel, stone: &mut TextureLayer) {
for mesh in &mut model.meshes {
    mesh.limit_texture_size(512);
}
stone.limit_texture_size(512);
let _current = (world.memory_pressure(), world.texture_mip_drop());
# }
```

## Changing the engine itself

- Keep heavy work off the main thread, including startup and transitions.
  Skip redundant work first. Use the existing frame workers for independent
  work needed this frame and background jobs for work that can finish later.
  Bound concurrency and memory. Preserve ordering, check readiness before
  handoff and keep owner-only work small. Explain unavoidable main-thread costs.

- Work on a branch and open a pull request into `main`. **Merge first, check
  afterwards** (Arnd, 2026-12-29): `python tools/merge.py <number>` takes the
  newest main in, gives the version, compiles (format, clippy with
  `-D warnings`) and merges. If another merge gets in first it starts over by
  itself. Then run `python tools/merge.py check`: Arnd's server runs the
  whole check (`tools/check.py`) on every new main and moves the branch
  `passed` to it when it is green (Solvane's `tools/builder`); the command
  waits for its word and prints what failed. When the server does not answer
  it says so and checks in your checkout: commit first then, and leave the
  files alone until it is done. When main fails, whoever
  sees it fixes it or takes the change back, with another merge. The check
  runs clippy for Windows and for a web page too when platform code was
  touched since the last version that passed (`--all` forces it). Nothing
  runs on GitHub on push or pull request; Windows tests, full tests and
  verify runs are the slow suite ("Run workflow").
- **Merge when the work is ready; don't ask** (Arnd, 2026-12-17): never ask
  Arnd whether to merge, and never wait for a review. Going back to an
  earlier version is cheap. A slow run in an agent's own cloud container that
  should finish within 30 minutes needs no OK either; ask first only for
  longer runs and for runs on his PCs.
- Tests: only essential tests (they catch bugs that break games) are part of
  the check. `tools/test.py` measures each, in three stages (Arnd,
  2027-01-01): up to 10 ms is fine, up to 100 ms is flagged, and over 100 ms
  it cannot stay. Its time alone never holds a version back: `tools/merge.py
  check` names the tests that have to leave, and whoever reads that moves
  them right away. One that must be slower
  says `// Over budget: <reason>` above its `#[test]`. Every other test is
  `#[ignore = "full"]` and runs only on demand: `python tools/test.py --full`
  (also the doc examples) and the verify runs, which the ci workflow runs when
  started by hand ("Run workflow"). A new test is full unless it guards
  against a game-breaking bug and fits the budget. Run the full set when you
  change what the slow tests cover (water, fluids, streaming, ragdolls,
  crowds, animation); ask Arnd first unless it runs in an agent's cloud within
  30 minutes.
- **A fast test finishes in 100 ms or less** (Arnd, 2026-12-11; this rule
  comes before the 2 minute budget), better in 10. A really important test may be longer for a good reason
  (Arnd, 2026-12-22), written as `// Over budget: <reason>`. Slow suites (full tests, Windows tests, verify runs) run
  only when Arnd starts or approves them (a bug hunt): ask him first, unless
  it runs in an agent's cloud within 30 minutes (see "Merge when the work is
  ready").
- **Test budget: 2 minutes.** The essential tests of the check
  finish within 2 minutes (the time the tests run; compiling doesn't
  count). `tools/test.py` fails when the essential tests together run longer.
  Never raise the budget to fit a test: make it faster or make it a full test.
  Slow suites (Windows tests, the full tests, the verify runs) never start on
  their own: only by hand ("Run workflow"), when Arnd starts or approves them,
  or by an agent in its own cloud (30 minutes or less).
- Leave the version alone: write what your change brings, in plain words, on
  top of `CHANGELOG.md` under the heading `## next`. The merge gives the
  number, 0.001 up.
- Start a new runnable example with `python tools/new_example.py <name>
  "<what it shows>" --find "<a 'You want' line>"`: it adds the crate to the
  workspace `Cargo.toml`, the README Examples table, the "Where to find
  things" table above and a verify step in `.github/workflows/ci.yml` (by hand)
  (`--no-ci` when it cannot check itself). Variants with environment
  settings go into `run_examples.py` (`VARIANTS`). Examples call
  `world.set_vsync(false)` (or `Settings::vsync(false)`).
- A new feature gets a README section and, if agents will reach for it, a
  compiled snippet here (this file is a doctest).
- A shader that does not build stops every game, and two changes to one shader
  can merge without a conflict and break it (0.573 did). So the test that
  validates a shader (`assert_valid_wgsl` in `render/mod.rs`) is essential,
  never `"full"`: a new shader brings one with it.
- Fix bugs with a test that fails before the fix
  (`engine/src/tests.rs` has physics, world and save tests without a GPU).
  Add a `world.check` to an example when a bug shows only in a running game.
- Rendering changes: compare screenshots before and after
  (`--save-reference` on `main`, `--reference` on your branch) and look at
  them.
- Changes that must not alter the picture at all (moving code, changing
  who owns what): `python tools/reference_set.py --save <folder>` on `main`,
  then `--against <folder>` on your branch. It shoots 14 examples that
  between them draw every part of the renderer and fails when a pixel
  differs. Save and compare on the same machine. It is a slow suite (about
  half an hour without a GPU): ask Arnd first. It only works while a verify
  run repeats exactly: a new time budget or a result taken from another
  thread needs a `crate::verify::steady_frames()` branch that does all of the
  work at once (README "Verify runs").
- The renderer reads a frame's camera and settings from the `View`
  (`engine/src/view.rs`, passed down as `vw`), which `app.rs` copies out of
  the world once a frame, before the renderer takes the world's changes.
  Never `world.<setting>()` in `engine/src/render/`: one frame then uses one
  set of settings from its first step to its last pass. A new setting the
  renderer needs is a field of `View`, filled in `World::view`, with a
  getter of the world's name.
- The drawing code (everything `render_with` reaches) never gets the
  `World`. It gets a `Scene` (`engine/src/scene.rs`, passed down as `sc`):
  the frame's `View` and its lists (lamps, decals, crowds, doorways,
  animated bodies with their poses, the land's rules, what is hidden). No
  lookup into the world is left (the renderer's self-checks alone get it,
  in a frame drawn in step). Only the sync step takes the world
  (`sync_world`, and `sync_land_and_water` for the voxel land and the
  water, which begins the frame's own command encoder). What a pass needs
  of an entity (texture, material, space) is in the renderer's own record,
  which sync writes with the entity's mesh (`render::DrawRecord`,
  `Renderer::record`), and sync brings the lists of what each pass draws up
  to date (`bring_sources_current`). A pass that needs something else of
  the world gets it as a field of that record or as a list built once a
  frame (`FrameLists::fill`), never as a lookup.
- Drawing can run on a thread of its own (`engine/src/draw_thread.rs`,
  `Settings::render_thread`, on by default). The renderer and the UI
  painter travel to that thread with each frame and come back at the
  meeting point (`DrawSeat::claim`), so whoever holds them has them alone:
  no lock, and no code that reaches the renderer "from the other side".
  What goes with a frame is a value that is `Send` (`draw_thread::Frame`:
  view, lists, UI triangles; the compiler checks it); what comes back is
  `Drawn`. Work that needs the renderer and the world together (sync,
  resize, loading, self-checks, screenshots) happens on the game thread
  after a claim, and `App::end_frame` books a frame when it is back, one
  meeting later for a frame drawn beside. A frame that must not be late (a
  capture, a self-check, a loading screen) is drawn in step: add to that
  list in `run_frame` rather than waiting inside a frame. Use
  `parallel::frame_pool()` for frame work on either thread (each has its
  share of the workers), and test a change to the frame with
  `ENGINE_RENDER_THREAD=1 python tools/verify.py <example>` too: the
  report's `drawn_beside` says the thread drew the frames.
- A table the renderer keeps between frames (draw sources, rows on the
  GPU, the instanced batches' layout) is told what changed and decides
  itself the least it must redo, by comparing with what it was built from
  (`render::mega_instance`: `batch_change`, `MegaInstances::need`). Give it
  no `mark_dirty` or `invalidate` that callers reach: one careless caller
  then makes the whole table anew every frame, and no single frame shows
  it. Every place that does make a table anew reports to the rebuild meter
  (`engine/src/rebuilds.rs`: a new table gets a `Table` and a `note`). The
  meter is in `ENGINE_CPU_TRACE` (`rebuilds: <table>`, the share of frames),
  the hitch log and every verify report (`rebuilds`); read it after a
  change to sync or to anything that moves every frame.
- `World`'s methods live in `engine/src/world_<topic>.rs` (spawn,
  physics, hierarchy, animation, lighting, sky, terrain, ...) and the
  renderer's in `engine/src/render/renderer_<topic>.rs` (setup, sync,
  frame, opaque, shadows, ...); `world.rs` and `render/mod.rs` hold the
  types. Search (`grep -rn "pub fn <name>" engine/src`) before reading
  whole files.
