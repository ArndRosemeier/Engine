# Engine

A procedural 3D engine in Rust on [`wgpu`](https://wgpu.rs): large generated
worlds, destructible terrain and props, and a small, friendly API. You write
one closure that runs every frame; the engine owns the window, the GPU and the
render loop.

![The starter example](docs/starter.jpg)

**What you get**

- **Rendering:** HDR with AgX tone mapping (ACES on request) and wide multi-level bloom, temporal anti-aliasing (4x MSAA optional), PBR materials
  (glTF metallic-roughness, normal, occlusion and emissive maps), four shadow
  cascades with soft filtering (towers cast to 1.5 km), contact shadows, SSAO, voxel-probe global illumination, a
  physical sky with day/night, clouds and weather, distance haze.
- **Big worlds:** grass blades grown on the GPU around the camera, per-instance LOD with dithered cross-fades, GPU frustum
  culling, an endless GPU clipmap terrain, chunk streaming, a floating origin
  for kilometre-scale coordinates, portals between separate spaces.
- **Generated assets:** sixteen tree species and shrubs that sway in the wind,
  turn with the seasons and can stand in blossom of any colour, four rock shapes, 61 tileable PBR texture layers
  (ground, cliffs, facades, roofs, paving, medieval), procedural surface
  materials, caves and landscapes.
- **Destruction:** smooth voxel terrain you can dig into (meshed on the GPU),
  and meshes that shatter into solid pieces that tumble and pile up.
- **Physics:** rigid bodies (Rapier) for any mesh: stacking, pushing,
  throwing, explosions, kinematic movers, floating and sinking in water,
  impacts for sounds, rays. Voxel and height terrain are colliders
  automatically, and stay right after digging.
- **Characters and models:** glTF/GLB loading with full materials, skinned
  animation with blending, Actors characters, AssetGenerator `.fmpk` prop packs.
- **Everything else a game needs:** keyboard and mouse input, a fly camera,
  collision and character movement, particles, ribbons and VFX, audio, and
  immediate-mode UI (egui).
- **Self-tuning:** one call picks a quality preset, another keeps a frame-rate
  target by trading detail for speed.
- **Safe by default:** bad input (NaN positions, broken meshes, oversized
  files) is an `EngineError`, never a silent glitch or a crash.

How far does it go? [What Engine can do, and what it
costs](docs/WHAT_ENGINE_CAN_DO.md) has pictures from a full game, every feature
on one page and frame times at 4K.

Writing a game with a coding agent? Point it at [AGENTS.md](AGENTS.md): the
model in one minute, a game skeleton, the rules that avoid common mistakes,
and how to check a game with `tools/verify.py`.

## Getting started

Run the starter scene, a track along a wooded hillside over a lake that you
can fly through:

```bash
cargo run --release -p starter
```

Right mouse + move looks around, WASD flies, Space/Ctrl go up and down, Shift
is fast, Esc quits.

### Your own project

Add the engine as a dependency. Optimising dependencies keeps debug builds
playable (the generators and the renderer are slow without optimisation):

```toml
[dependencies]
engine = { git = "https://github.com/ArndRosemeier/Engine" }

[profile.dev.package."*"]
opt-level = 3
```

The smallest program spawns a box and looks at it:

```rust
use engine::prelude::*;

fn main() -> EngineResult<()> {
    Engine::run("hello", |world, frame| {
        if frame.first {
            world.spawn(Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), rgb(220, 160, 100))?);
            world.spawn(Shape::box_at((0.0, -0.05, 0.0), (20.0, 0.1, 20.0), rgb(90, 120, 70))?);
            world.set_physical_sky(Some(PhysicalSky::at_hour(15.0)));
        }
        world.look_orbit((0.0, 0.5, 0.0), 6.0, frame.time * 20.0, 25.0);
        Ok(())
    })
}
```

Startup settings go in one value: `Engine::run_with_settings("my game",
Settings::default().window(1280, 720).vsync(false).quality(Quality::Medium),
update)`. `Settings` holds the window size, vsync, quality preset, TAA, MSAA,
tone map, render scale, frame-rate target, view distance, audio, a fixed time
step and resource limits; each is documented on the struct, and bad values
are reported by name before the window opens. The `World` setters change them
while the game runs.

Ctrl+Enter (or Alt+Enter) switches every game between windowed and borderless
full screen. The engine takes that key press, so Enter in a menu or chat line
does not fire with it; `world.fullscreen()` follows the switch,
`world.set_fullscreen(on)` sets it from the game, and
`world.set_fullscreen_shortcut(false)` turns the shortcut off.
`Settings::default().fullscreen(true)` opens the window borderless full screen
from the start (no small window first); leaving full screen gives the window back
at the `window(w, h)` size. Verify and screenshot runs always stay windowed at
their fixed size.

The quickest real start is to copy [`examples/starter`](examples/starter) into
your project. `main.rs` holds the light, the camera and the start, `land.rs` the
land and what stands on it: streamed ground painted with texture sets, stones,
grass and clutter on it, a crag of broken rock, a wood with LOD, a lake, real
air and clouds.

### In a browser

The same source runs on a web page. A native build is not touched by it.

```sh
python tools/web.py starter --serve            # an example, on http://localhost:8080
python <engine>/tools/web.py my_game --manifest-path Cargo.toml --files assets
```

The page lands in `target/web/<program>/`: copy that folder to any web server
(https, or localhost). Players need a browser with WebGPU, such as a current Chrome or Edge.
The tool says what is missing on the machine that builds: the compiler for it (one fixed nightly,
for the page alone), `wasm-bindgen`, clang and llvm-ar.

The program has its threads there too, one Web Worker each, and runs beside the page in a worker
of its own: building a world uses every core, and the page never hangs. For memory they share, a
browser wants two headers from the web server:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

A server that doesn't send them is fine: the page then adds them itself, with a small service
worker, and loads twice on the first visit. `--one-thread` builds a page without threads, which
needs neither the headers nor the nightly compiler but builds worlds on one core and has no sound.

A program in a repository of its own takes the engine's wgpu too, in its workspace's `Cargo.toml`:

```toml
[patch.crates-io]
wgpu = { git = "https://github.com/ArndRosemeier/Engine" }
wgpu-core = { git = "https://github.com/ArndRosemeier/Engine" }
wgpu-hal = { git = "https://github.com/ArndRosemeier/Engine" }
gpu-alloc = { git = "https://github.com/ArndRosemeier/Engine" }
```

What a program does so that it runs both ways:

- Files: name what it reads with `--files`. The page fetches it before `main`, and the
  engine's own loaders find it under the same relative path. Its own reads and writes go
  through `engine::platform::files` (`std::fs` in a native build). What it writes, saved games
  included, stays in the player's browser.
- Clocks: `engine::platform::time` instead of `std::time`, whose clocks stop a program on a page.
- Threads: `engine::parallel::spawn_background` or `Job` instead of `std::thread`, whose threads
  don't start on a page. `rayon`'s loops use all cores once there is a `World`.
- Lines for the developer: `engine::platform::log`; `println!` and `eprintln!` go nowhere on a page.
- Switches: `engine::env` instead of `std::env::var`; on a page they stand in the address
  (`?ENGINE_QUALITY=low`).

Sound is the same as natively. A browser lets a page be heard only after the player clicked or
pressed a key, so begin with a title screen: what plays before that is not heard, and music is then
some way in. While the tab is hidden the program and its sound rest.

What a page cannot do yet:

- Everything that talks to the graphics card stays on one thread, and the browser compiles the
  shaders before the first frame of every visit. Materials added later (`world.add_material`) are
  compiled beside the game, and things wearing them appear when they are ready, as natively.
- Recorded clips, screenshots and verify runs are for native builds.

## How it fits together

| Idea | What it is |
|---|---|
| `Engine::run(title, update)` | Opens the window and calls `update(world, frame)` once per frame. Return an error to stop. |
| `World` | Everything in the scene: entities, camera, lights, sky, terrain, settings. |
| `Frame` | This frame's `dt`, `time`, `fps`, window size, `first` (true once, for setup), `input` and `ui`. |
| `Mesh` | Geometry you build (`add_box`, `add_point`, `add_triangle`, ...) or get from a generator or `Model::load`. |
| `EntityId` | What `world.spawn(mesh)` returns: move it with `set_place`, remove it with `despawn`. |
| `Place` | Position, yaw, pitch, scale and tint of one entity or instance. |
| `LodLevel` / `LodId` | Detail levels of one model, drawn per instance by camera distance (`spawn_lod_at`). |
| `SpaceId` / `Portal` | Separate pockets of the world (a house interior) joined by portals. |
| `EngineResult` | Every fallible call returns one; use `?` inside the closure. |

Coordinates are metres, Y is up. Yaw is in degrees, 0 faces +Z and 90 faces +X.
Colours are sRGB (`rgb(220, 160, 100)`).

Import `engine::prelude::*` for everyday work. `engine::advanced` has the power
tools (`Volume`, `ChunkStreamer`, custom GPU fields).

### Common recipes

**Put a forest on the ground:** generate a model, scatter places, spawn with LOD.

```rust
let ground = HeightField::new(demo_terrain_rules());
let places = Scatter::new(1)
    .disc(0.0, 0.0, 300.0)       // where
    .spacing(10.0)               // how dense
    .density(0.6)                // clumps and clearings
    .scale_range(0.8, 1.2)
    .on_ground(|x, z| ground.height_at(x, z))
    .only_where(|x, z| !ground.sample(x, z).water)
    .places()?;
// Generating models is the slow part: build_all makes them on all cores.
let oaks = build_all(&[0, 1, 2, 3], |&v| tree_model(TreeSpecies::Oak, v))?;
for (tree, mine) in oaks.iter().zip(Scatter::split(&places, 4, 1)) {
    world.spawn_lod_at(tree.lod_levels(), &mine)?;
}
```

**Load a model:** `world.spawn_model(&Model::load_scene("assets/house.glb")?, Place::new(0.0, 0.0, 0.0))?`
spawns a glTF/GLB with all its materials (`Model::load` merges it into one
`Mesh` instead). Paths must lie under the working directory; `load_scene_with`
takes another root. Animated characters: `AnimatedModel::load`, then
`world.spawn_animated(model, place)` and `play_animation(id, "Walk")`. To load a
self-contained GLB/glTF buffer directly from memory (embedded chunks or `data:`
URIs, no external files), use `Model::load_bytes`, `Model::load_scene_bytes`,
`AnimatedModel::load_bytes`, or their `*_with` forms with custom `EngineLimits`.
Faces and other shape changes are morph targets: a glTF's named targets
(`extras.targetNames` on the mesh, as Blender, three.js and Actors write them)
load as live ones at weight 0, or fill `AnimatedModel::morph_targets` and each
`SkinMesh::morphs` yourself; then set weights any frame with
`world.set_morph_weight(id, "eye-left-closure", 1.0)` or `set_morph_weights(id, &weights)`
(up to 64 targets; the GPU blends them before skinning).

**Robots and machines of moving parts, with LODs:** make each part's levels
once (`part.simplified(0.2)` gives a lighter mesh with the same textures),
`let model = world.spawn_lod(levels)?`, and for every copy
`let thigh = world.spawn_lod_like(model, &[])?; world.attach_lod(thigh, hip_pivot, Place::default())?`. Many copies on one thing (crates on a ship): `world.attach_lod_places(crates, ship, &places)?`.
The set follows its pivot as it moves, picks its level by distance and shares
the model's meshes and maps with every other copy; it goes when the pivot is
despawned.

**LOD sets made while the game runs:** build the levels on a worker thread
and `prepare()` them there, then hand them over with
`world.spawn_lod_prepared(vec![(near, 2500.0), (far, 6000.0)])?` and
`set_lod_places`: the main thread does no vertex work, so streamed tiles (a
distant city's skyline, say) come in without a hitch, and cross-fade between
levels and out at the last distance like any LOD set.

**Models off the graphics card while nobody is near:** the levels of a LOD
set can leave the card while the camera is far from every instance:
`world.set_lod_detail_unload(id, true)?`. A level goes off 1.65 times its
distance away (at most 160 m past it) and comes back at 1.4 times it (at
most 100 m before it), packed on a background thread first, so a walk away
from a big town gives its video memory back. The last level leaves too if it
ends somewhere and has a thousand vertices or more. The mesh stays in the
world (feet still stand on it); until a level is back its instances draw
with the next one, and the last level, for which nothing stands in, is back
in the very frame that needs it (after a jump, or when the set gets new
places). Behind a loading screen with an upload budget,
`world.loading_uploads_pending()` waits for the close-ups too, and
`world.land_pending()` for the voxel land in view, which is meshed over
several frames after the stream has it. `world.bodies_pending(at, within_m)` does
the same for the characters near a point: a body is prepared on a background
thread first, and until it is on the card only what it holds shows. A set whose
places are taken away stays on the card for some ten seconds. In a world that lets go of its meshes after the upload
(`world.set_cpu_meshes(CpuMeshes::Release)`) it is on by itself for every set
of a thousand vertices or more that gets places, so a dungeon kilometres
away costs the card nothing; `set_lod_detail_unload(id, false)` keeps one
there. `world.lod_parked()` counts what is off the card, and the game's
`gpu memory` log line shows it.

**Lights that switch with the hour:** put emissive surfaces on a glow channel
(`SurfaceMaterial { emission: 1.2, ..SurfaceMaterial::DEFAULT }.on_glow_channel(3)`)
and switch the channel any frame with `world.set_glow_channel(3, strength, Some(colour))`:
windows that come on at dusk, neon that flickers, no mesh rebuilt. Fog volumes
with `grade_on_top(grade)` add their look to a base grade that changes with the
day instead of replacing it.

**Dyed things on plain poles:** `Place::with_tint` colours the whole thing.
What should keep its own colour (a banner's pole, a tent's ropes) gets the
surface `mesh.surface_material().in_own_color()`. `ModelScene::materials`
names the parts of a model file, so the cloth can be told from the wood.

**Texture anything:** `texture_layer(NaturalLayer::RockFace).apply_triplanar(&mut mesh)?`
wraps a mesh in a generated PBR layer without UVs.

**Light and atmosphere:** `world.set_physical_sky(Some(PhysicalSky::at_hour(18.5)))`
drives sun, ambient light, fog and exposure. `set_wind(0..2)` and
`set_season(0..1)` move and colour the vegetation. With a camera that follows
a player, `world.set_leaf_clearance(Some((chest, 2.0)))?` every frame dissolves
the leaves round the lens and between it and the player, so walking under a
willow never fills the screen with it.

**Trodden grass:** `world.set_trodden(&[Trodden { line, half_width: 0.4, flat: 0.8 }])?`
lays the blades of the streamed ground's grass flat along a line of points
(x, z), the way somebody went, without their flowers: a track through a
meadow, a place where something slept. Each call replaces the ways before it,
so hand over those near the camera, 128 points in all. See
`examples/open_world` (`ENGINE_OPEN_WORLD_TRODDEN=1`).

**A physically based atmosphere:** add
`world.set_atmosphere(Some(Atmosphere::earth().haze(8.0).distance_scale(6.0)))?`
to a physical sky and the light comes from real air, the way Unreal's Sky
Atmosphere works (Hillaire 2020): the sky's colour in every direction (deep
blue overhead, pale at the horizon, a warm glow round a low sun), the sun's
colour after its path through the air, sky light on surfaces from that same
sky (warmer on the side facing the sun), and aerial perspective: far things
fade into the air's own light, golden towards the sun and blue away from it.
`haze` adds dust and water (1 very clear, 5 to 15 a summer haze),
`distance_scale` thickens the air between the eye and the scene so a world of
a few kilometres shows the depth of a real landscape, and `ground_albedo` sets
the light thrown back up from the ground. The tables are computed on the CPU
(about 20 to 40 ms in a release build) only when the sun moves by more than a
twentieth of a degree. In a running day (the hour set every frame) that work
runs on a background thread and the new sky shows a frame or two later, so a
moving sun costs no frame time; the first sky, a jump of the hour and verify
runs work it out within the frame. The GPU pays one lookup for the sky and a few
multiplications per pixel for the haze. Weather fog (`SkyWeather::fog`) is
drawn on top as before.

**Volumetric clouds:** `world.set_volumetric_clouds(Some(VolumetricClouds::cumulus()))?`
swaps the physical sky's flat cloud layer for real clouds with depth, marched
through a shell of the sky (bases at `bottom_m`, towers up to
`thickness_m` deep, each about `size_m` across), the way Unreal's and Horizon
Zero Dawn's clouds work. The shapes come from a tiling 3D noise
(Perlin-Worley billows, Worley-eroded edges, wisps at the bases), made once
when clouds are first asked for. Each point is lit by the sun through the
cloud above it (Beer's law, the powder darkening of thin edges, a forward and
a back lobe, three octaves of multiple scattering) and by the sky from
above, so tops are bright, bases grey-blue and edges glow towards the sun.
Cover, density, storm darkness and drift still come from `SkyWeather`. With
the atmosphere on, the sun and sky light come from the air and far clouds
sink into the horizon haze. `steps` (default 40) trades smoothness for
speed. The march runs per sky pixel at full resolution, so lower it for 4K
on smaller GPUs.

**Clouds that cover the sun:** volumetric clouds shade the land under them.
A 1024-texel map, 16 km across, holds how much sunlight gets through the
cloud shell (marched from the same shapes the sky draws). The wind carries
the map along with the clouds, so it is drawn anew an eighth a frame, and
only when the camera, the sun or the weather has moved on. Every lit surface
looks itself up in it along the sun's ray: cloud shadows
drift over the hills with the wind, the sun's light and the shadows it casts
go soft and faint under thin cloud and vanish under thick, the hazy air lies
dark in a cloud's shadow (so looking towards a sun behind broken cloud, rays
fan out from the gaps, over the land and below the clouds in the sky), local
fog dims under them, and the sun's disc hides behind a cloud however far it
is. `VolumetricClouds::cumulus().shadows(0.5)` halves the effect, `0.0`
turns it off; it fades out as the sun sinks. See `examples/cloud_shadows`
(`CLOUDS_VIEW=sun|land|air`, `CLOUDS_SPEED=200` for a time-lapse) and
compare with `ENGINE_CLOUD_SHADOWS=0`.

**Destruction:** `world.set_voxel_terrain(Some(VoxelTerrain::new(volume)))`
gives diggable ground (see `examples/voxel_destruction`);
`world.shatter(entity, impact_point, Shatter::default())?` breaks a mesh into
solid pieces; they become physics bodies that hit each other and sink away
after `keep_seconds`.

**Terrain with several floors.** Existing generators and callers keep
`height(x, z)`. Use `WorldGenerator::height_with` to find the floor
under a bridge or the ceiling over a path. For repeated probes at one
location, `TerrainColumn` caches the base and enumerates floors and
ceilings from the same density used to generate the rock. Use
[`solid_above(min, max)`](AGENTS.md#rock-above-ground) for rock above
ground. This bound lets distant tiles preserve the underside of an arch
and the view through it using the same density as nearby voxels.
`GroundLayers::with_exposed_rock(layer)` gives exposed surfaces a texture
set so road and field paint stays on the base. A part of the world whose
rock is another one (red fins in the east of a land of white cliffs)
takes its own inside a rectangle: `.with_exposed_rock_within(layer, min, max)?`.
Raised rock is bare on every side, its level top too: a tunnel's roof
shows as a strip of stone across the meadow it runs under. Name what
grows there with `.with_rock_cap(rock, turf)?`; faces and undersides stay rock.
The rock of a steep wall stands out over the ground at its foot. Name the sets that lie on
level ground only (meadows, roads, streets) with `.with_level_only(layer)?`, or they run up
the rock there: the wall then wears what is painted behind its face.
From afar a cliff is drawn wider than it is and its faces reach over the meadows: name the
rock they wear there with `.with_wall_rock(layer)?`, and let the cliff lean over about three
cells in `WorldGenerator::far_height(x, z, cell_m)` (on a planet `GlobeGenerator::far_height`),
or it comes out in upright folds.
See the [example](AGENTS.md#query-the-ground-at-a-particular-level)
and [sampling limits](docs/ARCHITECTURE.md#terrain-columns).

**Huge streamed worlds:** implement `WorldGenerator` (in `engine::stream`):
`height(x, z)` for the ground, optionally `density(p, ground)` for caves and
overhangs (with `carved_below(min, max)` saying how deep the caves reach, so
the rock is made down to them under any hill), `populate(tile)` for what stands on each tile, and `sea()` /
`water_level(x, z)` for water. Then
`world.set_stream(Some(WorldStream::new(my_world, StreamSettings::default())))?`
and the engine does the rest on worker threads, a little per frame so moving
never stalls:

- diggable voxel ground in blocks around the camera (3 x 3 blocks of 128 m by
  default). Digging works as usual; edits are kept when a block unloads, come
  back when you return and go into save files;
- height tiles with sparse 3D rock from there to `view_distance` (6 km), coarser with distance,
  drawn with the voxel shader so far ground matches near ground;
- tiles (128 m) populated out to `content_distance` (1.2 km): in `populate`,
  `tile.place(model, place)` puts down a model (a LOD set you spawned once
  with `world.spawn_lod(levels)` and no places: every tile's copies share its
  meshes and GPU batches), `tile.spawn(mesh, place)` / `spawn_solid` a one-off
  mesh (with a collider), `tile.add_lamp(lamp)` a light. `tile.seed()` and
  `Scatter::rect` make this a few lines;
- a water simulation window that follows the camera and opens onto your sea,
  drawn on to the horizon. Lakes and rivers above the sea: return their
  surface height from `water_level(x, z)`. Near the camera they are simulated
  (a river whose level steps down runs over the step as a waterfall, flowing
  in and out through the window's edges; give its head a spring with
  `water_sources(min, max)` so it never runs dry), further off they are drawn
  as still sheets on the far ground. A shaft your `density` cuts through dry
  land stays dry, however deep it goes beside the sea; a hole in the bed of a
  lake or of the sea is full. `world.stream()`'s `lay_water(mid)` gives a test
  the water at a place.

**What a tile costs.** `WorldStream::survey(centre, tiles)` makes some land of
every kind on the calling thread, times each kind and takes a fingerprint of
what came out, so a change that should only make the land quicker can prove
that it is still the same land.

**Open ocean.** A sea with swell draws wind waves between its long swell and
its fine ripples. The strongest swell sets their direction. The same pattern
continues across the simulation edge and fades in shallow water. This detail
changes reflections and sun glitter only. Swimmers still follow the simulated
surface. Set `WaterLook::ripples` to zero for a smooth swell. Try the `coast`
example with `ENGINE_COAST_VIEW=bridge` to see both regions at once.

**Waves that break on the beach.** `Sea::calm(level).with_swell(..)
.with_surf(Surf { height, period })` gives every open beach rows of waves
that slow, rise and steepen as the water shoals, throw their crest forward,
tumble in as whitewater and run up the sand in tongues that drain back and
leave it dark. There is nothing to place: a worker works out from the depths
how long a wave takes to each spot (so crests bend to lie along the shore)
and how open the coast lies, and harbours, creeks and lakes stay calm. The
waves are formulas over the still sea, the same on the card
(`water/surf.wgsl`) and for whoever swims in them (`Water::sample`), and the
simulation rests while nothing disturbs it. The height is typical. Each group
of seven has a taller wave between two smaller ones. Its place varies, so
the largest crests arrive three to eleven periods apart. A gently shelving bed breaks the
waves far out and in several rows, a steep one close in; without a shallow
bed there is no surf. The bed and strand are the generator's to shape: a
straight beach gives ruler-straight foam, so let it wander in bays and bars.
Fine patches draw the waves within 75 m of the eye. Near a front their
vertices travel with the wave and ease from row to row. The lip pitches
forward in sections. Where it comes down hard, a low tongue of whitewater
runs ahead and throws up spray. Beside it the face can still be clear.
Froth pours down the face in lumps that swell and burst within half a second. The froth
it leaves drifts and tears into strands. A tall wave can leave foam farther out
than the next one reaches. Thin patches clear first. A crest has
gaps where it has not broken yet. The simulation's cells draw the waves
beyond, and past the water window only white lines are left. Try the
`coast` example with `ENGINE_COAST_VIEW=breakers`, `swash`, `dive`, `grey` or `rain`.

**Running water.** Water above the sea that flows shows which way: drawn out
tongues and ripples along the current, foam that trails off a riffle in
threads, and standing waves where it runs fast and shallow. There is nothing
to set; it follows the simulated current, so it comes from the bed the
generator gives: narrow a channel or raise its bed and the water quickens
there. Rivers and lakes can have a colour of their own beside a blue sea:
`water.set_inland(Some(WaterBody::stream()))` (amber over gravel, dark olive
in the pools) counts for all water above the sea's level. A brook two metres
across is fine near the eye but too narrow for the far ground's cells: say so
in `WorldGenerator::water_width`, and far tiles leave it out instead of
drawing dashes. Try the `running_water` example (`RUNNING_WATER_VIEW=riffle`,
`rapids`, `pool` or `brook`).

**Tides in a streamed world**: `world.set_tide(metres)` lets the sea stand
that far above, or with a minus below, the level its generator gives. Bays
fall dry and fill again, pools stay behind in the hollows, the surf moves to
the new shore, and swimmers follow. Rivers and lakes keep their level. The
sea is there at once, so change it a little every frame: two metres in a
minute or two look like a tide. What the generator says about its sea stays
as it was; ask `world.water_level_at` for the water as it stands now.

**Under water** the eye sees sunbeams, drifting specks and the waves'
underside with the sky pressed into a window overhead. Beams show by what they
light in the water: full where a `WaterLook` scatters 0.026 a metre or more,
faint in clearer water, so a clear sea stays deep blue. `WaterLook::beams`
makes them stronger or weaker for a place (1 as it comes). What grows on the bed
swings with the waves by `mesh.sway_in_current(|p| metres)`: 0 at the
holdfast, a few decimetres at the tip of a long blade. Such blades are thin:
against the sun they glow with the light that comes through them. Call it
last, after materials and textures. `mesh.smooth_normals(max_degrees)` shades stems and
fronds built from strips round and keeps sharper edges than that apart.

**Land that changes while the game runs** (a star leaves a crater, a slope
slides, a wall is raised): change what your generator answers, then tell the
world where, in x and z: `world.refresh_land(min, max)`. The ground and its
collision, what `populate` placed there, the grass, the paint, the water and
the far ground of that part are built anew on the workers. Each old piece stays
until its new one takes its place, so nothing shows a hole, and what was dug by
hand stays dug. It is meant for something that happens once, not for every
frame. The generator is shared with the workers, so keep what changes behind
an atomic or a lock, and change it before the call.

**Portals in a streamed world** (a doorway to land kilometres away, a spell
that opens one): link two openings with `world.create_portal(a, b,
PortalSettings::TELEPORTING)` as usual. An open portal within
`FAR_VIEW_PULL_M` (300 m) of the camera, which the camera stands in front of,
lends the world a second eye: the place the view through it looks from
(`world.far_views()`). The stream loads the voxel ground (solid, so a walker
coming through lands on it), fine far ground out to `far_view_distance`
(1.5 km) and populated tiles out to `far_view_content` (400 m) around it;
LOD sets keep their detail for it and the voxel ground is meshed finely
there; views through portals draw the streamed land. To have the far side
ready before a portal opens (during a spell's cast), set it yourself:
`world.set_far_views(&[destination])?` (up to `MAX_FAR_VIEWS`), and
`stream.ground_ready_at(destination)` says when its ground is in. Walk
through with `world.travel(&mut eye_or_chest, &mut yaw)`. See
`examples/portal_world` (`PORTAL_WORLD_VIEW=look`, or `there` to stand at
the far end for comparison). Painted ground (`with_ground_layers`) has a third
paint map, 1 m fine over 160 m round the first far view, so roads and fields
show through a doorway to land past the far map, and grass grows there too
(a second ground map round the first far view; the first view through a
portal each frame has grass). Sun shadows fall there too: a fifth
cascade, 120 m round the first far view, drawn every other frame while there
is one. Not yet on the far side: GI.
An opening has one face: from behind it shows nothing (right for a door in
a wall). A free-standing doorway that works from both sides is two portals
back to back: a second pair of openings in the same places turned by 180°,
linked to each other. Each side then looks and walks through its own face
(in from behind comes out behind the far end), and a view through one face
never looks back through the other (`PORTAL_WORLD_VIEW=behind`).

**Doorways drawn only up close.** A view through a doorway is a second
scene drawn behind it. `world.set_portal_view_distance(Some(10.0))?` draws
an opening's far side only while it is within 10 m (to the opening's
nearest point); farther away the opening shows its own colour, unlit, in
the air like the rest, and costs no more than a wall. Over the last
`PORTAL_VIEW_FADE_M` (2 m) the view fades into it, so it does not pop in.
Give the opening its colour with `Mesh::opening(w, h)?.opening_colour(centre,
edge, brightness)?` (points at the origin get `centre`; black by default, a
dark doorway; 3 to 5 glows); see-through rifts stay see-through. The same
colour shows where a view is not drawn for other reasons (past the portal
recursion depth or the frame's slot budget, no stencil). Measure from the
player rather than the camera with `world.set_portal_view_from(Some(chest))?`
each frame (a follow camera's zoom then changes nothing). With a distance
set, open portals lend far views (and so load their far side) only within
`world.far_view_pull_m()`: the distance plus `FAR_VIEW_LEAD_M` (60 m), so the
far side is in when the view comes near. `PORTAL_WORLD_VIEW_M=10` shows it
in `examples/portal_world`.

**Pocket worlds behind a rift** (a spell that shows the plane its magic
comes from): make the pocket a named space (`world.space("veil_of_flame")?`)
and spawn into it with `world.place_in(space, mesh, place)`. A named space
draws no sky and no ground, so give it a backdrop (an inside-out dome with a
custom material) and a few pieces; nothing else is paid for. Custom materials
(solid and see-through) and particles draw in views through openings:
give a pocket's emitters `ParticleEmitter::in_space(space)` and they draw only
in views of that space, through the rift and not in the meadow. The opening
at the caster is `Mesh::rift_opening(width, height, jag, seed)` (a torn lens;
`Mesh::rift_outline` gives its edge for a rim), joined to an opening in the
pocket with `PortalSettings::VIEW_ONLY`. Scale both ends together to open and
close it, and turn only the caster's end to face the camera: the pocket is
then always seen from the front. `Mesh::opening_opacity(0.6)` makes an
opening see-through (the caster still sees the target behind the rift): it
marks that share of its pixels in a pattern that moves every frame, and TAA
blends them (without TAA it shows as a fine dither). The rift shows a cone of about 20 degrees
down the pocket opening's `+Z`, so build the pocket as a set along that line
(a focal piece at 20 to 30 m, framing pieces near the edges). In a view
through an opening, see-through sprites keep the previous frame's
far-to-near order, and particle soft edges are off (the depth test is hard).
`occlusion_stats().doorway_particle_views` counts views that drew a pocket's
particles. See `examples/rift_planes` (`RIFT_PLANE=flame|astral`). Not yet
through an opening in the world: FX lines and FX volumes (a screen view
draws them, see below).

**A window in a dialog onto a scene of its own** (a training ground beside
an ability's text, a character on a plinth): build the scene in a named
space and call, every frame the window shows,
`world.set_screen_view(Some(ScreenView { space, rect, eye, target }))?`.
`rect` is `[x, y, w, h]` in shares of the window (top left 0, 0), the same
rectangle the dialog draws its frame round; `eye` and `target` place the
view's camera in the space, and the target sits in the middle of the
rectangle. The engine glues a view-only doorway to the camera, just in
front of it, sized to the rectangle, so the scene is drawn from its own
camera while the world goes on behind (and in front of nothing: the window
covers what it overlaps, like a panel). `set_screen_view(None)` closes it.
Everything that draws through doorways draws in it (meshes, animated
bodies, custom materials, particles with `in_space`), and so do spell
effects: play them with `FxPlay::in_space(space)` and their volumes, lines,
sigils and body looks are drawn with the view's camera, cut to the
rectangle and hidden by the scene's own walls. Labels and numbers over the
scene: `world.screen_view_point(at, width, height)` projects a point of the
space onto the screen (`None` behind its eye; a point outside the rectangle is
the game's to clip).
`world.screen_view_camera()` is the camera it was drawn with. One screen
view at a time. A skinned dialog round it:
`ui.window(Window::titled(id, rect, title).modal().pane(view_rect))` (design
units) lays its glass and the modal dim round the pane and a brass rim on
its edge, so the view shows clear. See `examples/screen_view`.

**A live camera picture on a screen in the world** (what lies ahead of a
ship, a door camera, a rear mirror, straight down for a landing):
`let picture = world.create_feed_texture(1536, 512)?` once, hung on any mesh
with uv 0..1 by `world.set_entity_texture(screen, picture)?`, then each frame
`world.set_camera_feed(Some(CameraFeed::new(picture, eye, target).up(up).fov(40.0)))?`.
The engine draws the space the player is in from that camera before the scene
itself: sky, land, sea, lakes, a planet and its clouds, buildings, woods and
bodies, culled for that view on the GPU. Left out are grass, particles,
plumes, spell effects and doorways; characters and crowds show where the main
view has them too. The picture holds the scene's own light, so a custom
material that returns `o.emission = base.color.rgb` shows it as bright as a
window would, and may draw marks over it. `CameraFeed::camera(far)` is the
camera it is drawn with: its `view_projection(width / height)` tells where a
place in the world shows in the picture. It is a second view and costs like
one of its size, so choose its pixels by what it covers on the screen;
`.smooth(true)` smooths its edges by drawing four times the pixels;
`.every(2)` draws it every other frame, and while nothing that shows the
picture is in view it costs nothing (`world.camera_feed` in `ENGINE_CPU_TRACE`).
One feed at a time. See `examples/camera_feed`.

GI, shadows, physics and navigation see the streamed ground like any other.
`world.prepare_stream(10.0)` on the first frame waits until the ground under
the camera is there; `stream.set_focus(Some(player))` loads around a player
instead of the camera; `stream.stats()` counts what is loaded;
`.with_terrain(|t| t.with_beach(2.0))` styles the ground. Deserts, steppe and
snowy peaks: return a `GroundCover { green, snow_line, soil }` from the generator's
`ground_cover(x, z)` (`green` 1 is grass, 0 bare ground in the colour set with
`t.with_dry_ground(rgb(196, 170, 120))`; snow lies above `snow_line`), and
near and far ground both show it. On painted ground, `soil` 1 keeps the
ground's own painted colour between thin grass instead of that one dry
colour (a bog's dark peat, red earth, black ash; 0 as before). `t.with_flowers(1.0)` grows wildflower
fields on the grass (a wash of scarlet, gold, violet, pink or cream from afar,
dots close by; `flower_field(x, z)` gives the same amount and colour on the CPU,
so a game can stand real flowers in them), and `t.with_painted_rock(1.0)` bands
the rock's level beds red, ochre and cream.

**Distant foliage.** Implement `WorldGenerator::far_foliage(x, z, height, green)`
to carry woods and meadows beyond individual models. Return `None` for clearings,
water and other bare sites. Use the same world-space planting rules as
`populate`. Cache `TreeModel::far_foliage()` when generating a species, then
set its coverage to the local density. Heights are in metres (0 for meadow,
up to 60 for a wood of giants). Use linear leaf colour before lighting. The stream
samples each far tile on a worker and reuses the terrain's vertex storage.
The GPU blends toward the canopy as trees thin out and raises a distant
silhouette. Only colour continues to the horizon. Crowns are
drawn into that colour, about a third as wide as `height`, until a pixel is too
coarse for them. Relief follows the
standard 900 m tree range scaled by the current LOD bias. Colour
finishes blending at about 440–1200 m. Crowns rise beyond 365 m. It affects visible terrain and camera depth, leaving collision,
water simulation and shadow casters on the original ground. A stand is only
as precise as the far grid, so give narrow clearings room at their edges.

`t.with_grass(Some(Grass { height: 0.45, density: 2.0, distance: 60.0 }))`
grows grass blades on the streamed ground near the camera, the same blades
as on `ProcTerrain`: thick where `green` is 1, thinning to bare ground at 0,
none on steep rock or above the snow line. The stream samples your
`height` and `ground_cover` into a small map around the focus on a worker
thread (`world.ground_map()`), and the blades stand on it.
Uncut ground (verges, field margins, banks): return 0..1 from the
generator's `wild(x, z)`, and the grass there grows twice as long, in
tussocks, with seed heads; the terrain's wildflowers (`with_flowers`) stand in
it as real flowers on stems (poppy, cornflower, yarrow, buttercup, knapweed),
in drifts of mostly one kind and gathered in small clusters, and a few in the
grazed grass too. Everywhere the blades gather into tufts of their own
height and shade, and settle lower into the sward towards the end of the
grass, so a far hillside does not bristle.
The grass has no edge: from about half its distance the blades thin out,
each by its own lot (a dither, not a ring), while the ground under them
takes the sward's colour (the blades' own green and straw, drying with
`green`, with their clumps, patches and flowers). Flat tufts, one card each
and without shadows, come up where the blades thin and go one by one by 3.7
times the grass's distance (300 m at most), as many as there is grass. The
ground keeps the colour all the way: seen at a slant the grass hides more of
it, as standing grass does. The stream keeps a second, coarse map (4 m
cells, 384 m each way) round the focus for this (`world.ground_map_far()`).
Loose stones and the broken stone of the scatter rules carry on in the
ground's colour too.
Your own low plants (flowers, bushes, ferns) are no longer drawn at that
distance either. Return their mean colour, the share of the ground they
cover and their height from the generator's `low_cover(x, z, height, green)`
(`TreeModel::far_foliage()` has a model's colour), by the same rules as
`populate` lays them: the ground wears them from there and tufts of their
colour and height stand on it. Past 370 m `far_foliage` with height 0
carries the same on. The grass map is made ahead
of a moving focus (about 1.5 s of its movement) and made again before the
grass reaches its edge; if a fast camera outruns it anyway, the blades fade
out towards the map's edge instead of stopping there.
Fields of barley or wheat: return 0..1 from the generator's `grain(x, z)`,
and the blades there grow as even, tall, thin golden stalks (give the
field a low `green` so it reads golden from afar too). Painted ground: give
the terrain up to 128 texture sets (`MAX_GROUND_LAYERS`; each paint map cell
keeps its 4 heaviest, so only those painted at a pixel cost anything there,
and a big palette costs texture memory for its sets but nothing per pixel;
up to `MAX_GROUND_SETS`, 224, in all: those past the first 128 are never
painted on the land, they line caves and dungeons with
`with_under_land_within`),
`t.with_ground_layers(Some(GroundLayers::new(vec![turf, road, chalk])?))`
(each a `TextureLayer::load(folder, tile_metres)` made from a photograph),
and return from the generator's `paint(x, z)` how much of each covers a
point (0..1 each, at most 1 together; the rest stays the procedural
ground). The stream samples `paint` on two grids around the focus (every
0.5 m out to 128 m, every 6 m out to 1.5 km; `world.ground_paint()`) and
the ground shows the sets height-blended: a road's flags give out unevenly
into the turf instead of meeting it along a line, and steep banks take the
sets from the side. A layer that carries a crop (a field's
soil under its barley) can read as the crop from afar, where the blades
end: `GroundLayers::new(..)?.with_crop(3, rgb(200, 165, 92), grass.distance)?`. A layer of
flags or cobbles can grow weeds in its joints: `.with_joints(4, 0.7)?` (0..1; 0.3 a kept street,
0.7 an old road) roots short grass and clover where the set's relief is low and lays moss
and dark earth there in patches (needs the terrain's grass). A layer of rock can show level
beds on its steep faces, each bed one colour along the whole cliff (a mesa's red, ochre and
cream strata): `.with_strata(5, Strata::new([red, rust, ochre, cream], 3.2))?` (bed
thickness in metres; `strength` and `on_slopes` say how fully the beds colour the face and
how much they show on talus and benches). The texture keeps its own light and shade.
Blocks and slabs you stand in such a wall take the same beds, each at its height, with
`mesh.set_rock_beds(layers.rock_beds(5))` after the texture set; without it they show as plain
patches on the bands.
No set repeats in a grid: seen from above, every set is laid in small hex cells (a third of
the median tile across, one lattice for all sets), each cell moved, turned and a little
resized, blended at their edges by the relief, and the whole ground drifts lighter and darker
over metres. Sets with a direction keep it: `.with_tiling(2, Tiling::Upright)?` moves and
resizes the cells but never turns them (field rows, bedded rock; `Tiling::Bedded` for dark
rock with a few pale beds in it), and `.with_tiling(3,
Tiling::Plain)?` lays one plain repeat for paving whose joints must line up (flags laid in
courses, setts, cobbles). Past about 60 m the ground shows each set's colour only, with its
normal and roughness taken as the set's mean: a pixel there spans many texels anyway, and the
fetches saved pay for the cells.
Caves and dug passages under the land wear their own rock, not the paint of the land above
(its grass, its fields): `.with_under_land(UnderLand { walls: 6, floors: 7 })?` puts layer 6 on
the walls and roofs and layer 7 on the floors wherever the voxel ground lies more than about
4 m under the land's top (fully from 8 m; it needs a streamed world with caves, which knows the
land's top). Rock laid open under the open sky wears them too where the world sets no exposed
rock there (`with_exposed_rock`, `with_exposed_rock_within`): a ravine cut deep into the ground,
a hole dug in a meadow, rock a density raises over the land. Without them that rock shows only a
plain colour. Give the walls layer strata for bedded rock. On the natural ground, in the open and
on cliffs, the paint map rules as before. Both layers, alone with nothing over them to hide a repeat, are laid down
by hex tiling: each hex cell takes the texture at its own random place (and on floors its own
turn; the beds of walls and roofs keep their direction), and the cells blend at their edges where the relief is higher, so
no grid of tiles shows. It costs three samples of each map instead of one, only there.
Where the land itself is rock (a chalk cliff, a basalt wall), a tunnel through it should show
that rock and not the world's one cave rock: `.with_rock_of_the_land(layer)?` marks a layer as
the land's own rock, and ground painted with it keeps it under the land, on walls and roofs
alike. Mark the exposed-rock layer the same way and the underside of a rock roof matches;
under the land that exposed rock stays only by the share of the land's own paint there that is
rock of the land, so a cave dug under a meadow keeps the cave rock and is not made of the cliffs.
Rain never reaches a cave, so a damp one says so itself: `.with_damp_under_land(0.5)?`
(0..1) wets the rock under the land in broad patches, darker and glossy so torches and lamps
shine on it, and on the floors water stands in the hollows as small puddles (more as the
amount rises). 0, the default, leaves the rock dry.
A layer can carry loose stones near the camera, real little stones lying on it, not
painted ones: `.with_stones(0, Stones::new(0.5, 0.4, rgb(184, 112, 74)))?` (amount 0..1:
0.15 a scatter, 0.5 a stony floor, 1 a scree; the largest stones' size in metres, most are
much smaller; their colour). They are made on the GPU round the camera like the grass
blades (out to about 18 m, fading out), cost no memory, gather in drifts and take the
mix of the sets under them, and need the terrain's grass on.
Stone broken from the rock it lies on: `.like_ground(0.8)` on `Stones` or a `ScatterRule`
takes on that share of the ground's own mean colour (0, the default, keeps the given one),
so one rule fits chalk, granite and cinders.
A layer can glow with molten rock in its cracks: lava rock on a volcano's flanks, a cooling
flow, still-warm rock in a burnt land: `.with_glow(0, Glow::lava())?`. Some of the cracks of
a wandering crack network in world space (it holds on cliffs and overhangs too) glow in
broken runs over part of the layer, the heat crawls slowly downhill through them and the
glow breathes; the crust beside a hot crack is scorched darker. `Glow` sets the colour
(sRGB), `strength` (emission at the brightest; 2 to 3 reads as warm rock by day and glows at
night), `spacing_m` (how far apart the cracks are), `cover` (how much of the layer has hot
veins, 0..1), `crawl` (m/s) and `pulse_hz`. From afar the cracks give way to their mean glow,
so they never shimmer. Up to four different glows in one set of layers
(`examples/cliff_faces`, `CLIFF_GLOW=1 CLIFF_HOUR=19.2`).
For richer biome ground clutter — pebbles, broken flat-faced stone (`ScatterKind::Shard`), fallen twigs, curled leaves, woodland
mushrooms, arched ferns, waterside reeds and fen tussocks (a moss cushion under a tuft of
sedge, `ScatterKind::Tussock`) — add up to 16 GPU scatter rules
(`GroundLayers::with_scatter`, `ScatterRule`, `ScatterKind`). Each rule matches one or
more painted layers (`on_layer`, `on_layers`, `layer_mask`, `min_layer_weight`), slopes,
altitude bands and organic patch clumping, and stays inside a rectangle of the world if you
give one (`within`, for a plant of one region whose ground others share); instances are anchored to integer world cells,
frustum-culled and compacted in compute, drawn with indirect indexed draws (zero CPU
instances, zero `discard` for Early-Z, zero GPU cost when no rules are configured), and
scale smoothly to zero before `reach`:

```rust,no_run
use engine::prelude::*;

fn biome_layers(turf: TextureLayer, forest: TextureLayer, shore: TextureLayer) -> EngineResult<GroundLayers> {
    GroundLayers::new(vec![turf, forest, shore])?
        .with_scatter(
            ScatterRule::new(ScatterKind::Pebble)
                .on_layer(2)
                .density(0.45)
                .spacing(0.45)
                .scale(0.6, 1.4)
                .reach(22.0)
                .color(rgb(142, 132, 118), rgb(98, 92, 82)),
        )?
        .with_scatter(
            ScatterRule::new(ScatterKind::Fern)
                .on_layers(&[0, 1])
                .min_layer_weight(0.35)
                .density(0.38)
                .spacing(0.95)
                .clump(7.0, 0.65)
                .reach(38.0),
        )?
        .with_scatter(
            ScatterRule::new(ScatterKind::Reed)
                .on_layer(2)
                .altitude(-0.3, 2.0)
                .max_slope(0.42)
                .reach(44.0),
        )
}
```

Coordinates stay plain metres (fine for worlds tens of kilometres across). See
`examples/open_world` (`ENGINE_OPEN_WORLD_SCATTER=1`, in mist with
`ENGINE_OPEN_WORLD_MIST=1`, under snow with `ENGINE_OPEN_WORLD_SNOW=0.8`).

**Cave walls and floors by location**

To line a passage in dressed stone, call
`.with_under_land_within(UnderLand { walls: 8, floors: 9 }, min, max)?`
on the painted ground layers. Give both layers `Tiling::Plain` to keep the courses
and paving aligned. Use separate layers from the global `with_under_land` pair,
which always uses hex cells. The usual cave coverage, wall-to-floor blend,
local bedrock and dampness still apply.

`min` and `max` are opposite corners of a box in world metres (`Vec3`, inclusive).
Use up to 512 boxes, and add those of one place one after the other: the shader
skips sixteen at a time that lie elsewhere. At each surface point the last matching box wins, so a cellar
can have different stone from the cavern below it. Outside the boxes the global
cave layers apply if set. `layers.under_land_at(point)` reports the selected pair
independently of whether the ground has been carved there.

One texture set can serve as several stones: `.with_tinted_under_land_within(pair,
UnderTint { walls: Vec3::new(1.2, 0.9, 0.7), ..UnderTint::NONE }, min, max)?` multiplies
the layers' colours in that box (linear light, 1 changes nothing). `UnderTint::damp` (0..1)
is the box's share of the caves' damp: 0 keeps a desert burrow or an ash crypt dry while
the caves round it drip.

**Mesas and buttes** (`engine::landform::Mesas`): flat tops, sheer cliffs and talus aprons,
the profile a noise heightmap never makes. Pure maths for a generator's `height`:
`Mesas::new(seed).scale(500.0).cover(0.4).height(48.0).tiers(2).cliff(0.62, 5.0).talus(32.0)`,
then `mesas.sample(x, z).rise` added to the ground. The sample also says how much of the
point is `cliff`, `talus` or `top` and how far the nearest cliff top is (`edge_m`): paint
the cliffs with a strata layer, scatter fallen blocks on the talus. `sample_biased(x, z,
|x, z| bias)` lowers the mass where it must stay open (roads run along canyon floors,
towns stand in the flats). A cliff's foot is the land's own surface, not a cave: it keeps
its painted ground (only points under the ground on every side within 8 m are bare cave
rock).

**Cliff faces** (`engine::landform::CliffFace`): steep ground as broken rock instead of a smooth
heightmap wall. Return one from the generator's `cliff_face(x, z)`:
`Some(CliffFace::new(1.0).beds(3.0).depth(1.6).joints(5.0).rough(0.3))` (bed thickness, how far
the blocks stand out, joint spacing, how far a face lies out of true, all in metres; `min_slope`
says where the rock starts, 1.1 rise per run by default). The voxel ground near the camera pushes
its steep faces out by the face's relief, in the ground's own painted rock, solid to walk and
climb against, with nothing hung on the wall. Gentle ground is left as it is, and the generator
decides where (per region, not on a road's bed or by a doorway). Far ground beyond the voxels
stays smooth. See `examples/cliff_faces` (`CLIFF_FACES=0` for the plain wall).
A generator whose `density` measures anything from the ground (a bed that juts so many metres
over the land) also overrides `density_on_face(p, ground, face)`: where a face stands out it gets
the ground and the face's height apart, takes `face - p.y` for the land and keeps measuring from
`ground`. Left alone, such a bed climbs over its wall's rim by as much as the face stands out.

**Rock is broken, not moulded.** The relief has no curves in it: each bed stands forward or back
along its whole length (a ledge that runs along the face), two families of upright joints on fixed
strikes cut the face into columns that run through several beds (buttresses and recesses with
upright corners), single blocks have fallen out or stand proud, and every face is a plane a little
out of true. Nothing in it is finer than the voxels that carry it: finer detail belongs to the
texture set and to meshes laid on the wall. All steep voxel ground (steeper than about 35 to 50
degrees), cliff face or not, is shaded by the planes of its own triangles, so a block shows a flat
face and a corner an edge; what grows on the ground still follows the smooth lie of the land.
Round rock is the exception and has to be asked for: `CliffFace::worn(1.0)` gives the old relief
of soft-footed blocks, knobs and hollows (river-worn stone, old boulder country), and values
between mix the two.

**Physics:** `world.add_body(id, Body::dynamic())?` and the entity falls,
collides and comes to rest; `Body::fixed()` for walls and floors (exact mesh),
`Body::kinematic()` for things you move with `set_place` (lifts, doors, a
sweeper) that shove others aside. Set `.density(0.6)` (relative to water: it
floats), `.friction()`, `.bounce()`, `.velocity()`, `.shape(BodyShape::Ball(r))`
and `.ccd(true)` for small fast things. Then `push`, `push_at`,
`set_body_velocity`, `blast(center, radius, speed)` for explosions,
`cast_ray(origin, dir, max)` for what's in the way (a body or the ground), and
`take_impacts()` each frame for hits worth a sound. Moving a body's entity with
`set_place` teleports it. The ground needs nothing: voxel or height terrain
becomes colliders around moving bodies (flat floor at y = 0 without terrain;
`set_physics_settings` changes that and gravity). See `examples/physics`.
A big mesh that comes into a running game should bring its triangles sorted:
`SolidMesh::new(&prepared, &place)?` on the worker that prepared it, then
`Body::fixed().shape(BodyShape::Solid(solid))`. Tiles do it by themselves
(`Tile::spawn_solid`).

**Gravity from a field (down differs from place to place):**
`world.set_gravity_field(Some(Arc::new(|p: &FieldProbe| -p.position.normalize_or_zero() * 9.81)))`
and every moving dynamic body, ragdoll part and character asks the field
for its own acceleration each physics step instead of using the one global
gravity: planets, a spinning station, attraction stones. The probe says which
body (`p.entity()`, or `p.body()` in a `PhysicsWorld`), what kind
(`FieldBody::Body`, `RagdollPart`, `Character`, `Water`), where its centre of mass is
and how heavy it is, so a field can pick bodies by mass or by id. Zero is a
fine answer (things drift); a NaN counts as zero. Build the field as a cheap
snapshot of your sources and replace it whenever they change: a sleeping
body wakes when the answer at its place changes. `None` goes back to
`PhysicsSettings::gravity`. Characters stand upright in y and follow the
field's vertical part unless they are made with `CharacterUp::field()`; water stays level and lifts against the field's
downward part (3D fluid boxes follow the whole field, see below). `PhysicsWorld::set_gravity_field` is the same without a window.

### Waterfalls

Run `cargo run --release -p waterfall`. Keys 1 through 5 visit a 60 m
plunge, a three-step cascade, a broad spill, the impact and the crest.
WASD flies and the right mouse button looks around. For repeatable captures
set `WATERFALL_VIEW` to `plunge`, `cascade`, `wide`, `impact` or `crest`.
The verification `tour` visits them in that order. `WATERFALL_HOLD` sets
the number of frames per view (default 3).

The optional `engine_waterfalls` crate draws a continuous spill. The
game supplies the lip and receiving water level. Place a pool under
`fall.impact()?`. Where the stream lands on a shelf, end the fall there
and start a new one at the next lip. This is a visual layer. It does
not transfer water between simulation cells or change swimming physics.

```rust,ignore
use engine_waterfalls::{Ends, Waterfall, WaterfallMaterial};
let fall = Waterfall {
    lip: Vec3::new(0., 60., 0.), direction: Vec2::Y, // downstream along +Z
    width: 27., drop_m: 60., speed: 4.6, seed: 14,
    ends: Ends::POOLS,
};
// Worker: prepare the geometry and an existing StillWater basin.
let prepared = fall.prepare()?;
let pool = fall.plunge_pool(pool)?;
// On the World thread
let pool_id = world.add_still_water(pool)?;
let material = WaterfallMaterial::register(world)?; // once per World
let active = material.install(world, prepared)?;
// When the tile unloads
active.remove(world);
world.remove_still_water(pool_id)?;
```

Land whose map is laid anew under the eye, such as a planet's, takes its
falls along with `active.stand(world, lip, direction)?`.
Where mist of your own hangs over the foot, `prepared.without_clouds()` saves
the two volumes, the dearest part of a fall close by.

The worker bakes horizontal position and travel time into the mesh.
The vertex shader deforms it, the fragment shader carries detail along
the accelerating flow, and GPU particles and volumes supply the spray.
The distant mesh drops the fine fans. Each spill uses two emitters and
two mist volumes until removed. No per-frame mesh update or readback is
needed. See `examples/waterfall/src/gorge.rs` for the worker handoff.

End the upper pool one metre before the lip. The continuous sheet starts
six metres upstream, follows the scalloped lip and runs five metres out
onto the receiving pool. Use `Waterfall::join_pool(pool, &incoming,
&outgoing, |xz| (velocity, foam))?` once for each shelf. Pass the same
falls that you prepare and install. The first slice lands on this shelf,
the second leaves it. Either may be empty. See
`examples/great_tree/src/river.rs` for split streams and successive drops.
For a single incoming fall and no background current, `fall.plunge_pool(pool)?`
does this directly. Both methods replace any previous flow map.

Water off a mill wheel or through a gap between planks has no pool behind
it, and water that lands on a wheel or a ledge has none under it. Say so with
`ends: Ends { pool_above: false, pool_below: true }`: the sheet then begins
in the air at the lip, or breaks up into spray where it lands, instead of
running on level over water that is not there. A fall may be as narrow as
0.3 m and as low as 1 m.

The callback runs once per corner, in world XZ. The existing four bytes
per vertex hold velocity (up to ±8 m/s on each axis), foam and the blend
with the animated sheet. Ordinary `with_surface_flow` pools keep zero
blend. This leaves pool depths, swimming and the number of draws unchanged.

**Still water in caves, cisterns and basins:** the simulation would pour
a pool in a cave down its tunnels. For water that just lies at one level,
give the world a `StillWater`: `StillWater::fill(level, min_xz, max_xz,
cell, |x, z| floor)` samples the floor under an area (`None` where there is
none: inside rock, beyond a wall) and lies wherever the floor is under the
level; `.joined_to(xz)` keeps only the body of water joined to that point
(a hollow nearby behind dry rock stays dry), `.with_bank(cells)` carries
the sheet further under the ground when the floor samples are coarser than
the drawn ground. `world.add_still_water(water)` returns a `StillWaterId`
(`remove_still_water(id)` takes it away). It is drawn by the same water
pass and look as the lakes (refraction, reflections, absorption, shore
foam), with the shoreline where the water plane cuts the ground, and
characters that swim wade and float in it (`world.water_level_at` sees it,
but not from a storey below its bed). See `examples/glow_cave` (its pool).
Water whose surface the game works out itself (a sluice race it simulates,
a weir's pour, stepped basins) is `StillWater::shaped(min_xz, max_xz, cell,
|x, z| Some((surface, floor)))`: drawn and swum in the same way, its sheet
following the surface corner by corner. To move it, add the new one and
remove the old.

**Water that flows in 3D (a fluid box):** the water sheet above is a
level height field. For water that pours, splashes, fills a basin or, in a
gravity field, climbs a wall and hangs under a ceiling, add a `Fluid`: a box
of cells (0.25 to 0.5 m) where particles carry the water and a grid keeps
it from compressing (FLIP).
`let mut pool = Fluid::new(FluidSettings::new(corner, size, 0.25))?;` then
`pool.mark_solid(|p| ...)` for rock inside the box (its walls are always
closed), `pool.fill_box(min, max)` or `fill_ball` for still water, and
`world.add_fluid(pool)?`. The world steps it each frame with the gravity
bodies feel (with a field: `FieldBody::Water` probes, one per cell holding
water), draws its surface see-through (`FluidSettings::color`, its alpha;
`.mesh_every(2)` rebuilds it every other frame), and lifts and slows the
dynamic bodies in it against whatever pulls them. While it runs,
`world.fluid_mut(id)` pours (`pour(at, radius, velocity, count)`, eight
particles fill a cell), drains and changes rock; `fluid(id)` reads
`volume()`, `is_water_at(p)`, `velocity_at(p)` and `particles()`. It runs on
the CPU and is deterministic. Cost grows with the water: about 70,000
particles (1,100 m³ at 0.5 m cells) take some 15 ms a frame on four cores,
so keep boxes to the active zone and `world.set_fluid_awake(id, false)` the
far ones. `Fluid::step(dt, accel)` runs one without a world. See
`examples/fluids`.

**Triggers, layers and shape queries (gameplay physics):**
`world.spawn_trigger(place, Trigger::cuboid((2.0, 1.0, 2.0)))?` makes an
invisible zone (`Trigger::ball(r)`, `Trigger::capsule(h, r)`); or
`world.add_trigger(coin, Trigger::ball(0.6))?` puts one on an entity you
already have, and it follows it. Every frame, `world.take_trigger_events()`
says what went in or came out (`e.trigger`, `e.other`, `e.entered`), and
`world.in_trigger(zone)` lists who is inside. Triggers notice bodies of every
kind and ragdolls, never push anything, and rays and queries pass through
them. Collision layers: `Body::dynamic().layer(2).ignores(&[1])` (layers 0 to
27) passes through layer 1 but still lands on the ground;
`.collides_with(&[0, 2])` lists the layers it hits, and
`Trigger::ball(2.0).layers(&[1])` notices only layer 1. Queries:
`world.overlap_sphere(center, r)` and `overlap_box(center, half)` list the
bodies touching a shape, and `cast_sphere(origin, dir, radius, max)` is a fat
`cast_ray` (bodies and ground). `examples/physics` counts crates thrown out of
a trigger around its pyramid.

**Characters you walk (a character controller):**
`world.add_character(player, Character::default())?` turns any entity (a
mesh, an animated model, a pivot) into a walking capsule whose place is its
feet. Every frame `world.walk(player, frame.input.move_dir_xz(yaw) * 5.0)?`
and `if frame.input.pressed(Key::Space) { world.jump(player, 5.0)?; }`;
it slides along walls, climbs steps (`step_height`, 0.35 m) and slopes
(`max_slope`, 45 degrees), keeps its feet on the ground going downhill, falls,
and shoves crates aside. `world.character(player)` says whether it is
`grounded`, its real `velocity` and `feet`. Physics only moves it: turn it
with `set_place` as usual, and `set_place` somewhere else teleports it.
Triggers notice characters.
`Character::default().up(CharacterUp::field())` makes a character stand
against the gravity field instead of upright in y (see "Gravity from a
field" above): it walks on walls and ceilings, turns to a new down at up to
180 degrees a second (a stumble, not a snap), falls along the field, and
below 0.05 g drifts on its own momentum, never grounded. `walk` then counts
the part of the velocity across its up, `jump` leaves along its up, and
`world.push_character(id, dv)` adds to its own motion (pushing off while
drifting). `world.character(id)` also gives its `up`, its `fall` velocity,
the `gravity` on it and `up_rotation()` for drawing it. The camera follows
with `world.look_follow_entity_up(player, up, forward, distance, height)`,
`look_first_person_up(eye, forward, up)` or `look_at_up(eye, target, up)`
(`Camera::with_up` for your own).

**Swimming characters:** `Character::default().swims()` (or
`.swim(Swim { float_depth, eye_height, rise_mps, carried_mps })`; `Swim::for_height(h)`
sizes it to a body) lets a character float in water deeper than it can
stand in. The water's surface comes from, in this order: the game's own
`world.set_water_level(WaterLevel::new(|p: Vec3| -> Option<f32> ...))` (a
sea, lakes, rivers; `WaterLevel::flat(y)` for one level), still water the game placed
(`world.add_still_water`), the water simulation, or the streamed world's
`water_level`; `world.water_level_at(x,
y, z)` reads it. Water that does not lie flat (a sea round a moon) is
`world.set_water_depth(..)`, and a swimmer that stands against the gravity
field floats along its own up. Afloat, the character hangs with its chest at the surface
(`float_depth` below the head), `walk` moves it across and the y of the
walk velocity dives (negative) or rises (positive) at up to `rise_mps`;
with no y it drifts back up to the float line. A river of the simulated
water (`WorldGenerator::perennial_channel`) carries it along with the current
its surface shows, at the surface and below, but never faster than
`carried_mps`: keep that well under its swimming speed, so it can always swim
back up. `world.character(id).carried` is that part of its `velocity` (take it
off for clips and for "does it move?"), and `world.water_current_at(x, y, z)`
reads the current for anything the game moves itself. Lakes, the sea and
placed still water carry nobody, nor does shallow water one stands in. Falling in slows it in a
splash, wading slows a fall, and at the shore it stands up again once its
feet reach the bottom. `world.character(id)` gives `water_depth`,
`swimming` and `head_under` (the eye below the surface) for the game's
breath, clips and sounds; `jump` near the surface hops out. In the
simulated water (`World::water`, a streamed world's water window) a
character that swims or wades on pushes the water aside: a bow wave, rings
and foam behind it. Grass on streamed ground stops at the waterline.

**Climbing characters:** `Character::default().climbs()` (or `.climb(Climb
{ min_steep_deg, grab_after_s, min_width, mantle_s })`) lets a character
take hold of a wall it walks into for a moment (a quarter of a second by
default): a fixed face steeper than 70 degrees and wider than 0.7 m (posts,
trunks and moving bodies are not walls), the ground's cliffs included.
Holding on, gravity is off and `walk` moves it over the face: towards the
wall is up, away from it down, along it sideways, keeping a hand's breadth
off the stone. At the top it pulls itself up onto the ledge over `mantle_s`
(a box or a wall lower than its head it pulls itself straight onto), at
the bottom its feet find the ground and it stands, `world.jump` pushes off
the wall and `world.let_go(id)` drops it. One that let go or pushed off
falls all the way: it takes no new hold, however it walks into the wall,
until it stands on ground it could walk on or floats (`off_wall` is true
until then). `world.character(id)` gives `climbing`, `mantling`,
`off_wall` and `wall_normal` (face `-wall_normal`) for the game's clips
and facing. A pull-up rises first, then moves over the edge:
`Climb::mantle_shares(t)` gives both shares `t` of the way through, so a
pull-up clip that carries its own rise can take it out along the same path
(otherwise the clip's rise and the character's add up, and the body flies
above the ledge). A character that stands against a gravity field climbs
along its own up.

**Weightless characters:** `Character::default().floats()` (or `.float(Float
{ thrust, top_speed, turn_deg_per_s, reach, push_speed, boots })`) moves
wherever nothing pulls on it: outside a ship, in a shaft whose gravity is
off. It uses the gravity field: where the field pulls it stands, walks and
jumps like any character that follows the field, and where it does not it
floats, so flying out of a lock and landing back in it needs no switch.
Say every frame what it should do, beside `walk` (which counts on a floor):

```rust,ignore
let wish = look.direction(input.move_xz(), input.axis(Key::C, Key::Space));
let mut go = FloatMove::thrust(wish).facing(look.rotation()).hold(input.down(Key::F)).boots(boots);
if input.down(Key::Shift) {
    go = go.steady(Vec3::ZERO); // take the drift out; a ship's velocity to stay beside it
}
world.float_move(player, go)?;
if input.pressed(Key::R) {
    world.push_off(player, look.forward(), 2.5)?; // false: nothing in reach behind it
}
```

`thrust` accelerates it, and it drifts on when that stops. `facing` turns it
any way about its middle, easing in and out. `hold` takes hold of what is in
reach and goes along with it. `push_off` needs something behind it; a loose
crate flies off the other way, by its mass. `boots` makes a fixed or
kinematic surface in reach its floor: it walks round the edges of a hull
and up its walls with `walk`, seams and small steps do not rock it, and
`jump` or `push_off` leaves. Physics writes the entity's rotation as well
as its place (+z ahead, +y to the head); `world.character(id)` gives
`floating`, `holding`, `boots`, `in_reach` and `attitude`. `Float { thrust:
0.0, .. }` is somebody with no thrusters, who can only push off and hold.
`Place::with_rotation(quat)` puts a hull at any angle.

`FreeLook` is the view that goes with it: it turns about its own axes
(`turn(yaw, pitch, roll)`), so one can loop and roll without end, `settle`
brings it upright on a floor, and `follow(world, player, 4.0)` draws from
behind the player, pulled in at walls (0 looks out of the eyes). The boots
hold fixed and kinematic bodies only, not loose ones. See `examples/zero_g`.

**Walls and ceilings to walk on:** put a `WalkSurface` into the world and
every character on it stands, runs, jumps and falls by the ground's own up.
There is nothing to switch when somebody comes, leaves, is teleported or is
made anew there, and nothing to say to the character: the default one does it.

```rust,ignore
// A room with every edge rounded off: its ground (to draw and to stand on) ...
let room = RoundedRoom::new((0.0, 6.5, 0.0), (18.0, 13.0, 18.0), 3.5)?;
let ground = world.place(room.ground(3.0, |_| false)?, Place::new(0.0, 6.5, 0.0))?;
world.add_body(ground, Body::fixed().shape(BodyShape::Mesh))?;
// ... and which way is up on it.
world.add_walk_surface(room);
// A desk on the ceiling, 2 m to the right of its middle.
world.place(desk, room.place(RoomSide::CEILING, 2.0, 0.0, 0.0))?;
// Any other shape says it by its mesh: a twisting path, a pipe, a loop.
let at = Place::new(0.0, 60.0, 0.0);
let surface = WalkMesh::new(&ribbon.clone().prepare(), &at, 4.0)?;
world.add_walk_surface(surface);
let path = world.place(ribbon, at)?;
world.add_body(path, Body::fixed().shape(BodyShape::Mesh))?;
```

The ground must turn gradually: round corners by 2 m or more. The surface only
says where up is; what one stands on is a body as anywhere. `RoundedRoom` and
`WalkMesh` are two surfaces, and a game writes its own with one function
(`WalkSurface::underfoot`). Where a surface ends, the world's own up counts
again, and whoever stood on a wall is upright at once.

A heading means nothing without the up it belongs to, so a game keeps both:

```rust,ignore
let mut feet = world.world_transform(me)?.w_axis.truncate();
let mut up = view.up();
if world.travel_upright(&mut feet, &mut up, yaw).is_some() {
    view.put(up); // through a gate, on a wall or on a ceiling
    world.set_place(me, Place::new(feet.x, feet.y, feet.z))?;
}
*yaw += view.follow(world.walk_up_at(feet), frame.dt); // straight on stays straight on
let up = view.up();
world.walk(me, walking_frame(up) * frame.input.move_dir_xz(*yaw) * 5.0)?;
world.look_follow_entity_up(me, up, standing(up, *yaw) * Vec3::Z, 5.0, 2.5)?;
```

`standing(up, yaw)` is also how the body, a friend's figure or a gate is
turned, and `heading_of(up, ahead)` the heading of whoever looks along
`ahead`. On level ground all of them change nothing, so the same code runs
everywhere. Never use `.y`, `Vec3::Y` or a yaw alone there: height over the
ground is `world.underfoot(p)`, the ground itself `world.walk_ground(p)`.
Solids (`add_solids`) are upright in the world and are not asked about on a
wall, so furniture there needs bodies. Nobody hangs there for good: whoever
neither stands nor falls for 1.5 s is put back on the ground
(`CharacterState::put_back` counts it; `WalkSurface::way_on` says where).
See `examples/wall_walk`.

**Solid trees, rocks and fences (cheap solids):** trees, rocks and walls
drawn as LOD instances carry no bodies, and a forest is too many things for
a collider each. A `Solid` is a shape only: `Solid::post(foot, radius,
height)` (a trunk, a post, a boulder) or `Solid::cuboid(center, half,
yaw_deg)` (a stretch of fence, a slab). `world.add_solids(vec![...])?` adds
a set (`remove_solids(id)` takes it away); on streamed land
`tile.add_solid(...)` in `populate`, and the solids come and go with their
tile: `tile.place(oak_id, place); tile.add_solid(oak.trunk_solid(&place));`
(`TreeModel::trunk_solid`, `RockModel::solid`, or `Solid::trunk(&place,
radius, height)` for your own models). A few big models that boxes would
close (a rock one swims through) take their exact triangles instead:
`tile.add_solid_mesh(SolidMesh::new(&prepared, &place)?, place)`. A rock that lies half in the
ground takes its true shape, or a walker is lifted by the flat top of a post
wider than what shows of it: make `let hull = rock.hull()?` once per model
(`SolidHull::new(&mesh.build())?` for your own) and call
`tile.add_hull(rock.solid(&place), &hull, place)`, or `world.add_hulls(...)`
without a stream. It costs what a post costs. Adding thousands costs a few pushes
into an index and no physics call. Bodies and characters bump into them:
physics makes a collider only for the solids within 2 m of a dynamic body
and 12 m of a character, and drops it 3 s after the last one left, so the
cost follows the bodies, not the trees (`world.solid_count()` gives both
numbers). Rays and a follow camera's pull-in find those near colliders;
solids far from every body are not seen by rays. Things the game moves
itself (mobs, herds, anything placed with `set_place`) ask the index:
`let next = world.slide(feet, feet + step, 0.4);` walks a circle of that
radius towards the new place, sliding round trunks, along fences and along
`add_collider_box` boxes (a town's walls; tilted boxes are stairs and stay
out); `world.solid_blocks(feet, radius)`, `world.free_place(feet, radius)`
(where to put someone who would arrive inside a trunk) and
`world.solids_near(center, radius)` answer the rest. A solid stops feet when it stands between a step
(0.35 m) and a head (1.6 m) above them. A town's paddock fences and
haystacks are in `settlement::solids::town_solids`, and
`draw::spawn_town_solids_on(world, &plan, interiors, &height)` adds the
fences or hedges round the back yards too.

### Standalone walk-in buildings

For an estate or a single framed house, use `building::open_building_mesh` for
the shell. Pass one `interior::plan_interior` result to both
`interior::interior_mesh` and `solids::append_open_building_solids`. The latter
appends the walls, floors, stairs, furniture, landing and approach to your
collision boxes in the building's world frame. This works even for buildings
a town would keep closed. These modules live under `engine::settlement`.

#### A passage under a building

Set `TownBuilding::floor_opening` before planning the interior or preparing
the town. Supply `Some([a_min, a_max, b_min, b_max])` in metres from the
footprint centre. The first axis runs along the street front and the second
points into the building. Choose a clear rectangle inside the walls, away
from the door, chimney and fixed fittings. Check `building.ground_opening()`
for the accepted bounds. Straight framed buildings support this cut.
Temples, ruins, burrows, curved buildings and invalid rectangles keep their
original floors.

The planner reserves a ground-floor well. The open shell, interior, walking
routes and solid boxes leave it clear through the foundation. The game
provides the terrain opening, stairs and any moving cover. Leave the field
as `None` for an uncut floor.

#### Ruins

A building left to ruin: set `style.ruin = Some(Ruin { decay, fall })` before
planning. `decay` (0..1) wears the inside: plaster fallen to the stone, boards
gone from the floors, litter of plaster, slates, laths and leaves, dirtier
grime and balusters missing from the stairs. `fall: Some(RoofFall { a, b, ha,
hb, floors })` caves the roof in over a rectangle of the building's frame: the
cover is cut away along a ragged edge over rafters and laths, snapped or still
spanning, the top ceiling and `floors` floors under it open with splintered
boards and joists round the rim, and the wreck lies heaped on the floor that
held (`InteriorFixtureKind::Fallen` and `Wreck` in the plan), with daylight
falling in. The plan carries the holes, so drawing, the solids and the
walkable floors agree. Keep the hole clear of the stairs; what stood in it is
gone.

**Vehicles one drives:** `world.add_vehicle(hull, Vehicle::wheeled(wheels))?`
makes a mesh entity a car, a truck or a rover; `Vehicle::hovering(pads, height)`
floats over the ground and over water instead. Each `Wheel::new(hub, radius)` has
a spring, a tyre with real grip and, with `.model(id)`, a model that the engine hangs on the
hull, turns, steers and lifts. Model it as it stands on level ground: origin anywhere,
+Z ahead. A vehicle is an ordinary dynamic body, so it pushes crates, is thrown about by
explosions, rides lifts, moving decks and turning moons, and sleeps when parked.

```rust
# use engine::prelude::*;
# fn f(world: &mut World, hull: EntityId, tyres: [EntityId; 4], player: EntityId) -> EngineResult<()> {
let at = [(0.8, 1.4), (-0.8, 1.4), (0.8, -1.3), (-0.8, -1.3)];
let wheels = at.iter().zip(tyres).map(|(&(x, z), tyre)| {
    let wheel = Wheel::new((x, 0.4, z), 0.4).model(tyre);
    if z > 0.0 { wheel.steers() } else { wheel }
});
let car = Vehicle::wheeled(wheels.collect())
    .mass(1600.0)
    .top_speed(30.0)
    .seats(vec![Place::new(0.4, 0.3, 0.2), Place::new(-0.4, 0.3, 0.2)]); // the driver's first
world.add_vehicle(hull, car)?;
world.board(player, hull, 0)?; // near enough? that is the game's to ask
# Ok(()) }
```

- Each frame: `world.drive(car, Drive::from_input(&frame.input))?` (W S A D, Space
  brakes) or a `Drive` of your own; it holds until told otherwise. A driver without a
  player: `world.drive_to(car, next_point_of_its_path, speed)?`.
  `Drive::at_speed(want, now, steer)` holds a speed up and down hills instead.
- `world.leave(player)?` puts them on the ground beside it, where there is room (`false`:
  nowhere), and parks it. `riding(player)` and `riders(car)` say who sits where.
- `world.vehicle(car)` tells its speed, how upright it is, how hard the motor works
  and what each wheel does (where it touches, its load, how much it slides): for dust,
  tracks and sound. `world.right_vehicle(car)?` helps one up that lies on its roof.
- `VehicleView::new(distance, height)` is a camera that eases after it (`follow`) or
  looks out of a seat (`ride`), with the mouse through `look`.
- What to change first: `.springs(hz, bump)` (1 is soft, 2 a truck), `.grip(0.3)` (ice),
  `.centre(..)` (lower tips less), `.steer_deg(..)`. Steering at speed turns only as far as
  the tyres hold.
- Down is what pulls at it, never an axis, so it drives right round a small moon. Where
  next to nothing pulls, wheels have no grip: `.clings(4.0)` makes it press itself to the
  ground with up to 4 m/s².
- `world.carry_body(car, place)?` puts it elsewhere as it drives, for a planet's map
  laid anew (`Followed::moved`).

`examples/vehicles`: a rover and a hovering car over hills, over a full-size moon
and round a tiny one that turns (`VEHICLES=hills|moon|small`).

**Joints:** `world.add_joint(a, b, Joint::hinge(Vec3::Y).at(point))?` joins two
bodies; `world.pin(body, joint)?` joins one to a fixed point in the world.
`Joint::hinge(axis)` (doors, wheels, levers; `.limits(min_deg, max_deg)`,
`.motor(deg_per_s, max_force)`), `Joint::ball()` (chains, pendulums),
`Joint::slider(axis)` (drawers, lifts; limits in metres, motor in m/s),
`Joint::rope(length)` and `Joint::weld()`. Limits and motors move the second
body relative to the first. `remove_joint(id)` breaks one; despawning a body
removes its joints. `examples/gameplay` has all of this in one small park.

**Physics without a window (game servers, tools, tests):** `PhysicsWorld::new()`
runs the same bodies, shapes and ground with no `World` and no GPU.
`add(&body, transform)` for boxes, balls and capsules, `add_mesh(&body,
transform, &mesh)` for hulls and triangle meshes, and you keep the returned
`BodyId` (send it as `id.raw()`). `step(dt)` runs the fixed steps that are due,
`step_once()` exactly one; read `transform(id)` (interpolated, for drawing) or
`pose(id)` (last whole step, for sending). Ground comes from
`set_height_terrain(HeightField)`, `set_height_fn(|x, z| ..)` or
`set_voxel_terrain(..)`. Built in the same order, it gives the same result as
the same scene inside `World`.

**Fixed simulation tick:** `world.set_sim_rate(Some(30.0))?` and every frame's
`frame.sim.steps` says how many fixed steps are due (`frame.sim.dt` long). Run
your simulation that many times; in each step call `world.begin_sim_step()`
and `world.set_sim_place(id, place)?` for what moved. The world draws those
entities between their last two steps (`frame.sim.alpha`), so a 30 Hz game
looks smooth at 144 FPS. A client that keeps previous and current state itself
calls `world.set_sim_poses(id, prev, cur)` instead. `Headless::new()` runs the
same update closure with no window or GPU (`frame(dt, update)` for one frame,
`run(HeadlessRun { .. }, update)` for a server loop). See `examples/fixed_tick`.

**Breakable buildings:** a building is a list of elements (wall panels per
bay per floor, slab tiles, columns, roof pieces, inner walls), each a box with
a strength. `BuildingPlan::tower(&TowerSpec { .. })` makes a generic one, or
add your own elements and their meshes with `BuildingPlan::add`. Textured
buildings: register each texture once with `plan.add_texture(albedo, maps)`
and give an element its meshes with `add_parts(element, &[(&mesh, Some(tex))])`
(`add_all` adds many elements in one go, so big towers plan in linear time);
broken buildings then keep their brick and stone, one draw call per texture,
and buildings with the same textures share them on the GPU. Share the
plan (`Arc`) and `world.spawn_building(plan, place)?`. Then
`hit_building(id, point, radius, power)`, `hit_buildings(..)`,
`break_building_elements(..)` and `cast_ray_buildings(..)`. Broken elements are
one bit each and the shaders hide them (no mesh upload). A storey that loses
half its support, or a whole side, fails: even damage pancakes the floors
above, one-sided damage topples them around a hinge; the falling part sheds
pre-fractured debris (a bounded pool that freezes into static rubble) and
leaves rubble mounds. `engine::building::Building` is the same state without
a window for the server: send `building.broken()` (`to_bytes()`), and
`world.apply_building_state(id, &bits, animate)` on a client gives the same
building and the same mounds. `PhysicsWorld::add_building` gives a server the
element colliders. See `examples/buildings`.

**Ragdolls:** `world.knock_down(id, Knock::new(impulse).at(point))?` on any
skinned character with a humanlike skeleton (Unreal, Mixamo, MakeHuman and
Rigify bone names). It goes limp from the pose it is drawn in (no pop) as 14
jointed bodies sized from its skeleton, tumbles, comes to rest (bodies
removed, pose kept), then gets up from the back or face down and blends back
into its animation. `.stay_down(true)` keeps it down until `world.get_up(id)`.
`world.ragdoll_state(id)`, `take_ragdoll_events()` (settled, got up),
`knock_down_in(center, radius, speed)` for blasts, `pick_character(..)` for
clicks, and `RagdollSettings { max_active, get_up_after, .. }`: beyond
`max_active` tumbling at once, the calmest one is settled. See
`examples/ragdolls`.

**Rooms (indoor culling):** describe interiors as rooms (boxes, optionally
rotated) joined by openings (doors, windows, holes):
`let r = world.add_room(Room::new(center, half))?`,
`world.add_opening(Opening::rect(r, None, bottom_center, normal, w, h), open)?`
(`None` is the outside), then `world.set_room(entity, Some(r))` or
`set_room_by_position(entity)`. Each frame only rooms the camera can see
through open openings are drawn; buildings in front hide the rooms behind
them. `set_opening_open` changes an opening at runtime. Buildings made with
`spawn_building` get rooms and openings from their plan automatically
(`BuildingPlan::add_room`, `add_gap`; the tower preset has offices per floor):
windows are open, and a wall or door that breaks becomes a new opening.
`room_count()` and `set_room_culling(false)` to compare. See
`examples/interiors`.

Use `world.set_lamp_room(lamp, Some(r))?` to omit a hidden room's lamps
before shadow selection. Mark outdoor-only scenery with
`world.set_exterior(id, true)?`. Keep walls, shared floors and equipment
unassigned. Assign instanced geometry per prototype, with a separate
batch for each room. A streamed furnished town owns its rooms and doorway
handles in `SpawnedTown`. Its doors start open so games can add moving leaves.
For large static landmarks, `mesh.spatial_parts(48., 0.1)` returns a local
offset, a centred mesh and a small-detail flag for each part. Prepare
the parts on a worker and transform the offset by the original placement.
Make the room of a house `Room::new(..).walled()`, reaching to the outside of its
walls: a lamp in it that casts no shadows then lights nothing beyond them, so
the hearth does not shine through the wall onto the street. A house open to
its pitched roof takes a box up to the ridge and `.roomier_than_it_looks()`:
the camera under the rafters is then in the room, and the box's empty upper
corners hide nothing behind them. Give a room only the openings one can really
look through: a window with a solid wall behind its panes is none.

Rooms of anything round (a disc-shaped ship, a tower, a dome) are slices of a
cake. Boxes round two such slices overlap, so make them narrower at their near
end: `Room::new(..).rotated(..).tapered(r0 / r1)`, with `half.x` as `r1 * tan` of
half the slice's angle and +z outward. Neighbours then meet in a plane, and the
camera near a wall is in the right room.

A lamp in a room that is open on some sides (a stretch of corridor that goes on
into the next) should still not shine through the walls it has:
`Room::walled_past((0.0, 0.0, 9.0))` lets its light go that many metres past the
box along each axis and no farther, `walled()` stops it at the box.

**Interiors loaded room by room (ships, stations, castles):** when there are more
rooms than one wants in memory, hand over a plan and a function that furnishes
one room when it is asked for. The plan has rooms and the doorways between them,
in metres of the thing itself:

```rust,ignore
let mut plan = InteriorPlan::new();
let hall = plan.add_room(Room::new((0.0, 2.0, 0.0), (6.0, 2.0, 9.0)));
let cabin = plan.add_room(Room::new((9.0, 2.0, 0.0), (3.0, 2.0, 3.0)).walled());
plan.add_doorway(Doorway::rect(hall, Some(cabin), (6.0, 0.0, 0.0), Vec3::X, 1.2, 2.1));
plan.add_doorway(Doorway::rect(cabin, None, (12.0, 1.0, 0.0), Vec3::X, 2.0, 1.2).window());
let ship = world.spawn_interior(plan, furnish, InteriorSettings::default())?;
world.prepare_interior(ship, 20.0); // the rooms here, before the first frame
```

`furnish(room, detail)` runs on worker threads and returns a `RoomContent` in
metres from the middle of that room's box: meshes (`with`, `with_solid`), copies
of models spawned once (`place(lod_id, places)`, by far the cheapest), plain
shapes to walk on (`solid`) and lamps. It is asked with `RoomDetail::Far` for a
room one sees from afar: return something plain that carries its light itself
(emission) and has no lamps, for a world holds 256 of them. Which rooms are loaded follows
what shows through the doorways and how far one would have to walk; how far
ahead, how near in full and how near with colliders are in `InteriorSettings`.
Rooms come in within the time a frame has left over.

Everything hangs on one entity. Move or turn that, and the rooms, their lamps,
colliders and doorways go along. A room in which one sees no sun needs a sun
colour of zero, or a hull that is always there: rooms that are not loaded cast no
shadow. Doorways can be shut (`Doorway::shut`, `set_doorway_open`): what is behind a
shut door is not drawn. Open a door only when `interior_ready(ship, room)` says
that the room behind it is there. `Doorway::level` is a hole in a floor, for
stairs and shafts. `interior_state` has the counts, and `problem` when `furnish`
returned an error; `missing` is how many rooms in view are not there yet.
See `examples/ship_decks`: 16,432 rooms on 24 decks.

**Reflections:** glossy surfaces (chrome, glass, wet streets, polished
floors) reflect what is around them. Screen-space reflections are on by
default (`set_screen_space_reflections(None)` or `Quality::Low` turns them
off): each glossy pixel traces its reflected ray through the last frame's
image, so the street mirrors towers and lamps. For what is off screen, add
reflection probes: `world.add_reflection_probe(ReflectionProbe::new(center,
half_extents))?` captures a cube map once and projects it onto that box
(a hall, a street), so a mirror inside shows the walls in the right place;
rough surfaces read blurrier mips. `.dynamic()` re-captures continuously,
`refresh_reflection_probe(id)` once (after a wall broke or the lights
changed); up to 8 probes, smaller boxes win where they overlap. Outside
every probe, surfaces reflect the sky. See `examples/reflections`.

**See-through things (glass, water in a tank, ghosts):** give the mesh a
colour with alpha, `rgba(60, 130, 240, 110)`. The engine draws see-through
meshes after the solid ones and sorts them far to near from the camera every
frame, so nearer glass tints what is behind it from any side. The sort is per
entity (and per instanced spawn), not per triangle: for glass you look
through from many sides, make each pane its own entity rather than one big
mesh. See `examples/glass`.

**Custom materials (lava, holograms, force fields):** write the surface's
look as a small WGSL function and the engine runs it inside its lit shader,
so it still gets sun, shadows, lamps, fog and AO:

```rust,ignore
let lava = world.add_material(CustomMaterial::new("lava", r#"
    fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
        var o = base;
        let flow = sin(m.world_pos.x * 2.0 + m.time) * 0.5 + 0.5;
        o.color = vec4<f32>(0.1, 0.02, 0.0, 1.0);
        o.emission = vec3<f32>(1.0, 0.4, 0.05) * flow * m.params[0].x;
        return o;
    }
"#).param(0, [2.0, 0.0, 0.0, 0.0]))?;
world.set_custom_material(pool, lava)?;
world.set_material_param(lava, 0, [heat, 0.0, 0.0, 0.0])?; // any frame
```

`m` has `world_pos`, `seen_pos` (the same from the camera: take `dpdx` and
`fwidth` of this one, far out `world_pos` is too coarse for them),
`object_pos` (moves with the entity), `normal`,
`view_dir`, `uv`, `time` and `params` (four `vec4`s the game sets with
`set_material_param`); `base` is what the mesh would look like without the
material, so change only what you need. Return `color` (with alpha),
`normal`, `roughness`, `metallic` and `emission` (light of its own).
`.see_through()` blends it using the colour's alpha, sorted far to near
like glass. The code is checked when it is added: a mistake is an error
naming the line in your code and what is wrong. Up to 64 different
shaders, and up to 512 materials that use them with `params` of their own.
A display of thin light or a written pane is a `CustomMaterial::pane(name, code)`:
blended as well, but it stands in the depth, so a planet's clouds and the sea
far behind are never laid over its lettering. Keep `see_through` for glass.

For a transparent surface that moves, use
`CustomMaterial::moving_sheet("veil", code)`. Define both `material`
and `fn vertex_offset(p: vec3<f32>, n: vec3<f32>, uv: vec2<f32>,
color: vec4<f32>, time: f32) -> vec3<f32>`. Return a local offset in
metres. Keep deformation inside the mesh bounds for culling. Turn off
shadow casting with `world.set_casts_shadow(id, false)?`. The depth
prepass, shadows and physics use the original shape. See
`waterfalls/src/waterfall.wgsl` for moving detail that follows the mesh.

Within one world, identical WGSL text is checked once and shares one worker
build per renderer, even for materials registered while that build is in
progress. Each build makes solid and blended variants with and without a
portal mask. Names, parameters and blending choices remain independent.
Vary colours, timing and strength through parameters to reuse the program. See
`examples/materials`.

A new material compiles on a worker thread, and things wearing it are
drawn from the frame it is done (tens of milliseconds on a real graphics
card). A scene that must appear whole, such as a title screen or a cut,
keeps a fade or loading screen up until `world.materials_ready()` (or
`world.material_ready(id)`) is true.

**Decals:** `world.spawn_decal(Decal::new(DecalKind::Scorch, hit.point,
hit.normal, 1.5).on(hit.entity))?` paints a mark onto whatever is there:
terrain, walls, moving bodies and animated characters (it sticks to the
nearest bone), and the grass blades growing in it (fading up the blade
with the decal's `.depth`). Built-in kinds are `Scorch`, `Crack`, `Frost`, `Impact`,
`Splat` (tint it) and `Power` (a glowing ring; tint and `.emission(..)`),
or your own image with `add_decal_image(rgba, w, h, roughness)`. Each one
changes albedo, normal, roughness and metalness, so scorch is matte and
dented and frost glossy. `.lifetime(s)` and `.fade(in, out)` make it fade;
the pool holds `set_decal_budget(n)` decals (256 by default, up to 512) and
the oldest make room. A character only wears decals attached to it with `.on(id)`:
a ring or a scorch on the ground does not paint the legs of who stands on it.
See `examples/decals`.

**Rain:** a physical sky's weather with rain (`SkyWeather::STORM`, or
`rain` above 0) also makes rain fall around the camera, heavier the stronger
the rain; it follows the camera and stops when the weather clears.
Drops and flakes end where water stands, so a diver sees none under the surface.
`world.set_rain_particles(false)` keeps only what rain does to the sky.
Indoors, broken windows can still blow slanted rain into a room even when
global rain particles are off: register openings with
`world.add_rain_breach(RainBreach::new(center, inward_dir, size_wh))?` (remove
with `remove_rain_breach`, or override their outdoor storm strength with
`set_rain_breaches_rain(0.8)`), or start `ParticleEmitter::rain_breach(...)`
directly; the streaks are lit by indoor lanterns and candles.

**Lightning:** `world.trigger_lightning(Lightning::at((120.0, 320.0, 300.0)))?`
fires a two-stroke storm flash (`lightning_envelope`): it backlights both flat
and volumetric storm clouds from any distance so distant towers and ridges
stand out in silhouette, pulses local directional and ambient light within
`light_range_m` (default 420 m) without disturbing exposure, and with
`.with_bolt(seed)` spawns a brief deterministic forked bolt (`FxLine`) that
cleans itself up as it fades. `world.lightning_level()` reads the current
envelope (`0..=1`). `ENGINE_SKY_HOUR=0 ENGINE_SKY_WEATHER=storm
ENGINE_SKY_LIGHTNING=bolt` on `examples/sky_day` shows it.

**Wet in the rain:** the same rain soaks the scene. Surfaces turn darker
(porous stone more, metal not at all) and glossy; faces that look up gather
puddles in the low parts of their height map (the alpha of a normal map, as
texgen layers and `TextureLayer::load` sets carry) and in broad dips, flat
and mirror-smooth, with rings where drops land. Anything with a roof over it
(an arch, a canopy, a tree) stays dry: a depth view looking straight down
over 80 m around the camera tells what the rain reaches, and takes the first
lamp-shadow layer while anything is wet. A scene that opens in rain opens
wet; after that surfaces soak in about 40 s and dry over minutes, puddles
more slowly. `world.set_wetness(Some(0.0..=1.0))` fixes it (wet streets
after the rain), `None` follows the weather again; `world.wetness()` and
`world.puddles()` read it. Lit by lamps, puddles show them as streaks: lamp
highlights are widened by the size of the lamp. `ENGINE_CLOSEUP_WEATHER=rain`
on `examples/materials_up_close` shows it.

**Light in the air:** in haze, fog or rain, lamps light the air around
them: a glow round a torch in the drizzle, a street lamp's halo against the
night sky. The four most important lamps of a frame do, their shadows
included, so a lamp behind a wall lights no air in front of it and a figure
in front of a torch cuts a shaft of shadow into its glow. How much there is
follows the air (the haze's density, the weather's fog and rain);
`world.set_air_glow(s)` scales it for the look (default 1, 0 off), and
`world.air_scatter()` reads it. Clear nights barely change.
`ENGINE_LAMPS_WEATHER=fog|rain` on `examples/lamps` shows it.

**Faint light and mist in caves:** a hall under the land is black wherever
no lamp reaches. `world.set_under_land_light(Some(UnderLandLight { fill,
strength, mist, mist_strength, mist_per_m }))?` gives such places a little
light from everywhere at once and a mist that far walls fade into, so their
size and shape stay readable between two torches. Start at a strength of
0.02 to 0.05 and 0.01 to 0.03 of mist a metre. It shows only where a
streamed world's land lies over both the eye and what it sees, needs global
illumination on, and costs next to nothing.

**A floor that glows (a lake of lava):** an emissive floor lights nothing by
itself, and a field of lamps wide enough for a lake fills the lamp grid.
`world.set_floor_glow(Some(FloorGlow { center, radius_m, color, strength,
rise_m, air_per_m }))?` lights everything in and over the floor from below in
one step: undersides most, walls half as much, tops next to nothing, metal
with the floor's reflection. The light falls to a third every `rise_m` metres
upward and past the floor's edge, and `air_per_m` lets the air over it glow.
It casts no shadows and does not know of roofs, and there is one for the
world. It costs next to nothing.

**Sunbeams and moonbeams (light shafts):** `world.set_light_shafts(4.0)?`
lets the sun, or the moon at night, light the same murky air: whatever
stands in its way casts a shadow through it, so light falls in beams
between trees, out of windows and past battlements, brightest looking
towards the light. The view ray's first 80 m are marched through the sun's
shadow cascades, jittered per pixel and smoothed by TAA. How much there is
follows the air as for lamps (haze, fog, rain); the number scales it (0
off, the default; 1 the same as lamps; 3 to 10 for clear beams, up to 50).
Needs sun shadows. `world.shaft_scatter()` reads what it comes to. See
`examples/light_shafts` (`ENGINE_SHAFTS=0` to compare).

**Fog that sits in places (local fog):** the haze and the atmosphere fill
all the air; a `LocalFog` is a box or an ellipsoid of fog of its own that
you see from outside as well as from within, like Unreal's local fog
volumes: mist lying in a hollow, dust in a ruined hall, smoke under a
ceiling, a fog bank over a lake.
```rust,ignore
// Morning mist 2 m deep in a 60 x 40 m hollow (the box's bottom on the ground).
world.local_fog_mut().spawn(LocalFog::ground_mist((0.0, 3.0, 0.0), (60.0, 6.0, 40.0)))?;
// Dust in a hall, turned with it: sunbeams through the windows, glow round torches.
world.local_fog_mut().spawn(LocalFog::haze((30.0, 4.0, 0.0), (18.0, 9.0, 11.0)).yaw(15.0))?;
// A fog bank you can see 40 m into, and a green marsh glow.
world.local_fog_mut().spawn(LocalFog::bank((0.0, 6.0, 200.0), (90.0, 20.0, 50.0)).visibility(40.0))?;
world.local_fog_mut().spawn(LocalFog::ground_mist((80.0, 2.0, 0.0), (30.0, 4.0, 30.0)).glow(rgb(40, 90, 30)))?;
```
Each fog marches the view ray through its shape (up to 32 steps, jittered
and smoothed by TAA, stopping at the scene), at half the picture's width and
height and only where a fog is in view; each pixel then takes the fog of its
neighbours that lie as far away as it does, so edges in front of it stay
sharp. The sun lights it through its
shadow cascades and the hills' shadow, so trees and windows cast beams and
shadows into it; the sky, or the light probes where there are any, light it
from all round; lamps light the fog around them, their shadows included.
`density` is light lost per metre (`visibility(m)` sets it by how far you
see), `falloff_m` thins it going up from the box's bottom (ground mist;
`rising(m)` thickens it toward the top instead), `edge_m` fades it in from
the sides and top (the bottom stays hard: it lies on the ground),
`patchiness`, `patch_m` and `wind` break it into drifting patches, `forward`
makes it glow toward the light, `glow` lets it give off light, `opacity`
fades it. Up to 64; change one with `world.local_fog_mut().get_mut(id)`.

Fog over open land needs more than patches, or it looks like a grey filter
over the picture. `.banks(FogBanks { size_m: 95.0, clear: 0.5, lane: 0.06,
high_m: 18.0, foot_m: 5.0 })` lets a wide fog stand in walls with torn tops
and leaves lanes between them in which one sees far; the patches tear the
walls' edges. Keep the world's haze thin beside it: haze lies evenly over
everything. Where the wind changes, leave `wind` at zero and raise `drift` by
each frame's way. `fog.density_at(p)` says how thick it is at a spot.
It is drawn before the spell effects, after water. This is not `FogVolume`,
which changes the grade and haze while the camera is inside its box. See
`examples/local_fog` (`LOCAL_FOG_VIEW=mist|hall|night|banks`, `ENGINE_LOCAL_FOG=0`
to compare).

**Several moons:** `world.set_moons(vec![MoonSpec::new(2.2, 29.5, 0.38),
MoonSpec::new(0.8, 3.1, 0.27).tilt(-10.0).color(rgb(255, 150, 120))])?` gives
the physical sky up to four moons, each with its size, phase cycle (days),
starting phase, path tilt, brightness and colour. Each is drawn with its own
phase and surface, bigger ones in front; at night their light adds up, comes
from where the brightest stand and takes on their colours. Clouds catch it
too: by night each moon lights the cloud layer by its brightness and phase,
and rims the thin edges near its disc in silver. An empty list keeps the one
usual moon. See `examples/moons`.

**A broken moon:** `MoonSpec::new(3.0, 29.5, 0.5).cracked(0.6).debris(0.85,
8.0)` splits a moon's face with fissures (dark cuts on the lit side, a faint
cold glow from its core on the dark side) and breaks chunks off its rim, and
lays a ribbon of its debris along its path across the sky, horizon to
horizon: a luminous band of dust full of glinting specks and broken stones,
with boulders crowding round the moon, densest and widest there and
thinning and narrowing away from it (a band, not a thin bright line that
would read as a beam).
The shards have a sunlit and a dark side; by day the ribbon is a faint
ghost; clouds and overcast hide it like the moon. `cracked` and `debris`
run 0 to 1, the width 1 to 30 degrees. `shine(3.0)` draws a moon's disc
and debris three times as bright without changing the light it throws on
the land (`brightness`), so a night sky can catch the eye and the night
stay dark. `ENGINE_MOONS_BROKEN=1` on
`examples/moons` breaks its big moon.

**A broken moon whose core still burns:** `.glowing(0.9, rgb(150, 190, 255))`
lets the core's light through the fissures (strongest round the torn side,
on the dark side as well as the lit one) and seep through the whole unlit
face, so the moon still shines at new moon and its phases still show, lays the inside of the moon bare
where plates broke away (rough rock run through with glowing veins, hottest
deep in the wound) and puts a soft halo round the disc; by day it is a faint
ghost. It is drawn in the sky only and lights nothing on the land.
`.shedding(0.8)` pours a stream of rubble from the torn side along the
debris ribbon: boulders by the wound, with a lit and a dark side and hiding
the dust and stars behind them, smaller and denser stones farther out, all
drifting slowly away from the moon and tumbling as they go. Both run 0 to 1;
the stream needs `debris` above 0.

### Open space

`world.set_space_sky(Some(SpaceSky::new(stars).glow(glow).sun(sun).planet(home)))?`
puts open space behind the scene, all round, with nothing of a horizon. Off
until a game sets it. Set it again whenever something in it moves: it is a
handful of numbers, and the star list and the glow are uploaded only when
they are other ones. `examples/deep_space` shows all of it.

- **Stars** are the game's own list: `SkyStar::new(toward, magnitude,
  kelvin)`, up to a million, each a small quad that never flickers.
  `SkyStar.away` gives one a distance; it then shifts and brightens as
  `SpaceSky::moved` grows. `scattered_stars(seed, count, glow)` makes some up.
- **The glow** of all that is too faint to list is baked once from any
  function of the direction: `SkyGlow::from_fn(512, |d| galaxy.light(d))?`.
  `GalaxyGlow` is a ready one, seen from inside a galaxy: its band, lanes of
  dust, nebulae in your colours. Bake it on a loading thread.
- **Planets** have their true place (metres, `f64`) and radius:
  `Planet::new(at, 6.4e6, PlanetFace::living(3)).air(PlanetAir::default())
  .rings(rings).turn(tilt).spin_deg(angle)`. Every face is worked out from a
  seed and a few numbers, without a texture: `living`, `desert`, `frozen`,
  `barren` and `gas`, with `cities` lit at night, clouds and their shadows,
  craters, storms, a blue rim and red dusk. They stay sharp from a dot to a
  low orbit. Up to 8, and they throw shadows on each other and on rings: a
  moon's shadow has its exact soft edge, and a world in the shadow of one
  with air turns copper red.
- **A planet one can land on** is the same one from afar: bake
  `PlanetPicture::of(&globe)` from its `Globe` on a loading thread (a quarter
  of a second and more, 4 MB) and give it to `Planet::picture`. Near the planet
  call `set_globe`, and leave the planet out of the sky once
  `world.globe_shown()`; some 6 radii away both look alike. Thin its air for
  that: `PlanetAir { density: 0.55, height: 0.016, .. }`.
- **Rings** (`PlanetRings::new(1.4, 2.4, color)`, in radii of the planet)
  come from the planet's seed: a thin inner part, a dense bright one, lanes
  that moons have swept, waves and hundreds of ringlets. They stay sharp on the
  way down: ringlets break up into drifts some hundred metres long, and from
  about 300 m into chunks of ice. The layer is 80 m thick, and a ship can go
  through it. `rings.stops(seed, radii)` tells a game how dense they are
  somewhere, and `turned_deg` turns the chunks as they go round.
  The chunks themselves, to fly between: `let ice = world.add_drift(rings.ice(&planet, to_sun)?)?` once one is
  near, and every frame `world.place_drift(ice, planet.at, rings.axes(&planet))?`. They are blocks of 0.5 to 12 m, as many as the picture of the rings is dense there,
  and the painted chunks fade for them on the last 100 m down. Ice near the eye stops ships and bodies.
- **Nebulae** (`SpaceSky::nebula`, up to 4): `Nebula::new(NebulaKind::Nursery,
  seed, toward, radius_deg)`. A `Nursery` is a bubble of glowing gas with
  pillars of dust that point at its young stars (`nebula.stars(60)` gives
  these for the star list), a `Remnant` the torn shell of a burst star, a
  `Ring` the coat of a dying one, and `Dark` a cloud that hides what is behind
  it. Each is a cloud in depth, drawn once into a picture as sharp as the
  screen, a few tiles a frame. Give it a distance (`.away(100.0)`) and it is
  drawn anew as `moved` carries one past it, so its pillars shift.
- **Giants of gas** (`PlanetFace::gas(seed).colors(..)`) flow. Their winds
  come from the seed: bands that run against each other, curls between them
  and great storms (`storms` 0 to 1, `storm_color`), and the gas is carried
  along by them on the card. `Planet::weather_s` is the giant's clock: raise
  it by the game's seconds (`SpaceAnchor::sky` does), faster to watch the
  storms turn. One giant at a time flows, the one that looks largest. Give it
  thin `air` for its blue rim. From 900 km over its clouds down they
  become a volume: towers of cloud, clear gulfs between them, a darker deck
  with lightning 50 km below, and night from about 150 km down. The scene's light
  fails with the depth by itself. What a ship suffers there is the game's.
- **Suns** (`SkySun::new(toward, kelvin)`, up to 4). The first one lights the
  scene too, and goes dark while a planet stands before it; sunlit planets
  throw a little of their colour into the shadows. `lights: false` leaves the
  scene's light to the game. The rest is black, so give a ship lamps. A sun
  that is more than a point wide shows its face: boiling cells, groups of
  spots, arches of flame that stand on its rim, and its corona. `kelvin` picks
  the kind, `.face(SunFace::giant(3500.0))` another (`SunFace::dwarf` is the
  bare core of a dead star), or set the numbers of `SunFace` yourself. When a
  moon covers all of it, its glare goes out and the corona is left.
- **From the ground to orbit:** `with_air(SpaceSky::air_above(height, 5500.0))`
  says how much of the world's own sky (`set_physical_sky`, `set_atmosphere`)
  still lies above the eye. The blue and the haze thin out and the stars come
  through. Put a planet under the ground so there is one to look back at. The
  painted clouds fade on the way up.
- **Rushing:** `rush` (a direction as long as the speed looks, 0 to 0.99)
  crowds the stars ahead, bluer, and draws them out into streaks.
- **Coming about:** `turn` (a `Quat`) turns the stars and the glow, for a ship
  that swings round while the game's own world stays as it is. Suns, planets
  and `rush` are told in the world, as ever.

These bodies are a backdrop: nothing collides with them, and the scene always
lies in front. Land one can walk on is a streamed world, not one of these.


### Flying through a solar system

Three parts that work alone or together: where everything is
(`StarSystem`), where the world stands in it (`SpaceAnchor`), and a ship that
flies there (`Ship`). `examples/star_flight` flies from a low orbit to a moon,
round it, and on to a ringed giant a billion kilometres away.

```rust,no_run
use engine::prelude::*;
use engine::star_system::AU;

struct Game { system: StarSystem, stars: SpaceSky, ship: Ship, anchor: SpaceAnchor, time: f64 }

fn start() -> EngineResult<Game> {
    let look = |face| Planet::new(DVec3::ZERO, 1.0, face); // place and size are filled in
    let mut system = StarSystem::new();
    let sun = system.add(SpaceBody::star("Ember", 7.3e8, 260.0).sun(SkySun::new(Vec3::Y, 5600.0)))?;
    let home = system.add(SpaceBody::rock("Tarn", 6.2e6, 9.6) // radius in metres, pull in m/s²
        .orbits(sun, Orbit::circle(AU)).day(81_000.0).tilt_deg(19.0, 40.0).air_top(8.0e4)
        .planet(look(PlanetFace::living(11)).air(PlanetAir::default())))?;
    let moon = system.add(SpaceBody::rock("Flint", 1.9e6, 1.9)
        .orbits(home, Orbit::circle(2.6e8)).locked().planet(look(PlanetFace::barren(2))))?;
    let mut ship = Ship::landed(&system, ShipSpec::default(), home, DVec3::X, 0.0);
    ship.go(ShipGoal::Orbit { body: moon, altitude_m: 3.0e5 });
    let anchor = SpaceAnchor::new(ship.frame(), ship.motion().at);
    Ok(Game { system, stars: SpaceSky::new(scattered_stars(1, 40_000, None)), ship, anchor, time: 0.0 })
}
/// Every frame.
fn fly(g: &mut Game, world: &mut World, frame: &Frame, hull: EntityId) -> EngineResult<()> {
    let axis = |down, up| f64::from(frame.input.axis(down, up));
    let helm = Helm { pitch: axis(Key::S, Key::W), yaw: axis(Key::D, Key::A), throttle: axis(Key::Down, Key::Up), ..Helm::default() };
    g.ship.step(&g.system, g.time, f64::from(frame.dt), &helm);
    g.time += f64::from(frame.dt);
    // The world goes along with the ship; everything else is placed from there.
    g.anchor.near(&g.system, g.ship.motion(), g.ship.frame(), 0.0, g.time);
    world.set_place(hull, g.anchor.place(&g.system, g.ship.motion(), g.ship.frame(), g.time))?;
    let eye = world.camera().eye();
    world.set_space_sky(Some(g.anchor.sky(&g.system, &g.stars, eye, g.time)))
}
### From star to star: bent space and shaken senses

What a jump between stars is made of, and each part works alone.
`examples/star_jump` puts them together: space bends round a ship, it is gone,
it crosses a place that is none while the next system is made, and its crew
comes round under another sun.

```rust,no_run
use engine::prelude::*;

/// A whole galaxy from a seed: every star has its place, so the sky of each
/// system is its own. Places are light years.
fn galaxy() -> StarField {
    StarField::new(11).disk(DVec3::new(7_800.0, 0.0, 24_700.0), DVec3::Y, 8_500.0, 1_000.0)
}
/// The stars as they stand over `star`, down to what an eye sees. Too
/// much work for one frame: do it beside the game.
fn sky_over(field: &StarField, star: &FieldStar) -> SpaceSky {
    SpaceSky::new(field.sky_from(star.at, 7.5))
}
/// Space tightens round `ship`: stars, suns and planets behind it are drawn
/// out into rings, `how` 0 to 1.
fn bend(sky: SpaceSky, ship: Vec3, eye: Vec3, how: f32) -> SpaceSky {
    SpaceSky { lens: Some(SkyLens::new(ship - eye, 17.0 * how).drag(0.5 * how)), ..sky }
}
/// It is gone: a ring of bent space runs out and bends all it passes.
fn gone(world: &mut World, ship: Vec3) -> EngineResult<()> {
    world.send_ripple(Ripple::new(ship, 6.0).speed(105.0).bend_deg(5.0).seconds(3.0))
}
/// What it does to those aboard, `bad` 1 to 0 as they come round.
fn come_round(world: &mut World, bad: f32) -> EngineResult<()> {
    world.set_dazed((bad > 0.0).then(|| Dazed::by(bad)))
}
/// Out of one system and into another: the world keeps its axes among the
/// stars, so nothing turns. Then put the anchor where the ship arrives.
fn leave(anchor: &SpaceAnchor, old: &StarSystem, time: f64) -> SpaceAnchor {
    anchor.in_frame(old, SpaceFrame::System, time)
}
# fn main() {}
```

- `StarField::near(place, radius)` lists the stars round a place, each with a
  `StarId` whose `seed()` stays the same: make its system from it. `add` puts
  real stars in, `leave_out` keeps made-up ones away from them.
- A `SkyLens` bends the sky exactly, at no loss of sharpness, and not the
  things in front of it. A `Ripple` bends the finished picture, things
  included. Up to eight run at once.
- `Dazed` has each sense by itself: double sight, a narrow field, blur,
  paleness, closing lids, dull hearing. Sounds played with `PlaySound::ui()`
  are not dulled, such as the ringing in one's own ears.
- The crossing hides the work: start the system ahead with a
  `parallel::Job`, and let the way between go on until it is done.

# fn main() {}
```

- **The system** is in metres and seconds, `f64`. Bodies run on Kepler's
  orbits (`Orbit::circle(radius).eccentricity(..).leaning(..)`), so the system
  at any time is asked, not simulated, and time may be skipped. Their round
  follows from the pull of what they go round, unless `period_s` says
  otherwise. `SpaceBody::ground` takes the height of the real ground, for
  altitude and landing; without it a body is a smooth ball.
- **Frames:** a place is told in a `SpaceFrame`: `System` (the suns' zero),
  `Around(body)` (goes with it, never turns) or `Fixed(body)` (turns with it:
  what stands on the ground stands still, +Y is the north pole).
  `system.convert(motion, from, to, time)` changes place, speed and attitude
  from one to the other. Near a moon it stays exact to a fraction of a
  millimetre, however far its sun is.
- **The anchor** says where the world's middle is, as the world's own metres
  are `f32`. In space it goes with the ship (`near`). On a planet it is fixed
  to the ground with +Y up (`SpaceAnchor::on_ground(system, body, direction,
  height, heading)`), so land, physics and people are as anywhere. `place`
  puts a thing of the system into the world, `sky` the suns and planets.
  What the game placed itself does not move when the anchor does: place it
  again, or by `to_new`.
- **Assisted flight** (`FlightMode::Assisted`, the usual) holds the speed asked for and
  the ship's weight, and allows less speed the closer a surface is. The
  throttle is a share of `ship.speed_limit()`.
- **Free flight** (`FlightMode::Free`): push and pull, nothing else. Without a
  push the way is exact for any step, so `step` with 1000 times `dt` keeps an
  orbit what it is. One body pulls at a time, the one in whose reach the ship
  is (`system.ruler`); there are no Lagrange points and there is no drag.
- **The autopilot:** `ship.go(goal)` with `ShipGoal::Approach`, `Orbit` or
  `Land { body, site, nose }` (`system.level_site` finds a level spot). It
  climbs clear, goes round what stands in the way and hands back with
  `ShipEvent::Arrived`. With `ShipSpec::leap` it skips ways that take too long;
  what a leap looks like is the game's (`ship.leaping()`, `SpaceSky::rush`).
- **What happened** is in `ship.take_events()`: touchdown, liftoff, a strike
  and how hard, another body's pull. A strike only throws the ship back;
  damage is the game's. `ship.push_out` keeps it out of hangars and
  other ships, and `ship.felt()` is for sound and shake.

### Modern and future cities

`engine::city` plans a whole city from a seed and builds it in pieces, from
the skyline down to the window frames. `examples/city` shows it from the air,
a roof, the river and the pavement, by day and at night.

```rust,no_run
use engine::city::{City, CityPeople, CitySpec, CityTraffic};
use engine::prelude::*;

/// Once. Planning takes up to a second or two: do it on a loading thread.
fn build(world: &mut World, folk: Vec<CrowdId>) -> EngineResult<(City, CityTraffic, CityPeople)> {
    let city = City::plan(CitySpec { seed: 7, radius_m: 2600.0, ..CitySpec::default() });
    city.spawn(world, PieceSettings::default().solid_within_m(60.0))?;
    let traffic = CityTraffic::new(world, city.plan_of(), 1.0)?;
    // `folk`: crowds of the game's own people (`World::add_crowd`).
    Ok((city, traffic, CityPeople::new(folk, 220.0, 400)))
}
/// Every frame. `night`: 0 by day, 1 with every lamp on.
fn live(world: &mut World, city: &City, traffic: &CityTraffic, people: &mut CityPeople, time: f32, night: f32) -> EngineResult<()> {
    city.set_night(world, night)?;
    city.light_streets(world, if night > 0.0 { 40 } else { 0 })?;
    traffic.update(world, time)?;
    people.update(world, city.plan_of(), time, 1.0)
}
```

- The city makes its buildings, pavings, street lamps, benches and basins.
  The land under it is the game's generator: ask the `CityPlan` for
  `land_height` (height), `ground` (what lies there), `share` (1 in the city,
  0 in open land) and `plants_in` (where trees, shrubs and beds grow).
  `examples/city/src/land.rs` is such a generator, to copy.
- `CitySpec::bold` sets how far the buildings leave the box behind: round corners and a bow front
  now and then at 0.35 (the default); at 1 swept terraces, arcades, bridges and towers that turn,
  lean and open like chalices.
- `CitySpec` sets the size of the core, the old town, the river, the coast,
  the share of parks and the height of the skyline. `river_m: 0.0`,
  `old_m: 0.0` and `coast_m: None` leave those out.
- A large city has its landmarks by itself: a harbour with moles, jetties and
  boats where it lies on a coast (`coast_m`, `radius_m` over 1200, nothing of
  `keep_out` in the way), a great church with two spires in an old town of
  250 m and more, and a garden on tall columns over its middle square.
- `keep_out` holds convex rings that belong to something else, a port or a
  palace made by hand: no house, street, tree or vehicle there. `roads` are
  avenues that run out of the city to such a place.
- `City::set_place` puts it anywhere and at any turn, on a planet's map say; tell
  `CityTraffic` and `CityPeople` by their `set_place`.
- Traffic and people are functions of the time: nothing to store or save.
  `CityTraffic::ceiling` keeps the air free above a height.
- The fronts serve a game's own floor plans too, in a port or a palace:

```rust,no_run
use engine::city::{body, front, Buildings, CityLook, Roof};
use engine::prelude::*;

fn terminal(world: &mut World) -> EngineResult<EntityId> {
    let look = CityLook::add(world)?; // once a world
    // Convex, the same way round as this one.
    let ring = vec![Vec2::new(0.0, 0.0), Vec2::new(0.0, 30.0), Vec2::new(60.0, 30.0), Vec2::new(60.0, 0.0)];
    let mut hall = body(ring, 4.0, 5, front::GARDEN, 1);
    (hall.roof, hall.sunk) = (Roof::Garden, 2.0);
    let all = Buildings::new(look, vec![hall]);
    // `all.plants()` says where its terraces want shrubs and trees.
    world.spawn_in_pieces(all, PieceSettings::default().solid_within_m(60.0))
}
```

### Cities on a planet of full size

`SettledGlobe` works hundreds of cities into a planet's rule: level ground,
streets, a river down to the sea, woods up to the last houses, and their
light at night, seen from orbit. Each is planned when somebody comes near.

`find_sites` looks for good places by itself. For cities that have a place of
their own, `sites_at(&*land, 20_000.0, &[(direction, spec), ..])` gives each the
best ground within that many metres, or `None` where there is none.

```rust,no_run
use engine::city::{find_sites, CityPaint, CityPeople, CitySpec, GlobeCities, SettledGlobe};
use engine::globe::{Followed, Globe, GlobeGround, LivingGlobe};
use engine::prelude::*;
use std::sync::Arc;

fn settle(world: &mut World, folk: Vec<CrowdId>) -> EngineResult<GlobeCities> {
    let land = Arc::new(LivingGlobe::new(11));
    // Level places, by the sea where there is one; the best come first.
    let sites = find_sites(&*land, 5, 400, |at| at.direction.y.abs() < 0.85, |good, seed| CitySpec {
        seed,
        radius_m: 700.0 + 2500.0 * good.powi(6),
        core_m: 120.0 + 630.0 * good.powi(6),
        ..CitySpec::default()
    });
    // The numbers of the texture sets its streets and parks are painted with.
    let paint = CityPaint { street: 8, lane: 9, path: 10, bed: 1, green: 0 };
    let settled = Arc::new(SettledGlobe::new(land, sites, paint).countryside(1.0));
    world.set_globe(Some(Globe::shared(settled.clone())))?;
    // `folk`: crowds of the game's own people (`World::add_crowd`).
    Ok(GlobeCities::new(settled, PieceSettings::default().solid_within_m(60.0))
        .with_people(CityPeople::new(folk, 220.0, 300)))
}
/// Every frame, after `GlobeGround::follow`.
fn stand(world: &mut World, cities: &mut GlobeCities, ground: &GlobeGround, now: &Followed, time: f32) -> EngineResult<()> {
    cities.follow(world, ground, now, 0.0)?; // 1.0 at night
    cities.live(world, time, 1.0) // traffic and people, if wanted
}
```

In `GlobeGround::dress`, plant `SettledGlobe::plants_in` and keep the wild
trees out with `is_city`. `GlobeCities::live` sends hover cars and craft over
the streets of every city in sight and the game's people along the pavements
around the eye; `GlobeCities::standing` says where a city lies on the map in
use, for things of your own, and `GlobeCities::leave` takes all of them out of the
world. Any planet can glow by night: `GlobeGenerator::lights`.
A city of the game's own gets the same glow there from `CityPlan::lights`.

`countryside` settles the land between the cities: small towns, villages with
their fields, and roads from city to city that go round mountains and open
water. Every light seen from orbit is a place one can walk into.
`villages_near` lists them. Say `keep_out` before it, with the places of the
game's own, and no village, field or road comes near those. `roof` tells how
high the houses about a place go up, for a ship that comes down there. A city plan under 400 m of `radius_m` is such a
village by itself, with its street along X. See
`examples/planetfall` with `PLANETFALL_CITIES=400` (and `PLANETFALL_NIGHT=1`,
`PLANETFALL_VIEW=street`, `harbour`, `village` or `country`).

### A planet of full size

`World::set_globe` draws a whole planet, 6 371 km of radius or what you give
it, and the same ground holds from far out in space down to the grass.
One rule makes it, a `GlobeGenerator`: height, colour, texture sets, woods and
clouds for any direction from the planet's middle. `LivingGlobe` is one from a
seed, with oceans, continents, mountain ranges cut by gullies, climates from
ice to desert, woods with a tree line, and storms and fronts in its clouds.

```rust,ignore
let land = Arc::new(LivingGlobe::new(11).sea_share(0.66).relief(1.0));
world.set_atmosphere(Some(Atmosphere::earth()))?;
world.set_globe(Some(Globe::shared(land.clone())))?;
let mut ground = GlobeGround::new(StreamSettings::default())
    .terrain(|t| t.with_ground_layers(Some(layers()))) // in LivingGlobe's order
    .dress(|here, tile| plant(here, tile)); // trees where here.canopy(x, z) says
// every frame: `eye` in f64 metres from the planet's middle, on its own axes
let now = ground.follow(world, eye)?;
world.look_first_person(now.eye, yaw, pitch);
```

- **Landing works anywhere.** `GlobeGround::follow` keeps a flat map (a
  `Chart`) under the eye at any height. Below 5 km it lays streamed land on
  it by the planet's own rule, to walk on, dig and plant; the globe shows until
  that land is there and then makes room for it. Above 7.5 km it is taken away.
  24 km from its middle a new map is laid. `Followed::moved` is set in that
  frame: move your own things by it, or place them anew from `f64`.
- **Places.** `Chart::from_planet` and `Chart::to_planet` go between the map
  and the planet. While land is laid the map is bent to the planet's round
  (`World::set_land_curve`); above, a thing stands at
  `GlobePlace::to_world` of its place on the planet.
- **Colours.** Give the planet the mean colours of your own texture sets
  (`GroundLayers::mean_color`, `LivingGlobe::colors`, `wood_of`), so the land
  below matches the land beyond. `examples/planetfall/src/ground.rs` does.
- **Clouds** are a shell round the whole planet, seen from space, from among
  them and from under them (`Globe::clouds` for their height and size,
  `GlobeGenerator::clouds` for where they are). They take the place of
  `set_volumetric_clouds` and throw their shadows on the globe and on streamed
  land. They stand still on the planet.
- **Night** is the physical sky's, on the globe as on the land near by: its
  moons (`World::set_moons`), its light and its glow. It fades with the air, and
  from space only starlight and the planets of the space sky light the dark side.
- **Loading.** Patches are made on background threads; what is not there yet
  shows coarser. `World::prepare_globe` waits for what the camera needs, and
  `prepare_stream` before it for the ground close by.
- In a solar system (`StarSystem`), give a body this ground with
  `SpaceBody::ground(globe.ground())`.
- **A planet of your own drawing.** `python tools/planet/make_atlas.py
  drawing.json out` turns a few strokes (spines of continents, gulfs and
  mountain belts, see `tools/planet/example.json`) into a map: wind carries
  rain in from the sea, rivers wear the land down for ages and run from their
  springs to the coast. `Atlas::read` loads it. Your `GlobeGenerator` takes the
  broad shape from `atlas.height(dir)`, `rain`, `rough_m` and `marked`, and the
  fine one from `globe::relief` (`fbm`, `massif`, `gullies`).
- **A real planet.** `LivingGlobe::new(seed).on_map(Arc::new(Atlas::read(&bytes)?))`
  takes its broad shape, climate, rivers and lakes from a map, and grows the rest
  as ever. A map of measured heights is written by
  `write(.., given, levels)` in `tools/planet/make_atlas.py`: the warmth of each cell
  and the level of its lake, and how high the rivers' water stands. Direction +Z is longitude 0 there, +X is 90 degrees east.
- **Rivers and lakes.** `GlobeGenerator::water(dir, finest)` says how high
  water stands over a place and how wide it is, and `has_inland_water` that
  there is any. `atlas.near_river(dir, least_m)` tells of the river by a place:
  lower your `height` by it to cut the valley and the bed. From space a river is
  a shining line (`inland_color`); on the land laid under the eye it is water
  that runs and that one swims in.
- **Cliffs and wild growth** of the planet's own rule reach the laid land by
  `GlobeGenerator::cliff_face` and `wild`, as `WorldGenerator`'s do.
- Not there yet: light of the ground's own, such as cities at night.

See `examples/planetfall` (`PLANETFALL_VIEW=orbit`, `high`, `air`, `low`,
`coast`, `trees`, `ground`; without it the camera flies the whole way).

The sea near by is that of a fair day, with surf, a swell and a few white
crests: `GlobeGround::sea` sets another (one with surf and no `Swell` gets the
fair day's swell, a `Swell` of no height keeps it smooth). Far off it takes the
waves and the colour of the planet's own sea, which goes on behind it.

### Asteroids, drifting rocks, airless moons and comets

**An asteroid** is a body from a seed, from a boulder to some tens of
kilometres, with craters, blocks, gravel and dust. It loads in pieces, as fine
as the eye can see, and is solid near the eye, so one can land and walk on it.

```rust,ignore
let body = Asteroid::stony(7, 900.0); // or rubble, metal, comet, ice
let rock = world.spawn_asteroid(&body)?;
world.set_place(rock, Place::new(0.0, 0.0, -4000.0))?; // move and turn it as any entity
let (feet, up) = body.stand(Vec3::X); // a place on its ground, in its own metres
world.set_gravity_field(Some(body.gravity(0.4, Place::new(0.0, 0.0, -4000.0))));
```

`size`, `two_lobes`, `strewn` and `look` change its form, what lies on it and
its colours. `Asteroid::mesh` gives it in one piece. For a first picture wait with
`World::prepare_pieces`.

**Drifting rocks**, by the thousand, are a `DriftField`: a seed, sizes, a number
per km³, and a `DriftRule` that says where they are and how much sun reaches
them. The same rocks are at the same places whenever one comes by. Each shows as
far as it is a dot on the screen; each tumbles; those near the eye are solid, and
from `land_from` metres of radius on a near one becomes a whole `Asteroid`.

```rust,ignore
let field = DriftField::stones(7, Belt)?.sizes(2.0, 400.0).per_km3(3.0);
let belt = world.add_drift(field)?;
world.place_drift(belt, middle, turn)?; // where the field's zero is, every frame, in f64
for rock in world.drift_near(belt, ship, 500.0) { /* what to steer round */ }
```

`DriftField::new` takes your own models (`DriftModel`): ice for a planet's
rings, plates for a wreck. `take_drift_rock` takes one out for good, when it is
mined or blown up. A true belt is all but empty; for one as films have it ask for
100 a km³.

**A moon without air** is an `AirlessGlobe`, a generator for
`World::set_globe` (see "A planet of full size"): craters of every size, rays
round the young ones, dark plains, cracks in ice. `AirlessGlobe::moon`,
`scorched` and `ice` are three kinds. `ground` gives the land to walk on, with its dust,
stones and blocks. Don't set an atmosphere: the sky stays black and the
sun's light comes hard.

```rust,ignore
let moon = AirlessGlobe::moon(7).radius(1.2e6);
world.set_globe(Some(Globe::new(moon.clone())))?;
let mut ground = moon.ground(world)?;
let now = ground.follow(world, eye)?; // every frame
```

**A comet** is a `Comet` in `World::comets_mut()`: the glowing cloud round
its body, jets out of its sunlit side, a broad dust tail bent back along its way
and a thin blue one of gas straight from the sun. `at_distance` sets how much of
that it has so many astronomical units from its sun. The body is an
`Asteroid::comet` at the same place.

```rust,ignore
let id = world.comets_mut().spawn(Comet::great(place, to_sun, motion).at_distance(0.9))?;
```

See `examples/space_rocks` (`SPACE_ROCKS_VIEW=rock`, `walk`, `belt`, `comet`,
`moon`, `moon_walk` and more).

### Exhaust plumes

What streams out of a ship's drive, a thruster or a rocket is a `Plume`: a
thin bright core with standing shock diamonds, in a wide faint sheath that
spreads and fades. It is light, not smoke.

```rust
let main = world.plumes_mut().spawn_on(
    ship, Plume::drive((0.0, 0.0, -40.0), Vec3::NEG_Z, 3.0))?;
// Every frame: how hard it burns, 0 off to 1 full.
if let Some(p) = world.plumes_mut().get_mut(main) {
    p.throttle = 0.8;
}
```

- `spawn_on` ties it to an entity (or a pivot), its mouth and direction told
  in the entity's own metres; it hides and ends with the entity. `spawn` puts
  it in the world.
- `Plume::drive` is a big engine in empty space, `Plume::thruster` a short
  fan of cold gas, `Plume::rocket` a flame in air. Every number of them can
  be changed: `length`, `colors(core, sheath)`, `core_width`, `spread_deg`,
  `diamonds(strength, spacing)`, `flicker`, `brightness`.
- It lights the stern by itself (`light`, 0 for none; `shadows(true)` when
  thin walls must stop it). That is one lamp a plume.
- It is there at any distance: a core of centimetres in a jet of kilometres
  is not stepped over, and from far off it shrinks to a steady spark. Raise
  `World::set_view_distance` to see the ship itself that far.
- Up to 256 at once. Plumes are drawn after smoke and mist, so smoke in
  front of a jet does not hide it; add a rocket's smoke with particles.

See `examples/ship_drives`.

### Very large things loaded in pieces

A ship kilometres long, a station or a whole city in one block is too much to
build at once and too large for one level of detail: its bow is far away
while one stands on its stern. `World::spawn_in_pieces` loads such a thing in
cubes. The game says what is inside a cube at some detail (`PieceSource`);
the engine asks for small cubes near the eye, for ever larger and plainer
ones farther off, and from very far for one that holds all of it.

```rust,no_run
use engine::prelude::*;

struct Hulk; // whatever it takes to know its shape

impl PieceSource for Hulk {
    fn bounds(&self) -> (Vec3, Vec3) {
        (Vec3::new(-300.0, -200.0, -4000.0), Vec3::new(300.0, 200.0, 4000.0))
    }
    fn finest_m(&self) -> f32 {
        32.0 // sides of the smallest cubes
    }
    fn piece(&self, cube: &PieceCube) -> EngineResult<Option<Piece>> {
        // From the cube's corner. Leave out what is too small to show.
        let side = Vec3::splat(cube.size - cube.size / 64.0);
        let mesh = Shape::box_at(side * 0.5, side, rgb(120, 116, 110))?;
        Ok(Some(Piece::new(mesh)))
    }
}

fn arrive(world: &mut World) -> EngineResult<EntityId> {
    let settings = PieceSettings::default().solid_within_m(60.0);
    let ship = world.spawn_in_pieces(Hulk, settings)?;
    world.set_place(ship, Place::new(0.0, 0.0, 9000.0))?; // it moves as one
    world.prepare_pieces(ship, 20.0); // wait for what the camera sees now
    Ok(ship)
}
```

- Pieces are made on background threads and handed over one
  a frame, while the frame has time for it (`World::spare_ms`). A coarse piece
  stays until everything that takes its place is there, so nothing is ever
  missing, only plainer for a moment.
- `PieceSource::holds` is a quick no for empty cubes. `error_m` says how far
  a coarse piece may be off, `PieceSettings::error_px` how many pixels of that
  may be seen (2 for what one looks at, 6 for a backdrop). It can be changed
  while the game runs (`set_piece_settings`).
- A piece may have several meshes, each with a custom material of its own
  (`Piece::with_material`). A piece that is `solid()` stops bodies near the
  eye, within `solid_within_m`.
- The camera chooses the detail. `set_piece_eye` chooses it from another
  place. `pieces_state` tells what is drawn and what is still on its way.
- Two levels meet where they may differ by a hair: let surfaces reach a
  little past the cube, or build of closed parts.

`examples/long_ship` flies from 40 km off down to a roof of a ship six
kilometres long.

### Land that curves

`world.set_land_curve(Some(LandCurve::ring(7_000.0)))?` bends the land on the
screen: one stands inside a ring whose ground rises ahead and behind and
meets overhead. `LandCurve::planet(radius)` falls away on every side instead,
for a small moon with a near horizon. Off by default; `examples/ring_land`
walks a whole ring.

- **The game stays on a plane.** x runs along the ring, z across it, y is up.
  Streaming, digging, painted ground, grass, water, characters, colliders,
  navigation and lamps know nothing of the curve. Each vertex is bent where it
  is put on the screen, exactly: a place x metres ahead is drawn x metres
  further along the arc, and the floor under the camera stays where it is with
  +Y up. Sunlight, view and air follow the bent land, so the far side has its
  own time of day. `.floor(y)` sets the height whose radius is given.
- **Rays go as one sees.** `cast_ray` and `cast_sphere` follow a ray of light
  over the bent land: a ray from the camera hits what shows there, on the far
  side overhead too. The point comes back in the land's flat metres, ready for
  digging or placing, and `distance` is the true one.
- **Things fly as over round land** with
  `world.set_gravity_field(Some(curve.gravity(9.8)))`. In a ring the weight
  comes from turning: there is less of it up high and none in the middle, and a
  ball thrown up falls a little behind. Over a planet something fast enough
  goes round it.
- **What flies keeps its shape.** A tower narrows towards the middle of a ring
  along with the land under it. A dynamic body or a character does not; for a
  ship your game moves say `world.set_keeps_shape(ship, true)?`.
- **Sun shadows follow the bend**, those of the hills too.
- **Round already?** A mesh in its true shape (a hull, a spindle, the far side
  as one model) goes to `world.set_outside_curve(id, true)?` and is placed in
  the frame of the floor under the camera; `LandCurve::bend(eye, p)` says
  where a point of the flat land stands there. For meshes, not for animated
  models.
- **Land that ends:** `StreamSettings::land_within` gives the lowest and the
  highest x and z there is ground at, in whole voxel blocks (128 m by
  default), infinite where it goes on. Nothing is generated, drawn or stood on
  past it. The cut is open: put a wall along it.
- **All the way round:** make the generator repeat after `TAU * radius` metres
  of x (take its noise on the circle, as the example does) and set
  `view_distance` to `PI * radius`; the two ends then meet overhead. On a
  large ring show the far part as one mesh outside the curve.

**A shadow too large for the shadow maps** (`World::set_land_shade`,
`LandShade`): of a ring's walls and roof, of a mountain, of a city that hangs
over the land. The game works out how much of the sun reaches each place of a
stretch of land and hands it in as a picture, together with the sun it is
for. It falls on the ground and all that stands on it, on grass, water and
the air, up to 7 km from the camera, clouds or not, and fades away when the
light comes from elsewhere. It says nothing of heights: what throws it should
stand outside the curve, where it does not wear it. Off by default;
`examples/ring_land` shades its land with its two walls
(`RING_LAND_SHADE=0` leaves that out).

Long flat triangles do not bend: cut a wall or a road into pieces no longer
than the square root of the radius (30 m at 1 km, 80 m at 7 km), which leaves
the straight piece about a hand off the arc. Within about 2% of the radius
from the middle of a ring a step is a long way along it: the land loads wildly
there, so cross the middle quickly or show the far side as one mesh.
A `Sea` runs to the horizon on every side, so give a ring lakes
(`WorldGenerator::water_level`). Occlusion culling is off while land curves. `RING_LAND_VIEW=play` in the example
has balls in the air, a ship high up and a mast where the eye points.

### Ground that is truly round

A small moon one walks all the way round, a hollow asteroid, the inside of a
drum: `Round::moon(centre, radius)`, `Round::hollow(centre, radius)` and
`Round::drum(centre, axis, radius, length)` (`.outside()` stands one on the
outside of it). Nothing is bent: the ground is where it is drawn, so physics,
rays, shadows and digging hold on every side. `examples/small_worlds` has all
three (`SMALL_WORLDS=moon|hollow|drum`).

```rust,no_run
use engine::prelude::*;
use engine::stream::{StreamSettings, WorldStream};

struct Moon(Round, Noise);

impl RoundGenerator for Moon {
    fn round(&self) -> Round { self.0 }
    /// Metres above the bare ball at a point of it.
    fn height(&self, at: Vec3) -> f32 { self.1.fbm3(at / 40.0, 4, 2.0, 0.5) * 6.0 }
    fn relief_m(&self) -> f32 { 7.0 } // the most `height` ever is
}

fn setup(world: &mut World) -> EngineResult<()> {
    let round = Round::moon(Vec3::ZERO, 75.0);
    let grass = Grass { height: 0.3, density: 3.0, distance: 60.0 };
    let ground = WorldStream::round(Moon(round, Noise::new(1)), StreamSettings::default());
    world.set_stream(Some(ground.with_terrain(move |t| t.with_grass(Some(grass)))))?;
    world.set_gravity_field(Some(round.gravity(9.81)));
    // Something that stands on the ground, upright there.
    let post = world.spawn(Shape::box_at((0.0, 1.0, 0.0), (0.2, 2.0, 0.2), rgb(120, 90, 60))?);
    world.set_place(post, round.stand(Vec3::new(0.0, -75.0, 0.0), 0.0, 0.0))?;
    let player = world.spawn_pivot(round.stand(Vec3::Y * 75.0, 8.0, 0.0));
    world.add_character(player, Character::default().up(CharacterUp::field()).climbs())?;
    Ok(())
}
# fn main() {}
```

- **Everything asks the place which way is up.** The light of the sky, haze,
  snow, rain and moss on surfaces, painted ground, grass, flowers and loose
  stones follow `world.up_at(point)`. Characters do by the gravity field, and
  climb and swim along it. A game that builds a round place from its own
  meshes calls `world.set_round(Some(round))`; a stream sets it by itself.
- **The generator** answers at points of the ball or drum: `height`, `green`,
  `wild`, `paint` (shares of the `GroundLayers`), and `density` for caves and
  arches. `crust_m` is the thickness of the shell behind a hollow place.
- **Pull:** `round.gravity(mps2)` is even everywhere; `round.spin_gravity(mps2)`
  is that of a turning drum, weaker towards the axis.
- **Light inside:** no sun gets in. Hang a `Lamp` in the middle, its intensity
  about twice the radius squared.
- **Water:** `world.set_water_depth(Some(WaterDepth::new(|p| ..)))` says how
  deep a point is, whichever way is up there, and swimmers float in it. The
  game draws the surface.
- **Not there yet:** one round place as the world itself
  ([more are set down in it](#several-lands-in-one-world)), up to a few kilometres across
  (larger: [land that curves](#land-that-curves)); trees, rocks and their
  colliders are placed by the game (`round.stand`), not by `populate`; ground
  scatter (`with_scatter`) is left out, and lakes, rivers and the sea are
  those of flat land.

### Several lands in one world

A world holds one land that is the world itself (`set_stream`) and any number
set down in it: moons beside each other, a hollow asteroid, a garden on a
tilted deck. Each has its own stream, generator, texture sets, grass and
voxels to dig, stands anywhere and at any tilt, and answers for itself which
way is up. `examples/many_worlds` has three moons and a garden close together.

```rust,no_run
use engine::glam::Vec2;
use engine::prelude::*;
use engine::stream::{StreamSettings, WorldGenerator, WorldStream};

fn setup(world: &mut World, moon: impl RoundGenerator, garden: impl WorldGenerator) -> EngineResult<()> {
    // Each generator speaks its own metres, +Y up, its middle at zero.
    let moon = world.add_land(
        WorldStream::round(moon, StreamSettings::default()),
        Place::new(0.0, 0.0, 900.0),
    )?;
    let edge = Vec2::splat(128.0);
    let within = StreamSettings { land_within: Some((-edge, edge)), ..Default::default() };
    let deck = world.add_land(
        WorldStream::new(garden, within),
        Place::new(300.0, 50.0, 0.0).with_roll_deg(30.0),
    )?;
    // Down is towards the nearest of them, none between them.
    world.set_gravity_field(Some(world.land_gravity(9.81)));
    // Something that stands upright on the deck, in the deck's metres.
    let place = world.land(deck).unwrap().place(Place::new(5.0, 0.0, 8.0).with_yaw_deg(40.0));
    let post = world.spawn(Shape::box_at((0.0, 1.0, 0.0), (0.2, 2.0, 0.2), rgb(120, 90, 60))?);
    world.set_place(post, place)?;
    let top = world.land(moon).unwrap().to_world(Vec3::new(0.0, 80.0, 0.0));
    world.dig_land(moon, top, 3.0);
    Ok(())
}
# fn main() {}
```

- **Which land:** `world.land_at(point)` is the one whose ground is nearest
  among those that reach the point; `world.up_at` answers by it. `land.up(p)`,
  `land.altitude(p)`, `land.to_world`, `land.to_local` and `land.place` speak
  for one of them. `world.remove_land(id)` takes one away with all on it.
- **Everything in world metres stays so:** rays, characters, bodies and
  `prepare_stream` know every land. What a generator's `populate` places is
  turned and moved with its land.
- **A flat land ends** where `StreamSettings::land_within` says, in whole
  voxel blocks (`voxel_size` 0.5 and `voxel_lod` 1 make them 32 m). What
  holds it up and hides its underside is a mesh of the game's.
- **Texture sets** cloned from the same `GroundLayers` are on the card once.
- **`land_gravity`** follows the lands as they come, go and move: set it once.
- **Not there yet:** a land set down has no lakes, sea or
  ground scatter, `navigation` and saved digging know only the world's own
  land, and light from the sky does not dim in its caves. Shaders ask at most
  the eight lands nearest the eye which way is up.

### Lands that move and spin

Tell a land where it is each frame, and everything on it goes along: ground,
grass, trees, lamps, colliders, and whoever stands or climbs there. A moon on
its way round, a station that spins, a garden on a ship that turns. The moons
and the deck of `examples/many_worlds` move
(`MANY_WORLDS_STILL=1` stops them).

```rust,no_run
use engine::prelude::*;

/// Once: what the game itself puts on the land, in the land's own metres.
fn furnish(world: &mut World, land: LandId, round: Round, tree: &TreeModel, hut: Mesh) -> EngineResult<()> {
    let at = round.stand(Vec3::Y * 60.0, 0.0, 30.0);
    world.spawn_lod_on_land(land, tree.lod_levels(), &[at])?;
    world.add_land_boxes(land, &[(at, Vec3::new(0.2, 2.5, 0.2))])?; // its trunk
    // Solid as it is drawn.
    let (hut, at) = (hut.prepare(), round.stand(Vec3::X * 60.0, 0.0, 0.0));
    let solid = SolidMesh::new(&hut, &at)?;
    let id = world.spawn_prepared(hut);
    world.put_on_land(land, id, at, Some(&solid))
}
/// Every frame. `heading` is the way the player looks.
fn go(world: &mut World, frame: &Frame, land: LandId, player: EntityId, heading: &mut Vec3) -> EngineResult<()> {
    let turn = Quat::from_axis_angle(Vec3::Y, frame.time * 0.1);
    world.set_land_place(land, Place::new(0.0, 0.0, frame.time * 30.0).with_rotation(turn))?;
    // Look steadily at the land one stands on.
    let on = world.character_land(player);
    world.set_camera_land(on);
    if let Some(land) = on.and_then(|id| world.land(id)) {
        *heading = land.turned() * *heading;
    }
    Ok(())
}
# fn main() {}
```

- **What goes along:** all that a generator's `populate` placed, and what the
  game put on with `spawn_lod_on_land` (copies of a model), `add_land_boxes`
  (things to bump into), `put_on_land` (one entity, solid if you say so) or
  `attach` to `land.pivot()` (only drawn). A thing set in world metres
  stays where it is and the land moves away under it.
- **Characters** are carried at any speed, turn with the ground, climb what
  is on it and are not pushed off. A leap comes down where it began, as on
  land that lies still; one who leaves the land's reach keeps the speed it gave.
  `character_platform_velocity` is the ground's share of their speed.
- **Rays** meet what is on a land where it is drawn, people included, however
  fast it goes. Loose bodies lie on it by friction;
  `land.velocity_at(point)` is the speed to give one that is set down there.
- **The picture stays sharp:** `set_camera_land` keeps the eye with the land it
  is on, and temporal anti-aliasing knows how each land moved.
- **What it costs:** a land that moves redraws its shadows every frame. One
  that lies still costs no more than before.
- **Not there yet:** a land passes through whatever is not its own, another land
  included. Smoke that has left its fire stays behind, bounced light
  (`set_global_illumination`) is only renewed where the land is dug, and on the inside of a land
  that spins, `land_gravity` pulls loose bodies on top of what their own
  motion presses them down with.

**Moonlight through the clouds:** a moon lights the scene as much as the
clouds the sky draws over its disc let through, read each frame from the
same cloud layer, not from the weather's `sun`. A full moon in a gap of a
rain sky puts a silver sheen on wet stone and rims figures that face it; it
dims as a cloud drifts across, and a moon behind thick overcast gives none.
`PhysicalSky::cloud_alpha(direction, eye, time)` says how solid the clouds
are in any direction.

**Eyes that adjust (auto exposure):**
`world.set_eye_adaptation(Some(EyeAdaptation::default()))` meters how
bright the view is each frame and moves the exposure towards it: in a dark
tunnel the walls slowly come out of the gloom, and stepping back into the
sun first glares, then settles. It corrects around the exposure the sky
already sets, so night still looks like night: by default it makes up half
the difference to an evenly lit view, up to 3 stops brighter and 1 darker,
gets used to glare in about a third of a second and to the dark in about
one and a half. `.range(darker, brighter)`, `.speeds(brighten, darken)`,
`.strength(share)` and `.compensation(stops)` change that. Open sky counts
as no brighter than half white, so a view with a lot of sky does not stop
the eye down. In space `.black_counts(0.05)` lets the eye go by the sunlit
planet and not by the black round it, which would wash its colours out.
`world.reset_eye_adaptation()` takes the next view as it is
(after a cut or a teleport), and `world.eye_adaptation_stops()` says how
far it has adapted. Off by default; see `examples/eye_adaptation`.

**Crowds:** `let crowd = world.add_crowd(model, CrowdProfile::new("idle",
"walk").walk_speed(1.2))?`, then `add_crowd_agent(crowd, place)?` per person
and `set_crowd_agent(crowd, agent, place, speed_mps)?` as they move. Far
agents are one instanced draw per mesh for the whole crowd, posed on the GPU
from the idle and walk clips baked into a texture (they walk or idle by
speed and cross-fade between the two), drawn with a mesh simplified to 5% of
its triangles (`.far_detail(f)`, or `.far_model(m)` for a ready-made one such
as Actors' "Crowd" level). The nearest (`.near(metres, max)`, 18 m and 24 by
default) become full characters at the same pose and step and go back the
same way; `crowd_agent_character` gives the stand-in to hit or decorate.
Extra clips named in `.poses(["sit", ...])` are baked too, and
`set_crowd_agent_pose(crowd, agent, Some("sit"))?` holds an agent in one
while it still moves with its place (people in cars, on benches); its
stand-in plays it too, without foot IK. A pose that ends, such as sitting down,
belongs in `.played_once([...])` as well: it is held as it ends instead of
beginning again. See `examples/crowds`.

People who make way: give the crowd's profile `.making_way()` and name the
player's character once with `world.set_crowds_make_way(Some(player))`. Whoever
walks then steps round the player, beside the place you give them, and comes
back to it; your own simulation needs to know nothing of it. They step to the
side that has room (no wall, no kerb). The eight nearest have a body, so a
character can't walk through them, standing or sitting ones included.
`crowd_agent_aside` says how far off somebody is, for what you move with them
(a case they carry). Herds and cats flee in ways of their own: leave it off.

**Herds (farm animals, grazing game):** animals that graze, wander and
rest inside a pen, drawn as crowds (one instanced draw per kind far away,
full animated characters close by). Describe a kind once, put herds down,
tick them every frame:
```rust,ignore
let mut herds = Herds::new();
let cows = herds.add_animal(
    Animal::new("cow", cow_model, "Idle_2", "Walk_100").walk_speed(1.0)
        .graze(["Idle", "Idle_3"])                       // head-down loops
        .rest(Rest::lying("Sitting02").down("IdleToLying").up("LyingToStand")),
)?;
herds.add_herd(world, Herd::new(pen).animals(cows, 3).draw_to(trough).seed(7), &ground)?;
herds.tick(world, frame.dt, &ground)?;             // every frame
for a in herds.animals(id) { /* a.at, a.yaw, a.state: for targeting */ }
```
Each animal picks its next act on its own: grazing on the spot or a few
steps on with its head down, standing and looking round, wandering towards
the others while keeping its distance, going to a trough now and then,
lying down for a while and getting up (the `down` and `up` clips play
once). It turns before it walks, tilts with the slope and stays inside the
pen. The walk clip plays at the rate that keeps the hooves still: its
ground speed is measured from the clip for any number of legs
(`AnimatedModel::stance_speed`) unless given. `AnimalSpec` is the same
set-up as data (JSON). Which animals a planned town keeps and where (cows
and a calf, horses, goats and a donkey or swine in each paddock, hens, a
rooster, geese and a dog in the yard, hens by cottage hen houses, a herd of
cattle or a flock of sheep on the outfield pastures): `settlement::livestock::plan_livestock(&plan)`;
`TownLook::hens: false` leaves the dressing's still hens out where live
ones walk. See `examples/village` (`VILLAGE_VIEW=paddock|poultry|herd`,
`VILLAGE_ANIMALS=<folder>`; without it, deer stand in for the stock).

**Wild herds (game on open land):** `Herd::wild` turns a herd into one that
lives together. Its pen is then the range it stays in, hundreds of metres
across. It grazes round one pasture and sets out for the next together, round
water and whatever else `set_barred` names. Young (`Herd::young`, each kind a
model of its own or the same one smaller) keep beside a mother, who waits for
them. A few adults keep watch:
```rust,ignore
let cows = herds.add_rigged_animal(
    Animal::new("bison", model.clone(), "Idle", "Walk")
        .run("Run", 0.0)                                 // 0: its speed is measured
        .warn("Bellow")                                  // played once, at a danger
        .graze(["Eat"]).rest(Rest::lying("Lie").down("LieDown").up("GetUp"))
        .space(6.0)                                      // about a body's length
        .mid_model(lighter, 30.0).far_model(lightest),   // levels made by hand, if any
    Arc::new(LifeRig::of(&model)),
)?;
let id = herds.add_herd(world, Herd::new(range).animals(cows, 7).young(calves, 2)
    .wild(Wild { pastures, notice_m: 60.0, bolt_m: 25.0, flee_m: 120.0, ..Wild::default() }), &ground)?;
herds.set_barred(Some(Arc::new(move |p| water(p) > 0.0)));
// Every frame:
herds.set_dangers([Danger { at: player, dread: if sneaking { 0.5 } else { 1.0 } }]);
herds.tick(world, frame.dt, &ground)?;
for e in herds.take_events() { /* e.news: Warned, Bolted, Calmed, MovedOn; play its sound at e.at */ }
```
A danger nearer than `notice_m` makes the watchers look up, and one of them
calls. Nearer than `bolt_m`, or after a blow (`herds.alarm`), all of them run
the same way: the scare passes from one to the next, those that lie get up
first, and the young run on the side away from the danger. Then they look
back, gather and graze again. Bodies are kept apart by their length and width,
not as circles, so long animals run side by side. `herds.take` hands the game
one to fight or to let die; a young one that loses its mother follows another.
When the world's middle moves (flight over a planet), `herds.carry(old_to_new)`
takes them along, with the matrix `World::carry_view` gets; give `set_barred`
anew then. A herd of nine costs about 5 µs a frame besides its drawing.

**Cats (house cats round a town):** cats that behave like cats, drawn as
crowds. Give a kind its model (clip names default to AssetGenerator's
`creature_house_cat`), let a town's cats loose round its centre with the
raised spots they like, tick them with the people they watch:
```rust,ignore
let mut cats = Cats::new();
let tabby = cats.add_kind(Cat::new("tabby", model).speeds(0.354, 0.68, 2.0))?;
let home = CatHome::new(centre, radius).spots(cat_spots(&plan, &height));
cats.add_town(world, tabby, home, 4, seed, &ground, &free)?;
let me = CatPerson { at: feet, velocity, still_s };     // the player
cats.tick(world, frame.dt, &CatScene { ground: &ground, free: &free, people: &[me], daylight })?;
for c in cats.cats() { /* c.at, c.activity, c.perched */ }
```
Each cat plans a few clips at a time, each with a way to move: it wanders
(a walk, now and then a trot), sits with its tail round its paws and
grooms, loafs, curls up for a nap (more by day; then wakes and stretches),
stalks, wiggles and pounces (more by day), and walks to a raised spot,
jumps up (Jump, then Air while it is carried along an arc, then Land), sits,
loafs or sleeps up there and hops down again. A person standing still near
a friendly cat (`Cat::friendly` share) gets a visit: it gets up, walks over
tail high, rubs round their legs and sits beside them, and gives up when
they walk off. A rush makes it start and dart off at a run, up onto a spot
away from them when one is near, and watch; up on a spot it feels safe.
`free(x, z)` says where a cat may walk (it never walks into a house).
Cats keep to their spots, which stand by the houses: about two in five
start the day already up on one (sitting, loafing or asleep, and still
there a quarter of a minute later, most after a minute), the others
on the ground within 5 m of one, and a wandering cat over 10 m from every
spot turns back (a home without spots keeps them round its middle; spots
outside the home start no cat). A home with too little free ground gets
fewer cats, not an error (`Cats::count`). `Cats::prepare(world)` makes the
kinds' crowds while loading (about 10 ms a kind), so the first town does
not pay for them in a frame of play. A
spot says how much it is liked (`CatSpot::liked`, 1 by default: liked
spots are chosen more often) and whether it only has room to sit
(`CatSpot::narrow`, a post: nobody sleeps on it). A town of several coats:
one kind per model and `add_town_of(world, &[(tabby, 3.0), (ginger, 1.0)],
home, ..)` deals each cat the kind furthest behind its share, so four cats
of four coats wear one each (`CatView::kind`).
`settlement::perches::cat_spots(&plan, &height)` gives a planned town's
barrel lids, well rims, bench ends and fence posts (the posts narrow and
liked a twentieth as much as a lid, as a town has hundreds), and `cat_ground(&plan,
x, z)` its open ground. See `examples/village` (`VILLAGE_CATS=<glb>`,
`VILLAGE_VIEW=cats`, `VILLAGE_CAT=<n>` follows the n-th cat,
`VILLAGE_CAT=perched` the first that starts up on a spot).

**Townsfolk (people going about their day):** a planned town's people
live in its houses and work its trades: `settlement::life::TownLife::new(&plan,
seed, share)` takes `share` of each household (every workplace keeps its
worker) and gives each person a job from their building and the town's
fixtures (the smith at forge, anvil and quench, the baker at the oven,
crafters at the workbench, merchants at the market stalls, farmers in the
fields and paddocks, fishers at the nets, a priest at the temple, two guards
per gate or a few at the market of an open town; the rest keep house:
garden, washing, wood, the well, the market). `life.day(&resident, day,
&walk_h)` is their day as stints from midnight: asleep at home, up at dawn,
work rotating round the workplace's fixtures, a meal at noon, an evening at
the inn, on a bench or at the well, bed; guards keep the posts round the
clock in watches with patrols between. Wells, stalls and benches are kept to
about what they hold. `life.walk(a, b)` walks the streets (round a house to a
back-yard fixture). Draw them with `Townsfolk`:
```rust,ignore
let mut folk = Townsfolk::new(180.0);            // real seconds per clock hour
let look = folk.add_look(world, PersonLook::new(model, "idle", "walk")
    .pose("forge", "hammering").pose("sit", "sitting").near(24.0, 6))?;
let town = folk.add_town(world, TownLife::new(&plan, seed, 0.25), looks)?; // one look per resident
folk.tick(world, clock_hours, &ground)?;           // every frame
for p in folk.people(town) { /* p.at, p.doing, p.walking, p.inside, p.building */ }
```
Each look is one crowd (instanced far away, full characters near;
`folk.stand_in(world, town, i)` gives a near one's entity for a face or a
name). Where a person is follows from the clock alone, so the town is right
after a jump in time and the same on every machine with the same clock;
indoors they leave the crowd until they come out. In a town drawn with its
insides (`TownLook { interiors: true, .. }`) call `life.open_rooms(&plan)`
before `add_town`: the people who go into an open building then walk in
through its door, up its steps, to a place of their own and are seen there
(`p.building`). An inn's guests take its seats in the order they come (the
game table in twos, the tables from the fire outwards two at a time, the
corner stool, the counter, the armchairs), its keeper stands behind the
counter and carries to the tables along the plan's `Carry` routes until the
last guest has gone, the others of the house cook at the range; a temple's
visitors sit in its pews at dawn, the priest tends the altar, a shop's
keeper stands at the counter. `life.walk_spots(&from, &to)` is that way
(`Way`: the points, and how much of each end lies in a room, where nobody
keeps to a side); `life.floor_at(x, z)` is the height of a room's floor, its
landing and its steps; `interior::InteriorFloor` finds ways across any
storey (`route`, in straight legs round the furniture). The pose names are in
`settlement::life::pose` (a pose a look does not name plays its idle). See
`examples/village` (`VILLAGE_PEOPLE=1`, `VILLAGE_HOUR`; with
`VILLAGE_VIEW=inn VILLAGE_HOUR=20` the inn of an evening).

### Lettering in the world

Use `Inscription` for text on buildings, objects, plaques and open books.
It produces an ordinary mesh centred on the origin, upright along +Y and
readable from +Z. Position it in metres. The camera, lights, shadows and
nearby objects all affect it like other scenery. Prepare it on a worker
when the text changes and reuse the mesh for as long as it stays the same.

* `raised` fits a short title into a box and extrudes the font outlines
  towards +Z. One mesh holds all the letters, including their backs and
  the inside edges of holes. Set its surface to metal, stone or a glowing
  finish. Use a short draw distance for fine ornament.
* `painted` fits ink on an opaque background. A flat page is one quad,
  with a baked albedo map at most 512 pixels on its long side. Use
  `paragraph()` for left-aligned prose with automatic wrapping. Split a
  dense page when capitals would fall below ten texels. Leave a small
  physical gap over any backing to avoid flicker.
* Add `curved(radius)` to either. Width follows the arc in metres,
  positive radius for inside walls and negative for outside walls.
  `panel` makes a matching blank surface with UVs for a frame or painting.
  See `examples/inscriptions` for a gallery and a reading view.

The ten bundled `SignFont` faces share their font cache and kerning with
road signs. Layout keeps explicit line breaks and normalises horizontal
whitespace. Use left-to-right text with precomposed accents. Missing
glyphs return an error. Complex script shaping is outside this API.

**Signposts (road signs of the people nearby):** a post with one lettered
board per way, each pointing down its road and carrying the place's name
and how far it is: `settlement::signpost::signpost(&style, &arms, seed)`
with `SignArm::new("Wayfarer's Rest", "300 paces", yaw_deg)` per way (1 to
6; yaw 0 points down +Z, 90 down +X). It returns a `Signpost`: `meshes`
(the post and boards in texgen materials, and the lettered faces on their
own strip texture), `lights` (braziers, lanterns and glowing letters: where
to put a lamp or flames, `SignLightKind`), `solid` (one box to collide with)
and `height`. Spawn the meshes at the post's foot without yaw: the boards
carry the directions. How a signpost looks is data (`SignStyle`, serde):
the post (`PostShape`: square, round, obelisk, monolith, pipe, trunk), the
boards (`BoardShape`: arrow, round, leaf, plate, bark, fishtail; wood,
metal or stone, painted or bare, tilted), the lettering (`SignFont`, ten
open-licence faces from Roman capitals to runes and blackletter;
`Finish`: carved, painted, burnt, inlaid metal, glowing), what crowns it
(`SignCap`: a pyramid, a little roof, a skull, a brazier, a lantern, a
leaf, a crystal...), what stands at its foot (`SignFoot`: a block, a cairn,
steps, bones, roots) and what hangs on it (`Trinket`: iron bands, rags,
flowers, gears, vines, rope), and how weathered it is (`age`: paint chips,
grime towards the edges). Board length follows the name; long names
shrink a little before the board grows past `max_length`. Ten styles are
built in, `SignStyle::preset(name)` (`preset_names()`): `oak_fingerpost`
(a village's painted oak), `hedge_post` (round green boards under a
shingle hat), `war_stone` (iron plates on a red monolith, skull on top),
`pipe_post` (driftwood on a copper pipe, stencilled), `flame_obelisk`
(bronze on basalt, a brazier), `silver_leaf` (leaf boards inlaid in
silver), `living_tree` (bark boards burnt into a trunk, a lantern),
`bronze_stele` (runes on bronze), `tusk_monolith` (a giant's rough
plank and tusks) and `lichen_slate` (slate with glowing letters, a
crystal). Fire, lantern glass and glowing letters always glow; light their
`lights` by night as the game likes. Lettering and texgen take a few milliseconds per sign: build
them on a worker and hand the meshes over (`Mesh::prepare`). See
`examples/signposts` (`SIGNPOSTS_STYLE=<name>` for a close look,
`SIGNPOSTS_HOUR` for the time of day). The fonts' licence is
`engine/assets/fonts/OFL.txt`.

**Small life (butterflies, songbirds, fireflies, midges, moths):**
`Critters` keeps a ring of the world round the player alive. Tell it the
ground and what grows where (`CritterGround`: `height` and a `Habitat`:
meadow, wood edge, wood, water, town, bare), how high water stands
(`CritterGround::water`), and each frame where the player is, how light it is
and who moves about:
```rust,ignore
let mut critters = Critters::new(CritterSettings::default(), seed)?;
// every frame; daylight 1 by day, 0 at night; movers scare things off
critters.update(world, &land, &CritterScene { focus: player, daylight, movers: &[player] }, frame.dt)?;
critters.startle(hit_point, 12.0); // a blow or a spell: flocks lift, butterflies scatter
```
By day butterflies (five species) flutter over meadows and settle on
flowers, flocks of songbirds (sparrows in towns, starlings and finches out
of town) peck in the grass, and midges dance in the light at wood edges and
over water; after dusk fireflies glow low over the grass and moths circle
every lit lamp under the open sky. All of it keeps out from under roofs:
nothing is dealt, lands or flies to a spot with a ceiling, a roof or a cave
over it (`world.roof_over(point, reach)`, which a game can use too: is
something that stays put straight overhead?), so the lamps in a room draw no
moths and no butterfly comes in through a wall. And all of it keeps above the
water: fireflies and midges stay near its banks, birds land on dry ground, and a
lamp under water draws no moths. A flock lifts off when someone comes within
`startle_m` (11 m), the nearest birds first, flies away from the threat in a
loose bounding flock and lands 40 to 100 m on; it also moves on by itself
now and then. A bird hops in an arc and turns on its feet, and a butterfly
glides down to its flower: none is simply somewhere else in the next frame. Butterflies, moths and birds are instanced meshes with a few
wing-beat frames (about 50 instanced entities in all, no shadows), fireflies
and midges are GPU particles; cells are dealt from the seed as the player
nears them and let go behind.

Larger birds are signs one reads from afar. `critters.set_circles(&[BirdCircle { at: carcass, kind: Wheeler::Crow, count: 6, since_s: 90.0 }])?`
keeps crows, vultures, gulls or bats wheeling over a spot, at any distance, until it is no longer named: then they break up and drift off.
`critters.flush(&land, at, threat, Wheeler::Crow, 12)?` lets them burst out of the trees or the grass, away from whoever came, and settle
farther on. Their places follow from the seed and the time alone.

`stats()` counts what lives;
`bird_positions()` and `butterfly_positions()` say where. See
`examples/critters` (`ENGINE_CRITTERS_VIEW=day|birds|close|dusk|night|circle|flush`).

**Colour grading and fog by zone:** `world.set_color_grade(ColorGrade::warm())?`
sets the look of the image (exposure, contrast, saturation, white balance,
shadow and highlight tints, vignette; presets `warm`, `smog`, `cool`,
`bleak`). More contrast deepens the shade with a soft foot, as film does: its
darkest tones keep some light and detail instead of going black. `world.add_fog_volume(FogVolume::new(center, half_extents)
.grade(ColorGrade::smog()).fog(rgb(128, 112, 84), 110.0).blend(40.0))?` gives
a district its own grade and fog. Inside the box's faces the look fades in
over `blend` metres, and it eases toward the camera's place over
`set_zone_transition(seconds)` (2.5 by default), so flying from one zone into
another blends over a few seconds with no pop. Overlapping volumes stack by
`.priority(n)`. See `examples/fog_volumes`.
A grade's `colors` field is a colour mixer (`ColorMix`): a strength and a
hue shift for each of six colour ranges (red, gold, yellow-green, green,
cyan, blue; `COLOR_MIX_HUES`), so a grade can calm an electric sky, lift
golds and deepen greens without touching the rest:
`ColorGrade { colors: ColorMix { saturation: [0.9, 1.2, 0.95, 1.15, 0.7, 0.7],
hue_deg: [0.0, -5.0, -4.0, 0.0, 0.0, 0.0] }, ..ColorGrade::NEUTRAL }`. It works
in Oklab after tone mapping, so lightness stays.

**Living lights and minerals (glow-jellies, wisps, glow-worms, veins, geodes):**
creatures that carry their own light for caves, crypts and night water, and
strange minerals that grow over any rock. A `Swarm` of jellies or wisps lives
in a box of air round its home; the game says what is open air (`air(p)`,
e.g. a cave's carved field), so nothing drifts into the rock. Each drifter
can carry a lamp that moves with it and breathes with its pulse; wisps shy
from passers-by, and one can lead them to a spot (`lead_to`). A
`GlowCeiling` hangs glow-worms with beaded silk threads from a list of
points. `grow_veins` walks a branching, braided vein over whatever surface
`surface(p)` projects onto, with one shared pulse material
(`vein_material`: a light travels out from the root along every branch);
`geode` and `crystal_cluster` build crystals. Every builder needs no world:
prepare on a background thread, then `LivingLights::add` /
`add_ceiling` / `spawn`. Swarms far from the focus (`wake_m`, 70 m) sleep
and drop their lamps.

```rust,ignore
let mut lights = LivingLights::new();
let jellies = Swarm::new(Drifter::Jelly, home).reach(Vec3::new(6.0, 2.0, 5.0)).count(6).lamps(4);
lights.add(world, jellies.prepare()?)?;            // prepare() off the main thread
let veins = grow_veins(start, Vec3::Y, &VeinLook::default(), seed, &surface)?;
let e = world.spawn(veins);
world.set_custom_material(e, world.add_material(vein_material(&VeinLook::default()))?)?;
// every frame:
lights.update(world, &air, player, &[player], frame.dt)?;
```

See `examples/glow_cave` (`GLOW_VIEW=wide|jellies|veins|wisps|ceiling`).

**Lamps:** `world.add_lamp(Lamp::fire(pos))?`, `Lamp::street_lamp(pos)`, or
`Lamp::point(pos, color, intensity, range)` and
`Lamp::spot(pos, direction, angle_deg, color, intensity, range)` for your own;
add `.shadows(true)` and `.flicker(0.4)`. Move a carried lantern with
`set_lamp_position`, change anything with `set_lamp`, `remove_lamp` when done.
A lamp carried close to a body (a belt lantern, a torch in hand) takes
`.carried_by(hero)`: the bearer's own animated body then casts no shadow from
it, instead of darkening half the world (walls, trees and other people still
do). A lamp mounted with `attach_lamp`/`attach_lamp_to_bone` does this by
itself. Add `.even_on_carrier()` and a point lamp lights its bearer evenly:
the body and what it wears glow at one strength all over, with no dark side,
no shadows and no highlights swinging about as the lantern sways, while the
world round the bearer is lit as before. `ENGINE_LAMPS_VIEW=walker` follows
the lantern-bearer.
Hundreds of lamps are fine (each pixel only looks at the lamps that reach it);
shadows go to the lamps that matter most this frame, 4 by default
(`set_lamp_shadow_budget`, up to 8). Each face of a lamp's shadow is drawn
every third frame, the faces taking turns (`set_lamp_shadow_refresh`; 1 for
every frame). Give bulbs and windows an emissive
`SurfaceMaterial` so they glow. See `examples/lamps`.
A face whose casters stand still is not drawn again at all. That holds aboard a
ship under way, too: hang its walls and its lamps on one thing (`attach`,
`attach_lamp`, `spawn_interior`), and only what moves aboard costs a shadow.

**Lamplight bounces** (global illumination, on from `Quality::High`): the
light probes around the camera see the walls, floor and ceiling a lamp lights
and pass that light on, so the far side of a pillar, the ceiling above a torch
and a room seen through a lit doorway are not black. Lamps with shadows only
bounce from what they reach. `GlobalIllumination::default().with_lamp_bounce(0.5)?`
weakens it (0 for sun and sky only). Rooms want walls and vaults about 1.5 m
thick or dug into the ground: the probes sit 2 m apart, so thinner walls let
them see the night outside. `ENGINE_LAMPS_VIEW=cellar` in `examples/lamps` is a
torch-lit cellar to compare (`ENGINE_GI_LAMPS=0`).

**Light through leaves.** Crowns are no wall for this light: a quarter of it ends in each metre of
leaves. Under a forest tens of metres high that still makes the floor black.
`GlobalIllumination::default().with_leaf_stop(0.06)?` lets it down through crowns over crowns as a
green dusk.

**The bounce reaches 64 m.** The probes lie in a box round the camera and give way to the open
sky's light between about 40 and 55 m from it. Those near the camera trace their rays every frame,
the others in turns, so what is far off follows a change within a second or two. Lamps bounce
within 32 m of the camera, and wherever they are in view.

**Caves are dark by day.** Under the land (caves and halls a `WorldGenerator`'s
`density` cuts into the ground) there is no sun, no sky light and no daylight
haze, however deep the cave and however far its walls: the sun's shadow maps
take the hill above as a caster, the probes know the cave is air and that no
sky lies past their box under the ground, and beyond the probes a point well
under the land's top gets no open-sky light. What lights a cave is what you
put there: lamps, glowing things, and the daylight that really falls in
through a mouth or a shaft. A shaft more than about 30 m deep gets its sky
light only from the sun's shadows and the lamps, not from the probes.

**So is a tunnel through a block.** Rock that `density` adds over the ground (see
`solid_above`) roofs places the land's own height knows nothing of. Tell the lighting where
such a roof shuts the sky out with `WorldGenerator::land_top(x, z)`: the top of the roof there,
the ground everywhere else (the default). Under it a point is treated as in a cave: no sun, no
sky light, no daylight haze, and the paint of the land under the ground. Without it only the
sun's shadow maps darken a tunnel, as far as they reach round the camera, and daylight stands
in its far end and moves off as one walks in. Leave ledges that merely overhang out of it: the
ground under one is lit from the side. The game reads the same map with `World::land_top()`
(`LandTop::sample`), to light a lantern where the daylight ends.

How far the day reaches in at a mouth is this map's to say, the same from every camera: a
point is in the dark from 8 m under the land's top, in the light less than 4 m under it. So
let `land_top` rise over the first metres under a roof (from 4 m over the floor at the mouth
to the roof's real top 20 m in, say) and the daylight fades into the tunnel; return the
roof's top at once and it ends at the mouth. The light probes add nothing of the sky to that
under the land (they reach 64 m from the camera, so what they found down a mouth moved with
the player): only what comes off lit surfaces, lamps and sunlit ground.

**The floor of a gorge throws up no sunlight.** Beyond the probes a surface gets the open
sky's light by the way it faces, and what faces down gets the light the ground throws up:
the sun's and the sky's on it, in the ground's colour. Where the scene knows the land's top,
that ground is looked at first: four steps toward the sun from the ground under the point,
and where the land stands in the way (the floor of a gorge, the foot of a scarp that faces
away from the sun) only the sky's share comes up (`ground_light_from_below` in
`render/shadow.rs`). Without it the underside of every ledge high on a gorge's wall glows in
the colour of sunlit earth, 30 m and more from the camera.

**Parents and prefabs:** `world.attach(wheel, cart, Place::new(0.8, 0.3, 1.0))?`
hangs one entity on another: it follows wherever the parent goes, and
`set_place` on a child is relative to its parent. `spawn_pivot(place)` is an
invisible handle to group things under; `attach_to_bone(sword, hero, "hand_r",
local)` and `attach_lamp_to_bone(lantern, hero, "hand_l", offset)` hold things
in a character's hand; `attach_lamp(lamp, entity, offset)` mounts headlights.
`set_parent`/`detach` keep things where they are on screen; despawning a parent
removes its children. A `Prefab` is a blueprint of named parts (meshes,
characters, pivots, lamps, bodies): `world.spawn_prefab(&cart, place)?` returns
the root plus `.part("wheel_fl")`; `register_prefab` + `spawn_named("cart",
place)` place it by name. A hull body wraps the parts hanging on it, so a
dropped cart tumbles on its wheels. `Place` now has a roll too
(`with_roll_deg`). See `examples/prefabs`.

**Game data on entities (components):** hang any struct of yours on an
entity and the engine keeps it with the entity:
`world.insert(orc, Health(100))?`, `world.get::<Health>(orc)`,
`world.get_mut::<Health>(orc)`, `world.remove::<Health>(orc)`, `has`. Walk
them with `world.query::<Health>()`, `query_mut`, `query2::<Health,
Burning>()` (both types), `query2_mut`, or `ids_with::<Health>()` when the
loop despawns or spawns. Queries list entities oldest first, so runs repeat
exactly. Despawning removes an entity's components; `component_names(id)`
lists what it carries, and verify reports count them.
`world.save_component::<Health>("health")` (at startup, before `load`) makes
saves keep that type on saved things.

**Save and load:** `world.save("slot1.save", &my_game)?` writes what changed
during play: every placed prefab (parts, bodies with their speed and spin,
animation clip and time), free-standing lamps and lamps riding on prefab
things, dug and built voxel terrain, the time of day, plus your own game data
(anything serde can write; `EntityId` included). To load, build the world as
at startup (terrain, scenery, `register_prefab` for every prefab), then
`let loaded = world.load("slot1.save")?; let game: MyGame = loaded.game()?;`
and map saved ids with `loaded.entity(old)`. `save_to_bytes` /
`load_from_bytes` work in memory. Derive with
`#[derive(engine::serde::Serialize, engine::serde::Deserialize)]` and
`#[serde(crate = "engine::serde")]`, or add serde to your crate. See K and L in
`examples/voxel_destruction`.

**Character animation:** a switch of clips never jumps: the new clip plays at
once, and where the body was and how fast each joint went dies away on top of
it, over 0.2 s (`set_animation_blend(id, seconds)`, 0 snaps) or as long as a
body needs for that much, so an arm that comes from the other side or a dragon
that lands takes its time. What is left of the old move never folds a knee past
where either clip has it, nor bends it backwards.
`AnimatedModel::smooth_clip(name, looping)` takes the jerks out of a clip that
has some and closes a loop that ends a frame early; `smooth_clips(round, once)`
does it for all the clips a body uses (`AnimalSpec` and `CatClips` name theirs:
`round_clips()`, `once_clips()`). Do it on the loading thread. With an `AnimationProfile` that
says how fast the clips move (`.walk_speed(1.4).run_speed(3.2)`),
`set_locomotion(id, Locomotion::Moving { speed_mps })` plays walk or run at the
rate that matches the real speed and keeps the step phase when switching, so
feet don't slide or skip. `set_foot_ik(id, Some(FootIk::default()))` makes feet
stand on what is drawn under them (any mesh's upward faces, the terrain,
bodies): each sole is set on the surface even when the character's origin is a
few centimetres off (a game server's simpler floor) or the clip's soles sit
under its own floor; knees bend, hips follow the lower foot, feet keep their
tilt. Crowd characters close up get it too. `world.ground_below(p, depth)` asks
the same question for anything else; `set_walkable(id, false)` leaves grass
blades, glass or effects out, and so does `set_passable(id, true)`: undergrowth
that holds feet lifts the whole body with every leaf. Say it of a model before
the stream puts copies of it down; `sole_points(id)` says where both soles are, for
checks. Legs are found by bone name (UE, Mixamo, Blender rigs). See
`examples/characters`.

**Animation state machines:** say which clip plays when, instead of calling
`play_animation` from game code. States play a clip looped or once
(`.then("idle")` when it ends); transitions fire on values, flags and
triggers the game sets; clip events report moments such as footsteps.
```rust,ignore
let graph = AnimGraph::new("idle")
    .state(AnimState::looped("idle", "idle"))
    .state(AnimState::looped("walk", "walk").match_speed("speed", 1.4))
    .state(AnimState::once("attack", "sword attack").then("idle"))
    .transition("idle", "walk", When::above("speed", 0.2))
    .transition("walk", "idle", When::below("speed", 0.15))
    .transition_any("attack", When::trigger("attack")).blend(0.1)
    .event("walk", 0.0, "footstep");
world.set_anim_graph(hero, graph)?;
world.set_anim_value(hero, "speed", speed)?;   // every frame
world.anim_trigger(hero, "attack")?;           // once, on a key press
for e in world.take_anim_events() { /* e.entity, e.name, e.state */ }
```
`match_speed` plays the clip at the real speed so feet don't slide;
`When::flag`, `When::Finished` and `When::all([...])` cover the rest; the
first transition that holds wins, one per frame. `world.anim_state(id)` says
where it is. Misspelt states, clips or value names are errors that list the
right ones. See `examples/anim_states`.
Footsteps where the feet really land: `model.footfalls("walk")` gives the
moments each foot plants in a walk, run, strafe or backward clip (measured
from the clip, so mocap that starts mid-stride still sounds right); put a
`.event(clip, at, "footstep")` at each.

**Blend spaces:** one state that mixes several clips by one or two values,
so the gait changes smoothly with speed instead of switching, and a
character can strafe or back away while it faces its target.
```rust,ignore
// Walk and jog by speed: at 2.3 m/s half of each.
AnimState::blend("move", BlendSpace::new("speed").clip("walk", 1.4).clip("jog", 3.2))
// Moving while facing ahead: x = sideways, z = forward speed in the character's frame.
AnimState::blend("move", BlendSpace::new_2d("move_x", "move_z")
    .clip_at("idle", 0.0, 0.0).clip_at("walk", 0.0, 1.4).clip_at("walk back", 0.0, -1.2)
    .clip_at("strafe left", -1.3, 0.0).clip_at("strafe right", 1.3, 0.0))
```
The game sets the values with `set_anim_value` as for transitions. A clip
shows fully at its own point and fades toward its neighbours (gradient-band
weights, 2 to 9 clips); past the outer points the nearest side holds. Every
clip plays at the same phase as the first one, and a cycle lasts the
weighted mean of their lengths, so feet keep step across the mix; the first
clip also gives the clip events. `ENGINE_ANIM_BLEND=1` in
`examples/anim_states` shows walk and jog mixed by speed.

**Animation layers:** play a clip over the base pose on some joints only, or
add it on top, while the clips or state machine underneath go on: a sword
swing on the upper body while the legs keep running, a flinch on any stance.
```rust,ignore
// Arms, chest and head swing; hips and legs keep the run.
world.play_layer(hero, "upper", "sword attack", LayerPlay::once().upper_body())?;
// The clip's motion away from its first frame, added at 60 %.
world.play_layer(hero, "hit", "hit react", LayerPlay::once().additive().weight(0.6))?;
// A torch arm, looped until stopped.
world.play_layer(hero, "arm", "hold torch", LayerPlay::looped().from_joint("upperarm_l"))?;
world.stop_layer(hero, "arm", 0.3)?;
```
A layer is a named slot: a new clip there fades the old one out
(`.fade(s)`, `.fade_in`, `.fade_out`; once-clips fade out as they end, or
`.hold()` their last frame). Masks: `.upper_body()` finds the spine from the
legs (UE, Mixamo, Blender rigs) and lets the lower spine share the turn
(`.ramp(n)`); `.from_joint(name)` and `.without(name)` pick any limb. Layers
apply after the base cross-fade and before foot IK, in the order started (at
most 8 at once). A blow that cuts the last one short may start two metres from
where a foot is: with `.carried()` every joint goes on from where it was, and the
farther it has to go the longer it takes. In a state machine, `.overlay(Overlay::new("upper", "sword
attack", When::trigger("swing")).play(LayerPlay::once().upper_body())
.whole_body_below("speed", 0.5))` plays it on a trigger while the states go on;
standing still the whole body swings (footwork and all), running only the
upper body. Clip events fire for layer clips too (`e.state` is the layer).

**Life on top of the clips:** `graph.lively(Liveliness::of(&model))` gives any
skeleton weight: it leans into turns, starts and stops heavily, breathes, looks
about, and its tail, ears, wings, skirt and weapon swing late. The feet stay
where the clip put them. The body is read from the joints and the skin
(`LifeRig`: two-legged, beast, crawler, serpent, floating or a blob), so nothing
is authored per creature. `world.strike(id, at, toward, 0.6)?` makes it recoil
from a blow, away from where the blow came. A state that lies dead is
`.lifeless()`.
```rust,ignore
let life = Liveliness::of(&model);                 // once per model, off the main thread
let graph = AnimGraph::new("idle").state(/* ... */)
    .lively(life.clone().seed(n));                 // .weight .swing .breath .fidget: 0 is none
```

**Any body on uneven ground:** `world.set_footing(id, Some(life.rig.clone()))?`
sets a creature on the land as it is. Every foot finds the ground under it, a
body on four legs and more tips with the slope while one on two stays upright, a
snake or a slime lies on it, and whatever has died lies along the hill. Level
ground changes nothing: the clips play as they are. A foot takes no character
and no wall for ground. It costs a few looks at the ground a frame for each body,
so give it to those near the camera and take it away (`None`) farther off.
People with two feet of their own can use `set_foot_ik` as before.

**Moves and deaths for any body:** three ways to make clips that no artist made
for this model, each once per model on the loading thread.
```rust,ignore
let rig = LifeRig::of(&model);
// A few keys in the body's own measure: a dog and a dragon share one bite.
let bite: Move = serde_json::from_str(BITE)?;
if bite.suits(&rig) { model.clips.push(bite.bake(&model, &rig, "Idle", 1.1)?); }
// Someone else's arms (a motion capture) on this body: `anim_moves::lend`.
// A death: the blow drives it, its muscles let go, it falls by its own weight.
model.clips.push(fall(&model, &rig, "falls back", "Idle", Vec3::NEG_Z)?);
model.clips.push(fall(&model, &rig, "falls forward", "Idle", Vec3::Z)?);
```
`AnimState::struck("death", [(Vec3::NEG_Z, "falls back"), (Vec3::Z, "falls
forward")]).lifeless()` plays the one nearest to the last `world.strike`.
`AnimState::once("attack", "bite").or(["claw", "pounce"])` never plays the same
one twice running. `AnimState::looped("idle", "Idle").now_and_then(0.3, ["looks
round", "scratches"])` does one of those at the end of about every third round
of its clip; the state stays `idle`, so any transition leaves it at any moment.
A lent posture allows for a body that stands hunched, leaves a shield as the
forearm carries it, and its steps are measured by `rig.leg_m()`. A fall is worked out by the physics engine but kept as a
clip, so nothing is simulated in play and it is the same on every machine; for a
body that tumbles down stairs use a ragdoll. A blob has nothing to fall: it keeps
its own death.

**Look-at, aim and hand IK:** turn the head toward what a character watches,
point the chest (and a bow or staff) at a target, and put a hand on a point or
on the other hand, on top of whatever the clips and layers play.
```rust,ignore
// Head and neck follow the lantern; a quarter of the turn goes to the spine.
world.set_look_at(hero, Some(LookAt::at(lantern).limits(75.0, 45.0).spine(0.25)))?;
// The spine turns so the hand's joint axis points at the orc (bows, wands).
world.set_aim(hero, Some(Aim::at(orc_chest).with("hand_r", Vec3::Y)))?;
// The right hand on a door knob; the left hand on a spear held in the right.
world.set_hand_ik(hero, Hand::Right, Some(HandIk::to_point(knob)))?;
world.set_hand_ik(hero, Hand::Left, Some(HandIk::to_joint("hand_r", Vec3::new(0.0, 0.08, 0.0))))?;
world.set_look_at(hero, None)?; // eases back to the clip
```
Targets are world points, set every frame or once; weights and targets ease
in and out (`.response(per_s)`, `.weight(w)`). The torso and arms are found
from the joint names (UE, Mixamo, Blender rigs; on a four-legged rig the
front paws, `fore_paw.L`/`.R`, are the hands, so a cat can bat at a point). Look-at keeps within its yaw
and pitch limits and lets go of targets behind the character or right at its
head; the turn follows on a damped spring, slower for a big body, so a foe who
steps from left to right under a dragon's chin never flips its neck. The arm reaches
exactly with a two-bone solve and the hand keeps the clip's rotation. They
apply after foot IK, aim first, then look, then the hands.

**Eyes up close: blinks, darts, a gaze that leads, wet eyes with depth:**
`set_eyes` gives a character's eyes life, and `SurfaceLook::eye` their look.
```rust,ignore
let mut hero = AnimatedModel::load("hero.glb")?;
hero.set_look("eyeL", SurfaceLook::eye(EyeLook::default())); // a MetaHuman eye
hero.set_look("eyeR", SurfaceLook::eye(EyeLook::default()));
// villager.rig_eyes("eyes")?;  // eyes that are plain meshes: give them joints
// player.repair_eyes("eyeL", [0.5, 0.5])?; // a decimated export's damaged eyes
let hero = world.spawn_animated(hero, Place::default())?;
world.set_eyes(hero, Some(Eyes::new()))?;                 // follow the look-at
world.set_eyes(hero, Some(Eyes::new().look_at(face)))?;  // or rest on a point
world.blink(hero)?;                                        // a flinch, dust
```
The eyes blink about 17 times a minute (now and then twice; a big jump of the
gaze comes with one), make small darts while they rest on something, get to a
new target well before the head (look-at) does, and the upper lids follow
them down. They turn the eye joints (`FACIAL_L_Eye`, `eye_l`, `LeftEye`,
`eye.L`, ...) within limits and blink with the blink morph (`blink`,
`eyeBlink`, `eyeBlinkLeft`/`Right`, or `.blink_morphs(..)`), laid over the
weights the game sets (`set_morph_weight`). `world.eyes(hero)` reports lids,
blinks and darts. The eye look draws the iris as if it lay under the cornea
(it shifts as the view moves, bent the way the cornea bends light), a dark
limbal ring, the lids' shade on the white, a wet cornea with a catchlight
(the sky above the viewer), and draws MetaHuman's iris the size Unreal shows
it (its texture paints it about 1.4 times larger). `EyeLook::makehuman()` fits
MakeHuman's two-eye texture; `.iris_size`, `.depth`, `.limbus`, `.lid_shade`,
`.wet` tune it. See `examples/eyes` (`EYES_VIEW=face|close|side`,
`EYES_OFF=1` to compare, `EYES_MODEL=<glb>` for another character).

**Outfits: garments and armour on a character:** a garment made for the
character's skeleton (a .glb with the same joint names and rest pose, one
skinned mesh) is added with `attach_meshes`, which binds it to the body's
joints by name; `set_animated_model` gives a character the dressed model while
its animation goes on (clip, time, state machine, foot IK).
```rust,ignore
let body = AnimatedModel::load("hero.glb")?; // keep the undressed body
let mut dressed = body.clone();
for g in ["garments/tunic.glb", "garments/hauberk.glb"] {
    dressed.attach_meshes(&AnimatedModel::load(g)?)?;
}
world.set_animated_model(hero, Arc::new(dressed))?; // on every equip change
```
A garment skinned in another rest pose, or to a joint the body lacks, is
refused with the joint's name. Skin under a garment can be dropped by editing
the body mesh's `indices` before the swap.
`world.layer_weight(id, "upper")` says how strongly one shows. Press L in
`examples/characters` to compare with a whole-body clip.

**Clothes that never clip: `dress` and the clipping meter.** A garment fitted
in the rest pose is skinned with its own weights; once the body moves, skin
and cloth that blend their joints differently drift apart and the skin comes
through. `AnimatedModel::dress` puts a whole outfit on so that it can't: cloth
on the skin takes the skin's own weights (the two move as one), loose cloth
(a skirt between the legs, a wide sleeve) blends smoothly between those parts,
skin and inner garments an outer one covers are not drawn (except near its
hem, cuffs and collar), and with `.checked_in(clips, steps)` whatever still
comes through in the body's own clips is left out too, but only where
the outer layers hide it in every checked pose: hose that comes through a
greave's rim in a stride stays drawn where the leg bends out above it
(the skin under it is already cut, so leaving it out would show a hole
through the leg), unless another garment layer lies just beneath it.
A skirt that would stand stiff on the thigh (a jerkin's or a hauberk's)
goes to `Dresser::dress_garments` as `Garment::new(..).cloth(true)`: the
part of it that hangs off the legs swings, and so does the part lying on
another swinging skirt (a jerkin's skirt on a tunic's), while the rest
stays bound to the skin. Swinging cloth is never left out where it shows
in some pose. About 0.1 ms of cloth per character and frame, nearby only.
A belt or a baldric goes on as `Garment::new(..).strap()`: it lies over the
others, and nothing under it is left out (its hanging end moves, and a hole
cut to its shape would show beside it). It is lifted over the layers worn
under it, so a thick tunic does not swallow it.
`DressStyle::tucked()` is for bodies whose skirts stay stiff and that bend
far in the checked clips (a mob's fighting stance): inner cloth that comes
through there is laid closer to the body, and the cloth under a belt moves
with the belt instead of bulging over it.
`DressStyle::drawn_in()` does only the first of these, for bodies whose skirts
swing (a player's): a shirt that comes through a jerkin in a stroke lies closer
to the body there, and always stays over the skin. Check such a body in the
clips it really plays, its runs and strokes too, not only standing and walking.
A garment may come in pieces on one layer (a coat and its skirt): where their
rims run along each other is a seam, not an opening one sees into.
`dress::clipping`
poses the dressed model on the CPU and counts what comes through: put it in
a test over every body and outfit (Solvane's wardrobe gate does).
```rust,ignore
use engine::dress::{clipping, DressStyle};
let mut dressed = body.clone(); // skin whole: dress before hiding skin yourself
let style = DressStyle::skin(&["skin_body", "head"]).checked_in(&["idle", "walk"], 24);
let layers = dressed.dress(&[(&hose, 2.15), (&tunic, 2.6)], &style)?; // (garment, layer)
let check = clipping(&dressed, &layers, "walk", &[0.1, 0.4, 0.7])?;
assert_eq!(check.total(), 0, "{check}");
```
It looks 3 cm outside a fitted garment, and 15 cm outside loose cloth: a knee
that is through a skirt stands far out of it.
Dressing takes a few hundred milliseconds: do it on a thread. A `Dresser`
(`Dresser::new(Arc::new(body), style)?`, then `dresser.dress(&[("tunic", &tunic, 2.6)])?`)
keeps what it worked out per garment and per pair of layers, so the next
outfit of known garments on that body takes tens of milliseconds.
Cloth that would tear (neighbours following different bones: a hem between
the legs, mail by the hanging arms) is blended, or goes back to the
garment's own weights where blending does not hold; `dress::tears(&dressed,
&plain, &layers, clips)` counts edges stretched past what the garment's own
weights or the skin under it stretch them, for the same kind of gate.

**Even hems.** A garment modelled by cutting a body's surface along its
triangles ends in a zigzag, and a cape or a hood then looks torn. Call
`dress::even_rims(&mut mesh)` once per garment mesh after loading it: single
triangles that stick out of a rim come off, the rest of the rim is laid even
(a few millimetres to two centimetres), and the texture stays where it was on
the cloth. Closed meshes and everything away from an opening stay as they are.

**Loose cloth moves as cloth.** Weights can only say which bones a vertex
follows, so a skirt or a hem that hangs between the legs is torn or crossed
by a swinging thigh whatever weights it gets. Dressing therefore marks each
garment that is mostly off the skin as loose cloth (`SkinMesh::push`: how free
each vertex is, and how far out it stays) and fits capsules round the
limbs from the skeleton (`AnimatedModel::colliders`). The dressed model
carries the result as `AnimatedModel::cloth` (a `cloth::ClothRig`), and the
renderer simulates it for each character that wears it, on the frame's
threads: the cloth hangs, swings with the stride, stays outside the limbs, the
skin and every garment under it, and is held where it meets the cloth on the
skin. A big piece is simulated on an even net of at most 260 points, whose
threads are kept out of the limbs as well as its knots. Where a limb would go
through the cloth before it even swings (a raised knee in a robe), dressing
lets the cloth there follow that limb more. No garment needs anything of its
own: a new robe is cloth the moment it is dressed. The meters (`clipping`, `tears`, `stretch`) play the clips through
with the same simulation (60 steps a second, a loop to settle), so a gate
measures the cloth as it is drawn. Only characters within 25 m of the camera
simulate their cloth; further out it rides on the skin (the swing does not
show there, and a crowd would cost milliseconds a head). A simulated
character costs about 2 to 4 ms of one core per frame on a desktop, spread
over the frame's threads. `cloth::Cloth` is the simulation itself, to step
yourself (`Cloth::new(rig, ClothStyle::default())`, then
`cloth.step(&model, &pose, dt)` and `cloth.positions()`; `cloth.follow(&model,
&pose)` puts it on the skin without simulating).

**Navigation (AI walking):** `world.build_nav(min, max, NavSettings::default())?`
works out where characters can walk: ground, floors, steps and bridges made of
fixed bodies, several levels above each other, kept a radius away from walls
and drops (about 10 ms for a 40 x 40 m village). `world.find_path(from, to)`
gives straight walkable segments. `world.add_nav_agent(id, NavAgent::new(1.4))?`
and `world.set_nav_goal(id, Some(pos))?` make an entity walk there by itself:
it turns, slows for corners, keeps apart from other agents, and plays its walk
and run clips. Check `world.nav_status(id)` (Moving, Arrived, Unreachable).
Voxel digging updates the walkable area by itself; after adding or removing
fixed bodies call `world.rebuild_nav_area(min, max)`. `world.nav_debug_mesh()`
shows it.

**Particles:** up to 262 144 particles, emitted, moved and drawn on the GPU.
Ready-made emitters: `ParticleEmitter::flames`, `smoke`, `embers`, `sparks`,
`dust`, `debris` (solid chunks that tumble, bounce and settle), `fireball`
and `rain`; change any of them with the `with_..()` setters.
`world.particles_mut().start(emitter)?` runs one until `stop(id)`, and
`burst(emitter)?` fires a one-off burst that needs no handle (impacts,
explosions). Smoke, dust and rain are lit by sun, sky and lamps (smoke
glows over a torch, rain glints as it falls past one) and fade softly into the
ground. Alpha-blended sprites (`ParticleBlend::Alpha`) are sorted far to near
every frame, so big overlapping puffs (a cloud, thick smoke) blend the same
way from frame to frame instead of flickering; `with_collision(..)` makes particles bounce off whatever is on screen.
`world.start_fire(pos, size)?` lights a fire (flames, smoke, embers and a
flickering lamp) and `world.explosion(pos, radius)?` sets one off.
Destruction makes its own dust and chunks: `world.dig(pos, r)`,
`world.shatter(..)` and `world.hit_building(..)` (turn it off with
`world.set_destruction_effects(false)`). Streamed tiles can carry effects too
(`tile.add_fire(..)`, `tile.add_effect(..)`). Particles run by themselves;
call `particles_mut().advance(dt)` only for slow motion or fixed steps.

**Animated particles and moving trails**

A particle layer can use `glint`, `cinder`, `crystal`, `leaf`, `wisp`,
`droplet`, `feather` or `glyph` as its `silhouette`. Each samples two
adjacent poses over its lifetime. Colour, spin, light response, blend
and size curves still come from the layer. The main and portal views
share one 512 KiB array of single-channel masks. Regenerate the frames
and their mipmaps with `python tools/bake_particle_masks.py` (NumPy).
Use `--check` to verify the checked-in bytes.

Set `"trail": true` with a positive `rate` for a moving anchor.
The emitter spaces births at their scheduled times between positions,
including frames with fractional emissions. A step over four metres
starts a fresh segment. Bursts still originate at the anchor.

```json
{ "phase": "travel", "at": "projectile", "kind": "particles",
  "silhouette": "leaf", "rate": 28, "trail": true, "size": 0.13,
  "lifetime": 0.38, "color": "#a7e58d", "spin": 3.2 }
```

**Spell effects:** an effect is a JSON file of layers on a timeline: `cast`
(at the caster's hand while the spell charges), `travel` (a projectile flying
at `speed` m/s), `impact` and `status` (on the target while a debuff lasts).
`let fire = Fx::load("fx/fire_bolt.json")?;` then
`world.play_fx(&fire, FxPlay::between(caster, target).cast_time(1.2).power(2.0))?`
plays it and returns a handle (`world.stop_fx(handle)` ends the status). Power
makes the effect bigger (power^`power_size`, 0.5 by default), brighter and
denser, so a strong spell looks the part. A status that stays for minutes
need not go on glowing: `world.set_fx_strength(handle, 0.2)?` (0 to 1, ease it
yourself) dims its `status` layers to a hint, while a lamp in it goes on
giving light and a veil goes on hiding its body. `world.light_gain()` says how
many times brighter the picture shows light now than by day; divide by it to
keep the hint as faint at night. A layer is one of:

- `volume`: ray-marched medium (`FxVolume`, also usable alone through
  `world.fx_volumes_mut()`): `fire` glows by temperature with soot where it
  cools, `smoke` is lit by sun, sky and lamps and shadows itself, `mist`
  eats light and carries glowing filaments, `glow` is light alone, `frost`
  is cold scattering vapour, `shimmer` bends the scene behind it (heat haze,
  a spell's lens). Balls or capsules; `taper` thins a trail to a flame tip
  or spreads it into smoke.
- `body`: a look that grows over the caster's or target's animated mesh
  (`BodyFx`, `world.body_fx_mut()`): `frost` rime, `char` with ember
  cracks, `veins` with a running pulse, `holy` light, a `glow` rim, or a
  `veil`: the body turns unseen (invisibility, hiding). It sticks to the
  skin as the body moves and `amount` grows it. A veil past `amount` 0.5
  hides the body itself and its shadow and leaves a glass shell that bends
  the scene behind it, with a faint rim of `color`; below that it shimmers
  over the still visible body, so a fade in turns the body to glass. What
  the body holds or wears as separate entities (a sword on the hand bone)
  goes with `world.set_unseen(sword, true)`: an unseen entity is drawn in
  no pass (no colour, depth, shadow or motion) but still moves, collides
  and keeps its body looks.
  A whole creature can be a ghost for as long as it lives:
  `BodyFx::ghost(id, color)` draws the body as light and thin air instead of
  its solid mesh. You see through it, thin parts (`density`, 0 to 1) more
  than thick ones, its edges and folds glow (`glow`), and its last `fray`
  metres above the ground are torn into drifting rags. It has no solid
  picture and no shadow while the look is on; dark colours make a wraith of
  shade. Put mist round the hem and eyes in the hood with `FxVolume`s.
- `sigil`: crisp lines of light (`FxLine`, `world.fx_lines_mut()`, figures
  in `shapes`): a `polygon` or `star` halo or seal, a `ring`, a tumbling
  crystal `lattice`, forked `lightning` from hand to target.
  `"shape": "seal"` is a painted magic circle in fine line work instead,
  picked by `art`: `arcane`, `sun`, `moon`, `bloom`, `frost`, `ember`,
  `ward`, `storm`, `bane`, `tide`, `song` or `mark` (`SealArt`). It takes the
  layer's `color` and draws itself round its rim as the layer fades in.
  `drape` (metres) lays it on whatever is that near above or below its
  plane, so a circle on the ground follows slopes, steps and rubble; without
  it the seal is a flat disc in the air. From code:
  `FxLine::seal(SealArt::Sun, (center, normal), radius, turn, drape, color)`.
  All twelve share one 4 MB texture.
- `roots`: gnarled roots (furrowed bark, knots, rootlets that go back into
  the soil) that burst out of the ground round the anchor,
  overshoot, wind up the body (`count`, `reach`, `rise` as a share of the
  body's height, `thickness`, `wrap` in turns, `grow` seconds, `color`) and
  sink back when the layer ends. Low `rise` with a big `thickness` gives
  broken stumps round the target. One root alone: `root_mesh(&RootSpec)`.
- `particles`, `light`, `decal` and `sound` (played at the anchor; `looped`
  for the layer's life).

**Liquid shapes:** a body of water that is not a lake (a water spirit, a jet,
a wave, an ooze) is an `FxLiquid` in `world.fx_liquids_mut()`: up to
`MAX_LIQUID_BLOBS` blobs (`LiquidBlob::ball`, or `capsule` with a radius at
each end) that melt together (`blend` metres of smooth union). It is
sphere-traced and shaded like the lake: it bends the scene behind it
(`refraction`), tints by thickness (`absorption` per channel, Beer-Lambert),
reflects the sky with Fresnel and the sun with a highlight, ripples
(`ripple`, `detail`) and flows (`flow`, m/s, the ripples run along it without
a loop showing), foams where it is thin, churned or meets the ground
(`foam`) and may glow (`glow`, linear). Move a body by changing its blobs
every frame through `get_mut`. `FxLiquid::water()` is a clear river water;
`examples/liquid_shapes` has a water spirit and a slime.

```rust,no_run
use engine::prelude::*;
fn spirit(world: &mut World, t: f32) -> EngineResult<FxLiquidId> {
    let sway = (t * 0.7).sin() * 0.2;
    world.fx_liquids_mut().spawn(
        FxLiquid::water()
            .blob(LiquidBlob::capsule(Vec3::ZERO, Vec3::new(sway, 1.4, 0.0), 0.55, 0.3))
            .blob(LiquidBlob::ball(Vec3::new(sway, 1.75, 0.0), 0.28)),
    )
}
```

Anchors are `caster`, `caster_hand`, `caster_feet`, `target`, `target_feet`,
`target_top`, `projectile` and `between`. The layer's `offset` follows its
frame, with z toward the target.

For a sign above a character, use `FxPlay::on(body).height(height_m)` and
`"at": "target_top", "offset": [0, 0.15, 0]`. The anchor follows the target's
feet plus the supplied height, so leaning and raising a hand leave the sign
steady. When the head moves farther than an eighth of the height (a lunge, a
bow, a fall) the sign goes along with it. Its frame stays upright. The offset adds 15 cm vertically at power 1.
For `FxPlay::points`, the target point represents the chest, so the top is
40% of the supplied height above it.

`examples/spell_fx` has a fire bolt, frost bolt, heal, shadow curse,
mesmerize, lightning and a druid's root with their sounds, a gallery to try them
(`SPELL_FX=heal`, `SPELL_FX_POWER=4`, `SPELL_FX_VIEW=side`) and
`SPELL_FX_BODY=frost` to watch a body look grow.

**Curving spell layers around a moving anchor**

Add an optional `orbit` to a volume, moving particle stream, light or
sigil. A pair of motes with opposite phases can leave one hand, split in
flight and meet at the hit. Use the same speed for both. The path moves
the visual within its phase and leaves the hit time alone.

```json
{"phase":"travel","at":"projectile","kind":"volume","look":"glow",
 "radius":[0.06,0.09],"heat":[2,1.4],"flow_scale_m":0.09,
 "orbit":{"radius":[0,0],"bow":0.28,"turns":0.75,"phase":0.5}}
```

- The default axis is the flight direction. Use `"axis":"up"` for a
  horizontal spiral in world space. Phase and turns are in revolutions.
- The two radii interpolate over the layer. Bow adds a parabolic bulge
  peaking halfway. Advance moves along the axis. All distances are
  metres before power scaling.
- On a volume without a fixed length, `"wake":0.12` connects the head to
  the point 12% of the path earlier, relative to the same anchor. Use a
  small taper for a soft tail. This costs one capsule, sampled analytically.
- For a status give the moving layer a finite duration. For particles
  use a positive rate so the source keeps moving after the first burst.

**Flowing textures for spells and liquid**

Give a volume or liquid a positive `flow_scale_m` to choose the width of
its main eddies in metres. A growing bolt or an arm made of water can now
stretch without stretching the grain. Zero keeps the original materials.
When upgrading a Rust struct literal, add `flow_scale_m: 0.0` for the
original look. Constructors and JSON already default to zero.

- **Fire** looks hottest where turbulent fuel mixes with air. Start at
  0.12 m for a torch, with density around 0.7. For a whip, tune the width
  against its thickest section. Thin ends will naturally lose detail.
- **Cloud and smoke** catch light on ridges. For a funnel, give each
  section a flow tangent to the curve. Use a constant eddy width along
  the funnel so the texture moves continuously as the sections change size.
- **Liquid** uses its first blob's start as the texture origin. Keep that
  blob at the root and append splashes after it. Use `ripple` for the wave
  height, `detail` for the secondary chop, and `foam` for the broken white
  edges. Fine wavelets affect highlights without changing the silhouette.

A spell recipe can set the same value on any fire, smoke, mist, frost or
glow layer. Power scales the width with the rest of the effect.

```json
{"layers":[{"phase":"impact","at":"target","kind":"volume","look":"fire",
  "duration":0.55,"fade_out":0.25,"radius":[0.18,0.68],"flow":[0,1.2,0],
  "flow_scale_m":0.16,"detail":3.0,"turbulence":1.3,"erosion":0.75}]}
```

These materials share the existing 128³ noise texture. The additional
sampling cost grows with the number of covered pixels. Check a close
view and a distant view before enabling them across many effects.

**Input:** `frame.input.down(Key::W)`, `pressed(Key::Space)` (this frame only),
`mouse_down(MouseButton::Left)`, `move_xz()` for WASD, `mouse_delta()`.
`FlyCamera` does all of it for a free camera.

**Game UI (HUD):** one call each on `frame.ui`, every frame you want it shown.
`frame.ui.text(Anchor::TopLeft, format!("Coins: {coins}"))` writes shadowed
text in a corner or edge (`text_styled` adds size and colour);
`frame.ui.bar(Anchor::BottomLeft, "Health", hp, 100.0, rgb(200, 60, 60))`
draws a filled bar with the numbers on it; `frame.ui.crosshair()` marks the
middle; `frame.ui.menu("Paused", &["Resume", "Quit"])` dims the screen and
returns the index of the button clicked. Items on the same anchor stack
instead of overlapping. For anything else, `frame.ui.ctx()` is the full egui
context: panels, buttons, images, `frame.ui.modal(...)`.

**Skinned game UI (`UiSkin`):** a HUD and game pages with a look of their
own, drawn from data. `let skin = UiSkin::load("ui/skin.json")?` once (or
`UiSkin::moon_glass()`), then every frame
`let ui = frame.ui.skin(&skin, frame.time).design_height(900.0)` and
widgets placed in design units (`ui.at(Anchor::TopRight, vec2(250.0, 52.0))`
measures from a corner): `ui.portrait(id, at, &Portrait { .. })` (a ring
with crescent health and power gauges, frost creeping over at low health, a
threat ring), `ui.hotbar(id, &Hotbar { .. })` (sockets on an arc; cooldowns
frost over like a moon's phase and a glint runs round when they clear; an
on/off power that is on, `AbilitySlot::active`, is lit with a warm breathing
halo and rim; it returns the clicked and hovered socket), `ui.target(..)` (portrait, name,
health and cast; `Target::toward_deg` puts a small pointer on the portrait's rim towards
the target, clockwise from straight ahead, so the player sees which way to turn;
`Target::astrolabe` adds a moon-glass half-ring over it with an arm that swings as Tab
moves on), `ui.compass(..)`,
`ui.buffs(..)` (breathing glows; `ui.buffs_hit(..)` also returns the clicked one, so a click can end the player's own buff), `ui.pips(..)`, `ui.notched_bar(..)`,
`ui.rate_chevrons(id, at, &RateChevrons { color, level, count, boosted, idle })`
(a stack of chevrons for how fast a pool refills: one lights per `level`
1.0, the next partly, a glow runs up faster as it quickens, a gold rim for a
boost, the bottom one turns down for a drain; returns a hit for a tooltip),
`ui.round_button(..)` (glyphs: `Bag`, `Close`, `Swords`, an image or text),
`ui.round_toggle(.., on)` (the same button, lit with a warm breathing halo
and a bright ring while `on`: auto-attack, a stance), `ui.log(..)`, `ui.tooltip(..)` (unfolds like a leaf),
`ui.toast(..)`, `ui.paragraph(at, width, text, style)` and `ui.paragraph_colored(.., color)` (wrapped text; each returns the height used, and `ui.paragraph_height(width, text, style)` measures it first, to size a row or a panel before drawing: a long item name over two lines), `ui.notice(at, title, detail, age, life)` (a glass pane with a title and a line, fading in and out: "Screenshot saved"; draw it on `ui.above()`, which paints over everything else of the skin this frame), `ui.menu_bar(id, &MenuBarLayout::fit(n, left, right, y,
radius), &[MenuIcon { glyph, name, key, open }])` (a slim brass rail with one
small glass button per game window hanging from it, its key under it and
"Name (Key)" in a tooltip, the open window's button lit; returns the clicked
and hovered button: players click instead of learning keys, and learn the
keys as they go); for pages `ui.dim`, `ui.glass_panel`, `ui.orrery` with
`ui.hex_slot` and `ui.item_cell` (drag and drop: `dropped_from` names the
slot an item came from), `ui.book` with `ui.ink_text`, `ink_label`,
`ink_image`, `ink_stroke` and `ink_rule`, which write themselves in when the
book opens; `ui.ink_words` writes text whose `[keywords]` stand out in a
palette colour and can be clicked (`InkWords::clicked`), for a person's words
in a dialogue. The skin file is JSON merged onto the built-in moon-glass skin
(`engine/src/ui_skin/moon_glass.json` lists every key): a `palette` of named
colours, `fonts` (TTF files), `materials` made of layers (flat, `linear` or
`radial` gradients, and the textures `cracks`, `frost`, `paper` or an image
file, each optionally pulsing), `text` styles, `motion` (seconds per turn of
the rings, orbit of the moons, sway, breath, mote rate...) and `shape`
numbers (`shape.filigree` 0..1 engraves the brass: rivets, scrolls and
leaves round portraits, buttons and the ability arc, armillary bands turning
round big portraits; `shape.star_chart` puts that many twinkling stars, with
tropics and an ecliptic, under the target astrolabe's glass; 0 turns either
off). Colours are `#rrggbb`, `#rrggbbaa` or a palette name, with `@0.5`
for alpha. Everything idles gently on the game clock (verify runs give the
same pictures); `skin.set_reduced_motion(true)` stills the loops and makes
event animations instant for players who want that. `examples/ui_skin`
shows all of it, with a second skin file (`K` switches).

Front-end screens (a main menu, character select and creation, a pause
menu, options) use menu widgets on the same skin: `ui.button(id, rect,
"Begin", ButtonKind::Primary, enabled)` (`Normal`, `Primary` for the one
main action, `Danger` for delete and leave), `ui.slider(id, rect, "Height",
"1.72 m", &mut value, lo..=hi)` (label and what the value means above a
brass track; the knob glides when code sets the value), `ui.choice(id, rect,
&["Woman", "Man"], &mut index)`, `ui.swatch(id, at, radius, colour,
selected)`, `ui.text_field(id, rect, &mut name, "hint", max_chars)` (returns
`changed`, `submitted` on Enter, `focused`), `ui.medallion(id, at, radius,
glyph, label, picked, enabled)` (a crest or sigil to pick; the picked one
glows and its ring turns), `ui.card(id, rect, selected)` (a glass card to
click; draw its contents over it) and `ui.titled_panel(rect, "People")`.
Their text styles (`button`, `caption`, `value`, `field`, `medal`,
`heading`...) are in the skin file like the rest. `UI_SKIN_VIEW=menu` (or
`N`) in `examples/ui_skin` shows them as a character creation panel. Escape closes the
window by default; a game with its own pause menu calls
`world.set_escape_quits(false)` and reads Escape itself (it still closes
modals and releases a locked pointer first).

**Saving on window close.** By default the window close button and
Alt+F4 exit immediately. Call `world.set_handle_close(true)` during setup
to handle them in the game. Poll `world.take_close_requested()` each
update, including while paused. Repeated requests before the poll count
as one. Run the same save or confirmation flow as your Quit command, then
call `world.request_exit()` when ready. The window stays open if you cancel.
Set `world.set_escape_quits(false)` separately if Escape opens your menu.

**Screenshots:** `world.queue_screenshot("shot.png")` writes the window,
UI included, once this frame is drawn. `world.take_screenshot(Screenshot::new(path))`
chooses more: `.without_ui()` keeps the picture before the UI is painted (no
HUD, windows, names over heads or floating numbers: the world alone), and
`.in_background()` writes the PNG on a worker so the frame waits only for
the GPU's copy, not the encoding (a player's screenshot key, without a
hitch). Background results come back through `world.take_written_screenshots()`
(the path, or why it failed); the run waits for pictures still being written
before it ends.

**Back to the menu without restarting:** `world.reset()` starts the world
afresh, as a new program would have it: entities and components, models,
lamps, terrain and the world stream, water, sky and weather, physics,
characters, navigation, crowds, spaces, particles and effects, decals,
prefabs, textures and materials go, and playing sounds stop. The program's
settings stay: the startup `Settings`, the display and quality settings as
they are now, close and Escape handling, the loading screen, the hitch log,
the sound device with its volumes and mute, the game clock and a verify run's
checks. Ids keep counting, so an old `EntityId` is an error afterwards, never
another thing; the renderer drops every GPU copy of the old scene before the
next frame, and the old scene is freed on a background thread. Drop your own
state of the session with it (keep it in one value you replace), then build
the menu again as on the first frame. `world.generation()` counts resets.

**Windows and input in the skinned UI.** Every window, book and modal
question goes through `ui.window(Window::titled(id, rect, "Cheats"))`
(`Window::book(id, rect, spread)`, `Window::glass(id, rect, radii)`,
`Window::bare(id, rect)` for a frame you draw yourself; `.modal()` dims and
blocks the whole screen, `.no_close_button()`, `.no_escape()`). It lays a
floor under the window, draws the frame, title and close button, and returns
`WindowOut { rect, book, closed, .. }`: `closed` is the close button,
Escape, or another page that opened. A window takes the screen: what was
drawn before it (the HUD, names over things, another window) is neither seen
nor clicked while it is up, and only one page is open at a time, so windows
never collide. Two kinds live beside others: a small panel used while playing
(`Window::glass`, or `.beside()` on any look; the HUD stays), and a question
about the page under it (`.modal().over_page()`; the page stays, dimmed). Say
how dark the world gets with `.dim(0.8)`; a `ui.dim` before the window is
cleared with the rest. Draw the HUD first, then panels, then pages; a hint
drawn later asks `ui.page_open()` (`frame.ui.page_open()`). Input follows drawing order everywhere: a click goes to the topmost
widget under the press, and is a click when the release lands on the same
widget, whatever frames lie between; a second click on the same widget
within `DOUBLE_CLICK_S` (0.4 s), close to the first, also sets
`Hit::double_clicked` (and `ItemHit::double_clicked` on item cells: buy,
sell, equip); the wheel goes to the topmost
`ui.wheel_rect(id, rect)` (a list, a map) unless a window lies over it;
Escape goes to the topmost window only (modal first), and
`frame.ui.escape_for_game()` says when no window took it (read that, not the
Escape key). `frame.ui.pointer_over_ui()` says whether the pointer is on the
UI; Engine already clears `frame.input`'s mouse then. Widgets are known by
their ids: an id used twice in one frame is printed once (`ui: widget id ...
used twice`). Never read the raw pointer (`primary_clicked`,
`any_released`) for a skinned widget: use its `Hit`, `ui.hit_rect`,
`ui.hit_disc` or `ui.block`.

Maps on the skin: `ui.texture(rect, tex, uv, clip, alpha)` draws a game's
own texture (map tiles uploaded with `ctx.load_texture`) in design units, in
order with the skin's shapes, so ink labels drawn after it sit on top;
`ui.texture_disc(center, radius, tex, uv_center, uv_radius, turn_deg, alpha)`
draws a round window of a texture (a minimap, turned with the player when
wanted) and `ui.dial(id, center, radius, north_deg)` the brass ring round it
(ticks, the four winds on studs, a glint of glass). `ui.compass_rose(..)` is
the same dial round an inked eight-point star, for a map page;
`ui.page_edges(rect, strength)` darkens a page's rim like old vellum over
tiles drawn on it; `ui.map_pin(at, MapPin::You(deg), alpha)` (also `Friend`,
`Foe`, `Quest`, `Spot`) marks things on either, and `MapPin::Pointer(deg)`
is a brass arrowhead for the dial's ring, pointing at something beyond a
minimap's rim. Solvane's world map and minimap are built from these.

**Procedural UI.** Use `UiShader::new(code)?` for a WGSL effect in an egui
rectangle. Define `fn shade(uv: vec2<f32>, p: array<vec4<f32>,8>) -> vec4<f32>`
returning linear RGB and straight alpha. The first UV is the top left,
the last the bottom right. The shader gets eight vectors per draw. Use
`shader.paint(&painter, rect, params)` in any layer, including the independent
loading screen. Create it once and clone it to reuse the pipeline through
the handover. Pass the frame time in a parameter for continuous motion.
Keep the shader self-contained, with no resources or entry points of its own.

`UiShader::pictured(code)?` may read one picture, given at each draw:
`shader.paint_picture(&painter, rect, params, &picture)` with
`UiPicture::new(width, height, rgba)?`, and in the code
`picture(uv) -> vec4<f32>` (linear light). The picture goes to the card once
and leaves with its last clone. Put `engine::brush::BRUSH_WGSL` in front of
the code to lay it down in brushstrokes (see "The view as a painting").

**A loading screen that never stutters:** `world.show_loading(LoadingScreen::new(paint).skin(&skin))`
hands the window to a thread of its own, which paints `paint(&UiFrame, &LoadingFrame)`
(egui, `ui.skin(f.skin, f.time)` included) and presents it at the display's
rate, however long the game's closure takes: load in big steps, or block.
`world.set_loading_progress(0.4)` feeds `f.progress`. Meanwhile the world is
still drawn, unseen, a few times a second, so its pipelines are built and its
data is on the GPU when it shows. `world.hide_loading(0.8)` gives the window
back and fades the screen out over the world (`f.alpha`, painted on the main
thread for those frames). `paint` runs on two threads, so it captures only
copies; the skin gets its own memory there (`UiSkin::detached`).
Pictures in it: `ui.skin(f.skin, f.time).image_texture(path, px, repeat)` gives
a skin image's egui texture for meshes of your own (a tunnel in perspective
lined with paintings, stone tiled along its walls); list those paths with
`LoadingScreen::images(&paths, tiled)` so the main thread reads them as well and
the fade shows them at once. A picture the game showed before the screen came
up (the same tunnel seen from the menu) shows on the screen's first frame too
when the skin was made with `UiSkin::share_images()`: copies of that skin, the
screen's detached one included, share the decoded images instead of reading
the files again; the engine lets go of them when the screen has faded out.
`world.loading_stats()` says how many frames the screen showed and its longest
wait. A screenshot (a verify shot) taken while it is up shows the screen: the
main thread presents that one frame itself. `examples/loading_screen` blocks for 0.4 s per step under one.

**Text in the world:** `world.set_label(npc, Label::new("Guard"))?` hangs a
name over an entity (`.color`, `.size`, `.above(metres)`, `.max_distance`,
`.hidden_by_walls(true)`). It follows the entity, fades with distance and
goes away on despawn (it is a component). Names never cover each other: in
a crowd the nearer keeps its place and one behind it steps up above it.
`.mark(Some(color))` puts a small bobbing chevron over the name, the sign of
a selected target: a marked name shows at any distance and keeps room for
its chevron in a crowd (`.mark_size(points)`; `Label` is a component, so
`world.get_mut::<Label>(id)` marks and unmarks it). `engine::hud::chevron`
draws the same chevron anywhere on an egui painter (for a target without a name).
`.look(NameLook)` says a second fact without changing the colour (a mob's
rank beside its level colour): `NameLook::PLAIN.scale(1.2).bold(true)
.edge(rgb(230, 190, 90), 2.0).glow(2.0)` draws bigger, heavier letters with a
thin dark line and a gold edge round them; `.italic(true)` slants them. Edge
and glow are points at a 14 point name and grow with the text; the skinned
target frame takes the same look (`Target::name_look`).
`world.float_text(point, "+10",
rgb(255, 215, 60))` rises and fades over a second: damage numbers, pickups.
`world.screen_point(point, width, height)` gives where any world point shows
on screen. `examples/gameplay` uses all of it.

**Finding z-fighting (flickering surfaces):** run any app with
`ENGINE_ZFIGHT=1` and every place where two faces lie in the same plane and
overlap is marked with a glowing magenta post, with a list in the console
(where, which colours, which meshes). It scans again whenever the scene
changes. In code, `world.check_z_fighting()` does the same once,
`world.find_z_fighting()` returns a `ZFightReport` without marking anything,
and `world.set_name(id, "rug")` makes the report say "rug / floor" instead
of entity numbers. Keep generated content clean in a test, with no window:

```rust
let report = ZFightCheck::new()
    .options(engine::zfight::Options::ground_at(0.0)) // bottoms resting on the ground never show
    .with("house", &house_mesh)
    .with("ground", &ground_mesh)
    .run();
report.assert_clean(); // panics with the worst spots
```

Fix an overlap by lifting the face a centimetre or cutting the hidden one away.
Faces inside closed shapes (built into a wall, pressed against a floor) are
left out, since nobody sees them; `Options::buried` lists them too.
Faces closer than 4 mm count (`Options::gap`); see `engine::zfight` and
`examples/zfight`.
After changing how a town, a camp or a room is
drawn, run `cargo test --release -p engine --lib no_face_of_a_town_flickers --
--ignored --nocapture` (about a minute): it builds towns of every people and
names the two source lines that drew each pair of faces.

**Finding things that hang in the air:** run any app with
`ENGINE_FLOATING=1` (or a radius in metres, `all` for everything) and
whatever touches neither the ground nor anything that stands on it is
marked with a cyan post and listed in the console: a stone beside its
wall, a lamp off its bracket, a rock over a dip. A mesh that stands once is
looked at piece by piece, so one loose plank in a big building shows; a
copy of an instanced model counts as one thing. In code:
`world.show_floating()`, or `world.find_floating()` for a `FloatReport`
without posts. The ground is the height field and the voxel terrain; a
game with ground of its own passes it in `FloatScan::ground`. Say what is
up there on purpose with `world.set_airborne(id, true)` (a bird, a hovering
stone; the engine's critters are). Shining
things (flames, runes) are listed apart and never make a report unclean.
What a streamed world's generator lays on its tiles is looked at the same
way without a camera: `world.lay_stream_tiles(centre, reach)` puts it there
at once.
In a test, with no window:

```rust
let mut check = FloatCheck::on_level(0.0); // the ground is y = 0
check.add("cart", &cart_mesh, Place::default());
check.add("lantern", &lantern_mesh, Place::new(0.4, 1.2, 0.0));
check.run().assert_clean(); // panics with what hangs, where, and how far from the nearest thing
```

Bodies within 2 cm hold each other (`Options::touch`), and a body within
6 cm of the ground stands on it (`Options::ground`); see `engine::floating`.

**Finding what one walks through:** what a scene draws and what it lets a
body bump into are two lists, and a thing missing from the second looks solid
and is not there. Run any app with `ENGINE_WALK_THROUGH=1` (or a radius in
metres, `all` for everything): every firm surface that a walker or a swimmer
can reach and that has nothing solid near it is marked with an orange post and
listed in the console. In code: `world.find_walk_through()`, with
`WalkThroughScan::ground` for a game with ground of its own. Leaves, weed that
swings, glass, cut-out pictures, flames, ropes and what is low enough to step
over are left out. Say what one passes on purpose with
`world.set_passable(id, true)` (a curtain, a heap of straw, a fern): no foot
is set down on it either. To give a thing
its body, take it from the model, not from a list of measures beside it:

```rust
let mesh = dome.build();
for b in solids::fit::fit(&mesh, 0.25) { // boxes round all it shows, its door left open
    let (at, half) = b.at(&place);
    world.add_collider_box(at, half)?;
}
```

Where long smooth boxes were laid by hand already (a hall's walls and stairs),
`solids::gaps::Gaps` picks of those boxes only the ones that close what the hand
left open: `world.add_solids(Gaps::on_land(laid, &height).close(&boxes, &place))?`
(`Gaps::new` where rock with rooms in it is the ground). What of a
box would lie on a floor or a tread laid by hand is left out.
A town and a camp from `prepare_town` and `prepare_camp` do so by themselves.

**Finding bodies that jump or shake:** run any app with `ENGINE_JITTER=1` (or
a radius in metres, `all` for everything). Every animated body and crowd
character is followed from frame to frame, its place, its heading and each
joint of its pose, and what moves far in one frame and hardly in the frames
round it, or goes back and forth several times a second, is printed with the
joint and the clip that played. A verify run fails with them. A body may start,
stop, turn and strike as fast as a blow goes, a big one no faster than a man. In a test, without a window,
`JitterCheck` looks at a world after each step and `jitter::Track` follows a
place and a heading that a rule gives:

```rust
let mut check = JitterCheck::new(None); // no radius: everything
for _ in 0..600 {
    world.tick_animations(1.0 / 60.0);
    check.look(&world, 1.0 / 60.0);
}
assert!(check.report().is_empty(), "{:?}", check.report());
```

A find in the place or the heading is the game's own (two rules that move one
body, a place set in steps of the server's tick, a height read from ripples the
body makes itself); one in a joint is its animation's.

**Finding lamplight that jumps:** a wall that goes from dark to lit in one
frame, with nobody at a switch, is a fault: a lamp was left out because its
room was not in view, or it shone through a wall. `light_jumps::LightCheck`
finds them in a test, without a window. Set the camera, then let it look after
each step of a walk; it asks the renderer's own rules which lamps burn and
which cast shadows, and reckons what reaches the surfaces in view. Solid
bodies throw the shadows, so give everything that is drawn a `BodyShape::Mesh`
body for the test, ceilings too, or it finds what nobody sees:

```rust
let mut check = LightCheck::new().eyes_of(player); // its own body is not in the way
for _ in 0..6000 {
    // ... walk, tick, set the camera ...
    check.step(&mut world, 1.0 / 60.0);
}
assert!(check.finds().is_empty(), "{:?}", check.finds());
```

A lamp may be turned up or down by 0.2 of an intensity in a frame. One that a
game switches on at once counts as a jump: let it rise.

**Finding faces seen from behind:** solid things are drawn from the front
only, so a wall without a back or a roof without a ceiling is not there for
someone who walks round it. `world.eyes_round(feet, 1.6, 25.0, 48, seed)`
walks from a person's feet, round corners and through open doors, and
`world.find_seen_from_behind(&scan, &eyes, &Options::default())` lists what
each line of sight from those eyes meets first from behind: where, how much
of the view it fills, and the eye that sees it best (for a picture). In a
test, with no window: `engine::behind::find` over `zfight::triangles`.

**Finding bodies drawn inside out:** a builder whose frame is mirrored turns
every face of what it builds, and one looks through the front of a rock into
its hollow. `world.find_inside_out(&scan)` lists every closed body whose faces
look inwards, from its geometry alone, without an eye that has to stand near
it. In a test, of one mesh: `engine::inside_out::find(&mesh.build())`.
Left out are the wall of a hollow inside a solid thing, which looks in rightly,
and leaves, webs and sails drawn from both sides, which have no inside.

An open strip has no hollow to measure: the rim of a pool, a kerb, a cushion
of moss with no underside. `world.find_turned_over(&scan, &|p| rock(p))` lists
those whose faces run the wrong way, so that one looks straight through them
from above. It needs no eyes: a face that looks down with nothing over it shows
its back to everybody who looks at it. The closure says where solid ground is
that is no mesh (the land, a cave's roof), so a thing fixed to a ceiling is no
fault. Leaves with a cut-out picture, custom materials and worn things are left out.

### Sound

Sounds are placed in the world: they come from their direction, get
quieter and duller with distance, are muffled behind walls (a ray from the
camera; between `Room`s by way of the doorways, where a shut door counts for
much and an open one for little), shift pitch when they move fast against the
ears, and echo like the space the camera is in. The engine works that space out by itself: open air,
a room or a hall (from `Room`s and their size), a cave (ground on most
sides) or under water (everything muffled).

```rust
let boom = Sound::load("assets/boom.ogg")?;               // wav, ogg, mp3, flac
world.play_sound_at(&boom, [10.0, 0.0, -30.0]);           // one-shot in the world
let engine = world.play_sound(&Sound::load("assets/motor.ogg")?,
    PlaySound::following(car).looped().range(3.0, 200.0));
world.play_sound(&click, PlaySound::ui());                 // straight to the speakers
world.stop_sound(engine, 0.5);                             // fade out over 0.5 s

// Music in layers that loop in step; intensity picks which ones play.
world.play_music(MusicTrack::new()
    .layer(Sound::load("music/pad.ogg")?)                  // always
    .layer_between(Sound::load("music/drums.ogg")?, 0.6, 0.8), 2.0);
world.set_music_intensity(0.9);                            // a fight: bring in the drums

world.audio_mut().set_bus_volume(Bus::Music, 0.5);
world.set_room_reverb(hall, Some(Reverb::HALL));           // instead of the guess from its size
```

**Aboard a ship**, or in anything that moves: place a sound on the entity, in
its own metres, and say how thick the air outside is. In empty space only what
is in the rooms one is in (everything of one interior) is heard. For a view
from outside the ears can stay aboard.

```rust
let pump = world.play_sound(&hum, PlaySound::following(ship).offset([2.0, 1.0, -6.0]).looped().range(1.5, 30.0));
world.audio_mut().set_air(pressure_hpa / 1013.0);          // 0: nothing from outside is heard
world.set_ears(Some(seat));                                // None: the camera's place again
```

**Live sounds** are made while they play: music composed on the fly, a
synthesizer, a stream. Implement `LiveSound` (its rate, and `fill` for the
next stereo frames) and start it with `world.play_live`; it is placed, faded
and stopped like any sound, and the mixer resamples it to the device's rate.
`fill` runs on the audio thread: keep it quick and send it commands through
a channel.

```rust
struct Hum { phase: f32, pitch: std::sync::mpsc::Receiver<f32>, hz: f32 }
impl LiveSound for Hum {
    fn rate(&self) -> u32 { 48_000 }
    fn fill(&mut self, out: &mut [f32]) -> bool {
        while let Ok(hz) = self.pitch.try_recv() { self.hz = hz; }  // the game's wishes
        for frame in out.chunks_mut(2) {                             // left, right
            self.phase = (self.phase + self.hz / 48_000.0).fract();
            frame.fill((self.phase * std::f32::consts::TAU).sin() * 0.2);
        }
        true                                                         // false: it is over
    }
}
let (set_pitch, pitch) = std::sync::mpsc::channel();
let hum = world.play_live(Hum { phase: 0.0, pitch, hz: 110.0 }, PlaySound::following(machine));
set_pitch.send(220.0).ok();
world.stop_sound(hum, 1.0);
```

**Streamed sounds** are files played while they are read: recorded music
and other long pieces. `Sound::load` holds every sample (60 MB for three
minutes); a `SoundStream` decodes a second or two ahead on a thread of its
own. It is a live sound, so it is started, placed, faded and stopped the
same way, and it ends by itself at the end of the file. Its clock tells
where it is, and `open_at` goes on from there later.

```rust
let piece = SoundStream::open("music/downs.ogg")?;         // wav, ogg, mp3, flac
let clock = piece.clock();
let music = world.play_live(piece, PlaySound::ambient().bus(Bus::Music).volume(0.3).fade_in(4.0));
// A fight: fade it out, and go on from the same bar afterwards.
world.stop_sound(music, 1.5);
let again = SoundStream::open_at("music/downs.ogg", clock.seconds())?;
world.play_live(again, PlaySound::ambient().bus(Bus::Music).volume(0.3).fade_in(3.0));
if !world.audio().is_playing(music) { /* the piece is over: pick the next */ }
```

**A microphone** (`Microphone`) gives what the player says: voice chat, a
level meter, a game that listens. It comes as mono samples at 48 kHz
whatever the device does; the device is opened on a thread of its own, so
`open` never holds a frame up. An error says why it cannot be heard (none
there, no permission, unplugged): show it. It listens for as long as the
value lives, so drop it when nobody is meant to be heard. Encoding and
sending are the game's; what comes back from others is a `LiveSound` on
`Bus::Voice` (`PlaySound::ui().bus(Bus::Voice)`), which nothing muffles. On a
web page it is an error for now.

```rust
let mut mic = Microphone::open(None)?;                     // the system's choice, or Some(name)
let names = Microphone::names()?;                          // on a background thread: it asks the system
let mut heard = Vec::new();
mic.read(&mut heard)?;                                     // once a frame, or `wait` on a thread of yours
let level = heard.iter().fold(0.0f32, |a, s| a.max(s.abs()));
if let MicState::Live(name) = mic.state() { /* it runs */ }
```

No audio files needed to start: recorded explosions, crumbling, digging,
knocks, splashes and loops for fire, streams, rivers, surf and wind — plus
rolling thunder (`Stock::Thunder`) — are built in
(`Sound::stock(Stock::Explosion, variant)`), and `Sound::explosion(seed)`,
`thunder(seed, closeness)`, `knock`, `fire_loop` and friends plus
`MusicTrack::procedural(seed, bpm)` are made in code. The engine also makes
its own sounds for explosions, digging, crumbling and shattering, fires,
splashes, hard impacts between bodies, and flowing water and surf near the
camera (surf only on shallows at the sea's own level, so rivers and lakes
never sound like a beach); `world.set_auto_sounds(false)` turns them off. See `examples/audio`.

### Quality and performance

```rust
world.set_quality(Quality::Medium);   // Low, Medium, High (default), Ultra
world.set_target_fps(Some(60.0))?;    // keep 60 FPS: lower the render scale, pull LOD and grass in, then drop GI, then AO
world.set_min_render_scale(0.67);     // the lowest render scale the tuner may use (1.0: never lower it)
world.set_vsync(false);               // uncapped frame rate (the title bar always shows FPS)
```

**Your own threads.** Work that builds things over many frames (meshes,
plans, textures) belongs on a worker thread: call
`engine::parallel::background_thread()` first thing in it, so the frame
always wins the cores. Work a frame needs every frame beside the calls on
`world` (stepping a traffic simulation, say) runs on an idle frame thread
with `engine::parallel::beside_frame(job, main)`: it starts at once, where a
thread started each frame can wait many milliseconds for a core. Loading work
that should use every core goes through
`engine::parallel::on_background_threads(|| ...)`: rayon loops inside it run
on low-priority threads of their own, beside the threads that stream the land.

**Hash maps.** Use `engine::fast_map::HashMap` and `HashSet`. They are the
standard ones with a quick hasher (the keys here are ids and grid cells, not
what a stranger sends); the standard names are a clippy error in this repo.

**Drawing beside the game** (on by default;
`Settings::default().render_thread(false)` draws every frame in step on the
game's thread instead): the drawing has a thread of its own. The game thread computes frame N+1 (your closure, animation, the
world's ticks) while the drawing thread draws frame N, so a frame takes
about the longer of the two instead of their sum. The two meet once a
frame: the game thread waits until the frame before is drawn, takes the
renderer back, brings the world's changes over to the GPU (the sync, as
before) and hands the next frame over as plain values: the camera and
settings (`View`), the frame's lists and the UI's triangles. Nothing of the
`World` is read while the frame is drawn, so nothing in a game changes: no
locks, no new rules for the closure. What you pay: the frame workers are
shared out between the two threads, and what the renderer reports back
(timings, exposure, what was in view) reaches the world one frame later.

Some frames are still drawn in step, on the game thread: every frame under
a loading screen, frames that take a screenshot or a capture, and frames of
a self-check. Verify runs, screenshot runs and runs on a fixed step always
draw in step, so they repeat exactly; `ENGINE_RENDER_THREAD=1` puts them on
the drawing thread all the same (to test it), `=0` keeps any run off it. A
verify report says how many frames went that way (`drawn_beside`), the CPU
trace has the row `wait for the draw` (the game thread's wait at the meeting
point), and a hitch entry of such a frame says `drawn beside the game` and
counts the wait, not the drawing, as the frame's work. A panic on the
drawing thread stops the game with its message, like one on the game thread.

**First uploads during play** (nothing to set): what arrives while the game
plays goes to the card a little per frame. A camp that comes into view
brings bodies with a dozen maps each, and a map costs about half a
millisecond to put up (its smaller copies are drawn and it is packed), so a
frame brings up a few maps of a waiting body, as many as it has time to
spare for, and the body's buffers in a frame of their own once its maps are there. The
body is drawn when all of it is there, a few frames later than it was
spawned (`skinned_waiting` in the hitch log counts the bodies that wait).
Under a loading screen, and in a verify run, everything goes up at once.
The hitch log and the CPU trace name the parts: `skinned.map_uploads` and
`skinned.meshes` for bodies, `materials.maps`, `materials.textures`,
`materials.table` and `materials.walk` for the textures of other things
(these still go up in the frame they arrive), and `maps.write`, `maps.mips`,
`maps.pack` for the steps of one map. Spawn what you can a little per frame
yourself: every new thing also costs its mesh, its rows in the renderer's
tables and its own setup in your game.

**Work that can wait.** A town coming into view, a person waking, new
pictures: each is small, but several in one frame are a jolt. Ask the frame
first. `world.when_spare("people", |world| ...)` does one piece if the frame
has time for it and gives `None` if not (ask again next frame); for a loop,
`world.spare_ms("people")` says how many milliseconds you may use and
`world.spend_spare(began)` what it took. Engine's own first uploads and land
tiles, a town's `HandOver::spare(world)` and the game's work share that one
time: what the frames before stood idle for (1 ms at least, 4 at most),
nothing in a frame that runs late already, and one piece after three
frames without any. The hitch log shows it as `spare.used`.

**The frame's threads on cores of their own** (Windows, machines with six
or more cores that have two hardware threads each): the main thread, the
drawing thread and the frame workers keep to one hardware thread of every
core. Two busy threads on the two hardware threads of one core each run at
about two thirds of their speed, and the system does put them there while
other cores are idle: on a six-core machine with twelve hardware threads
every part of the game update and of the drawing took a third longer with
the drawing thread on (game update 6.4 ms against 4.5 ms; with the threads
kept apart the frame of a fight went from 8.6 ms to 6.4 to 6.6 ms). Threads
that load and build are not kept off the second hardware threads: loading
uses every one and took as long as before. `ENGINE_FRAME_OWN_CORES=0` leaves the frame's threads where the
system puts them; `ENGINE_CPU_TRACE=1` says in its first line which holds.

**Occlusion culling** (automatic by default): meshes and instances hidden
behind others, such as the blocks behind a street wall, are not drawn. In
`OcclusionMode::Auto` Engine tries it whenever 32 or more meshes are in view,
keeps it while it hides at least 15% of them, and switches it off where it
doesn't (open fields), trying again later and less often each time.
`world.set_occlusion_culling(true / false)` forces it on or off;
`world.set_occlusion_mode(...)` picks any of the three. Hills and voxel ground
count as occluders too. The
depth prepass draws what was visible a frame ago, a depth pyramid is built
from it, and the GPU tests every other mesh's box against this frame's depth,
so a camera cut can reveal a hidden mesh immediately. The same pyramid
tests skinned characters, far crowd agents and water sheets. Colour and
motion use the same visible agents. When only hidden sheets need water,
the GPU skips the full-screen refraction and depth shader. Simulated
water, open sea and underwater effects keep their own checks. Shadow
maps and reflection probes use their own views.
`world.occlusion_stats()` says how many meshes were tested and hidden.

**Render scale** (off by default): `world.set_render_scale(0.75)` draws the
scene at 75% of the window's width and height (56% of the pixels) and lets
the TAA pass upscale it, like FSR 2 or Unreal's TSR. Any value from 0.5 to 1.0
works. Depth, AO, reflections and occlusion shrink with it; bloom, tone
mapping and the UI stay at full size. A still view gathers nearly full detail
over a few frames. Worth it at 4K, where the GPU time per pixel dominates.
With `set_target_fps` the scale moves by itself: frames that run slow step it
down (to `set_min_render_scale`, default 0.67) before anything else is
traded, and room to spare steps it back up, one step at a time and only
where the frame rate would still hold. LOD distances come back the same way,
and after them the GI and AO it held off. A raise that had to be taken back
makes it wait longer before the next, so a view that is a little too dear comes
to rest. Frames behind a loading screen don't count. The scale set here is the most it draws at. The hitch log's `gpu_draw` line shows `render_scale=`.

#### Slow results kept on disk between runs

What takes seconds to make and comes out the same every time (a town, a
continent's height map, dressed people) can be made once and read on the next
start. The optional crate `engine_shelf` is a folder of such pieces:

```rust,ignore
use engine_shelf::{Keep, Print, Shelf};

#[derive(Keep)] // most of Engine's own data is: meshes, maps, models, towns
struct Village { houses: Vec<Mesh>, wells: Vec<Vec3> }

// All pieces depend on this program and on every file in `data`.
let base = Print::default().and_program()?.and_stamps("data".as_ref())?;
let shelf = Shelf::open("cache", base, 2 << 30)?; // 2 GB at most
let village = shelf.fetch("village", Print::of(&seed.to_le_bytes()), || build_village(seed))?;
```

- **No version to raise by hand.** The `Print` is a hash of what a piece was
  made from. Another build of the program or a changed file makes all pieces
  anew, and the old ones are deleted when the shelf opens. A damaged file is
  made again too.
- **Off the main thread.** `fetch` reads or builds where it is called. Give
  `Shelf::writing` something that runs a job in the background, and who made
  a piece does not wait until it is packed and written.
- **Room.** When the folder is full, the piece unused for longest goes, but
  none that this run used.
- **Pieces with the same picture keep it once.** A list of 256 KB or more has
  a file of its own, named by its content, which every piece with that list
  reads. It goes when no piece uses it any more, like a piece.
- What two owners share (`Arc`, `Shared`) is kept once and shared again when
  read. `#[keep(anew)]` on a field leaves it out: it comes back as its
  `Default` (a cache, a lock). Ids of entities and textures belong to one run:
  never keep them.
- `engine_shelf::copy(&piece)` gives a piece as it would come back, for tests.

The streamed ground round one place is such a piece too:
`WorldStream::surroundings` gives it once everything there stands, and
`WorldStream::take_up` starts with it on the next run (`hold` the stream while
it is read). `ENGINE_STREAM_TRACE=1` prints what each job of the stream took.

#### Adaptive memory and texture resolution

`world.memory_pressure()` tracks the driver's current local video memory budget.
It moves up at 85%, 90%, 95% and 100% usage. Coming down takes six consecutive
census readings at least five percentage points below the entry threshold per
step. With no driver budget the pressure stays `Normal`. The renderer also
estimates incoming character, building and ground costs before choosing detail.
These are estimates. Driver allocations, compression, sharing and in-flight work
can change the actual cost.

- Houses and other sets with `set_lod_detail_unload` keep less unused detail
  in memory as pressure rises.
- From `Tight` onwards, streamed terrain can halve the cell count on each axis
  of outer tiles (quadtree levels 2 and higher). The old tile covers the area
  until its replacement arrives. Nearby voxels and collision stay unchanged.
- Animated models can use smaller vertex, morph, cloth and deformation buffers.
  Instances sharing a model use the finest detail needed by any view. A worker
  builds the replacement while the old model remains visible. The renderer
  switches at most one resident model per frame.
- Distant characters can use smaller maps even at normal pressure. The FPS
  tuner can also trim character and painted ground maps after three seconds
  of slow frames dominated by rendering. Render time includes waiting for the
  swapchain, so it only approximates GPU load. Twelve seconds near or above
  target allow a step back up. The stronger of memory and FPS reductions wins.
  Turning off target FPS leaves the distance and memory policies in place.

**Trying a small card on a big one:** `Settings::vram_budget_mib(4096)` (or
`world.set_vram_budget_mib(Some(4096))`, or `ENGINE_VRAM_BUDGET_MIB=4096` for
one run) makes the engine save against that budget where the driver's own is
larger, so a 12 GB card behaves like a 4 GB one. Without a driver budget the
engine's own count of what it holds on the card stands in for the driver's.
The `gpu memory` line (`ENGINE_FRAME_STATS=1`) says "saving as on a N MiB card".

`world.texture_mip_drop()` is the requested reduction (0–2 levels). Power-of-two
ground arrays go down to 256 px and character maps to 128 px, with smaller
sources left alone. Ground arrays give up their largest levels one array at a
time. Restoring detail uploads one layer per frame. The resource census includes
`gpu_compact_models`, `gpu_character_map_mib` (included in character memory)
and `gpu_ground_layer_mib`. These counts track steady allocations. A swap can
briefly keep both versions alive.

For a game-specific ceiling call `limit_texture_size(max_side)` on a `Mesh`,
`SkinMesh` or `TextureLayer` on the loading worker. This selects whole mip
steps before upload, preserving tile size, linear-light colour filtering and
normalized normals. The source files stay intact. The game must reload from
source to exceed this ceiling.

**Motion vectors** (automatic with TAA): things that move on their own write
how far each of their pixels moved on screen since the last frame, so TAA
(and the render-scale upscale) fetches their history from where they really
were: animated characters, the far agents of crowds, and every single mesh
whose place changed since the last frame (a sword in a hand, a thrown crate,
a turning windmill, a door, a cart). They stay sharp instead of smearing or
shimmering. Everything else, and instance batches and wind sway, reprojects
by the camera. `ENGINE_MOTION_VECTORS=0` turns them off to compare.

**Depth of field and motion blur** (off by default): a lens on the finished
frame, after TAA and before bloom.
```rust,ignore
// Sharp on what is at the screen centre (a creator, a dialogue), soft beyond.
world.set_depth_of_field(Some(DepthOfField::auto().range(0.8).falloff(5.0)))?;
// Or a fixed focus 12 m away, only the background soft, blur up to 8 px.
world.set_depth_of_field(Some(DepthOfField::at(12.0).far_only().max_blur(8.0)))?;
// Streaks along the motion: half the frame's movement (a 180 degree shutter).
world.set_motion_blur(Some(MotionBlur::default().shutter(0.5).objects_only()))?;
```
Depth of field gathers 32 taps in a disk, each counting where its own blur
reaches the pixel, so a soft foreground spills over a sharp background but a
soft background never over a sharp foreground. Motion blur follows the
motion vectors (characters, crowds, moving meshes; TAA on) and, unless
`objects_only`, the camera's own movement; it streaks within each surface
(an edge does not smear over what lies behind it). Pixel sizes are at
1080 p and scale with the window. `ENGINE_DOF=0|1` and
`ENGINE_MOTION_BLUR=0|1` force them off, or on with the defaults, to
compare (`ENGINE_CHARACTERS_LENS=dof|blur|both` in `examples/characters`).

**The view as a painting:** `world.set_painted(Some(Painted::default()))?` turns
the whole view into oil paint for a moment out of the ordinary: a step into a
picture, a dream, a memory. `amount` 1 is all paint; as it falls to 0 the
strokes lift one by one and leave the view itself. `stroke` is a broad
stroke's width as a share of the view's height, `wash` with `wash_share` a
colour the paint leans to. HUD and menus stay as they are. Depth of field and
motion blur rest while any of it shows. The brush itself is one WGSL function,
`engine::brush::BRUSH_WGSL`, for any shader: supply `brush_source(p)`, the
motif in linear light, and `brush(p, width, clock, stir)` gives the paint's
colour and which way its ridges lean. In a custom material it makes a canvas
whose strokes move, in a `UiShader` a painted passage over the whole screen.

**Sun shadows near and far:** three near cascades (12, 40 and 120 m at
2048 x 2048) and a far one for what stands taller than the land (towers,
bridges, aqueducts, big trees) out to `ShadowSettings::far_end_m`: 1.5 km at
`Quality::High` and up, 600 m at Medium, off at Low. The far cascade is drawn
every fourth frame and its still casters come from the cache below; voxel
ground and characters stay out of it (land far off is height-marched).
Its texels are a metre and more across, so meshes of 128 triangles and more
without an alpha-tested texture (rocks, props) cast
into it with a coarser cut of their own triangles, about a sixth of them, made
when the mesh is built: at the Oakhaven market those were three quarters of
the far cascade's cost. A mesh can name what casts there in its place, a plain
version or nothing (`Mesh::set_far_shadow`), as the houses of a city do.
While there is a far view (an open portal near the camera, or
`set_far_views`), a fifth cascade of 120 m is drawn round the first one,
every other frame, so the land seen through a doorway is shadowed too.
**Contact shadows** come with ambient occlusion: from every pixel a short
march toward the sun through the depth buffer finds what the maps are too
coarse for (a stone on the ground, a foot, a fold of cloth, the gap under a
bench) and takes the sun away there.
`AmbientOcclusion::default().with_contact_shadows(0.35)` sets their reach in
metres (0 turns them off). Compare with `ENGINE_FAR_SHADOWS=0`,
`ENGINE_CONTACT_SHADOWS=0` and `ENGINE_SHADOW_MAP=1024`; see
`examples/shadows`.

**Cached static shadows** (on by default): each sun cascade keeps a second
map with only the casters that don't move (meshes and instance batches
unchanged for half a second that don't sway in the wind, or swaying trees in
calm weather and far cascades, plus voxel ground). While none of them changes
and the cascade stays anchored, that map is reused and only moving things are
drawn on top — skipping both the depth copy and the live render pass when no
dynamic casters are present. Empty or swaying-dominated near cascades draw
plain automatically. `world.set_shadow_cache(false)` or
`ENGINE_SHADOW_CACHE=0` turns it off.

**Stored ground** (on by default): the paint of a streamed ground with texture sets
(`with_ground_layers`) is worked out once and kept on the card, instead of for every
pixel of every frame. Six square rings of 4096 texels lie round the camera, the
inner one with 3.9 mm texels, each next one twice as wide; the ground out to about
230 m is read from them. As the camera moves only the tiles that come into reach are
painted, at most eight a frame, by the ground's own shader, so it looks as it does
without. Steep faces, dug ground, caves, snow, glowing cracks, the land past the
rings and a tile that is not painted yet are worked out in the frame as before. It
takes about 225 MB of video memory, which the engine gives back while the memory is
short and takes again when there is room. `Settings::ground_store(false)` or
`world.set_ground_store(false)` turns it off, `ENGINE_GROUND_STORE=0` for a
comparison; see `examples/painted_ground`.

**Far shadows on alternate frames** (on by default): the near sun cascade is
drawn every frame, the middle and third ones take turns (the far cascade
every fourth frame), so each frame draws two or three shadow maps instead of
four. A cascade not
drawn this frame is shaded with the matrix its map was drawn with, so its
shadows stay right, one frame old; it is drawn at once when the sun turns or
the camera moves a tenth of its radius. An animated body that walks is looked up in a
kept map where it stood when that map was drawn, so it does not flicker in its own old
shadow; the shadow it throws on the ground is still one frame old. `world.set_shadow_cascade_refresh([1, 1, 1])`
draws all three every frame again.

**Shared mesh buffers** (automatic): every mesh's vertices and indices live
in a few large GPU buffers ("pages") instead of two small buffers each, as in
Unreal or Frostbite, and so do their instance transforms. A draw names its place in the page, so neighbouring
draws keep their bindings. A mesh's room goes back to its page when the mesh
is removed.

**Multi-draw** (automatic where the GPU supports it, which every Vulkan and
DX12 card does): the world pass and the depth prepass send their opaque
meshes as one `multi_draw_indexed_indirect` per texture and buffer page, the
per-mesh arguments in a GPU buffer. Meshes the occlusion test decides take
their arguments straight from its output. In occlusion_city the 1,697 towers
in view go out in 5 calls instead of 1,697, and the CPU spends about 2 ms less
per frame on the world. Shadow maps (sun cascades, their static cache and
lamps) draw their casters the same way. In the main view, GPU-culled
instanced props join them: the cull copies each batch's draw arguments into
a packed list ordered by texture and buffers, so batches that share them go
out in one call (lod_forest: 38 batches in 4 calls). Shadow views still draw
those one by one.

**GPU instance culling** (automatic):
an instanced batch whose bounds cross a view's edge has its instances tested
on the GPU, and only those in view are drawn. Each view culls all such
batches with one reset and one compute dispatch per instance page: a job
table lists every batch's ranges and each workgroup looks up its own, so the
CPU cost does not grow with the number of batches. The kept instances go
into compact pages that mirror the instance pages slot for slot, and every
batch's draw arguments sit in one shared buffer. `ENGINE_CPU_TRACE=1`
prints the views, batches, dispatches and instances culled per frame.

**Texture arrays** (automatic where the GPU supports them; Vulkan and DX12
cards do): every mesh texture set sits in one material table, the four maps
of up to 4,096 materials in GPU texture arrays and their factors in a buffer.
Each instance carries its mesh's slot, so the multi-draws above no longer
split by texture, only by the sampler kind (baked albedo or imported
material). In occlusion_city with 16 facade textures
(`OCCLUSION_CITY_TEXTURES=16`) the towers go out in 5 calls instead of
1,696, with the same picture. Shadow cutouts (textured foliage casters)
still split by texture. `ENGINE_TEXTURE_ARRAYS=0` turns it off.

Only the table slots in use are bound (on GPUs with partially bound binding
arrays): wgpu checks every bound texture each time a pass binds the table, so
binding all 4096 slots cost about a millisecond of CPU per pass.
`ENGINE_PARTIAL_TABLE=0` binds them all, to compare.

**GPU scene** (automatic with multi-draws): every opaque mesh lives on the
GPU as a row that stays there from frame to frame; the CPU writes a row only
when its mesh changes (moved, new, hidden by a room). Each frame the GPU
tests every row against the view, and against the depth pyramid when
occlusion culling is on, and writes the draw arguments itself: what was seen
last frame draws first, then the rest that turns out visible. The CPU no
longer sorts, uploads or reads back the candidates, and no longer walks
every mesh for the second depth pass. Where the GPU can (Vulkan and DX12
cards), it also decides how many draws each multi-draw issues: it packs the
visible meshes of each group together and counts them, so hidden meshes cost
no draw at all (`multi_draw_indexed_indirect_count`; `ENGINE_DRAW_COUNT=0`
draws every row, hidden ones with no instances). Not on Mesa's software
driver (lavapipe, used by verify runs and CI): it carries an empty count over
to the draws after it, which hid instanced props up close, so there every
row is drawn. `ENGINE_GPU_SCENE=0` turns the GPU scene off.

**GPU shadows** (with GPU draw counts): the shadow-casting meshes live on
the GPU the same way. One compute pass tests every caster against every
shadow view drawn this frame (sun cascades, their static-cache layers, lamp
faces) with the CPU's own sphere test, and writes each view's draws; the
CPU no longer walks the casters per view. The static cache keeps working: a
cached cascade draws only the moving casters live, and its cached layer is
redrawn only when a static caster in its view changes.
`ENGINE_GPU_SHADOWS=0` turns it off.

**Long sessions: the resource census.** A frame rate that falls the longer
one plays is almost always something made and never freed. Textures made
from a mesh's albedo map are freed with the last entity that draws with
them, so streaming cells in and out keeps their number flat (before 0.048
they piled up: in a streamed city past the 4,096-slot material table, and
video memory with them). `world.resource_census()` counts what the world
and the renderer hold (entities, LOD sets, textures, lamps, decals, crowd
agents, bodies, sounds, GPU meshes, batches, textures, table slots,
characters, geometry pages, video memory in MiB); its `Display` is one
`key=value` line for a log. The GPU side is counted about twice a
second. Log it now and then, or at each lap of a route that goes over the
same ground again: every number should level off.

```rust,ignore
eprintln!("holds: {}", world.resource_census());
```

**Video memory: what the driver says.** The driver does not stop a game
at the size of the card: past its budget, Windows keeps the overflow in
system memory and pages it in and out, and the frame rate falls (on an
8 GB laptop card, from 60 to 10 fps) with nothing failing. The census adds
the driver's own figures, `vram_used_mib` and `vram_budget_mib` (Vulkan's
`VK_EXT_memory_budget`; 0 where the driver doesn't say), and splits the
mesh memory into `gpu_geometry_mib` (vertex and index pages) and
`gpu_instance_mib` (instance buffers). The `gpu memory` line of
`ENGINE_FRAME_STATS` and the verify report (`memory`) show the same. Keep
`vram_used_mib` well under `vram_budget_mib`. `gpu_buffer_mib` and
`gpu_all_texture_mib` count every buffer and texture the program holds
(render targets and shadow maps too), and `gpu_memory_blocks` the blocks of
device memory they are cut from; `examples/town_churn` draws a town, takes
it out and checks that all of it comes back.

Material maps (material sets, imported albedo, character maps) and painted
ground layers are stored as BC7, a quarter of RGBA8, where the GPU can
sample it (every desktop GPU): they are uploaded and mipmapped as before, then a compute pass encodes every
level and the RGBA8 copy is dropped, so no CPU work per texel.
`ENGINE_TEXTURE_COMPRESSION=0` keeps them uncompressed, to compare. Close up
the stone of `examples/materials_up_close` changes in under 1% of pixels.

To find what holds the rest, the `gpu memory` log line
(`ENGINE_FRAME_STATS=1`) is followed by `gpu memory by name:` with the
largest groups of live buffers and textures by their label, for example
`buf mesh-vertex-page 329 MiB (20), tex shadow-depth-array 80 MiB (1)`.
When the mesh arena gives a page back (a town taken out), the draw lists,
bundles and shadow views that baked its buffers in are recorded anew, so
its memory really leaves; `gpu_pages_live_mib` in the census counts the
pages still alive anywhere and should match `gpu_geometry_mib`.

Mesh memory is kept small on its own: vertices lie on the GPU in 48 bytes
(normals as 16-bit fractions, colours as half floats, positions and texture
coordinates at full precision). A vertex's surface (roughness, strata,
noise, coverage) is a row in one table that all meshes share, 64 bytes for
each different surface; a whole town needs a few thousand. The table has
room for 65,536 different surfaces at once, so don't give every point of a
mesh a surface of its own. The shared vertex pages hold the meshes of
one square kilometre each (meshes drawn in many places share their own),
so when a game despawns a town its pages go back to the device with it
(a town's LOD sets count as one place too). Buffers and textures are cut
from blocks of at most 64 MiB, so freed memory goes back to the driver
instead of keeping a half-used 512 MiB block.

In RAM, a texture map that is finished is kept compressed and once for
each content (`MapBytes::pack`; `Mesh::prepare`, `limit_texture_size` and
`AnimatedModel::pack` do it), detailed LOD levels that may leave
the card are kept compressed for their return, and the lists of an
`AnimatedModel` are shared by its clones until one is changed
(`engine::shared::Shared`). So load a model file once and clone it: a clone
costs next to nothing.

What is only read when a model goes to the card waits in a temporary file
instead of RAM: the compressed maps, the compressed LOD levels, and a
character's morphs, colours and texture coordinates (`AnimatedModel::pack`,
`Shared::put_away`). The system keeps the file in its spare memory as long
as there is any, and it is gone with the program, crash or not. Reading such
a list like a `Vec` brings it back to stay; `Shared::read` only looks at it.
A program that cannot make the file (or `ENGINE_SPILL=0`) keeps the
compressed copies in RAM.

Finer knobs: `set_shadows`, `set_grass_scale`, `set_ambient_occlusion`, `set_global_illumination`,
`set_bloom`, `set_tone_map`, `set_haze`, `set_lod_bias`, `set_view_distance`.

Shaders never compile mid-game. Every render and compute pipeline is built
before the first frame, on all CPU cores at once; parts only some games use
(the clipmap ground, the GPU water simulation) build on worker threads at
launch and are ready by the time they show up. On Vulkan the compiled
pipelines are also saved to disk (`%LOCALAPPDATA%\Engine\pipelines` on
Windows, `~/.cache/engine/pipelines` on Linux), so the next launch skips the
driver compile. Nothing to call: it is automatic.

## Generators

| Module | Makes |
|---|---|
| `vegetation` | `tree_model(species, variant)`, `shrub_model(variant)`: three LOD meshes, wind, seasons. Leaves and bark are pictures with their own relief (`engine/assets/vegetation`: its README says how to replace a twig or a bark, with `tools/twig_sheet.py` and `tools/bark_sheet.py`); a far crown is up to 18 masses of foliage on crossed cards. Twenty species (`TreeSpecies::ALL`: street and forest trees, palm, umbrella-crowned `Acacia`, gnarled `Juniper`, weeping `Willow`, bottle-trunked `Baobab`, the dark conifers `Spruce` (drooping tiers, scaly bark) and `Fir` (level tiers, smooth blistered bark), and `Ponderosa` (a tall orange-plated stem, bare below, under an open crown of needle tufts; `examples/vegetation` `ENGINE_VEG_NEW=4`), and the Mediterranean `StonePine` (a tall bare reddish stem under one wide, flat umbrella of dark needle tufts) and `Olive` (a short, thick, twisted grey trunk under a loose, airy crown of silver-grey-green leaves; `ENGINE_VEG_NEW=12`), and the swamp's `BaldCypress` (a hugely flared, fluted foot, a tall stem and level limbs shrouded in curtains of grey Spanish moss that end well above the water; `ENGINE_VEG_NEW=13`)). `tree_model_in_bloom(species, variant, Bloom::new(rgb(150, 90, 230), 1.0))` colours the crown (blossom, or leaves of another world), near and far, all year. `stump_model(species, variant)` and `log_model(species, variant)`: deadwood in that tree's own bark, cut ends with growth rings (a stump stands with its foot in the ground; a log lies along +x, so give it a yaw), still in the wind. `fern_model(variant)`: a knee-high bracken rosette of arching fronds for forest floors and shady banks. `wild_plant_model(WildPlant::Gorse, variant)`: 51 wild plants by kind of land (`WildPlant::ALL`; the jungle's broad leaves and heliconias, fen sedge, cattails, cotton grass and mangroves, the wood floor's bluebells, foxgloves, brambles, toadstools, moss cushions and hollow logs, the warm coast's lavender, poppies, rockrose, gorse and broom, the desert's cacti, agave, Joshua and dragon trees, the heights' heather, bilberry, edelweiss and gentian), 0.1 to 25 m, flowers and fruit included, whose skins and sprigs lie on three rows of the same atlas. They stand by the thousand, so give those under 2 m `lod_levels_at(14.0, 40.0, 90.0)`, less for the smallest; one walks through all but the trees, the banana, the cacti and the log (`trunk_solid`, or `solids::fit` from the mesh). `ENGINE_VEG_STAND=Wild:Gorse,Heather` shows any at each level, `Jungle` the first eight. The meshes come from TreeGen Studio (MIT), see `engine/assets/plants/README.md`. `reed_model(variant)`: a clump of reeds (bulrushes), tall blades and a few brown seed heads, for the shallows of still water (stand it where the water is 0 to 0.5 m deep; `ENGINE_VEG_NEW=5`). The `Willow` weeps: tresses of thin leafy strands hang from its arching limbs nearly to the ground, the hem ragged and the trunk showing between them, near and far (`ENGINE_VEG_NEW=6`). `hedge_model(&Hedge::trimmed(), variant)` (or `Hedge::wild()`, `.bank(0.6)` for an earth bank, `.bloom(Bloom::new(rgb(246, 242, 228), 0.3))` for hawthorn in flower, `.height(h)`): a hedgerow section along x that joins its neighbours without a seam (a dark core under leaf cards, bare stems at the foot, leaves over open ends); `HedgeModel::places_along(&line, ground)` fills a line with sections, `place_between(from, to)` sets one between two points on the ground, `solid(&place)` stops walkers (`ENGINE_VEG_NEW=7` and `8`). Trees the opposite of pristine: `tree_model_decayed(species, variant, &Decay::fen())` hangs long grey-green moss beards from the limbs, greens the tops of the bark with moss and crusts it with pale lichen, and leaves a thin, ragged, dull yellow-olive crown; `Decay::dead()` is a bare lichen-crusted snag; set `moss`, `lichen`, `sparse` (0 full .. 1 bare) and `sickly` yourself for anything between (`shrub_model_decayed` for bushes). Seen over kilometres, give such a tree `lod_levels_past(40., 120., 600., 2000.)`: from 600 m on it is a trunk under a few masses of foliage, a fifth to a tenth of the triangles. `deadwood_model_mossy(species, variant, log, lichen)`: stumps and logs mossed over (`ENGINE_VEG_NEW=9`, a fen wood; `11` looks up into a fen oak's moss). Woods a fire swept through: `Decay { char_m: 1.6, .. }` chars the bark black from the foot up to about that height, with a ragged edge (white birch too), and `deadwood_model_charred(species, variant, log, char_m, lichen)` burns stumps to that height and logs in long black patches (a birch in the fen wood shows it) |
| `rocks` | `rock_model(shape, seed)`: boulders, blocks, slabs, spires with LOD |
| `walls` | `drystone_wall(&WallSpec::default().height(1.4), seed)`: dry-stone field walls built stone by stone (courses that break joint, through-stones, closed ends, a coping of stones on edge), three LOD meshes; place sections with `set_lod_places` and give them bodies with `World::add_collider_box` (`examples/drystone_walls`) |
| `masonry` | `masonry_box(size, &Masonry::default(), seed)` and `masonry_arch(size, ..)`: cut-stone piers, ledges and arches built block by block in relief (chamfered and chipped edges, blocks a little proud or sunk, a few missing, deep joints over a dark core, interlocking corners, voussoirs with a keystone); about 50 triangles a block, so pair it with a plain far level in `spawn_lod_at`; texture it triplanar with a plain stone face and age it with `Growth` |
| `vegetation::ivy` | `IvyGrowth::new(Ivy::default(), seed)`, then `.climb(foot, along, out, width, height)` for vines up a standing face and `.hang(&edge, out)` for strands from a ledge or arch ring; `.build()` gives near and far meshes (`lod_levels()`) of glossy evergreen leaf sprigs from the vegetation atlas that light, sway and cast shadows like the trees |
| `vegetation::ledge` | `LedgeGrowth::new(Ledge::default(), seed)`, then `.edge(&lip, out, depth)` for each top edge of a ledge, parapet or ruined deck and `.settle_on(&stone)` to root it on the piece's own mesh (nothing over a missing block); `.build()` gives near and far meshes (`lod_levels()`): moss cushions that creep over the lip and hang down the face, and grass tufts that make a ragged fringe against the sky (broad blades far off, so the skyline keeps it) |
| Crested roofs | Set `site.culture.crested = true` before planning. Pitched homes use overlapping scale tiles, swept ridge fins and basalt or sunstone fronts. Inns and halls carry paired horns. The same crest runs through both detail levels. Try `VILLAGE_CULTURE=crested` in the village example. |
| `settlement` | `plan_town(&TownSite::new(seed, x, z, size, &height))`: a settlement from a seed and the ground it stands on, any size from a waystation (0) through hamlet, village and town to a capital (4) and past it: a market, roads out that follow the land, an outline that stops at water and cliffs, crooked lanes, plots facing the streets, houses by zone (tall timber houses round the market, cottages at the edge), a temple with its burial ground, an inn, smithy, bakery, stable, mill and crafts, and the yard fixtures people use (well, stalls, anvil, gardens, washing lines). `house_shape` gives every storey, window, door and chimney (for interiors); where a row of houses stops, the side wall that shows gets windows, corner stones and wall anchors (elves: half columns and blind arches) on its outside only, a temple's flanks buttresses, and `house_shape_in(&plan, &b)` gives the shape with those windows (for what a game hangs on the walls); `building_mesh`/`fixture_mesh` draw them; `draw::spawn_town(world, &plan, &height)` spawns it all as near and far LOD cells textured with texgen layers (`examples/village`); `spawn_town_with(.., TownLook { age, dress })` chooses how old it looks (moss on thatch and tiles, lichen on stone, rain stains on plaster, `material_growth`) and whether it is dressed (thatch laid in courses with rolled edges and ridges, half-round ridge tiles, produce, sacks and crates at the stalls, split-log stacks, hens round their house, greens in the garden beds, round-pole fences along the back yards (`dress::yard_fences`) ivy up some walls (`spawn_town_ivy`), boxes of flowers under windows, climbing roses arching over doors, and walls darkening towards the ground); `chimney_tops` gives where smoke rises. Each people builds its own way: `TownSite::culture` is a `Culture` (data, serde: how homes are built, roof covers, most storeys, hedges or fences); `Culture::halfling()` digs its homes into turf mounds (a front wall arched under the grass, a round door and round windows, a brick chimney out of the mound, grass hanging over the edge, wildflowers, pots by the door), roofs the rest with turf or thatch and bounds the yards with hedges (`VILLAGE_CULTURE=halfling VILLAGE_VIEW=home`). `Culture::coastal()` builds as a harbour town does: lime-washed houses over rubble limestone, low tile and slate roofs, painted shutters on every window, no jetties, bleached timber balconies, ground floors opened to the street in round stone arches (shops and doors in their vaults), and, when dressed, lanterns on iron brackets, pots of plants along the walls and rain streaks under the sills; each choice is a `Culture` field (`walls`, `pitch`, `washes`, `paints`, `timbers`, `shutters`, `jetties`, `stone_base`, `arcades`, `balconies`, `street_life`), rolled per building into its `Style` (`VILLAGE_CULTURE=coastal VILLAGE_VIEW=home`). Door steps keep to the house where a people builds so: with `Culture::wall_stairs` a flight of five risers or more runs along the front wall up to a landing before the door (`Style::side_steps`: from which side, the one the house's bench or trough leaves free; a fixture left in the way moves out before the flight) and never out into the street; it stays on the house's own front and stands out 1.2 m, shorter flights stay straight (they stand out less than a landing), as do the temple's, the seat's and a quay door's, and a smithy's where its forge and anvil take both sides of the door. `building::building_entrance` gives the landing, the steps, the slope a walker climbs (`EntranceRamp`: `foot`, `head`, `half`, with `top_at(u, v)` and `bounds()`, for flights straight out and along the wall alike) and `Entrance::way`, where a walker turns between the street and the door (`VILLAGE_CULTURE=coastal VILLAGE_STAIRS=wall VILLAGE_VIEW=stairs`). Other peoples live in quarters of their own: `TownSite::districts` holds `District`s (a `Culture` in a wedge round the market, from a share of the radius outward), and every building there builds that people's way (`Style::people` says whose). `Culture::dwarf()` builds low houses of dark basalt (`BuildingMat::Basalt`) under low slate roofs, with iron grilles on the windows, heavy lintels and door frames, massive chimneys and no flower boxes; `Culture::elf()` builds slender houses of pale cut limestone under steep green copper roofs (`RoofCover::Copper`, with standing seams) with spire finials, pointed hood mouldings over doors and windows and balconies (`VILLAGE_CULTURE=valenport VILLAGE_VIEW=dwarf|elf`: the coastal town with dwarf, elf and halfling quarters). Orcs build war towns (Grom-Vash): `Culture::orc_fortress()` lays huge rough-squared basalt blocks (`BuildingMat::Blockwork`) banded with courses of red sandstone (`Culture::bands`, `Style::band`) under flat roofs behind crenellated parapets with the beams' ends jutting from the walls (`RoofCover::Flat`), ragged hide awnings over the doors and hides hung from the parapets (`Culture::awnings`, `hides`), a stepped keep with fire cages on its towers even in a town (`Culture::fortress`), and `TownPlan::fortress` (`settlement::fortress::plan_fortress`): a duelling arena of stone terraces in the market in place of the well and stalls, open where the streets come in, braziers at the keep's, temple's, hall's and inns' doors and along the streets, banners, skulls on stakes, racks, drums, bone totems, chained standing stones outside each gate and bones strewn round them; `FortressPlan::fires()` says where to light lamps, its solids are in `town_solids` (`VILLAGE_SEED=1 VILLAGE_CULTURE=orc_fortress VILLAGE_SIZE=3 VILLAGE_VIEW=arena|keep|aerial`; a market too small for it gets no arena). In the field orcs camp: `settlement::camp::plan_camp(&CampSite::new(seed, x, z, radius, &height))` lays out a war-camp inside a ring palisade of sharpened stakes with gates, ridge and dome tents of patched hides around a bonfire, a fighting pit, a watch tower, pens, banners, racks, drums, skulls and leaning standing stones with chains; `camp_mesh` draws it and `draw::spawn_camp(world, &plan, &height, age)` spawns it as near and far LOD (`VILLAGE_CULTURE=orc VILLAGE_VIEW=gate|inside|aerial`). A scouting party, bandits or hunters camp in the open: `camp::plan_bivouac(&BivouacSite::new(seed, x, z, shelters, &height))` lays out a bivouac as the same `CampPlan` (no palisade): a cook fire with a spit on trodden ground, hide lean-tos on the sheltered side with two bedrolls each, logs to sit on round the fire, a bone totem with skulls and red rags, a drying rack, spears stuck in the ground, firewood, gnawed bones and skulls on stakes where one walks in; `BivouacSite::stones` stands uncut stones in an arc behind the totem, a place of rites (`VILLAGE_CULTURE=bivouac VILLAGE_SIZE=<lean-tos> VILLAGE_STONES=<n> VILLAGE_VIEW=camp|fire|aerial`). Camps say where their people are: `CampPlan::spots` (`CampSpotKind`: `Sit` facing a fire, `Sleep` on a bed, `Guard` at the edge looking out, `Cook` at the spit, `Chant` before the totem, `Stand` on free ground) so a game puts its creatures where the camp was built for them, `CampPlan::trodden` gives the circles of ground worn bare (for the ground's paint) and `CampPlan::solids()` what one cannot walk through, as posts (the palisade open at its gates, tent poles, fires, totems, logs), which `draw::spawn_camp_solids(world, &plan)` adds as collider boxes; every spot lies clear of them. The ground a town lies on, for streamed painted ground: `settlement::ground::TownGround::new(&plan, TownGroundStyle::for_plan(&plan))` answers per point which surface lies there (`paint(x, z)`: paved, gravel, trodden earth and muddy ruts as weights for four `GroundLayers`, and how much grass may grow), surfacing streets by kind (cobbles edge to edge; gravel on the wheel lines with grass down the middle; bare earth with the wheel lines worn into ruts) with trodden earth round doors, wells, stalls and work places and bare soil along the walls, and `height(x, z, land)` levels a pad under each framed house that eases back into the land (draw the town on that same height); `VILLAGE_GROUND=painted` shows it with weeds in the cobbles' joints. A town by the sea (`TownSite::harbour`, a `HarbourSite` on the shore, and `TownSite::water`) gets a harbour (`settlement::harbour`): a stone quay along the waterline paved with flagstones, timber piers on piles out to deep water with bollards and berths, cranes and cargo by the piers, nets and fish stalls along the quay, a way down from the market, and its tavern, harbour master, warehouses and fisherfolk fronting the quay; `spawn_town` draws it (`VILLAGE_CULTURE=coastal VILLAGE_VIEW=quay`, a town on a slope down to a sea). A walled town (a capital, or any `TownSite::wall`) gets `TownPlan::wall` (`settlement::town_wall`): a ring a little outside its edge, a gate where each road goes through, towers between; `Culture::rampart` says what it is: `Rampart::Stone` (dressed stone on a plinth, square towers with corbelled tops, merlons, arrow slits and banners, a round-arched gateway with voussoirs and oak leaves) or `Rampart::Palisade` (sharpened pine logs bound with iron on a fieldstone footing, a wall walk behind on posts, braced timber towers under shingle roofs with beacon baskets, `town_wall::beacons`, a timber gatehouse with a walkway over the road); `wall_blocks` says what it stops, `gate_leaves` gives the leaves to swing (`spawn_town` draws them open). `Culture::frontier()` builds as Oakhaven does: dark pine frames over fieldstone, steep shingle roofs, a palisade (`VILLAGE_CULTURE=frontier VILLAGE_VIEW=gate|walk|wallair`; `VILLAGE_WALL=stone` walls any town). A wall is older than the houses inside it: its pieces gather more moss, lichen and grime (`draw::wall_growth`, `TownPiece::weather`), its merlons are worn, broken down or gone here and there, its logs lean, silver unevenly and have split points, weeds grow along its foot and round the towers, and a fallen block lies in the grass now and then. The land that feeds a town: set `TownSite::farmland` and `TownPlan::farmland` (`settlement::farmland`) holds farmsteads on the roads out (a farmhouse, a barn and a stable round a yard, a post-and-rail paddock beside it, a well, trough, hayrack, woodpile, hens, garden and washing line, a track to the road), open fields of long strips in furlongs out to a reach that grows with the town (`farmland_reach`), farm tracks between the furlongs, a crop per strip (`CropKind`: wheat, rye, barley, oats in rotation, beans, cabbages and flax by the houses, ploughed and fallow land, hay meadows far out and on slopes, the paddocks' pasture), haystacks and fences (`TownProp`, drawn by `spawn_town`); `TownGround::paint` lays the crops on painted ground (standing grain as `grain`, furrows, crop rows, uncut meadows as `wild`; `TownGround::field(x, z)` says what grows where) (`VILLAGE_FARMLAND=1`, views `farm` and `fields`); the animals that live there come from `settlement::livestock::plan_livestock` (README "Herds"). Coarse paint maps (far off) now average several points per cell, so thin strips blur instead of speckling. Houses are built at game size, not real size (`town::HOUSE_SCALE` 1.5 on footprints, plots, lanes and radius; storeys 3.5 to 3.8 m, taprooms higher, halls 4.3 m and temples 7 to 8 m; doors and windows grow with the storey): a player and the camera behind them have room inside. Walk-in insides: `settlement::interior::plan_interior(&b, InteriorUse::Own)` furnishes every storey of a building (`enterable(&b)`: inns, shops, temples, halls, smithies, bakeries) by its trade, a taproom with tables and benches on 1.6 m walkways round a hearth and a bar, a shop with a counter, shelves and wares, a temple with benches facing an altar, a smithy with forge and anvil, bedrooms upstairs, stairs that one can climb from every floor (1.3 m wide, in an inn 1.8 m where they fit) (`InteriorPlan`: storeys, stairs, fixtures, the spots people stand, sit, serve and sleep at); `interior_mesh` draws it (lime-washed walls sooted towards the ceiling, joists and beams, flagstone or plank floors, window reveals, the daylight from the windows baked in), `interior_solids` and `interior_blocked` give what one walks into; `TownLook { interiors: true, .. }` draws the enterable buildings open (`open_building_mesh`) with their insides, the panes seen from inside glowing with the day (`draw::DAYLIGHT_GLOW_CHANNEL`, dim it at night); `TownLook { lit_windows: true, .. }` lights the windows of three houses in four, a little over half of each, from outside at night, close by and across the land (`draw::NIGHT_WINDOW_GLOW_CHANNEL`: 0 by day, 1 at night, in lamp colour; `VILLAGE_HOUR=21.5`) (`VILLAGE_VIEW=inn|shop|temple`); dressed, the tables are plank boards on trestles set with turned jugs, tankards, plates and candles, herbs dry on the beams, iron lanterns hang where `interior_lamps` says (put a lamp in each), and temples get banners, an altar cloth, candle stands and a runner up the aisle. An inn is built to be cosy: a wide open fireplace (stone jambs, an oak mantel with a shelf, firedogs, logs and a cauldron on a chain; two fur-covered armchairs and a rug before it, firewood beside it), round tables with four stools each, a kitchen walled off behind the counter with a doorway (`InteriorFixtureKind::Partition`; an open range with copper pans, a worktable with bread and onions, a shelf, sacks, a tub), straw on the flags, braids of garlic and onions among the herbs, and barrels, sacks and a chest along the taproom's free walls; the chimney is rough fieldstone to the ceiling and the furs are pelts with ragged edges; its spots say what people do there (`InteriorSpotKind`: `Serve`, `Drink`, `Warm`, `Cook`, `Play` beside the hearth for a bard, a `Game` pair of facing seats (`InteriorSpot::pair`), a `Lurk` seat in a corner), and `InteriorPlan::routes` are the server's ways from the counter to each table (`VILLAGE_VIEW=hearth|kitchen`). A town one cannot walk through: `settlement::solids::town_solids(&plan, interiors)` gives every building, fixture and wall as boxes (closed houses whole; open ones as walls with the door gap, floors, stairs, furniture and partitions; the plinth under them; a flight of steps, before the door or inside, as a slope through its noses, which a character walks smoothly, with a rail up the open sides of one inside; the town wall open at its gates), and `draw::spawn_town_solids(world, &plan, interiors)` adds them as collider boxes (`VILLAGE_VIEW=walkin`: someone walks up the steps and in through the inn's door). A town that comes into view while the game runs must not cost a frame (`spawn_town_with` takes a second or two: it is for loading screens): `draw::prepare_town(&plan, &height, look, solids)` builds the same town ready to spawn without a `World`, on a thread of your own (mark it with `parallel::background_thread()`; its loops run on the background workers), and `PreparedTown::spawn_some(world, &mut spawned, HandOver::default())` puts it into the world a little each frame (2 ms, 60 000 vertices and 64 collider boxes by default; `nearest_first(x, z)` starts where the player is), keeping what it spawned in a `SpawnedTown` (`despawn` takes the town out again). A port of AssetGenerator's `@futuremagic/settlement`; ships are not ported yet |
| `texgen` | `texture_layer(layer)`: 65 tileable albedo/normal/roughness layers (`FacadeLayer::Marble` for polished, veined floors). What towns and their furniture are built of (plaster, cut stone, rubble, oak, boards, thatch, tiles, slate, brick, iron, ...) comes from picture-made sets in `engine/assets/surfaces` (its README says how to replace one: `tools/surface_set.py`); the rest is computed |
| `scatter` | `Scatter`: deterministic places with clumping, ground snapping, filters |
| `stream` | `WorldStream` + your `WorldGenerator`: huge worlds streamed around the camera (diggable voxels near, height tiles to the horizon, populated tiles, water window) |
| `proc_terrain` | `ProcTerrain::gpu_clipmap`: endless terrain with lakes, painted with texgen layers (`with_layers(Some(TerrainLayers { .. }))`) and grown with grass (`with_grass(Some(Grass { height, density, distance }))`), `HeightField` to query it |
| `landscape` | `Landscape::new(seed)`: hills and caves as a mesh |
| `voxel_terrain` | Smooth, diggable voxel ground meshed on the GPU (`with_beach(top_y)` for sand along the sea) |
| `fracture` / `debris` | Shatter meshes into solid chunks |
| `physics` | `Body`, `BodyShape`, `PhysicsSettings`: rigid bodies on top of Rapier |
| `lamps` | `Lamp`: point and spot lights with shadows and flicker |
| `hierarchy` / `prefab` | Parent/child entities, bones, pivots; `Prefab` blueprints spawned whole |
| `save` | `World::save` / `load`: prefab things, bodies, lamps, dug terrain, your game data |
| `proc` | `Noise`, carving helpers |
| `props` | AssetGenerator `.fmpk` prop packs |

### Monumental trees

Run `cargo run -p great_tree` to explore a crystal city above a gorge.
Fourteen living trees carry the markets, orchards and observatories.
Twenty-seven bridges join them to each other and to the suspended court.
The example uses static figures to show scale. Below, the river drops
72 metres over four ledges. The banks, pools and six curtains follow
the same channel. Set `GREAT_TREE_HOUR` in decimal hours (default 15.6)
to see the light move across the canopy.

Move with WASD, hold the right mouse button to look, and hold Shift for
speed. In flight, E rises and Q descends. F puts you on foot on the original
bridge or returns you to flight where you stand. Walking uses the actual
floor triangles and slides against rails, columns, furniture and people.

| Key | View | `GREAT_TREE_VIEW` |
| --- | --- | --- |
| 1 | Valley | `grove` |
| 2 | Arrival, the default | `balcony` |
| 3 | Central spire | `court` |
| 4 | On the bridge, walking | `walk` |
| 5 | Market, walking | `market` |
| 6 | Above the court | `high` |
| 7 | From upriver | `arcade` |
| 8 | Split waterfall | `falls` |
| 9 | Upper cascade | `cascade` |
| 0 | River overlook, walking | `overlook` |

The `roots` and `gorge` views are also available. Set `GREAT_TREE_VIEW=tour`
to visit the ten numbered views in order, or `river` to see the gorge,
falls, cascade, overlook, balcony and valley. Each view lasts
`GREAT_TREE_HOLD` frames (default 3). Capture frames 3, 6, 9 and so on.

The verifier checks the floor and clearance around each trunk, at each entrance,
along every span and through the furnished bays. To check the routes
without a window run `cargo test -p great_tree -- --include-ignored`.

Set `GREAT_TREE_STYLE=arbor` to grow the second city with branching
supports, woven rails, hanging gardens and a crown hall over the gorge.
The example and games can share the optional `engine_canopy` crate.
On a worker, call `city::sites()?`, then `crossing::build(&sites, design)?`.
Give `Design::approach` a western street entrance in local metres and
turn off `figures` when the game supplies its own inhabitants. Use
`City::into_batches` to stream the assets at a common origin. For a save
or a server, `crossing::walk_plan` builds just the crossing and floor index.
`glass()` is the city's clear crystal. `stained_glass()` is the same crystal
glowing in the colours of its faces, for windows with light behind them.

To build another city, start with the tree sites and connections in
`canopy/src/city.rs`. The bridge ends cut the openings in each
terrace. The free arcs between them determine the room for pavilions.

1. Choose a stable seed, mature height (20 through 1000 metres) and the
   heading towards the next tree (degrees from +Z towards +X). Call
   `engine::vegetation::great_tree::GreatTree::plan` once. The standalone
   `engine_procgen` crate provides the same layout without window or GPU
   dependencies. Limb indices refer to this plan only. For a complete
   ring call `plan_for_terrace()` instead. It returns the tree and a
   `TerraceSite` with the centre at deck height and a minimum opening
   radius. It grows the low branches higher. Use that same plan for
   every visual detail level and check tall roofs against the canopy.
2. Build the route from `plan.landing()`. The deck centre, outward direction
   and usable radius are local to the tree. The support grows towards the
   deck from below. Clearance scales with height, so check character and
   building dimensions when using smaller trees. Branch radii and leaf
   envelopes describe growth, not exact collision surfaces.
3. On a worker call `great_tree::mesh(&plan, detail)?.prepare()` for the
   desired `TreeLod`. Hero, Mid and Far keep the same support and share
   the vegetation atlas. Foliage moves in the wind while the wood stays
   fixed. The game chooses when to swap detail levels. Spawn the result
   with `world.place_prepared` and give walkable decks their own bodies.

### A wood of giants

`GreatTree::plan_in_forest(spread)` grows the same old tree as one of a wood:
no approach and no deck, its crown closed all round, its boughs `spread`
times as long and its roots deep enough for a slope. `great_tree::forest_model`
makes a `TreeModel` of it in three levels, the far one of about a thousand
triangles, with a crown in any `Bloom` or green that turns in autumn. So it
is spawned, scattered and streamed like every tree, and `far_foliage` carries
the wood on to the horizon (crowns up to 60 m high).

- At 75 m and a spread of 1.3 the crown is about 70 m across: trunks 50 to
  60 m apart close the roof. A few common trees between them show the size.
- Give the levels distances of their own (`lod_levels_at(75., 210., 1150.)`):
  what `lod_levels` takes from the height is meant for a tree of 15 m.
- `great_tree::foot(&plan, 14.)` is the trunk and the roots alone. Fit boxes
  to it (`solids::fit::fit`) so that one walks round the tree and not into it.
- On a slope sink the tree by what the ground falls under its roots, less
  about 2.6 m, and leave it out where the ground falls more than 5 m.

Look at one with `ENGINE_VEG_STAND=Giants cargo run --release -p vegetation`.

### Curved walkways and 3D profiles

Run `cargo run -p high_walk` for two crossing paths, or set
`HIGH_WALK_VIEW=deck` to see the railing from above. Fly with WASD and
the right mouse button.

- Build an `engine::architecture::Walkway` on a worker from ordered
  points on the deck centreline and full widths in metres. Sample more
  closely where the path bends. Cross sections stay level across the path
  as it climbs. Tight inside turns that would fold the slab are errors.
- Use `edges()` to place attachments. For a rib, pipe or handrail, use
  `sweep` with a convex counterclockwise profile and a `Section` per sample.
  The initial up direction sets the roll. Each bend turns the previous
  frame with the tangent. Check tight bends for self-intersection. The UV
  coordinates follow distance around the first profile and along the path.
- Prepare the deck once. `FloorIndex::new` indexes that exact mesh for
  height queries before spawning, in the mesh's local coordinates. Restrict
  the query to the height interval reachable from the current floor. Keep
  ornaments out of this index. It does not check headroom or path connectivity.
  Use `Body::fixed()` on the spawned deck for physics and layered navigation.

### Structural masonry

Use `Architecture` for a piece that characters walk on or through. Its
mesh, local box colliders (pose and **half** extents) and visible doorway
come from one cut. A pointed wall is centred on X and Z, with the feet of
its jambs at Y=0. For a lancet, set a narrow wall on a sill. A matching
pointed barrel vault starts at the spring height and runs along Z.

```rust,no_run
use engine::prelude::*;

fn gate(world: &mut World, hall: RoomId, wall: Architecture, at: Vec3) -> EngineResult<()> {
    for &(mut pose, half) in wall.solids() {
        pose.position += at;
        world.add_collider_box(pose, half)?;
    }
    if let Some(corners) = wall.opening() {
        let q = corners.map(|p| p + at);
        world.add_opening(Opening::door(hall, None, q), true)?;
    }
    let id = world.spawn(wall.into_mesh());
    world.set_place(id, Place::new(at.x, at.y, at.z))?;
    Ok(())
}
```

For rotated modules, compose the same rigid transform with every pose and
corner. Retain the handles to unload streamed pieces. The visibility quad
bounds the whole opening through its point, including some stone. Use the
solid boxes for shelter rays. For a broken window with wind blowing along
+Z, restrict rain to the clear rectangle below the spring, for example
`RainBreach::new(at + Vec3::Y * (spring / 2.), Vec3::Z, Vec2::new(span, spring))`.
Add it with `world.add_rain_breach` only at an exposed opening.

A straight flight rises from (0,0,0) towards +Z. The curved variant bends
from +X towards +Z around Y by up to 180 degrees. Both are solid down
to the floor. Allow at least 0.8 m of width, 0.24 m of tread even at the
inner edge and 0.08–0.25 m per riser. Join a landing at the full rise.
A `slab` starts at its underside, so subtract its thickness when positioning
it. Build a broken parapet from separated short slabs so its gap is also
open to movement and sight.

Each structural stone costs 48 triangles of chipped faces plus 12 for
mortar. The structural modules use the course and block ranges, joints,
chamfer, chipping and tint variation. Keep openings explicit rather than
dropping random stones. Build in loading or on a worker, prepare the mesh
there with `Mesh::prepare`, and share repeated pieces. Use a simple far
LOD. For a joined two-storey route including a player-controller test,
see `joined_gallery_has_a_dry_route_and_a_clear_lancet` in
`engine/src/masonry/architecture.rs`.

### Round masonry: towers, columns, spires

`Architecture::tower` builds a round, tapering tower or column of curved
blocks in courses that break joint, chamfered and chipped like the rest of
the masonry: a lighthouse, a pillar, a wizard's spire. Its foot is at
`y = 0`, centred on X and Z. A `Shear` ends it on a slanted plane, `low` m
on one side and `high` m on the side the yaw `toward_deg` faces: with
`ragged: 0.0` the blocks are cut clean along the plane (a spire sheared by
a cataclysm), above 0 whole blocks fall out down to that far below it (a
column snapped in a storm). Inside the top band, rings of blocks fill the
round, so the cut or the break shows stone laid through, not a flat core.
The solids are two boxes turned 45 degrees (an octagon) up to the lowest
point of the top.

```rust,no_run
use engine::prelude::*;
# fn make() -> EngineResult<()> {
let m = Masonry::default();
let lighthouse = Architecture::tower(&Tower { radius: [4.5, 3.1], height: 26.0, shear: None }, &m, 1)?;
let snapped = Tower {
    shear: Some(Shear { low: 11.0, high: 16.0, toward_deg: 40.0, ragged: 2.5 }),
    ..Tower::column(2.2, 24.0)
};
let pillar = Architecture::tower(&snapped, &m, 2)?;
# Ok(()) }
```

About 50 triangles a block; a 26 m lighthouse is some 40 000. Build it on
a worker, `Mesh::prepare` it there, and give it a plain far level.
`examples/masonry_towers` shows all three (`MASONRY_TOWERS_VIEW=close` for
the cut face).

## Examples

```bash
cargo run --release -p <name>
```

| Example | Shows |
|---|---|
| `starter` | The template to copy: a track along a wooded hillside over a lake, with real air and clouds, painted ground, long grass, a crag, a wood and a fly camera (`STARTER_VIEW=crag`, `lake` or `wood` starts elsewhere) |
| `open_world` | An endless streamed world: continents, mountains, beaches, woods, huts and the sea to the horizon, generated around you as you fly (F very fast, click digs, B builds) |
| `island` | Everything together: a wooded island in an open sea with surf, characters on the beach, digging, swimming |
| `hello_mesh` | Building a mesh by hand (a little house) |
| `vegetation` | All tree species, shrubs and rocks in the wind |
| `lod_forest` | 12 000 trees with per-instance LOD |
| `sky_day` | A day passing under the physical sky |
| `texgen` | The texture layers (`ENGINE_TEXGEN_FAMILY=natural/ground/facade/roof/medieval`) |
| `voxel_destruction` | Digging terrain and shattering towers; K saves, L loads |
| `lamps` | A hamlet at night: street lamps, a camp fire, lit windows, a lantern walker and a sweeping searchlight, all casting shadows (L your own lantern, T shadows, N/M the hour) |
| `anim_states` | An animation state machine: idle, walk, jog, sword attack and talk chosen by rules on speed, a flag and a trigger; footstep sounds from clip events |
| `glass` | Coloured glass panes, a glass ball and glass cubes seen from every side, sorted far to near (`ENGINE_GLASS_YAW` holds the camera) |
| `materials` | Custom WGSL materials: a flowing lava pool, a flickering hologram and a force-field dome that ripples when the game says it is hit |
| `characters` | Walk, run and idle blending into each other, speed-matched; feet planted on stone steps by foot IK; sword swings on an upper-body layer while running (I toggles IK, B blending, L layer or whole-body clip) |
| `navigation` | Villagers find their own way around houses, walls, a fountain and crates and up stairs to a terrace; click sends everyone there, N shows the walkable area |
| `prefabs` | Carts built from parts driving with spinning wheels, a windmill turning its sails, a lantern carried in a hand; C drops carts that tumble whole, X removes them |
| `buildings` | A block of breakable towers: punch panels (click), blast (F), topple (T), pancake (P), rebuild (R) |
| `gameplay` | A walking character (WASD, Space) shoving a hinged door open, climbing stairs, picking up coins with trigger zones; a lamp swings on a rope; HUD, pause menu (P), names over things and floating "+1" |
| `ragdolls` | People strolling about: click knocks one flying, F a blast; they tumble, settle and get up (K keeps them down, G gets everyone up) |
| `crowds` | A thousand people walking about a town square: far ones instanced and GPU-animated, near ones full characters (N: near characters on/off, F: far mesh) |
| `moons` | A night under three moons of different sizes, colours, cycles and paths (Space: time, arrows: hour and day, M: one moon to compare) |
| `fog_volumes` | Colour grading and fog by zone: the camera flies from a warm old town into a smog-choked factory district and back (T: transition time, G: volumes on/off) |
| `decals` | Scorch marks, cracks, frost, impacts, paint and glowing power marks sprayed on terrain, a wall, a sliding block and people walking by (click sprays, 1-6 pick the kind, B the budget) |
| `occlusion_city` | 2 000 towers and 4 000 lamps on a street grid: occlusion culling skips the ones hidden behind the first walls (`OCCLUSION_CITY_VIEW=street/roof/air`, `ENGINE_OCCLUSION=0` to compare) |
| `interiors` | A city block of office towers, every floor furnished (about a million triangles); from the street only the rooms you can see through windows are drawn (C toggles culling, I interiors, click punches a wall open) |
| `reflections` | A rain-wet street between glass towers at dusk mirrors lamps, windows and chrome spheres; a polished hall's chrome ball shows the hall from a reflection probe (R toggles SSR, P the probe) |
| `zfight` | The z-fighting finder: a yard with four classic mistakes marked with magenta posts; F shows the fixed yard |
| `fixed_tick` | A 30 Hz simulation drawn smoothly at any frame rate, next to the raw steps; I toggles interpolation, 1/2/3 change the rate |
| `physics` | Crates, a brick wall, dominoes, rolling boulders and a sweeper; throw balls (click), blow things up (F), shatter (X) |
| `model_viewer` | Any glTF/GLB or `.fmpk` file: `-- path/to/model.glb` |
| `animated_animal` | Skinned glTF animation |
| `infinite_walker` | Endless clipmap terrain with a walker |
| `portals`, `portal_pair` | Spaces joined by portals |
| `material_showcase` | Procedural surface materials |
| `particles` | A camp fire, a forge throwing sparks and explosions that dig craters and blow towers apart into dust and chunks (click: explosion, 1/2/3: sparks, dust, debris, F: fire) |
| `audio` | Sound: a camp fire crackling from its direction, a cave and a stone hall that echo differently, a bell muffled by walls, explosions, and music in layers (click: explosion, 1-4: music intensity, M: music, K: knock, F: fire) |
| `vfx_showcase` | Particles, ribbons and spell effects |
| `batch_churn` | Instance batches that change, vanish and come back (a city size switch) |
| `fluids` | 3D water that pours, fills a basin, floats crates and follows a sideways pull |
| `materials_up_close` | Stone walls and floors from up close and far away: detail near the camera, no visible tiling |
| `eye_adaptation` | Eye adaptation: the view opens up in a dark tunnel and stops down again in the sun |
| `light_shafts` | Light shafts: low sun through a misty spruce wood and the windows of a ruin |
| `ui_skin` | A game HUD, inventory, journal and map drawn with a data-driven UI skin (moon-glass) |
| `spell_fx` | Spell effects as data: volumetric fire, smoke, mist and frost, looks that grow on bodies, glowing sigils and lightning, sounds, scaled by spell power |
| `drystone_walls` | Dry-stone walls built stone by stone: courses, coping, three details |
| `village` | A village planned from a seed: streets, plots, timber houses, temple, inn, smithy and yard fixtures |
| `shadows` | Sun shadows near and far: contact shadows under small things, towers and an aqueduct casting a kilometre away |
| `local_fog` | Fog that sits in places: mist in a hollow at dawn, dust in a ruined hall, a fog bank, lamps in the fog at night |
| `cloud_shadows` | Clouds that cover the sun: drifting cloud shadows over hills, a dimmed sun, rays from the gaps |
| `eyes` | Eyes up close: a wet cornea over an iris with depth, blinks, small darts, a gaze that leads the head |
| `portal_world` | A portal in a streamed world: look through to land kilometres away, walk through onto it |
| `critters` | Small life: butterflies, moths at lamps, songbird flocks that lift off, fireflies and midges |
| `loading_screen` | A loading screen that keeps moving on its own thread while the game loads in big blocking steps |
| `cliff_faces` | Gorge walls in beds and jointed blocks: rock on steep streamed ground (CliffFace) |
| `rift_planes` | A spell rift: a torn opening at a caster shows a small animated pocket world (its own space) with shader-animated surfaces and particles |
| `town_churn` | A town that comes and goes: its video memory comes back when it is despawned |
| `glow_cave` | Living lights and strange minerals in a dark cave: glow-jellies, wisps over a pool, glowing veins, geodes, crystals and a glow-worm ceiling |
| `masonry_towers` | Round masonry: a lighthouse, a spire sheared along a plane and a snapped column |
| `liquid_shapes` | A body of water made of blobs: a water spirit rising out of its pool, and a jet (FxLiquid) |
| `high_walk` | Follow a curved bridge with tapered ribs and cross beneath it |
| `great_tree` | Walk or fly through a city of crystal terraces and bridges |
| `waterfall` | Three GPU-animated waterfalls with spray and plunge pools |
| `signposts` | Signposts in the style of the people nearby, lettered with real names and distances |
| `screen_view` | A window in a dialog onto a small scene of its own: a figure casting on a training post, drawn from its own camera while the world goes on behind |
| `inscriptions` | Raised lettering and a painted passage on a curved gallery wall |
| `painted_ground` | Streamed land painted with texture sets: a cobbled market, a road, fields and a banded cutting; the paint kept in video memory (PAINTED_STORE=0 to compare) |
| `running_water` | Running water: a river that quickens from a pool over a riffle into rapids, and a brook running into it |
| `deep_space` | Open space behind the scene: a star list, the glow of a galaxy, suns, planets with air, clouds, city lights and rings, a giant of gas to dive into, four kinds of sun, eclipses, and the climb from the ground to orbit |
| `ring_land` | Land that curves: walk a ring in space whose ground rises ahead and closes overhead, with woods, lakes and walls |
| `zero_g` | Weightless movement: a suited figure that drifts, thrusts, turns any way, pushes off and walks a hull in magnetic boots |
| `ship_drives` | Exhaust plumes: a ship's drives with shock diamonds, side thrusters, the same ship as a spark kilometres off, and a rocket climbing through air |
| `long_ship` | A ship six kilometres long loaded in pieces: from a spark of a hull 40 km off down to hatches and lit windows under one's feet, with nothing missing on the way |
| `small_worlds` | Small round worlds one can walk all the way round: a green moon, a hollow one and a drum |
| `many_worlds` | Several lands in one world: small moons near each other and a tilted garden deck, each with its own ground, grass, trees and down, turning, orbiting and swaying with whoever walks there (World::add_land, World::set_land_place) |
| `wall_walk` | A room lived in on all six sides, a path that twists over, and gates between them: every character stands, runs and jumps by the ground's own up |
| `city` | A city planned from a seed: a river, a harbour side, an old town, towers, and every building down to its window frames and lit rooms |
| `planetfall` | Come down from orbit to the ground of a full-size planet and go back up, without a break |
| `star_flight` | Flying a ship through a whole solar system: to a moon, into its orbit, and by a leap to a ringed giant |
| `ship_decks` | Walk through a ship with 24 decks and thousands of rooms that are loaded as one goes |
| `space_rocks` | Asteroids, belts, airless moons and a comet, from a dot to under one's boots |
| `star_jump` | A jump from one star system into another: space bends round the ship, it is gone, crosses a place that is none, and the crew comes round under another sun |
| `vehicles` | A six-wheeled rover and a hovering car one gets into and drives: over broken hills, over a full-size moon and round a tiny one that turns |
| `camera_feed` | A live camera on a mast, its picture on a monitor: land, trees, a pool and a passing rover, ahead or straight down |
| `procedural_caves`, `populate_world`, `gpu_field_demo`, `ui_modal` | Caves, prop scattering, GPU density fields, UI |

`run_examples.py` (or `run_examples.bat` on Windows) opens a launcher with a button per example, plus ready-made variants (texture families, the Actors character, sunset, storm...). Add new variants to its `VARIANTS` list.

## Environment variables

Every program built on the engine understands these. They are debug and
comparison switches that override the game's `Settings` (a game should not
depend on them); `world.env_overrides()` and verify reports list the ones set.

Every on/off switch means the same: unset or empty is its default, `1`
(`on`, `true`, `yes`) turns it on, `0` (`off`, `false`, `no`) turns it off,
and any other value stops the program with a message naming the switch, so a
typo never quietly does nothing. Numbers that do not parse stop it the same
way. The engine reads them all through `engine::env` (`flag`, `number`,
`text`, `path`, `verify_run`); a game can read its own switches with it too.

| Variable | Effect |
|---|---|
| `ENGINE_WIDTH`, `ENGINE_HEIGHT` | Window size (default 1920 x 1080) |
| `ENGINE_GPU_CHECKPOINTS=0` | No GPU checkpoints (Vulkan, `VK_AMD_buffer_marker`, which NVIDIA's driver has too, else NVIDIA's `VK_NV_device_diagnostic_checkpoints`; on by default where the driver has one): with them a driver reset names the pass or part of the scene the GPU hung in, and with `VK_EXT_device_fault` what the driver itself says of it |
| `ENGINE_STOP_ON_HANG=1` | For finding what hangs a card (Vulkan drivers with `VK_AMD_buffer_marker`): the program ends itself as soon as one drawing step has stood unfinished for more than a second, before the system resets the card, and writes the step into `gpu-hang.txt` in the folder it runs from |
| `ENGINE_NO_DIALOGS=1` | No message box when the engine has to stop (GPU driver reset, a worker thread panicked): for test loops. The crash report (`World::set_crash_reports`, `crash-<time>.txt` in the folder the game runs from by default) is still written |
| `ENGINE_DXC_DIR=<folder>` | Folder with Microsoft's `dxcompiler.dll` and `dxil.dll`: needed to run on DirectX 12 (`WGPU_BACKEND=dx12`); without it a DirectX 12 start stops with an error naming this. Vulkan needs nothing |
| `ENGINE_SPILL=0` | Keep the compressed copies of maps, meshes and morphs in RAM instead of a temporary file |
| `ENGINE_SCREENSHOT=out.png` | Save frame `ENGINE_SCREENSHOT_FRAME` (default 3) to a PNG and exit |
| `ENGINE_SCREENSHOT_WAIT=1` | Wait for `world.mark_ready()` before counting screenshot frames |
| `ENGINE_MSAA=4` | 4x MSAA on top of TAA (default 1 while TAA is on: TAA smooths edges and costs 10-15% less at 4K; 4 when `ENGINE_TAA=0`) |
| `ENGINE_TONEMAP=aces` | Tone-map with ACES instead of AgX (`world.set_tone_map(ToneMap::Aces)` in code) |
| `ENGINE_OCCLUSION=0`, `=1` or `=auto` | Occlusion culling off, on or automatic whatever the game set (`world.set_occlusion_mode`), to compare frame times |
| `ENGINE_RENDER_SCALE=0.75` | Draw the scene at that share of the window and upscale (0.5 to 1.0), whatever `world.set_render_scale` says |
| `ENGINE_MULTI_DRAW=0` | Draw every opaque mesh with its own draw call instead of multi-draws, to compare |
| `ENGINE_TEXTURE_COMPRESSION=0` | Keep material maps and ground layers as RGBA8 instead of BC7, to compare pictures or memory (`=1` compresses on a software renderer too, which skips it by default) |
| `ENGINE_TEXTURE_ARRAYS=0` | Split multi-draws by texture instead of reading every texture through the material table, to compare |
| `ENGINE_PARTIAL_TABLE=0` | Bind every material-table slot (unused ones to fallbacks) instead of only the slots in use, to compare |
| `ENGINE_GPU_SCENE=0` | Build the opaque mesh draws on the CPU each frame instead of keeping them on the GPU, to compare |
| `ENGINE_MEGA_INSTANCES=0` | Draw opaque instanced prop batches via per-batch indirect culls instead of the unified GPU instance mega-buffer, to compare |
| `ENGINE_DRAW_COUNT=0` | GPU scene: draw every row (hidden ones with no instances) instead of letting the GPU count the visible ones, to compare |
| `ENGINE_GPU_SHADOWS=0` | Pick each shadow view's mesh casters on the CPU instead of the GPU, to compare |
| `ENGINE_LAMP_SHADOWS=N` | At most N lamps cast shadows (0 to 8), whatever the game set with `set_lamp_shadow_budget`, to compare frame times |
| `ENGINE_SHADOW_STILL_SWAY_FROM=N` | From sun cascade N on (default 2, 4 = never), trees and bushes that sway are cached as still shadow casters, to compare frame times |
| `ENGINE_SHADOW_CACHE=0\|1` | Turn the sun's static shadow cache off or on (on by default, `World::set_shadow_cache`), to compare frame times |
| `ENGINE_GROUND_STORE=0\|1` | Work the painted ground out for every pixel, or read it from the stored ground (on by default, `World::set_ground_store`), to compare pictures and frame times |
| `ENGINE_GI_LAMPS=0` | Lamps don't bounce in global illumination (another number scales the bounce), to compare |
| `ENGINE_CLOUD_SHADOWS=0` | Volumetric clouds cast no shadows on the land and air, to compare |
| `ENGINE_FAR_SHADOWS=0` | No far sun cascade (towers and bridges past 120 m cast no shadow), to compare |
| `ENGINE_CONTACT_SHADOWS=0` | No contact shadows (the short screen-space march toward the sun), to compare |
| `ENGINE_SHADOW_MAP=1024` | Draw the sun cascades at that size (256 .. 8192; default 2048), to compare sharpness and cost |
| `ENGINE_SHADOW_REFRESH=1` | Draw every sun cascade and every lamp shadow face every frame, whatever `world.set_shadow_cascade_refresh` and `world.set_lamp_shadow_refresh` say, to compare frame times |
| `ENGINE_PORTAL_OCCLUSION=0` | Draw the far side of every doorway in view, also one that something hides (by default an occlusion query skips a doorway that showed no pixel in its last two answers), to compare |
| `ENGINE_OCCLUSION_CHECK=1` | Read every frame's occlusion answers back and compare them with the CPU copy of the test; prints mismatches (slow, for driver trouble) |
| `ENGINE_TAA=0` | Turn temporal anti-aliasing off (`world.set_taa(false)` in code) |
| `ENGINE_MOTION_VECTORS=0` | TAA follows the camera only (no motion vectors for characters, crowds and moving meshes), to compare |
| `ENGINE_LOCAL_FOG=0` | Hides every local fog (`LocalFog`), to compare |
| `ENGINE_DOF=0\|1` | Depth of field off whatever the game asked, or on with the defaults (auto focus) |
| `ENGINE_MOTION_BLUR=0\|1` | Motion blur off whatever the game asked, or on with the defaults |
| `ENGINE_PRESENT_MODE` | `fifo` (default, vsync), `fifo-relaxed`, `mailbox` or `immediate` (uncapped, to see the real frame rate) |
| `ENGINE_VRAM_BUDGET_MIB=4096` | Save video memory as on a card of that size (`Settings::vram_budget_mib`): try a small card on a big one |
| `ENGINE_FRAME_STATS=1` | Print frame-time statistics every 2 s (average, worst, spread: judges smoothness) |
| `ENGINE_SMOOTH_DT=0` | Hand the raw frame time to `frame.dt` (by default it is smoothed so motion does not shake) |
| `ENGINE_RENDER_THREAD=0\|1` | Draw every frame in step on the game thread whatever the game asked (`0`), or on the drawing thread beside the game (`1`), also in verify, screenshot and fixed-step runs, which otherwise never use it ("Quality and performance", drawing beside the game). A verify report counts the frames drawn that way in `drawn_beside` |
| `ENGINE_FIXED_DT=0.016` | Every frame steps exactly this long, so two runs show the same frame (for picture comparisons) |
| `ENGINE_VERIFY=<folder>` | Verify run: fixed 1/60 s steps, run `ENGINE_VERIFY_FRAMES` frames (default 120), write `screenshot.png` and `report.json` into the folder, exit 1 if a `world.check` failed. `ENGINE_VERIFY_SHOTS=30,60` adds frames (frames under a loading screen don't count; `ENGINE_VERIFY_LOADING_S`, default 600, fails a run whose loading screen stays up longer), `ENGINE_VERIFY_REFERENCE=<png>` compares the last frame (`ENGINE_VERIFY_TOLERANCE`, default 0.002 of the pixels). Easiest through `tools/verify.py` |
| `ENGINE_AUTOFLY=1` | `FlyCamera` flies ahead in a slow curve by itself (for smoothness and speed checks) |
| `ENGINE_GPU_PROFILE_EVERY=N` | Print GPU timings every N frames: shadow, AO, scene, water, TAA, post; plus a split of the scene pass (sky, land, grass, voxel, meshes, ...) where the GPU supports it |
| `ENGINE_GPU_TRIALS=all` or `0,6,15` | With `ENGINE_GPU_PROFILE_EVERY`: what each piece of the surface shading costs. Every printed group leaves one piece out (noise, paint layers, sun shadows, bounce light, ...) and a line names it, round and round; hold the camera still (`render/gpu_profile.rs` lists them) |
| `ENGINE_HITCH_MS` | Log frames whose work is slower than this (default 33, or the game's `World::set_hitch_ms`) to the file set with `World::set_hitch_log` (not under a loading screen, where the main thread is there to load): phases, game spans, the files the main thread read (models, images, sounds, effects: by name, with the time each took), Engine's slow steps, GPU uploads, and how long the main thread itself was on a CPU in each phase (far less than the phase took: it waited, for other threads, a lock, the GPU driver or a core), how many cores the game's threads and the whole machine kept busy, and how long the main thread waited for the frame's threads |
| `ENGINE_HITCH_LOG` | A file to log hitches to, for a game that does not call `World::set_hitch_log` itself. Its own thread writes it. Each slow frame lists its phases, the time between frames, and the main thread's time outside both (`outside the phases`: before update, between update and the ticks, after the last frame's render). A sustained slowdown adds one warning with the busiest phase and mean rendering workload on slow frames. It takes at least 12 slow frames in each of two consecutive 60-frame blocks. Two blocks with fewer than six each rearm it. Loading, disabling the log or changing the threshold resets it. |
| `ENGINE_CONSOLE_RELAY` | `0` writes printed lines straight to the console. By default stdout and stderr that are a console go through a pipe that a background thread passes on, so a held console (a click into the window on Windows starts a selection that stops every write; Ctrl+S in a terminal) holds only that thread, not the game. Output to a file or a pipe is left alone |
| `ENGINE_FRAME_PRIORITY` | `normal` leaves the main thread and the frame's threads at normal priority. By default they run one step above (Windows), so loading threads and other programs cannot take their core for a time slice while every core is busy |
| `ENGINE_FRAME_OWN_CORES` | `0` lets the main thread, the drawing thread and the frame workers run on every hardware thread. By default (Windows, six or more cores with two hardware threads each) they keep to one hardware thread per core, so two of them never share a core ("Quality and performance", the frame's threads on cores of their own) |
| `ENGINE_STREAM_TRACE=1` | Print what every job of the streamed land's workers took (voxel blocks, tiles, grass and paint maps, water). |
| `ENGINE_CPU_TRACE=1` | Print every 2 s where the frame spent time on the main thread. The elapsed spans separate queue submission (`render.submit`), exposure (`render.eye_readback`), visibility readbacks (`render.visibility_readback`), optional GPU profiling (`render.profile`) and presentation. Verification waits for exposure readback to keep frames repeatable. Ordinary play reads it asynchronously. Other spans cover game update, each world tick, renderer sync and drawing (average and worst ms), the steps inside `world.collect_draws` (`draws.gpu_scene`, `draws.mega`, `draws.opaque`, `draws.others`, `draws.transparent`, `draws.voxel`), the rebuild meter (`rebuilds: <table>`: the share of frames in which the renderer made that table anew, which is 0 in a steady scene; also the `rebuilds` line of a hitch and `rebuilds` in a verify report) and every part the game names with `World::hitch_span` (as `game: <name>`; a hitch entry keeps the parts of 0.5 ms or more); also lists, every 120 full renderer syncs, which Engine calls asked for them (`sync.full` frames; moves, LOD switches and plain meshes spawned or despawned are synced one by one); and the change meter after the times (`changes: ...`, average and most per frame): how many parts of the drawn scene a frame changed and their size, counted as moved or changed entities (`touched`), new ones (`spawned`), lists of places the game set (`lists kB`), lists of model sets the engine rewrote as the camera moved (`lod lists`), characters' poses written (`poses`), and how often everything was brought over anew (`full`). A slow frame's hitch entry has the same numbers in its `changes` line |
| `ENGINE_VOXEL_INLINE=1` / `0` | Sample new voxel ground within the frame (`1`; what verify runs do, so their frames repeat) or on background threads (`0`, the default outside verify runs) |
| `ENGINE_UPLOAD_BUDGET=1` | Keep play's budget for first uploads (a few maps per frame, see "First uploads during play") in a verify run too, where everything otherwise goes up at once: a test of the budget. Things appear some frames later; the last frame is the same once all is there |
| `ENGINE_SCENE_CHECK=1` | After each sync compare the GPU scene, the GPU shadow scene, the draw and shadow source lists and the instance batches with a rebuild from scratch, and the instanced batches' jobs with a read of every batch, and stop at the first difference (slow; for tests) |
| `ENGINE_VERIFY_REBUILDS=<tables>` | Tables a verify run may make anew in nearly every frame without failing, by their names in the report's `rebuilds`, separated by commas |
| `ENGINE_AUDIO=0` | Run silent: do not open a sound device |
| `ENGINE_LOG_PIPELINES=1` | Print pipeline setup time, disk cache use, first five frames and custom shader validations, reuse, worker builds and join waits. Worker times can overlap. |
| `ENGINE_PIPELINE_CACHE=0` | Do not keep a pipeline cache on disk (`ENGINE_PIPELINE_CACHE_DIR=<dir>` moves it) |
| `ENGINE_WHATS_NEW=1` | Keep the "What's new" button in screenshot runs (`open` also opens the list) |
| `ENGINE_ZFIGHT=1` | Find z-fighting around the camera (250 m; a number sets the radius, `all` scans everything), mark it with magenta posts and print where it is |
| `ENGINE_JITTER=1` | Print every body around the camera that jumps or shakes as it moves (120 m; a number sets the radius, `all` follows everything), with the joint and the clip; a verify run fails with them |
| `ENGINE_FLOATING=1` | Find things that hang in the air around the camera (100 m; a number sets the radius, `all` scans everything), mark them with cyan posts and print where they are |
| `ENGINE_WALK_THROUGH=1` | Find things that look solid and stop nobody around the camera (40 m; a number sets the radius, `all` scans everything), mark them with orange posts and print where they are |

The examples add their own (listed at the top of each `main.rs`).

## Versioning

The engine version starts at 0.001 and goes up by 0.001 with **every merge
into `main`**. Its source of truth is [`CHANGELOG.md`](CHANGELOG.md):
the newest `## <version> (<date>)` entry is the current version. The engine
reads that file at build time, so `engine::version()`, every window title
("starter - Engine 0.004 - 144 FPS") and the "What's new" button in the
bottom right corner always match it. A game hides the button with
`world.set_whats_new_button(false)` or places it itself with
`engine::whats_new_ui(ctx)`. A game with its own changelog hands it over once,
`world.set_game_changelog("My Game", include_str!("../CHANGELOG.md"))` (same
`## <version> (<date>)` headings): the button then shows the game's version,
and its window lists the game's changes first and the engine's below them,
folded.

The release tool also writes the Engine package version in `engine/Cargo.toml`
and `Cargo.lock`. Cargo requires three numbers without leading zeros. Release
`0.322` becomes `0.322.0`, and `1.004` becomes `1.4.0`. Examples keep the
workspace version.

Nobody picks a number. A branch writes its entry on top of `CHANGELOG.md`
under the heading `## next`, one per pull request, in words a game developer
understands. The merge gives it its number and date and writes both Cargo
entries:

```bash
python tools/merge.py 715      # the pull request's number, from its branch
python tools/merge.py check    # afterwards: the whole check, on the newest main
```

The first takes the newest main in, compiles and merges, and starts over by
itself when another merge gets in first. The second moves the branch `passed`
to the newest main when it is green: the last version that passed.

## Testing

```bash
python tools/check.py                       # the whole check (below)
python tools/test.py                        # essential tests
python tools/test.py --full                 # every test and the doc examples, on demand
ENGINE_GPU_TESTS=1 python tools/test.py --full   # also the GPU checks
# A random world (bodies, joints, spells, crowds, ragdolls, doorways) must stay finite,
# repeat exactly and leave nothing behind; more of them, starting at any seed:
ENGINE_FUZZ_SEEDS=200 ENGINE_FUZZ_FIRST=0 cargo test -p engine --lib a_random_world -- --ignored
cargo clippy --workspace --all-targets
```

Only essential tests are part of the check: the ones that catch bugs that break
games. `tools/test.py` measures each: up to 10 ms is fine, up to 100 ms is
flagged, and over 100 ms the test has to leave them, unless
`// Over budget: <reason>` stands above its `#[test]`. Its time alone fails
nothing. The others are
marked `#[ignore = "full"]` and run only on demand, with no budget, as do the
doc examples and the verify runs of the examples. All essential tests together
have a budget of 2 minutes of running time (building them does not count):
`tools/test.py` fails past it, so test time cannot creep up unnoticed.

Warnings are errors in this workspace. Tests run where the work is done, not on
GitHub (since 2026-12-17): `python tools/check.py` runs formatting, clippy
(`-D warnings`, every example included) for Linux and, when platform code was
touched, for Windows (`--target x86_64-pc-windows-gnu`, with the target and MinGW
installed) and a web page, the essential tests and the version check. A merge waits
only for what compiles (`--compiles`); the rest runs on main afterwards. The `ci` workflow runs only when
started by hand ("Run workflow"): the essential tests on Windows, the full tests
and the verify runs, with the Rust version pinned in `.github/workflows/ci.yml`
(1.97.0); a newer local Rust may bring new lints: fix them. Screenshots work headless (for example
under Xvfb with a software Vulkan driver), which is how renders are checked
without a GPU.

## Verify runs (checking a game without looking at it)

A verify run plays a program headless-friendly for a fixed number of frames
on a fixed time step, so two runs give the same result, and writes what
happened into a folder. It is how an agent checks that a change
works:

```bash
python tools/verify.py physics                          # build, run 120 frames
python tools/verify.py physics --frames 300 --shots 60,120
python tools/verify.py starter --save-reference refs/starter.png
python tools/verify.py starter --reference refs/starter.png
python ../Engine/tools/verify.py mygame --manifest-path Cargo.toml  # a game in its own repo
```

The exit code is 0 when the run passed. `target/verify/<package>/` then holds
`screenshot.png` (the last frame), `shot-<N>.png` for `--shots`, and
`report.json`: passed or failed with the reasons, the GPU, frames and
seconds, the picture comparison, the game's checks and values, and a summary
of the world (entities, bodies, lamps, camera). A panic or a fatal error also
ends up in the report. On Linux without a display it runs under `xvfb-run`.
The window is `--width`/`--height`, else `ENGINE_WIDTH`/`ENGINE_HEIGHT`, else
1280x720 (`verify.py` prints which); the report's `window` is the size the
run really drew (its `settings` are the game's own, before `ENGINE_*`).
`wall_seconds` counts from program start; with a loading screen,
`loading_seconds` is the time until it went away and
`wall_seconds_after_loading` the time the counted frames took.

`rebuilds` in the report names every table the renderer made anew, with the
frames it happened in (in all, and of the last 60). A run fails when a table
was still made anew in 54 or more of its last 60 frames: a steady scene
makes none anew, so something tells that table every frame that it changed,
and every frame pays for it. A run that means to do so (it spawns a mesh
every frame) names the tables: `ENGINE_VERIFY_REBUILDS="mesh rows,shadow rows"`.

Frames under a loading screen (`World::show_loading`) don't count: the run is
so many frames of the game after it loaded, however long loading took on that
machine, and shots are numbered the same way. While the screen is up each frame
also takes its fixed step in real time, so the game's clock keeps pace with
loading done on other threads. A run whose loading screen is still up after
`ENGINE_VERIFY_LOADING_S` seconds (default 600) fails.

Nobody holds the mouse in such a run. A script that has to click moves a
pointer of its own, `world.play_pointer(Some(PlayedPointer { at, left: true,
right: false }))`, from the next frame on: buttons, `frame.input` and
`world.cursor_ray` take it for the mouse. A button goes down in one frame and
up in the next, and moving with `right` held turns a view that turns by
`look_delta`. `None` gives the mouse back.

For an engine change that must not alter the picture at all (moving code,
changing who owns what), `tools/reference_set.py` shoots a fixed set of 14
examples that between them draw every part of the renderer, two frames each:

```bash
python tools/reference_set.py --save refs-main       # on main, before the change
python tools/reference_set.py --against refs-main    # on the branch: fails when a pixel differs
```

Save and compare on the same machine and driver. A picture that changed is
left beside its reference as `*.new.png`. It takes about half an hour without
a GPU, so it runs only when asked for.

A verify run holds still whatever would make two runs of one program differ:
it waits for the land its stream asked for and for the renderer's workers,
installs and meshes all that is ready instead of stopping at a time budget,
reads the light meter back at once, and tells the game its step's frame rate
(`frame.fps` is 60) instead of the machine's. So a new time budget, or a
result picked up from another thread, needs its own
`crate::verify::steady_frames()` branch, and a readout of real time in a
game's own panel belongs behind `!world.is_verifying()`. What is left is
named in the tool (`NOISE`): the particle example, and the lamps example at
its camp fire, differ by one step of 255 on a few dozen pixels, because sprites
that add their light are blended in the order the GPU's threads finish.

The game states what must hold, every frame or whenever it matters:

```rust
world.check("player stays above ground", player_y > ground_y - 0.5);
world.report("score", score);              // anything serde can serialize
```

A normal run only counts the checks (`world.failed_checks()` lists failures);
a verify run fails when any check was ever false and names the first failing
frame. The `physics` example checks that no piece sinks into the ground; that
check found a bug where a boulder rolling along a collision-tile seam fell
through the terrain. The `verify` job of the ci workflow (by hand) runs `hello_mesh`, `physics` and
the other examples this way on a software GPU.

## Materials in depth

There are two material systems:

- `SurfaceMaterial` is attached to ordinary meshes, props, cave meshes and
  authored profiles. Start with `SurfaceMaterial::STONE`, `WOOD`, `DIRT`,
  `GRASS`, `SAND` or `SNOW`, then use `with_seed`, `with_orientation` and
  `with_coverage` when the asset needs variation. `Mesh::new()` already
  carries `SurfaceMaterial::DEFAULT`. Texture maps (`MaterialMaps`) add albedo,
  normal, occlusion-roughness-metallic and emissive maps, by UV or triplanar.
- `TerrainMaterialDesc` is for streamed world-XZ terrain. Create the eight
  generated albedos with `World::create_terrain_albedo`, pass them to
  `TerrainMaterialDesc::from_albedos`, tune the descriptor, then call
  `World::create_terrain_material` and `set_default_terrain_material`. All
  handles are required: a missing one is an error, not a silent fallback.

For directional materials, `with_orientation([x, y, z])` gives the local axis
(wood grain is the usual case).

**Up close and far away.** Triplanar maps (texgen layers, or `MaterialMaps`
with `triplanar` set) hold up at both ends without extra textures or
triangles. `relief` (metres; texgen layers use 2.5 cm) sinks the normal
map's low parts in: seen at an angle, mortar joints and the gaps between
flagstones hide behind the stones in front (parallax occlusion, near the
camera only, up to 16 extra texture reads a pixel there). `close_detail`
adds a fine grain of bumps where a texture pixel is bigger than a screen
pixel, so stone stays stone at arm's length. `breakup` lays large patches
of lighter and darker tone over the tiles, so a big floor does not show the
same stones in a grid. `examples/materials_up_close` shows all three from
across a court and from half a metre.

**Your own texture sets.** `TextureLayer::load(folder, tile_metres)` reads
`albedo.png`, `normal.png` (height in alpha, 0 deepest) and `orm.png` from a
folder, the layout texgen makes, so photographed or generated stone gets the
same triplanar projection, relief, grain and breakup:
`TextureLayer::load("textures/rubble", 3.0)?.apply_triplanar(&mut wall)?`.

**Worn edges and grimy corners.** `world.set_weathering(Weathering::new(0.8,
0.7)?.edge_width(0.04)?)` wears every mesh's outside edges paler (bare metal
brighter and smoother), in ragged chips rather than a ruled line, and
darkens inside corners with grime: where a wall meets the court, under a
block set on another. Both are measured each frame from the depth buffer,
so they follow any shape, box blockouts included, with no extra mesh data.
The first number is edge wear, the second cavity dirt (each 0 to 1);
`edge_width` is how far in from the corner the wear reaches (2 cm for a
table edge, 5 to 10 cm for rough stone). It needs ambient occlusion on (the
default from `Quality::Medium`), shows only on edges you can see across
(not on a silhouette), and fades where an edge gets thinner than a pixel.
Off by default; `examples/materials_up_close` uses it
(`ENGINE_CLOSEUP_VIEW=block`, `ENGINE_CLOSEUP_WEAR=off` to compare).

**Skin, hair and cloth on characters.** Animated models can say how light
behaves in each material beyond plain PBR, with `SurfaceLook`:
`SurfaceLook::skin()` gives skin a soft, warm shadow line (light scattered
under it comes out red; widest where the skin curves tightly: nose, ears,
lips) and red light through ears and nostrils lit from behind;
`SurfaceLook::hair()` gives hair cards two highlights along the strands (a
white one, and a longer one in the hair's colour); `SurfaceLook::cloth(color)`
gives fabric its soft sheen at grazing angles. The sun, the sky and every lamp
see them. A glTF file says it with the standard extensions
(`KHR_materials_diffuse_transmission` for skin, `KHR_materials_anisotropy`
for hair, `KHR_materials_sheen` for cloth); a game can set it on a loaded
model by material name: `hero.set_look("skin", SurfaceLook::skin())`.

**Two-pass skinned hair.** Give the cards a strand look with
`hero.set_look("hair", SurfaceLook::hair())`. Their texture and vertex
alpha multiply. Values of 0.60 and above write opaque colour, depth and
motion together. Values above 0.02 and below 0.60 blend over the finished
opaque scene without writing depth. This works with TAA, MSAA and through
portals. The transparent queue orders characters and glass far to near.
Cards within one character use authored triangle order. Opaque hair
meshes keep the solid path. Other cutouts retain temporal dithering or
MSAA coverage. Distant agents baked into crowds keep their single pass.

### Age: moss, lichen and rain stains

`mesh.set_growth(Growth { moss, lichen, stains })?` (each 0 to 1;
`Growth::old_stone()` for centuries-old ruins, `Growth::weathered()` for a
few decades) ages any mesh, textured or not, on top of its maps:

- **moss** in dark green cushions and drifts on what faces up (tops,
  ledges, fallen blocks) and in the deep joints of its height map, more on
  the side away from the sun;
- **lichen** in lobed crusts a few centimetres across, now and then an old
  one a hand across, mostly pale grey-green, some yellow-ochre, rarely a
  muted orange, on every face not turned to the ground; far off they become
  blotches of crust;
- **stains**: dark streaks where rain runs down standing faces.

It is measured in the world, so every piece of a ruin ages alike however it
lies, and it is data on the material (`MaterialMaps::growth`): one call per
material, no textures to paint.

### Snow on what stands in the land

Snow on the ground is a painted layer (or `snow_line`). What stands on it,
trees, rocks, roofs, wall tops and props, gets its snow from one setting:

```rust,no_run
# use engine::prelude::*;
# fn show(world: &mut World, eye: Vec3) -> EngineResult<()> {
world.set_snow_cover(Some(SnowCover::even(0.6)?)); // everywhere the same
// Or by place: more above 200 m. A map of 8 x 8 points round the eye, made
// anew when the eye leaves its middle.
let height = |x: f32, z: f32| x * 0.1 + z * 0.0;
if !world.snow_cover().is_some_and(|s| s.reaches(eye)) {
    let snow = SnowCover::around(eye, 200.0, |x, z| {
        ((height(x, z) - 200.0) / 100.0).clamp(0.0, 1.0)
    })?;
    world.set_snow_cover(Some(snow));
}
# Ok(()) }
```

It lies in ragged drifts on whatever looks up, near and far, on the ground's
own loose stones and litter, and on the upper side of leaf cards and needles; what stands under a roof stays bare
(the view from above that keeps rain out). No model or texture has a snowy
copy. `examples/vegetation` with `ENGINE_VEG_SNOW=0.7`.

Where it lies, the physical sky's rain falls as snow: soft flakes instead of
streaks, and nothing gets wet. `world.snowing()` tells how far (0 rain, 1
snow), to turn the sound of rain down by.

### Pictures that change every frame (video)

A texture the game made can be shown on any mesh and have its pixels
replaced each frame, for video or a painted canvas. The new pixels go to
the card in place on the next drawn frame, with no scene resync. Keep the
size, and keep it opaque. Textures are stored BC7-compressed where the card
can; one the game rewrites is stored again uncompressed at its first rewrite
(raw pixels written into a compressed texture show as block garbage). Its
smaller copies are made on the card with each change, so lettering on it stays
calm from afar. Where the picture changed, TAA starts afresh: old digits never
show under the new ones, and the rest of the picture stays still.

```rust,no_run
use engine::prelude::*;

fn setup_screen(world: &mut World) -> EngineResult<(EntityId, TextureId)> {
    let screen = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (1.6, 0.9, 0.02), rgb(255, 255, 255))?);
    let tex = world.create_texture_rgba(1280, 720, vec![0; 1280 * 720 * 4])?;
    world.set_entity_texture(screen, tex)?;
    Ok((screen, tex))
}

fn show_frame(world: &mut World, tex: TextureId, rgba: Vec<u8>) -> EngineResult<()> {
    world.update_texture_rgba(tex, rgba) // same 1280 x 720
}
# fn main() {}
```

#### Screens with live numbers

`Canvas` paints such a picture in code: lines, arcs, bars, lettering. The
height is 100 units, whatever the size in pixels.

```rust,no_run
use engine::prelude::*;

fn speed(world: &mut World, tex: TextureId, mps: f32) -> EngineResult<()> {
    let mut c = Canvas::new(640, 360)?; // the texture's size
    let pale = rgb(200, 236, 255);
    c.arc((50.0, 50.0), 38.0, (-120.0, -120.0 + 240.0 * (mps / 300.0).min(1.0)), 4.0, pale);
    c.text((50.0, 56.0), TextEnd::Middle, 14.0, &format!("{mps:.0}"), pale);
    world.update_texture_rgba(tex, c.texels())
}
# fn main() {}
```

`c.shade(lo, hi, color, |p| cover)` lays a gradient or a glow into a box, and
`SignFont::ModernLight` is a light weight for large figures.
Repaint a few times a second, one screen a frame, not every screen every frame.

`World::remove_texture` frees it when the screen goes. Sound that plays
with it: a `LiveSound` (see "Sound"), following the screen.

## Safety

- Bad mesh, colour or NaN input returns `EngineError`.
- Volume paints, glTF size and instance counts are capped (`EngineLimits`,
  adjustable with `Engine::run_with`).
- `Model::load` rejects paths outside an allowed root.
