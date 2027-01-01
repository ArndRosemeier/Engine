# What Engine can do, and what it costs

Read this before you design a scene. Agents new to Engine tend to aim far
below what it draws: flat colours, a bare ground, one light, and features
switched off to save time that was never short. This page shows the level to
aim for, what a full scene costs on a real graphics card, and every feature
worth knowing, with the call that switches it on.

## The level to aim for

![Eight frames from Solvane](level/scenes.jpg)

These are frames drawn by Engine, from Solvane, a game built on it. None of
them is a painting. Aim for this from the first scene, on the everyday views
too, and compare your shots with these before you call a scene done.

Three things separate them from a first attempt:

1. **A reference picture came first.** Rules 12, 13 and 15 in
   [AGENTS.md](../AGENTS.md) say how. Without one, nobody notices what is
   missing.
2. **No surface is a plain colour.** Ground, walls, rock and wood carry texture
   sets with relief. Things lie about on every floor.
3. **The light was switched on.** Much of the best of it is off until a game
   asks for it.

## Start with these calls

The same plain meadow, without and with four calls:

![A meadow without and with the four calls](level/four-calls.jpg)

```rust,no_run
use engine::prelude::*;

/// Outdoors by day. Call it in `if frame.first`.
fn good_light(world: &mut World) -> EngineResult<()> {
    world.set_physical_sky(Some(PhysicalSky::at_hour(16.0)));
    // The four calls a first scene tends to leave out:
    world.set_atmosphere(Some(Atmosphere::earth().haze(8.0).distance_scale(6.0)))?;
    world.set_volumetric_clouds(Some(VolumetricClouds::cumulus()))?;
    world.set_eye_adaptation(Some(EyeAdaptation::default()));
    world.set_light_shafts(1.0)?;
    // Worn edges and grimy corners on every mesh, box blockouts included.
    world.set_weathering(Weathering::new(0.6, 0.7)?.edge_width(0.05)?);
    Ok(())
}
# fn main() {}
```

The light is then right and the ground is still thin. The next steps are
painted ground with texture sets (`GroundLayers`), stones and clutter on it
(`with_stones`, `with_scatter`), grass that fits the place, and a colour grade
fitted to the reference picture. `examples/starter` takes all of them, in two
files made to be copied. Its four views:

![The starter: track, crag, lake and wood](level/starter.jpg)

The skeleton in [AGENTS.md](../AGENTS.md) is the shorter version, with a player
who walks on it.

| On from the start (`Quality::High`) | Off until you ask for it |
|---|---|
| Sun shadows to 1.5 km, contact shadows, ambient occlusion | Physical sky, atmosphere, volumetric clouds |
| Bounce light (global illumination) | Eye adaptation, light shafts, colour grade |
| Screen-space reflections, bloom, AgX tone mapping, temporal anti-aliasing | Worn edges (`set_weathering`), moss and stains (`Mesh::set_growth`), snow cover |
| Occlusion culling, drawing on its own thread, stored ground paint | Texture sets on your meshes and ground, wind, surf, moons |
| | Depth of field, motion blur, fog volumes, reflection probes |

Leave the left column on. Don't switch off bounce light or reflections to save
time before you have measured that you need to: the prices are below.

## What a full scene costs

![The measured frame](level/oakhaven-measured.jpg)

*The measured view: the market of Oakhaven, a town in Solvane.*

**11.8 ms of graphics card time a frame at 3840 x 2160**, `Quality::High`,
render scale 100 %, on an RTX 5070 (12 GB) with a Ryzen 5 9600X. That leaves
room for about 85 frames a second when the card sets the pace. The rate is
worked out from the card's time: the run had Engine's GPU profiler on, which
slows the frame itself. Measured on 2026-12-23 with Engine 0.480 and Solvane
0.794, standing still at two in the afternoon.

What the world held in that frame:

| | |
|---|---|
| Entities | 32,931 |
| Models with detail levels (LOD sets) | 13,033 |
| Meshes on the card | 8,074, in 6,583 batches |
| Instanced triangles in view | 3.5 million, 2.4 million of them hidden behind houses and not drawn |
| Lamps in the world | 3,151 (about 120 of them light the open houses near the market) |
| People and animals | 42 animated models near, 229 in crowds farther off |
| Materials | 560, and 27 custom shaders |
| Physics bodies | 277 |
| Video memory | 3.3 GB |

It runs with the atmosphere, volumetric clouds and their shadows, eye
adaptation, bounce light, reflections, worn edges and growth, painted ground
with stones and scatter, GPU grass, streamed land to the horizon and the
game's whole HUD.

Where the 11.8 ms go:

| Part of the frame | ms |
|---|---|
| Ground (painted, stored) | 2.8 |
| Meshes | 2.8 |
| Characters | 0.5 |
| Sky and clouds | 0.14 |
| Grass (little of it in this view) | 0.03 |
| The rest of the main pass | 0.2 |
| Depth prepass | 1.2 |
| Bloom, eye adaptation, grade, tone mapping | 0.9 |
| Sun shadows (their maps) | 0.8 |
| Ambient occlusion | 0.6 |
| Water | 0.5 |
| Bounce light (its probes) | 0.4 |
| Temporal anti-aliasing | 0.4 |
| Particles, reflections, motion, UI | 0.7 |

What each look costs, found by leaving it out of the shaders at the same place
(2026-12-22, just before Engine 0.473, when the frame took 14.5 ms; lamps and
bounce light have become cheaper since):

| Left out | Saved |
|---|---|
| All lamps | 1.05 ms |
| Bounce light on surfaces | 0.91 ms |
| Air and haze, cloud shadows included | 0.67 ms |
| Sun shadows on surfaces | 0.58 ms |
| Worn edges, moss and stains | 0.34 ms |
| Reflections | 0.13 ms |
| Decals, relief on meshes | too little to measure |

**So the looks are cheap.** Everything in this table together costs less than
4 ms at 4K. A small scene without them is not faster in any way a player
notices, only plainer.

The processor's side of the same frame: about 6 ms on the game's thread and 6
to 7 ms on the drawing thread beside it.

### Smaller scenes, for scale

The examples on the same PC at 3840 x 2160, `Quality::High`, on 2026-12-06
with Engine 0.099. The engine has changed a lot since, so read them as rough:

| Example | Frames a second |
|---|---|
| `buildings`: a block of breakable towers | 379 |
| `materials_up_close` | 202 |
| `crowds`: 1,000 people | 174 |
| `light_shafts` | 165 |
| `open_world` | 128 |

On a laptop (RTX 4060 mobile, Full HD) Solvane 0.062 ran at about 75 frames a
second on 2026-12-07.

### Not measured

- Running through a town or over open land at the current version. The number
  above is a still camera.
- Solvane's newest places: the wars, the volcano, the lamplit galleries.
- The starter as it is since Engine 0.538 (its grass is denser than Solvane's).
- Light shafts, `Quality::Ultra`, motion blur and depth of field at 4K. (Solvane
  has shafts on its title screen only.)
- Anything after Engine 0.480.

Measure your own scene with `ENGINE_GPU_PROFILE_EVERY=60`, and what each look
costs in it with `ENGINE_GPU_TRIALS=all` (README "Environment variables").
When a scene is too slow, lower the render scale first
(`set_target_fps`, `set_render_scale`): the picture is put back together at full
size over a few frames. Don't take the light away.

## Features

"Where" names a README section or a runnable example. **S** marks what Solvane
uses, so there is a full game to read for it.

### Light and air

| Feature | Call | Where | |
|---|---|---|---|
| Sun, moon, stars, day and night, weather | `set_physical_sky` | `sky_day` | S |
| Real air: sky colours, sunsets, blue distance | `set_atmosphere` | `coast`, README "A physically based atmosphere" | S |
| Clouds with depth, and their moving shadows | `set_volumetric_clouds` | `cloud_shadows` | S |
| Several moons of your own | `set_moons` | `moons` | S |
| Open space: stars, a galaxy, suns, planets, and the climb out of the air | `set_space_sky` | `deep_space` | |
| Nebulae with depth, and rings that break up into ice as one comes close | `Nebula`, `PlanetRings` | `deep_space` | |
| Giants of gas with flowing storms to dive into, suns with flames and spots, total eclipses | `PlanetFace::gas`, `SunFace` | `deep_space` | |
| A ship that flies through a whole solar system, by hand, by autopilot or under real gravity, with every planet where it belongs | `StarSystem`, `Ship`, `SpaceAnchor` | `star_flight` | |
| A planet of full size, one ground from orbit to the grass: oceans, mountain ranges, climates, woods, storms; landed on anywhere, without a break | `World::set_globe`, `LivingGlobe`, `GlobeGround` | `planetfall` | |
| Asteroids to land on, belts of thousands of tumbling rocks, moons without air from space down to their dust, comets with their tails | `World::spawn_asteroid`, `World::add_drift`, `AirlessGlobe`, `Comet` | `space_rocks` | |
| A small moon one walks right round, a hollow asteroid, the inside of a drum, with grass, paint, digging, climbing and swimming on every side | `WorldStream::round`, `RoundGenerator`, `Round` | `small_worlds` | |
| Several lands in one world: moons beside each other, a garden on a tilted deck, each streamed, painted, grown over and dug by itself | `World::add_land`, `World::land_gravity`, `World::land_at` | `many_worlds` | |
| Lands that move: a moon that spins or goes round another, a garden on a turning ship, with their trees, grass, lamps and whoever walks or climbs there | `World::set_land_place`, `World::set_camera_land`, `World::put_on_land` | `many_worlds` | |
| The inside of a ring that closes overhead, or a small round moon, with shadows, rays and flight to match; land that ends at an edge | `set_land_curve`, `LandCurve::gravity`, `StreamSettings::land_within` | `ring_land` | |
| Bounce light from sun, sky and lamps | `set_global_illumination` (on) | README "Light and atmosphere" | S |
| Eyes that adjust to dark and bright | `set_eye_adaptation` | `eye_adaptation` | S |
| Beams through trees and windows | `set_light_shafts` | `light_shafts` | S (title screen) |
| Mist, haze and smoke in one place | `FogVolume` | `local_fog`, `fog_volumes` | |
| Lamps by the thousand, with shadows and flicker | `Lamp` | `lamps`, `occlusion_city` | S |
| A lake of lava that lights what is above it | `set_floor_glow` | README "A floor that glows" | |
| Faint light and mist in caves | `set_under_land_light` | README "Faint light and mist in caves" | S |
| Reflections in wet streets and polished halls | on; `add_reflection_probe` indoors | `reflections` | S |
| Colour grade, also by zone and time of day | `set_color_grade` | `fog_volumes` | S |
| Blur in the background, streaks on fast movement | `set_depth_of_field`, `set_motion_blur` | `characters` | S (blur in the background) |

### Surfaces

| Feature | Call | Where | |
|---|---|---|---|
| Ready texture sets: ground, rock, walls, roofs, wood | `texture_layer` | `texgen` | S |
| Your own sets: photographed, or made by an image model | `TextureLayer::load(folder, tile_m)` | README "Materials in depth" | S |
| Relief, fine grain up close, no visible tiling | in every set | `materials_up_close` | S |
| Worn edges, grime in corners | `set_weathering` | `materials_up_close` | S |
| Moss, lichen, rain stains | `Mesh::set_growth` | README "Age" | S |
| Snow on trees, rocks and roofs | `set_snow_cover` | `vegetation` | S |
| Skin, hair and cloth that take light as they should | `SurfaceLook` | `characters` | S |
| Eyes with depth that blink and look | `set_eyes` | `eyes` | S |
| Your own shader on a surface, still lit and shadowed | `add_material` | `materials` | S |
| Marks, cracks, frost and paint on anything | `spawn_decal` | `decals` | S |
| Glass and see-through things | `see_through` materials | `glass` | S |

### Land and water

| Feature | Call | Where | |
|---|---|---|---|
| A streamed world to the horizon that can be dug | `WorldStream`, `set_stream` | `open_world` | S |
| Ground painted from texture sets: roads, fields, markets | `GroundLayers` | `painted_ground` | S |
| Loose stones, twigs, leaves, ferns laid by rules | `with_stones`, `with_scatter` | `open_world` | S |
| Cliffs in beds and broken blocks, banded mesas | `CliffFace`, `with_strata`, `Mesas` | `cliff_faces` | S |
| Overhangs, arches, caves, tunnels | `WorldGenerator::density` | `procedural_caves` | S |
| Grass around the camera, grown on the GPU | terrain and ground settings | `open_world` | S |
| Sea with surf, rivers with a current, tides | `Sea::with_surf`, `set_tide` | `coast`, `running_water` | S |
| Waterfalls, pools in caves, life under water | `StillWater`, `sway_in_current` | `waterfall`, `glow_cave` | S |
| Water that pours and fills | fluids | `fluids` | |

### Things that grow and things that are built

| Feature | Call | Where | |
|---|---|---|---|
| Twenty kinds of tree, shrubs, ferns, reeds, hedges, ivy, 51 wild plants (jungle, fen, wood floor, warm coast, desert, heights) | `tree_model`, `shrub_model`, `fern_model`, `hedge_model`, `wild_plant_model` | `vegetation` | S |
| Old, mossy, dead and burnt trees | `tree_model_decayed` | `vegetation` | S |
| Woods seen for kilometres | `FarFoliage` | README "Distant foliage" | S |
| Rocks, field walls, cut-stone masonry, towers | `rock_model`, `drystone_wall`, `masonry_box` | `drystone_walls`, `masonry_towers` | S |
| Whole towns with streets, trades and furnished rooms | `plan_town` | `village` | S |
| Arches, vaults, stairs, curved bridges | `Architecture`, `Walkway` | `high_walk`, `great_tree` | S |
| Crystals, glowing veins, glow-worms | `grow_veins`, `LivingLights` | `glow_cave` | S |
| Walls and towers that break | `examples/buildings` | `buildings`, `voxel_destruction` | |

### Life

| Feature | Call | Where | |
|---|---|---|---|
| Characters with blended clips, planted feet, a gaze | `AnimGraph`, `set_foot_ik`, `set_look_at` | `characters`, `anim_states` | S |
| Bodies that breathe, recoil and fall by the blow | `lively`, `strike`, `anim_fall` | README "Life on top of the clips" | S |
| Clothes that never clip, skirts that swing | `dress`, `cloth` | README "Outfits" | S |
| Crowds of a thousand | crowds | `crowds` | S |
| Herds (farm and wild, with young, that flee as one), cats, birds, butterflies, fireflies | `Herds`, `Herd::wild`, `Cats`, critters | `critters`, `village` | S |
| Modern and future cities with towers, traffic and rooms behind the windows | `City` | `city` | M |
| Townsfolk with homes and work | `TownLife` | `village` | |
| Ragdolls | ragdolls | `ragdolls` | |

### Effects, sound and play

| Feature | Call | Where | |
|---|---|---|---|
| Fire, smoke, sparks, rain, snow | particles | `particles` | S |
| Spells as data: volumetric fire, frost, lightning, sigils | `Fx`, `play_fx` | `spell_fx` | S |
| Bodies of water and slime | `FxLiquid` | `liquid_shapes` | S |
| Doorways one sees and walks through | portals | `portal_world`, `rift_planes` | S |
| Sound with a place, echo and walls in the way | `play_sound` | `audio` | S |
| Ships, stations and cities kilometres long, loaded in pieces from far off down to one's feet | `spawn_in_pieces`, `PieceSource` | `long_ship` | |
| The inside of ships, stations and castles with thousands of rooms on many decks, loaded room by room, standing or moving | `spawn_interior`, `InteriorPlan` | `ship_decks` | |
| Exhaust of ships' engines, thrusters and rockets, near and far, lighting the stern | `Plume`, `plumes_mut` | `ship_drives` | |
| Weightlessness: thrusters, pushing off, holding on, magnetic boots, a view with no up | `Character::floats`, `float_move`, `FreeLook` | `zero_g` | |
| Walking on walls and ceilings: rooms lived in on all six sides, twisting paths, gates at any angle | `add_walk_surface`, `RoundedRoom`, `WalkMesh` | `wall_walk` | |
| Physics, joints, triggers, swimming, climbing | `add_body`, `add_character` | `physics`, `gameplay` | S |
| Driving: rovers and cars on sprung wheels, hovering cars, getting in and out, on hills, round moons and on moving ground | `add_vehicle`, `drive`, `board`, `VehicleView` | `vehicles` | |
| A themed, animated HUD and windows | `UiSkin` | `ui_skin` | S |

Every feature has a README section with a recipe, and "Where to find things"
in [AGENTS.md](../AGENTS.md) is the longer index.

## When Engine does not fit

Look for the feature here before you write your own sky, fog, grass, trees or
terrain mesher: a replacement starts years behind and loses the light that
comes with it. When the feature is there and doesn't fit (Engine's sky, haze,
grass and land take +Y as up, so a ring world or a small planet bends them),
say so in an issue in this repo and extend Engine, as a general feature.
Engine is meant to grow that way.
