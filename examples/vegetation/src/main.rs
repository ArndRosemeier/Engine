//! The vegetation port: sixteen tree species and shrubs, swaying in the wind.
//!
//! A row of every species stands in front of a mixed wood of about 3000
//! trees (per-instance LOD: full detail, mid, far canopy hulls). The camera
//! drifts along the row; rocks of every shape lie in front and in the wood.
//!
//! `ENGINE_WIND=1.5` blows harder (0 calm .. 2 storm), `ENGINE_SEASON=0.8`
//! turns the leaves, `ENGINE_SKY_HOUR=17.5` sets the time of day,
//! `ENGINE_ROCKS_CLOSE=1` looks at the rocks up close, `ENGINE_VEG_NEW=1` at
//! the newest species (spruce and fir) and `ENGINE_VEG_NEW=2` at the trees in bloom,
//! `ENGINE_VEG_NEW=3` at a patch of ferns, `ENGINE_VEG_NEW=4` at the ponderosa pines,
//! `ENGINE_VEG_NEW=5` at a bed of reeds, `ENGINE_VEG_NEW=6` at weeping willows,
//! `ENGINE_VEG_NEW=7` at hedgerows (clipped, grown out on a bank, in blossom)
//! `ENGINE_VEG_NEW=8` at the willows and hedges from further off and
//! `ENGINE_VEG_NEW=9` at a fen wood: mossy, sickly oaks and willows, dead
//! snags, mossy logs and stumps (`tree_model_decayed`); `ENGINE_VEG_NEW=10` at
//! the fen wood far off, `ENGINE_VEG_NEW=11` up into a fen oak's moss and
//! `ENGINE_VEG_NEW=12` at stone pines and olives, `ENGINE_VEG_NEW=13` at bald
//! cypresses in a swamp, hung with moss, and `ENGINE_VEG_NEW=14` at the fen
//! wood at middle distance. `ENGINE_VEG_SNOW=0.7` lays snow
//! on all of it (`SnowCover`), 0 bare .. 1 deep. `ENGINE_VEG_GREY=1` shuts the
//! sky with grey cloud: judge a tree's shape there, the sun flatters it.
//! `ENGINE_VEG_RAIN=0.6` lets it rain from that grey sky, or snow over snow.
//! `ENGINE_VEG_AT=x,y,z,yaw,pitch` puts the camera anywhere (`ENGINE_VEG_SPIN=0.5`
//! turns it that many degrees a second, to see whether leaves flicker), and
//! `ENGINE_VEG_STAND=Oak,Birch` plants only a small stand of those kinds on grass,
//! `ENGINE_VEG_STAND=Giants` a wood of giants 75 m high.
//! `ENGINE_VEG_CLEAR=2` dissolves the leaves within 2 m of the camera of
//! `ENGINE_VEG_AT` and those on the way to a point 6 m ahead of it.
use engine::prelude::*;

mod stand;

fn env(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// The camera of `ENGINE_VEG_AT`: place, yaw and pitch.
fn camera_at() -> Option<[f32; 5]> {
    let text = std::env::var("ENGINE_VEG_AT").ok()?;
    let n: Vec<f32> = text.split(',').filter_map(|v| v.parse().ok()).collect();
    n.try_into().ok()
}

fn main() -> EngineResult<()> {
    let wind = env("ENGINE_WIND", 0.6);
    let season = env("ENGINE_SEASON", 0.0);
    let hour = env("ENGINE_SKY_HOUR", 15.5);
    let snow = env("ENGINE_VEG_SNOW", 0.0);
    let screenshot = std::env::var_os("ENGINE_SCREENSHOT").is_some();

    Engine::run("vegetation", move |world, frame| {
        world.set_vsync(false);
        if frame.first {
            if snow > 0.0 {
                world.set_snow_cover(Some(SnowCover::even(snow)?));
            }
            world.set_wind(wind)?;
            world.set_season(season)?;
            if let Some(kinds) = stand::asked() {
                world.set_view_distance(900.0)?;
                return stand::spawn(world, &kinds);
            }
            world.spawn(Shape::box_at(
                (0.0, -0.05, 0.0),
                (1600.0, 0.1, 1600.0),
                rgb(88, 116, 60),
            )?);
            // The row: every species twice (two variants), then shrubs.
            for (i, species) in TreeSpecies::ALL.iter().enumerate() {
                for v in 0..2u32 {
                    let model = tree_model(*species, v)?;
                    let x = (i as f32 - 4.5) * 16.0 + v as f32 * 7.0;
                    let z = 30.0 + v as f32 * 9.0;
                    let id = world.spawn_lod(model.lod_levels())?;
                    world.set_lod_places(
                        id,
                        &[Place::at(x, 0.0, z)?.yaw_deg(i as f32 * 41.0 + v as f32 * 97.0)?],
                    )?;
                }
            }
            // In bloom: the same species in colour, near the row's right end.
            let blooms = [
                (TreeSpecies::Acacia, rgb(150, 90, 230), 1.0),
                (TreeSpecies::Acacia, rgb(255, 80, 40), 0.8),
                (TreeSpecies::Linden, rgb(255, 150, 190), 0.9),
                (TreeSpecies::Willow, rgb(255, 210, 60), 0.7),
                (TreeSpecies::Baobab, rgb(60, 220, 210), 1.0),
            ];
            for (i, (species, color, share)) in blooms.into_iter().enumerate() {
                let model = tree_model_in_bloom(species, 3, Bloom::new(color, share))?;
                let id = world.spawn_lod(model.lod_levels())?;
                world.set_lod_places(id, &[Place::at(200.0 + i as f32 * 15.0, 0.0, 34.0)?])?;
            }
            let shrubs = (0..24)
                .map(|i| {
                    Place::at((i as f32 - 12.0) * 6.5, 0.0, 18.0 + (i % 3) as f32 * 2.0)?
                        .yaw_deg(i as f32 * 53.0)
                })
                .collect::<EngineResult<Vec<Place>>>()?;
            for v in 0..2u32 {
                let mine: Vec<Place> = shrubs.iter().skip(v as usize).step_by(2).copied().collect();
                let id = world.spawn_lod(shrub_model(v)?.lod_levels())?;
                world.set_lod_places(id, &mine)?;
            }
            // Ferns: a patch of bracken under the spruces (view ENGINE_VEG_NEW=3).
            for v in 0..3u32 {
                let ferns = (0..14)
                    .map(|i| {
                        let a = (i * 3 + v as usize) as f32 * 2.4;
                        let r = 0.8 + ((i * 7 + v as usize * 5) % 11) as f32 * 0.35;
                        Place::at(300.0 + a.cos() * r * 1.6, 0.0, 10.0 + a.sin() * r)?
                            .yaw_deg(i as f32 * 71.0)?
                            .scale(0.8 + (i % 4) as f32 * 0.12)
                    })
                    .collect::<EngineResult<Vec<Place>>>()?;
                let id = world.spawn_lod(fern_model(v)?.lod_levels())?;
                world.set_lod_places(id, &ferns)?;
            }
            // Reeds: a bed of bulrush clumps (view ENGINE_VEG_NEW=5).
            for v in 0..3u32 {
                let reeds = (0..12)
                    .map(|i| {
                        let a = (i * 3 + v as usize) as f32 * 2.4;
                        let r = 0.6 + ((i * 7 + v as usize * 5) % 11) as f32 * 0.3;
                        Place::at(340.0 + a.cos() * r * 1.8, 0.0, 10.0 + a.sin() * r)?
                            .yaw_deg(i as f32 * 53.0)?
                            .scale(0.85 + (i % 4) as f32 * 0.1)
                    })
                    .collect::<EngineResult<Vec<Place>>>()?;
                let id = world.spawn_lod(reed_model(v)?.lod_levels())?;
                world.set_lod_places(id, &reeds)?;
            }
            // Weeping willows (view ENGINE_VEG_NEW=6).
            for (i, (x, z)) in [(400.0, 34.0), (416.0, 44.0), (386.0, 48.0)]
                .into_iter()
                .enumerate()
            {
                let model = tree_model(TreeSpecies::Willow, 20 + i as u32)?;
                let id = world.spawn_lod(model.lod_levels())?;
                world.set_lod_places(id, &[Place::at(x, 0.0, z)?.yaw_deg(i as f32 * 120.0)?])?;
            }
            // Hedgerows (view ENGINE_VEG_NEW=7): a clipped one, a grown-out
            // one on a bank, and one in blossom turning a corner.
            let lines: [(Hedge, Vec<Vec3>); 3] = [
                (
                    Hedge::trimmed(),
                    vec![Vec3::new(440.0, 0.0, 14.0), Vec3::new(480.0, 0.0, 14.0)],
                ),
                (
                    Hedge::wild().bank(0.6),
                    vec![Vec3::new(436.0, 0.0, 24.0), Vec3::new(484.0, 0.0, 24.0)],
                ),
                (
                    Hedge::wild().bloom(Bloom::new(rgb(246, 242, 228), 0.35)),
                    vec![
                        Vec3::new(440.0, 0.0, 36.0),
                        Vec3::new(470.0, 0.0, 36.0),
                        Vec3::new(476.0, 0.0, 60.0),
                    ],
                ),
            ];
            for (hedge, line) in lines {
                for v in 0..3u32 {
                    let model = hedge_model(&hedge, v)?;
                    let mine: Vec<Place> = model
                        .places_along(&line, |_, _| 0.0)
                        .into_iter()
                        .skip(v as usize)
                        .step_by(3)
                        .collect();
                    let id = world.spawn_lod(model.lod_levels())?;
                    world.set_lod_places(id, &mine)?;
                }
            }
            // A fen wood (view ENGINE_VEG_NEW=9): worn, mossy, sickly, dead.
            let fen = [
                (TreeSpecies::Oak, Decay::fen(), 499.0, 36.0),
                (
                    TreeSpecies::Willow,
                    Decay {
                        sparse: 0.25,
                        ..Decay::fen()
                    },
                    512.0,
                    38.0,
                ),
                (TreeSpecies::Oak, Decay::dead(), 524.0, 36.0),
                (TreeSpecies::Oak, Decay::fen(), 536.0, 38.0),
                (TreeSpecies::Spruce, Decay::dead(), 548.0, 36.0),
                (
                    TreeSpecies::Birch,
                    Decay {
                        sparse: 0.6,
                        ..Decay::fen()
                    },
                    560.0,
                    38.0,
                ),
                // A birch a fire swept through: charred black at the foot.
                (
                    TreeSpecies::Birch,
                    Decay {
                        sparse: 0.6,
                        sickly: 0.3,
                        char_m: 1.6,
                        ..Decay::default()
                    },
                    572.0,
                    36.0,
                ),
            ];
            for (i, (species, decay, x, z)) in fen.into_iter().enumerate() {
                let model = tree_model_decayed(species, 30 + i as u32, &decay)?;
                let id = world.spawn_lod(model.lod_levels())?;
                world.set_lod_places(id, &[Place::at(x, 0.0, z)?.yaw_deg(i as f32 * 77.0)?])?;
            }
            for (i, (log, x, z)) in [
                (true, 526.0, 20.0),
                (false, 540.0, 22.0),
                (true, 512.0, 24.0),
            ]
            .into_iter()
            .enumerate()
            {
                let model = deadwood_model_mossy(TreeSpecies::Oak, i as u32, log, 1.0)?;
                let id = world.spawn_lod(model.lod_levels())?;
                world.set_lod_places(id, &[Place::at(x, 0.0, z)?.yaw_deg(i as f32 * 50.0)?])?;
            }
            // A Mediterranean grove (view ENGINE_VEG_NEW=12): stone pines
            // behind, olives in front.
            for (i, (species, x, z)) in [
                (TreeSpecies::StonePine, 604.0, 52.0),
                (TreeSpecies::StonePine, 624.0, 58.0),
                (TreeSpecies::StonePine, 640.0, 48.0),
                (TreeSpecies::Olive, 608.0, 26.0),
                (TreeSpecies::Olive, 618.0, 30.0),
                (TreeSpecies::Olive, 630.0, 25.0),
            ]
            .into_iter()
            .enumerate()
            {
                let model = tree_model(species, 40 + i as u32)?;
                let id = world.spawn_lod(model.lod_levels())?;
                world.set_lod_places(id, &[Place::at(x, 0.0, z)?.yaw_deg(i as f32 * 97.0)?])?;
            }
            // A swamp of bald cypresses (view ENGINE_VEG_NEW=13): two hung
            // with moss, one bare.
            for (i, (decay, x, z)) in [
                (
                    Decay {
                        moss: 1.0,
                        sparse: 0.35,
                        ..Decay::fen()
                    },
                    676.0,
                    40.0,
                ),
                (
                    Decay {
                        moss: 0.7,
                        sparse: 0.2,
                        ..Decay::fen()
                    },
                    692.0,
                    52.0,
                ),
                (Decay::default(), 708.0, 38.0),
            ]
            .into_iter()
            .enumerate()
            {
                let model = tree_model_decayed(TreeSpecies::BaldCypress, 50 + i as u32, &decay)?;
                let id = world.spawn_lod(model.lod_levels())?;
                world.set_lod_places(id, &[Place::at(x, 0.0, z)?.yaw_deg(i as f32 * 113.0)?])?;
            }
            // Rocks: every shape twice in front, then strewn through the wood.
            for (i, shape) in RockShape::ALL.iter().enumerate() {
                for seed in 0..2u32 {
                    let rock = rock_model(*shape, seed)?;
                    let scale = 0.8 + seed as f32 * 0.5;
                    let id = world.spawn_lod(rock.lod_levels_scaled(scale))?;
                    let x = -58.0 + (i * 2 + seed as usize) as f32 * 4.5;
                    world.set_lod_places(
                        id,
                        &[Place::at(x, 0.0, 12.0 + seed as f32 * 2.5)?
                            .yaw_deg(i as f32 * 67.0 + seed as f32 * 131.0)?
                            .scale(scale)?],
                    )?;
                }
            }
            // Strewn rocks keep apart, so no two grow into each other (their
            // flattened feet would fight under the ground).
            let mut taken: Vec<(f32, f32, f32)> = Vec::new();
            for k in 0..8u32 {
                let mut rocks = Vec::new();
                for i in 0..60 {
                    let h = |j: u32| (i * 7919 + k * 104_729 + j * 15_485_863) % 1000;
                    let (x, z) = (h(1) as f32 - 500.0, 25.0 + h(2) as f32 * 0.55);
                    let scale = 0.5 + h(4) as f32 / 1000.0 * 1.6;
                    let r = scale * 1.3 * 1.2;
                    if taken
                        .iter()
                        .any(|&(tx, tz, tr)| (tx - x).hypot(tz - z) < tr + r)
                    {
                        continue;
                    }
                    taken.push((x, z, r));
                    rocks.push(
                        Place::at(x, 0.0, z)?
                            .yaw_deg(h(3) as f32 * 0.36)?
                            .scale(scale)?,
                    );
                }
                let rock = rock_model(RockShape::ALL[k as usize % 4], 10 + k)?;
                let id = world.spawn_lod(rock.lod_levels_scaled(1.3))?;
                world.set_lod_places(id, &rocks)?;
            }
            // The wood behind: a few individuals per species, scattered.
            let positions = scatter_on_xz(
                9,
                (-500.0, 0.0, 70.0).into(),
                (500.0, 0.0, 600.0).into(),
                12.0,
                0.9,
                0.0,
            );
            // Shake the scatter off its grid, and vary size a little.
            let places = positions
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let h = |k: u32| {
                        ((i as u32).wrapping_mul(2_654_435_761) ^ k.wrapping_mul(40_503)) % 1000
                    };
                    let jx = h(1) as f32 / 1000.0 - 0.5;
                    let jz = h(2) as f32 / 1000.0 - 0.5;
                    Place::at(p.x + jx * 9.0, 0.0, p.z + jz * 9.0)?
                        .yaw_deg(h(3) as f32 * 0.36)?
                        .scale(0.85 + h(4) as f32 / 1000.0 * 0.3)
                })
                .collect::<EngineResult<Vec<Place>>>()?;
            let wood = [
                TreeSpecies::Oak,
                TreeSpecies::Linden,
                TreeSpecies::Maple,
                TreeSpecies::Birch,
                TreeSpecies::Pine,
                TreeSpecies::Chestnut,
            ];
            let kinds = wood.len() * 2;
            for k in 0..kinds {
                let mine: Vec<Place> = places.iter().skip(k).step_by(kinds).copied().collect();
                let model = tree_model(wood[k % wood.len()], 10 + k as u32)?;
                let id = world.spawn_lod(model.lod_levels())?;
                world.set_lod_places(id, &mine)?;
            }
            eprintln!("{} trees in the wood", places.len());
            world.set_view_distance(900.0)?;
        }
        // Under a closed grey sky only shape and shade tell leaves apart; the
        // sun flatters a tree that has neither.
        let sky = PhysicalSky::at_hour(hour);
        let grey = std::env::var_os("ENGINE_VEG_GREY").is_some();
        world.set_physical_sky(Some(if grey {
            sky.with_weather(SkyWeather {
                cover: 1.0,
                density: 0.9,
                rain: env("ENGINE_VEG_RAIN", 0.0),
                ..SkyWeather::CLEAR
            })
        } else {
            sky
        }));
        let t = if screenshot { 0.0 } else { frame.time };
        let close = std::env::var_os("ENGINE_VEG_CLOSE").is_some();
        let x = -70.0 + (t * 0.03).sin() * 60.0;
        let given = camera_at().or_else(|| stand::asked().map(|_| stand::eye(frame.time)));
        if let Some([x, y, z, yaw, pitch]) = given {
            let yaw = yaw + env("ENGINE_VEG_SPIN", 0.0) * frame.time;
            world.look_first_person(Vec3::new(x, y, z), yaw, pitch);
            let clear = env("ENGINE_VEG_CLEAR", 0.0);
            let (turn, up) = (yaw.to_radians(), pitch.to_radians());
            let ahead = Vec3::new(turn.sin() * up.cos(), up.sin(), turn.cos() * up.cos());
            let followed = Vec3::new(x, y, z) + ahead * 6.0;
            world.set_leaf_clearance((clear > 0.0).then_some((followed, clear)))?;
        } else if let Some(which) = std::env::var_os("ENGINE_VEG_NEW") {
            // The newest species, spruce and fir (1), or the trees in bloom (2).
            if which == "13" {
                // The bald cypresses, whole, from standing height.
                world.look_first_person(Vec3::new(692.0, 2.0, 6.0), 0.0, 14.0);
            } else if which == "12" {
                // The Mediterranean grove: olives in front, stone pines behind.
                world.look_first_person(Vec3::new(620.0, 2.2, 6.0), 0.0, 9.0);
            } else if which == "11" {
                // Under a fen oak, looking up into its moss beards.
                world.look_first_person(Vec3::new(533.0, 2.5, 28.0), 20.0, 18.0);
            } else if which == "14" {
                // The same wood at middle distance: its willows are tresses, not slabs.
                world.look_first_person(Vec3::new(520.0, 3.0, -28.0), 0.0, 3.0);
            } else if which == "10" {
                // The fen wood far off: thin, sickly crowns, not green balls.
                world.look_first_person(Vec3::new(530.0, 6.0, -190.0), 0.0, 1.5);
            } else if which == "9" {
                // The fen wood.
                world.look_first_person(Vec3::new(530.0, 4.0, -6.0), 0.0, 6.0);
            } else if which == "8" {
                // Willows and hedges from further off, a little above.
                world.look_first_person(Vec3::new(432.0, 9.0, -40.0), 0.0, -8.0);
            } else if which == "7" {
                // Hedgerows from standing height.
                world.look_first_person(Vec3::new(431.0, 2.2, 2.0), 52.0, -6.0);
            } else if which == "6" {
                // Weeping willows, whole.
                world.look_first_person(Vec3::new(402.0, 2.0, 6.0), 0.0, 8.0);
            } else if which == "5" {
                // Reeds from standing height.
                world.look_first_person(Vec3::new(340.0, 1.6, 4.0), 0.0, -6.0);
            } else if which == "4" {
                // The ponderosa pines, whole.
                world.look_first_person(Vec3::new(187.0, 2.0, 2.0), 0.0, 22.0);
            } else if which == "3" {
                // Ferns from standing height.
                world.look_first_person(Vec3::new(300.0, 1.7, 4.5), 0.0, -14.0);
            } else {
                let x = if which == "2" { 230.0 } else { 160.0 };
                world.look_first_person(Vec3::new(x, 5.0, 2.0), 0.0, 4.0);
            }
        } else if std::env::var_os("ENGINE_ROCKS_CLOSE").is_some() {
            world.look_first_person(Vec3::new(-44.0, 1.6, 6.5), 0.0, -12.0);
        } else if close {
            world.look_first_person(Vec3::new(-40.0, 3.0, 8.0), 20.0, 12.0);
        } else {
            world.look_first_person(Vec3::new(x, 4.0, -12.0), 8.0, 4.0);
        }
        Ok(())
    })
}
