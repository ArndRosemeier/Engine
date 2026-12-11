//! A town that comes and goes: its video memory comes back when it is despawned.
//!
//! A home village stays by the camera the whole run; a second town 3 km
//! away is drawn, then taken out again, as a game does when the player
//! walks away from a town. The arena pages that held the far town's meshes
//! must go back to the device (pages are grouped by square kilometre), and
//! every buffer the program holds must fall back near where it was before.
//! The far town is the smaller one, as a game's town is a small part of
//! all it draws, and the camera visits it while it stands. While the
//! camera is away, the home town's close-up meshes leave the card
//! (`World::set_lod_detail_unload`), and they come back when it returns.
use engine::prelude::*;
use engine::settlement::draw::{spawn_town_with, SpawnedTown, TownLook};
use engine::settlement::town::{plan_town, TownSite};

/// Frames: home town at 1, far town at SPAWN, gone at CLEAR, read at END.
const SPAWN: u64 = 40;
const CLEAR: u64 = 120;
const END: u64 = 200;

fn height(x: f64, z: f64) -> f64 {
    2.0 * (x / 45.0).sin() + 1.5 * (z / 60.0).cos()
}

fn town(world: &mut World, seed: u32, x: f64, size: f64) -> EngineResult<SpawnedTown> {
    let site = TownSite::new(seed, x, 0.0, size, &height);
    let plan = plan_town(&site);
    let sets = spawn_town_with(world, &plan, &height, TownLook::default())?;
    Ok(SpawnedTown {
        sets,
        ..SpawnedTown::default()
    })
}

#[derive(Default)]
struct Run {
    frame: u64,
    far: Option<SpawnedTown>,
    /// (geometry MiB, all buffers MiB, memory blocks) just before the far
    /// town came.
    before: Option<(u64, u64, u64)>,
    /// The same with the far town in.
    with_far: Option<(u64, u64, u64)>,
    /// Level meshes off the card while the camera was at the far town.
    parked_away: usize,
}

fn main() -> EngineResult<()> {
    let mut run = Run::default();
    let settings = Settings::default().window(960, 540).vsync(false);
    Engine::run_with_settings("town churn", settings, move |world, frame| {
        run.frame += 1;
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(15.0)));
            town(world, 7, 0.0, 3.0)?;
        }
        // The camera visits the far town while it stands, as a player
        // would: its meshes go into draw lists, bundles and shadow caches.
        let visiting = run.frame > SPAWN + 2 && run.frame < CLEAR;
        let target = if visiting { 3000.0 } else { 0.0 };
        world.look_orbit(Vec3::new(target, 4.0, 0.0), 120.0, 30.0, 25.0);
        let census = world.resource_census().gpu;
        let now = (census.geometry_mib, census.buffer_mib, census.memory_blocks);
        match run.frame {
            f if f == SPAWN => {
                run.before = Some(now);
                run.far = Some(town(world, 11, 3000.0, 1.5)?);
            }
            f if f == CLEAR => {
                run.with_far = Some(now);
                run.parked_away = world.lod_parked().0;
                // The far town's close-ups were on the card for the visit.
                let shown = run.far.as_ref().map_or(0, |far| {
                    far.sets
                        .iter()
                        .filter(|id| {
                            world
                                .lod_levels(**id)
                                .ok()
                                .and_then(|l| l.first().copied())
                                .is_some_and(|e| {
                                    world
                                        .entity(e)
                                        .is_ok_and(|e| !e.mesh().positions.is_empty())
                                })
                        })
                        .count()
                });
                world.report("far_close_ups_on_card", shown);
                world.check(
                    "the far town's close-ups came onto the card for the visit",
                    shown > 0,
                );
                if let Some(mut far) = run.far.take() {
                    far.despawn(world);
                }
            }
            f if f == END => {
                let (before, with_far) = (
                    run.before.unwrap_or_default(),
                    run.with_far.unwrap_or_default(),
                );
                world.report("geometry_mib_before", before.0);
                world.report("geometry_mib_with_far_town", with_far.0);
                world.report("geometry_mib_after", now.0);
                let (parked, parked_vertices) = world.lod_parked();
                world.report("close_ups_off_card_away", run.parked_away);
                world.report("close_ups_off_card_back_home", parked);
                world.report("vertices_off_card_back_home", parked_vertices);
                world.check(
                    "the home town's close-ups left the card while the camera was away",
                    run.parked_away > 0,
                );
                world.check(
                    "close-ups near the camera came back when it returned",
                    parked < run.parked_away,
                );
                world.report("pages_live_mib_after", census.pages_live_mib);
                world.check(
                    "no draw list or bundle keeps pages the arena let go",
                    census.pages_live_mib <= census.geometry_mib + 1,
                );
                world.report("buffer_mib_before", before.1);
                world.report("buffer_mib_with_far_town", with_far.1);
                world.report("buffer_mib_after", now.1);
                world.report("memory_blocks_before", before.2);
                world.report("memory_blocks_with_far_town", with_far.2);
                world.report("memory_blocks_after", now.2);
                world.check(
                    "the home town's close-ups gave their pages back while the camera was away",
                    with_far.0 + 200 < before.0,
                );
                // One spare page may stay (up to about 66 MiB).
                world.check(
                    "the far town's mesh pages came back",
                    now.0 <= before.0 + 70,
                );
                world.check(
                    "every buffer of the far town came back",
                    now.1 <= before.1 + 70,
                );
            }
            _ => {}
        }
        Ok(())
    })
}
