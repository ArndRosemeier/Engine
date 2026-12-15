//! Instance batches that change, vanish and come back (a city size switch).
//!
//! A streamed city moves and refills its instance lists, then a new city size
//! despawns every instanced thing at once. The renderer must drop the batches
//! of what is gone (it once kept them and panicked on the next shadow pass).
use engine::prelude::*;

const SPAWN: u32 = 5;
const CHANGE: u32 = 15;
const CLEAR: u32 = 25;
const AGAIN: u32 = 35;
const REPLACE: u32 = 40;
const GROW: u32 = 45;
const DIRECT: u32 = 50;
const INDIRECT: u32 = 55;
const END: u32 = 60;

fn lamp() -> EngineResult<Mesh> {
    Shape::box_at((0.0, 1.0, 0.0), (0.3, 2.0, 0.3), rgb(40, 44, 50))
}

fn row(count: usize, z: f32) -> Vec<Place> {
    (0..count)
        .map(|i| Place::new(-10.0 + i as f32 * 2.0, 0.0, z))
        .collect()
}

fn main() -> EngineResult<()> {
    let mut n = 0u32;
    let mut batch: Option<EntityId> = None;
    let mut rounds = 0u32;
    let mut tile = None;
    let mut house = None;
    Engine::run("batch churn", move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(15.0)));
            let ground = world.spawn(Shape::box_at(
                (0.0, 0.0, 0.0),
                (40.0, 0.2, 40.0),
                rgb(90, 120, 70),
            )?);
            world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;
        }
        world.look_orbit(Vec3::new(0.0, 1.0, 5.0), 18.0, 20.0, 25.0);
        n += 1;
        match n {
            SPAWN | AGAIN => {
                let proto = world.spawn_instanced(lamp()?);
                world.set_instances(proto, &row(8, 5.0))?;
                batch = Some(proto);
            }
            7 | 17 => {
                let copy = world.spawn_instanced_like(batch.expect("lamp model"))?;
                world.set_instances(copy, &row(4, 9.0))?;
                if let Some(old) = tile.replace(copy) {
                    world.despawn(old);
                }
            }
            8 => {
                let id = world.spawn_lod_prepared(vec![
                    (lamp()?.prepare(), 50.0),
                    (lamp()?.prepare(), 3000.0),
                ])?;
                world.set_lod_places(id, &[Place::new(900.0, 0.0, 0.0)])?;
                world.set_lod_detail_unload(id, true)?;
                world.check("the streamed detail parks", world.lod_parked().0 == 1);
                house = Some(id);
            }
            12 => {
                let id = house.expect("streamed house");
                world.set_lod_detail_unload(id, false)?;
                world.set_lod_places(id, &row(1, 1.0))?;
                world.check("the close level returns", world.lod_parked().0 == 0);
            }
            22 => {
                world.despawn(tile.take().expect("tile copy"));
                world.despawn_lod(house.take().expect("streamed house"));
            }
            // A touch: the same batch gets other places (updated in place).
            CHANGE => {
                if let Some(proto) = batch {
                    world.set_instances(proto, &row(8, 7.0))?;
                }
            }
            // A new city size: everything instanced goes at once.
            CLEAR => {
                if let Some(proto) = batch.take() {
                    world.despawn(proto);
                    rounds += 1;
                }
            }
            // The batch count is unchanged but the old target is gone.
            REPLACE => {
                world.despawn(batch.take().expect("second row"));
                let proto = world.spawn_instanced(lamp()?);
                world.set_instances(proto, &row(8, 3.0))?;
                batch = Some(proto);
            }
            // Force a new allocation, then skip GPU culling for a few frames.
            GROW => world.set_instances(batch.expect("replacement"), &row(128, 5.0))?,
            DIRECT => world.set_instance_submit(InstanceSubmit::CpuIndexed),
            INDIRECT => world.set_instance_submit(InstanceSubmit::GpuIndirect),
            _ => {}
        }
        world.check(
            "the run got past the despawn and the respawn",
            n < END || rounds >= 1,
        );
        world.report("frames", n);
        Ok(())
    })
}
