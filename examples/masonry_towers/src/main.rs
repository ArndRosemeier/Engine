//! Round masonry: a lighthouse, a spire sheared along a plane and a snapped
//! column, built from curved blocks with `Architecture::tower`.
//!
//! `MASONRY_TOWERS_VIEW=close` looks at the cut face of the spire from near by,
//! `MASONRY_TOWERS_VIEW=moss` at a paved floor in three ages of moss before a
//! wall with ivy.
use engine::prelude::*;

fn main() -> EngineResult<()> {
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    let view = engine::env::text("MASONRY_TOWERS_VIEW").unwrap_or_default();
    let mut yaw = 200.0f32;
    Engine::run_with_settings("masonry towers", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(16.0)));
            let ground = world.spawn(Shape::box_at(
                (0.0, 0.0, 0.0),
                (200.0, 0.2, 200.0),
                rgb(110, 118, 84),
            )?);
            world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;

            let m = Masonry::default();
            // Build on the loading thread in a game; here all three at once.
            let lighthouse = Tower {
                radius: [4.5, 3.1],
                height: 26.0,
                shear: None,
            };
            let spire = Tower {
                radius: [5.0, 2.6],
                height: 40.0,
                shear: Some(Shear {
                    low: 14.0,
                    high: 30.0,
                    toward_deg: 150.0,
                    ragged: 0.0,
                }),
            };
            let pillar = Tower {
                shear: Some(Shear {
                    low: 11.0,
                    high: 16.0,
                    toward_deg: 40.0,
                    ragged: 2.5,
                }),
                ..Tower::column(2.2, 24.0)
            };
            let mut blocks = 0;
            for (i, (t, at)) in [
                (lighthouse, Vec3::new(-18.0, 0.0, 6.0)),
                (spire, Vec3::new(4.0, 0.0, 0.0)),
                (pillar, Vec3::new(22.0, 0.0, 8.0)),
            ]
            .into_iter()
            .enumerate()
            {
                let piece = Architecture::tower(&t, &m, 7 + i as u32)?;
                for &(mut pose, half) in piece.solids() {
                    pose.position += at;
                    world.add_collider_box(pose, half)?;
                }
                let mesh = piece.into_mesh();
                blocks += mesh.face_count();
                let id = world.spawn(mesh);
                world.set_place(id, Place::new(at.x, at.y, at.z))?;
                world.check(
                    "every tower stands on its foot",
                    world.world_transform(id)?.w_axis.y.abs() < 1e-3,
                );
            }
            world.report("tower triangles", blocks);
            if view == "moss" {
                mossy_court(world, &m)?;
            }
        }
        if view == "moss" {
            world.look_first_person(COURT + Vec3::new(0.0, 1.7, -7.0), 0.0, -14.0);
        } else if view == "close" {
            world.look_orbit(Vec3::new(4.0, 20.0, 0.0), 22.0, 150.0, 18.0);
        } else {
            yaw += frame.dt * 4.0;
            world.look_orbit(Vec3::new(2.0, 11.0, 4.0), 62.0, yaw, 8.0);
        }
        Ok(())
    })
}

/// Where the paved floor of the `moss` view lies.
const COURT: Vec3 = Vec3::new(0.0, 0.0, 60.0);

/// A little moss, some and much on the same paving, and ivy on the wall
/// behind it.
fn mossy_court(world: &mut World, m: &Masonry) -> EngineResult<()> {
    let stone = natural_layer(NaturalLayer::Limestone);
    let mut lay = |mut mesh: Mesh, moss: f32, at: Vec3| -> EngineResult<()> {
        stone.apply_scaled(&mut mesh, 1.4)?;
        mesh.set_growth(Growth {
            moss,
            lichen: 0.2,
            stains: 0.4,
        })?;
        let id = world.spawn(mesh);
        world.set_place(id, Place::new(at.x, at.y, at.z))
    };
    for (i, moss) in [0.12, 0.24, 0.4].into_iter().enumerate() {
        let floor = Architecture::slab(Vec3::new(4.0, 0.4, 10.0), m, i as u32)?;
        let x = (i as f32 - 1.0) * 4.0;
        lay(floor.into_mesh(), moss, COURT + Vec3::new(x, -0.25, 0.0))?;
    }
    let wall = Architecture::slab(Vec3::new(12.0, 5.0, 1.0), m, 9)?;
    lay(wall.into_mesh(), 0.3, COURT + Vec3::new(0.0, 0.0, 5.5))?;
    let mut ivy = IvyGrowth::new(Ivy::default(), 4);
    ivy.climb(Vec3::new(1.5, 0.0, 0.0), Vec3::X, -Vec3::Z, 7.0, 4.8);
    let id = world.spawn_lod(ivy.build()?.lod_levels())?;
    let at = COURT + Vec3::new(0.0, 0.0, 4.98);
    world.set_lod_places(id, &[Place::new(at.x, at.y, at.z)])
}
