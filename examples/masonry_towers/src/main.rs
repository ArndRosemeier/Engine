//! Round masonry: a lighthouse, a spire sheared along a plane and a snapped
//! column, built from curved blocks with `Architecture::tower`.
//!
//! `MASONRY_TOWERS_VIEW=close` looks at the cut face of the spire from near by.
use engine::prelude::*;

fn main() -> EngineResult<()> {
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    let close = engine::env::text("MASONRY_TOWERS_VIEW").as_deref() == Some("close");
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
        }
        if close {
            world.look_orbit(Vec3::new(4.0, 20.0, 0.0), 22.0, 150.0, 18.0);
        } else {
            yaw += frame.dt * 4.0;
            world.look_orbit(Vec3::new(2.0, 11.0, 4.0), 62.0, yaw, 8.0);
        }
        Ok(())
    })
}
