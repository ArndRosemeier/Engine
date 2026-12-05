//! Stone walls and floors from up close and far away.
//!
//! A rubble wall runs beside a flagstone court under a low morning sun.
//! Two views, one after the other: along the wall and across the court
//! (where a texture that repeats shows as a grid), then a step from the wall
//! (where a texture with too few pixels turns soft).
//! `ENGINE_CLOSEUP_VIEW=wide|near` holds one view. `ENGINE_CLOSEUP_WEATHER=rain`
//! turns the morning to rain: the stone gets wet, puddles stand in the
//! court's low parts, and a stone canopy keeps the ground under it dry.
use engine::prelude::*;

/// Seconds the wide view is held before the near one (when not fixed).
const WIDE_SECONDS: f32 = 1.2;

fn textured(mut mesh: Mesh, layer: impl Into<Layer>, roughness: f32) -> EngineResult<Mesh> {
    texture_layer(layer).apply_triplanar(&mut mesh)?;
    mesh.set_surface_material(SurfaceMaterial {
        roughness,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(mesh)
}

fn main() -> EngineResult<()> {
    let view = std::env::var("ENGINE_CLOSEUP_VIEW").unwrap_or_default();
    let rain = std::env::var("ENGINE_CLOSEUP_WEATHER").is_ok_and(|w| w == "rain");
    let settings = Settings::default().vsync(false);
    Engine::run_with_settings("materials up close", settings, move |world, frame| {
        if frame.first {
            let mut sky = PhysicalSky::at_hour(9.0);
            if rain {
                sky = sky.with_weather(SkyWeather {
                    cover: 0.9,
                    density: 0.7,
                    dark: 0.3,
                    sun: 0.2,
                    fog: 0.2,
                    rain: 0.7,
                });
            }
            world.set_physical_sky(Some(sky));
            let court = Shape::box_at((0.0, -0.1, 20.0), (60.0, 0.2, 60.0), rgb(255, 255, 255))?;
            world.spawn(textured(court, MedievalLayer::Flagstone, 0.6)?);
            let wall = Shape::box_at((-2.0, 2.0, 15.0), (0.8, 4.0, 40.0), rgb(255, 255, 255))?;
            world.spawn(textured(wall, MedievalLayer::Rubble, 0.8)?);
            let block = Shape::box_at((1.5, 0.45, 4.0), (1.2, 0.9, 1.0), rgb(255, 255, 255))?;
            world.spawn(textured(block, NaturalLayer::Limestone, 0.7)?);
            if rain {
                // A canopy on two posts: the court under it stays dry.
                let mut canopy =
                    Shape::box_at((5.0, 2.6, 9.0), (2.6, 0.2, 2.6), rgb(255, 255, 255))?;
                canopy.add_box(
                    Vec3::new(3.9, 1.25, 9.0),
                    Vec3::new(0.25, 2.5, 0.25),
                    rgb(255, 255, 255),
                )?;
                canopy.add_box(
                    Vec3::new(6.1, 1.25, 9.0),
                    Vec3::new(0.25, 2.5, 0.25),
                    rgb(255, 255, 255),
                )?;
                world.spawn(textured(canopy, NaturalLayer::Limestone, 0.7)?);
            }
        }
        if rain && !frame.first {
            world.check("the stone is wet in the rain", world.wetness() > 0.5);
        }
        let near = match view.as_str() {
            "near" => true,
            "wide" => false,
            _ => frame.time > WIDE_SECONDS,
        };
        if near {
            // Half a metre from the wall, looking at it a little from the side.
            world.look_first_person(Vec3::new(-0.9, 1.5, 3.0), -60.0, -12.0);
        } else {
            // Head height, looking along the wall and across the court (in
            // the rain, towards the canopy and the dry ground under it).
            let (yaw, pitch) = if rain { (14.0, -14.0) } else { (-12.0, -9.0) };
            world.look_first_person(Vec3::new(0.2, 1.7, 0.0), yaw, pitch);
        }
        world.report("view", if near { "near" } else { "wide" });
        Ok(())
    })
}
