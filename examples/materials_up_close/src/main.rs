//! Stone walls and floors from up close and far away.
//!
//! A rubble wall runs beside a flagstone court under a low morning sun.
//! Two views, one after the other: along the wall and across the court
//! (where a texture that repeats shows as a grid), then a step from the wall
//! (where a texture with too few pixels turns soft).
//! `ENGINE_CLOSEUP_VIEW=wide|near` holds one view.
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
    let settings = Settings::default().vsync(false);
    Engine::run_with_settings("materials up close", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(9.0)));
            let court = Shape::box_at((0.0, -0.1, 20.0), (60.0, 0.2, 60.0), rgb(255, 255, 255))?;
            world.spawn(textured(court, MedievalLayer::Flagstone, 0.6)?);
            let wall = Shape::box_at((-2.0, 2.0, 15.0), (0.8, 4.0, 40.0), rgb(255, 255, 255))?;
            world.spawn(textured(wall, MedievalLayer::Rubble, 0.8)?);
            let block = Shape::box_at((1.5, 0.45, 4.0), (1.2, 0.9, 1.0), rgb(255, 255, 255))?;
            world.spawn(textured(block, NaturalLayer::Limestone, 0.7)?);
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
            // Head height, looking along the wall and across the court.
            world.look_first_person(Vec3::new(0.2, 1.7, 0.0), -12.0, -9.0);
        }
        world.report("view", if near { "near" } else { "wide" });
        Ok(())
    })
}
