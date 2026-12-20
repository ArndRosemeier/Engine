//! Two scales of lettering. All of it is ordinary scenery, ready before
//! the first frame. The camera moves past the raised title to the plaque.
use engine::prelude::*;

const R: f32 = 6.0;

fn gallery() -> EngineResult<Vec<(Mesh, Place)>> {
    use SignFont::*;
    let brass = rgb(232, 173, 86);
    let ink = rgb(18, 38, 46);
    let mut scene = Vec::new();
    let mut hang = |mesh, y, z| scene.push((mesh, Place::new(0., y, z)));
    let field = |w, h| Inscription::new(Roman, w, h).curved(R);
    hang(field(18., 10.).panel(rgb(39, 68, 74))?, 2., -0.18);
    hang(field(11., 1.24).panel(brass)?, 2.92, -0.085);
    hang(field(11., 1.18).panel(ink)?, 2.92, -0.063);
    for y in [2.4, 3.44] {
        hang(field(11., 0.012).panel(brass)?, y, -0.045);
    }
    let mut title = Inscription::new(Noble, 7.8, 0.68).curved(R).raised(
        "The Grand Athenaeum",
        0.082,
        rgb(255, 209, 127),
    )?;
    title.set_surface_material(SurfaceMaterial {
        metallic: 0.36,
        roughness: 0.32,
        ..SurfaceMaterial::METAL
    });
    hang(title, 2.92, -0.028);
    for side in [-1., 1.] {
        let w = 2.7;
        for i in 0..4 {
            let x = (1.34 + i as f32 * 0.16) * side;
            let h = [0.35, 0.68, 1.05, 1.23][i];
            let line = field(0.018, h).panel(brass)?;
            let mut placed = Mesh::new();
            placed.append_translated(&line, Vec3::new(x, 0., 0.))?;
            hang(placed, 1.44, x * x / (2. * R) - 0.055);
        }
        hang(field(w, 0.015).panel(brass)?, 1.44 + side * 0.77, -0.08);
    }
    hang(field(2.42, 1.39).panel(brass)?, 1.44, -0.105);
    hang(field(2.365, 1.335).panel(ink)?, 1.44, -0.09);
    hang(field(2.31, 1.28).panel(brass)?, 1.44, -0.069);
    hang(field(2.27, 1.24).panel(ink)?, 1.44, -0.056);
    hang(
        field(1.81, 0.165).raised("The Last Shift", 0.014, brass)?,
        1.83,
        -0.037,
    );
    hang(field(1.54, 0.009).panel(brass)?, 1.68, -0.022);
    let passage = "Eighteen strokes, then silence. The wheel still keeps time for the workers \
                   who never came up. Even now the keeper counts them, one by one.";
    let story = Inscription::new(Calligraphy, 2.08, 0.75)
        .curved(R)
        .paragraph()
        .painted(passage, rgb(46, 27, 17), rgb(250, 223, 174))?;
    hang(story, 1.265, -0.018);
    Ok(scene)
}

fn main() -> EngineResult<()> {
    let mut parts = gallery()?;
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("inscriptions", settings, move |world, frame| {
        if frame.first {
            world.set_sun((-0.45, 0.65, 0.8), 0.50);
            for (mesh, at) in parts.drain(..) {
                let id = world.spawn(mesh);
                world.set_place(id, at)?;
            }
            world.add_lamp(Lamp::point((-2.2, 3.9, 1.2), rgb(255, 206, 132), 4., 4.5))?;
            world.set_camera_lens(45., 0.05);
        }
        let t = (frame.time * 0.48).sin().powi(2);
        let eye = Vec3::new(-1.6 * (1. - t), 1.75 - 0.31 * t, 7.7 - 5.83 * t);
        world.look_at_up(eye, (0., 2.15 - 0.71 * t, 0.), Vec3::Y);
        world.check("eye stays in the gallery", eye.z > 1.);
        Ok(())
    })
}
