//! Road signposts that are read: every built-in style at a crossroads,
//! each board lettered with its place and distance and pointing down its
//! own road (`engine::settlement::signpost`).
//!
//! `SIGNPOSTS_STYLE=<name>` looks at one style from a few steps away (the
//! names are `SignStyle::preset_names()`); without it the camera stands
//! back and sees them all along the road. `SIGNPOSTS_HOUR` sets the time of
//! day (19.5 shows the lanterns, braziers and glowing letters at dusk).

use engine::flat;
use engine::prelude::*;
use engine::settlement::signpost::{signpost, SignArm, SignLightKind, SignStyle};

/// Made-up places, so every board has different words.
const WAYS: [(&str, &str); 12] = [
    ("Harrowden", "300 paces"),
    ("Thornwick Ford", "1.2 leagues"),
    ("Millbrook", "½ league"),
    ("Old Barrow Hill", "2.5 leagues"),
    ("Cider-Press Commons", "900 paces"),
    ("The Red Crags", "3 leagues"),
    ("Saltmere", "4 leagues"),
    ("Greywater Bridge", "650 paces"),
    ("Kettle Down", "1.8 leagues"),
    ("Fenlow", "2 leagues"),
    ("Starfall Circle", "400 paces"),
    ("Ash Hollow", "5 leagues"),
];

fn main() -> EngineResult<()> {
    let only = std::env::var("SIGNPOSTS_STYLE").ok();
    let hour: f32 = std::env::var("SIGNPOSTS_HOUR")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15.5);
    let names = SignStyle::preset_names();
    if let Some(n) = &only {
        if !names.contains(n) {
            return Err(EngineError::InvalidValue(format!(
                "SIGNPOSTS_STYLE={n}: built in are {}",
                names.join(", ")
            )));
        }
    }
    let mut eye_at = (Vec3::new(-6.0, 3.0, -9.0), Vec3::new(0.0, 1.6, 8.0));
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("signposts", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(hour)));
            let ground = world.spawn(Shape::box_at(
                (0.0, 0.0, 0.0),
                (300.0, 0.2, 300.0),
                rgb(86, 110, 58),
            )?);
            world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;
            world.add_body(
                ground,
                Body::fixed().shape(BodyShape::Box(Vec3::new(150.0, 0.1, 150.0))),
            )?;
            // A dirt road along +z with a side road at every signpost.
            let road = world.spawn(Shape::box_at(
                (0.0, 0.0, 0.0),
                (4.0, 0.02, 160.0),
                rgb(132, 110, 82),
            )?);
            world.set_place(road, Place::new(0.0, 0.005, 40.0))?;

            // Two rows of signposts beside the road, one style each; build
            // them on every core.
            let jobs: Vec<(usize, String)> = names
                .iter()
                .enumerate()
                .filter(|(_, n)| only.as_ref().is_none_or(|o| o == *n))
                .map(|(i, n)| (i, n.clone()))
                .collect();
            let built = build_all(&jobs, |(i, n)| {
                let style = SignStyle::preset(n)?;
                let k = *i;
                let arms: Vec<SignArm> = (0..3)
                    .map(|j| {
                        let (name, note) = WAYS[(k * 3 + j) % WAYS.len()];
                        SignArm::new(name, note, [0.0, 90.0 + 30.0 * (k % 2) as f32, 200.0][j])
                    })
                    .collect();
                signpost(&style, &arms, k as u32 + 1)
            })?;
            for ((i, _), sign) in jobs.iter().zip(built) {
                let (x, z) = if only.is_some() {
                    (2.8, 6.0)
                } else {
                    (
                        if i % 2 == 0 { 2.8 } else { -2.8 },
                        4.0 + (*i / 2) as f32 * 9.0,
                    )
                };
                for mesh in sign.meshes {
                    let id = world.spawn(mesh);
                    world.set_place(id, Place::new(x, 0.0, z))?;
                }
                let (c, h) = sign.solid;
                world.add_collider_box(Place::new(x + c.x, c.y, z + c.z), h)?;
                for l in sign.lights {
                    let (power, range) = match l.kind {
                        SignLightKind::Fire => (6.0, 9.0),
                        SignLightKind::Lamp => (3.0, 7.0),
                        SignLightKind::Glow => (1.5, 4.0),
                    };
                    world.add_lamp(Lamp::point(
                        Vec3::new(x, 0.0, z) + l.at,
                        rgb(l.color[0], l.color[1], l.color[2]),
                        power,
                        range,
                    ))?;
                }
                world.report(format!("height {}", names[*i]), sign.height);
            }
            if only.is_some() {
                // A few steps away, square to the board that points across
                // the road, at eye height.
                eye_at = (Vec3::new(1.9, 1.75, 2.6), Vec3::new(2.8, 2.05, 6.0));
            }
        }
        let (eye, at) = eye_at;
        let d = (at - eye).normalize();
        world.look_first_person(eye, flat::yaw_of(d), d.y.asin().to_degrees());
        world.check("camera above the ground", eye.y > 0.5);
        Ok(())
    })
}
