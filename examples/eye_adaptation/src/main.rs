//! Eye adaptation: the view opens up in a dark tunnel and stops down again
//! in the sun. The camera walks through a stone tunnel across a sunny
//! meadow: inside, the eye slowly gets used to the dark and the walls come
//! out of the gloom; at the far end the daylight first glares, then settles.
//!
//! Controls: Space turns eye adaptation on and off, R lets the eye take the
//! view as it is (as after a cut). `ENGINE_EYE=off` starts with it off.
use engine::prelude::*;

/// Tunnel: 6 m wide, 4.5 m high inside, from z = 10 to z = 50.
const NEAR_END: f32 = 10.0;
const FAR_END: f32 = 50.0;
const HALF_WIDTH: f32 = 3.0;
const HEIGHT: f32 = 4.5;
const WALL: f32 = 0.8;

/// The walk: from z = -6 through the tunnel to z = 66 in 12 seconds, with
/// a pause deep inside so the eye has time to adjust.
fn camera_z(t: f32) -> f32 {
    if t < 3.0 {
        -6.0 + t * 10.0 // reaches z = 24 at 3 s
    } else if t < 6.0 {
        24.0 + (t - 3.0) * 2.0 // slow, deep inside: z = 30 at 6 s
    } else {
        30.0 + (t - 6.0) * 6.0 // out at z = 50 after 9.3 s, z = 66 at 12 s
    }
}

fn setup(world: &mut World) -> EngineResult<()> {
    world.set_physical_sky(Some(PhysicalSky::at_hour(13.0)));
    world.set_eye_adaptation(match std::env::var("ENGINE_EYE").as_deref() {
        Ok("off") => None,
        _ => Some(EyeAdaptation::default()),
    });
    // The meadow.
    let ground = world.spawn(Shape::box_at(
        (0.0, 0.0, 0.0),
        (200.0, 0.2, 200.0),
        rgb(96, 128, 70),
    )?);
    world.set_place(ground, Place::new(0.0, -0.1, 30.0))?;
    // The tunnel: two walls and a roof of dark stone, open at both ends.
    let stone = rgb(110, 104, 96);
    let length = FAR_END - NEAR_END;
    let mid = (NEAR_END + FAR_END) * 0.5;
    for side in [-1.0f32, 1.0] {
        let wall = world.spawn(Shape::box_at(
            (0.0, 0.0, 0.0),
            (WALL, HEIGHT, length),
            stone,
        )?);
        world.set_place(
            wall,
            Place::new(side * (HALF_WIDTH + WALL * 0.5), HEIGHT * 0.5, mid),
        )?;
    }
    let roof = world.spawn(Shape::box_at(
        (0.0, 0.0, 0.0),
        (HALF_WIDTH * 2.0 + WALL * 2.0, WALL, length),
        stone,
    )?);
    world.set_place(roof, Place::new(0.0, HEIGHT + WALL * 0.5, mid))?;
    // Crates along the walls, to have something to see in the dark.
    for k in 0..6 {
        let z = NEAR_END + 5.0 + k as f32 * 6.0;
        let x = if k % 2 == 0 { -2.0 } else { 2.0 };
        let crate_box = world.spawn(Shape::box_at(
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            rgb(150, 112, 70),
        )?);
        world.set_place(
            crate_box,
            Place::new(x, 0.5, z).with_yaw_deg(k as f32 * 23.0),
        )?;
    }
    // One dim lamp half way in.
    world.add_lamp(Lamp::point((0.0, 3.6, mid), rgb(255, 190, 120), 0.6, 7.0))?;
    // Trees and rocks beyond the far end, in the sun.
    for k in 0..8 {
        let x = -14.0 + k as f32 * 4.0;
        let post = world.spawn(Shape::cylinder(
            (0.0, 0.0, 0.0),
            Vec3::Y,
            0.25,
            4.0,
            10,
            rgb(100, 76, 54),
        )?);
        world.set_place(post, Place::new(x, 2.0, 74.0 + (k % 3) as f32 * 3.0))?;
        let crown = world.spawn(Shape::ball((0.0, 0.0, 0.0), 1.6, rgb(70, 120, 60))?);
        world.set_place(crown, Place::new(x, 4.6, 74.0 + (k % 3) as f32 * 3.0))?;
    }
    Ok(())
}

fn main() -> EngineResult<()> {
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    // The most the eye opened up inside the tunnel, and where it stood after.
    let mut deepest = 0.0f32;
    Engine::run_with_settings("eye adaptation", settings, move |world, frame| {
        if frame.first {
            setup(world)?;
        }
        if frame.input.pressed(Key::Space) {
            let next = match world.eye_adaptation() {
                Some(_) => None,
                None => Some(EyeAdaptation::default()),
            };
            world.set_eye_adaptation(next);
        }
        if frame.input.pressed(Key::R) {
            world.reset_eye_adaptation();
        }
        let t = frame.time % 14.0;
        let z = camera_z(t.min(12.0));
        world.look_first_person(Vec3::new(0.0, 1.7, z), 0.0, -2.0);

        let stops = world.eye_adaptation_stops();
        let state = match world.eye_adaptation() {
            Some(_) => format!("Eye adaptation on: {stops:+.2} stops"),
            None => "Eye adaptation off".to_string(),
        };
        frame.ui.text(Anchor::TopLeft, state);
        frame
            .ui
            .text(Anchor::Bottom, "Space: eye adaptation on/off   R: reset");

        // Self-checks for a verify run (the walk is driven by time).
        let inside = z > NEAR_END + 6.0 && z < FAR_END - 4.0;
        if inside {
            deepest = deepest.max(stops);
        }
        if world.eye_adaptation().is_some() {
            if (5.9..6.0).contains(&frame.time) {
                world.check("the eye opens up in the dark tunnel", stops > 0.4);
            }
            if (11.9..12.0).contains(&frame.time) {
                world.check(
                    "back in the sun the eye stops down again",
                    stops < deepest - 0.4,
                );
            }
        }
        world.report("eye_stops", stops);
        world.report("deepest_stops", deepest);
        world.report("camera_z", z);
        Ok(())
    })
}
