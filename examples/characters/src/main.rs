//! Character animation: smooth blends between idle, walk and run, playback
//! matched to the real speed, and feet that find the ground (foot IK) on
//! stone steps; sword swings on an animation layer while running; the head
//! follows a lantern beside the path (look-at), and at rest a hand goes to
//! a post (hand IK).
//!
//! The character walks over the steps, runs back swinging a sword, rests,
//! and starts again.
//! - I: foot IK on or off, to compare (without it, feet float and sink).
//! - B: blending on or off (without it, clips jump).
//! - L: swings on the upper-body layer (the legs keep running) or as a
//!   whole-body clip (the old way: the run stops for the swing).
//! - K: look-at and hand reach on or off, to compare.
//! - Right mouse + move: turn the camera.
//!
//! `ENGINE_CHARACTERS_VIEW=steps|side|close` picks a camera
//! (`ENGINE_CHARACTERS_YAW` turns it); `ENGINE_CHARACTERS_IK=0`
//! starts with foot IK off; `ENGINE_CHARACTERS_AT=4.5` starts that many
//! seconds into the round; `ENGINE_CHARACTERS_SWING=clip|off` swings with a
//! whole-body clip, or not at all (default: on the layer);
//! `ENGINE_CHARACTERS_LOOK=off` starts without look-at and hand reach;
//! `ENGINE_CHARACTERS_LENS=dof|blur|both` turns on depth of field (sharp on
//! the character, auto focus), motion blur, or both.
use engine::prelude::*;
use glam::Vec3;
use std::sync::Arc;

const CHARACTER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../model_viewer/assets/character.glb"
);

const STEP_H: f32 = 0.17;
const STEP_D: f32 = 0.42;
const STEPS: usize = 6;
const WALK: f32 = 1.4;
const RUN: f32 = 3.2;

fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// Stone steps up, a landing, steps down: fixed bodies, so feet (and
/// anything else) stand on them.
fn build_steps(world: &mut World) -> EngineResult<()> {
    let stone = rgb(150, 144, 134);
    let width = 2.4;
    let landing = 2.0;
    let add = |world: &mut World, center: Vec3, size: Vec3, color: Color| -> EngineResult<()> {
        let id = world.spawn(Mesh::box_at(center, size, color)?);
        world.add_body(id, Body::fixed())?;
        Ok(())
    };
    for i in 0..STEPS {
        let h = STEP_H * (i + 1) as f32;
        let shade = if i % 2 == 0 {
            stone
        } else {
            rgb(140, 134, 124)
        };
        // Up...
        let x = STEP_D * (i as f32 + 0.5);
        add(
            world,
            Vec3::new(x, h * 0.5, 0.0),
            Vec3::new(STEP_D, h, width),
            shade,
        )?;
        // ... and down again on the far side of the landing.
        let x = STEP_D * STEPS as f32 * 2.0 + landing - STEP_D * (i as f32 + 0.5);
        add(
            world,
            Vec3::new(x, h * 0.5, 0.0),
            Vec3::new(STEP_D, h, width),
            shade,
        )?;
    }
    let top = STEP_H * STEPS as f32;
    add(
        world,
        Vec3::new(STEP_D * STEPS as f32 + landing * 0.5, top * 0.5, 0.0),
        Vec3::new(landing, top, width),
        stone,
    )?;
    // A few flat stones to step over on the way back.
    for (k, x) in [-3.0_f32, -1.6, 9.8, 11.2].into_iter().enumerate() {
        let h = 0.08 + 0.05 * (k % 2) as f32;
        add(
            world,
            Vec3::new(x, h * 0.5, 0.35),
            Vec3::new(0.5, h, 0.6),
            rgb(120, 116, 110),
        )?;
    }
    Ok(())
}

/// The lantern the character looks at as it passes.
const LANTERN: Vec3 = Vec3::new(4.0, 1.9, 1.7);
/// The knob on the post the character rests a hand on.
const KNOB: Vec3 = Vec3::new(-4.62, 1.02, 0.36);

/// A lantern on a pole beside the path, and a post with a knob at the
/// resting place.
fn build_props(world: &mut World) -> EngineResult<()> {
    let wood = rgb(92, 70, 52);
    let pole = world.spawn(Mesh::box_at(
        Vec3::new(LANTERN.x, (LANTERN.y - 0.15) * 0.5, LANTERN.z + 0.05),
        Vec3::new(0.08, LANTERN.y - 0.15, 0.08),
        wood,
    )?);
    world.add_body(pole, Body::fixed())?;
    let mut glass = Mesh::ball(LANTERN, 0.12, rgb(255, 214, 150))?;
    glass.set_surface_material(SurfaceMaterial {
        emission: 4.0,
        ..SurfaceMaterial::DEFAULT
    });
    world.spawn(glass);
    let post = world.spawn(Mesh::box_at(
        Vec3::new(KNOB.x, (KNOB.y - 0.04) * 0.5, KNOB.z + 0.1),
        Vec3::new(0.12, KNOB.y - 0.04, 0.12),
        wood,
    )?);
    world.add_body(post, Body::fixed())?;
    world.spawn(Mesh::ball(KNOB + Vec3::Z * 0.06, 0.07, rgb(120, 96, 70))?);
    Ok(())
}

/// Seconds into the run back at which the character swings.
const SWINGS: [f32; 3] = [0.4, 2.0, 3.6];

/// Seconds into the run back, if it is running back now.
fn run_time(t: f32) -> Option<f32> {
    let (walk_s, run_s, rest_s) = (18.0 / WALK, 18.0 / RUN, 2.5);
    let t = t.rem_euclid(walk_s + run_s + rest_s) - walk_s;
    (0.0..run_s).contains(&t).then_some(t)
}

/// Where the character is on its round, and how fast it should be going.
fn route(t: f32) -> (f32, f32, f32) {
    // Walk from x = -5 to 13 (18 m), run back, rest 2.5 s.
    let (walk_s, run_s, rest_s) = (18.0 / WALK, 18.0 / RUN, 2.5);
    let t = t.rem_euclid(walk_s + run_s + rest_s);
    if t < walk_s {
        (-5.0 + WALK * t, WALK, 90.0)
    } else if t < walk_s + run_s {
        (13.0 - RUN * (t - walk_s), RUN, -90.0)
    } else {
        (-5.0, 0.0, 90.0)
    }
}

fn main() -> EngineResult<()> {
    // The model lives in another example's folder: allow loads from `examples/`.
    let model = Arc::new(AnimatedModel::load_with(
        CHARACTER,
        concat!(env!("CARGO_MANIFEST_DIR"), "/.."),
        &EngineLimits::default(),
    )?);
    let view = setting("ENGINE_CHARACTERS_VIEW");
    let side = view.as_deref() == Some("side");
    let close = view.as_deref() == Some("close");
    let mut ik_on = setting("ENGINE_CHARACTERS_IK").as_deref() != Some("0");
    let mut blend_on = true;
    let mut hero = None;
    let mut time = setting("ENGINE_CHARACTERS_AT")
        .and_then(|t| t.parse::<f32>().ok())
        .unwrap_or(0.0);
    let mut cam_yaw = setting("ENGINE_CHARACTERS_YAW")
        .and_then(|y| y.parse::<f32>().ok())
        .unwrap_or(if side { 90.0 } else { 55.0 });
    let swing = setting("ENGINE_CHARACTERS_SWING");
    let mut swing_on = swing.as_deref() != Some("off");
    let mut swing_layer = swing.as_deref() != Some("clip");
    let mut look_on = setting("ENGINE_CHARACTERS_LOOK").as_deref() != Some("off");
    let lens = setting("ENGINE_CHARACTERS_LENS");
    let lens_dof = matches!(lens.as_deref(), Some("dof" | "both"));
    let lens_blur = matches!(lens.as_deref(), Some("blur" | "both"));

    Engine::run("characters", move |world, frame| {
        // Uncapped so the title bar shows the real frame rate.
        world.set_vsync(false);
        if frame.first {
            world.set_quality(Quality::High);
            world.set_view_distance(600.0)?;
            world.set_physical_sky(Some(PhysicalSky::at_hour(10.5)));
            if lens_dof {
                world.set_depth_of_field(Some(DepthOfField::auto().range(0.8).falloff(5.0)))?;
            }
            if lens_blur {
                world.set_motion_blur(Some(MotionBlur::default()))?;
            }
            world.set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(0.0),
                ..Default::default()
            })?;
            let mut ground = Mesh::box_at(
                Vec3::new(4.0, -0.5, 0.0),
                Vec3::new(60.0, 1.0, 40.0),
                rgb(98, 120, 72),
            )?;
            ground.add_box(
                // Sunk half into the ground so its underside never meets
                // the undersides of things standing on it.
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(24.0, 0.02, 1.2),
                rgb(150, 128, 98),
            )?;
            world.spawn(ground);
            build_steps(world)?;
            build_props(world)?;

            let id = world.spawn_animated_shared(model.clone(), Place::default())?;
            world.configure_animation(
                id,
                AnimationProfile::new()
                    .idle("idle")
                    .walk("walk")
                    .run("jog")
                    .attack("sword attack")
                    .walk_speed(WALK)
                    .run_speed(RUN),
            )?;
            if ik_on {
                world.set_foot_ik(id, Some(FootIk::default()))?;
            }
            hero = Some(id);
        }
        let before = time;
        time += frame.dt;
        let Some(id) = hero else {
            return Ok(());
        };

        // Follow the route; stand on whatever is under the character.
        let (x, speed, yaw) = route(time);
        let ground_y = world
            .cast_ray(Vec3::new(x, 3.0, 0.0), Vec3::NEG_Y, 6.0)
            .map_or(0.0, |h| h.point.y);
        world.set_place(id, Place::new(x, ground_y, 0.0).with_yaw_deg(yaw))?;
        world.report("hero x", x);
        world.report("ground y", ground_y);
        let state = if speed > 0.0 {
            Locomotion::Moving { speed_mps: speed }
        } else {
            Locomotion::Idle
        };
        world.set_locomotion(id, state)?;

        // Swings on the run back: on the upper-body layer the legs keep
        // running; as a whole-body clip (the old way) the run stops.
        if let (Some(a), Some(b)) = (run_time(before), run_time(time)) {
            if swing_on && SWINGS.iter().any(|&s| a < s && s <= b) {
                if swing_layer {
                    world.play_layer(
                        id,
                        "upper",
                        "sword attack",
                        LayerPlay::once().upper_body(),
                    )?;
                } else {
                    world.play_animation_action(id, engine::AnimationAction::Attack)?;
                }
            }
        }
        world.report("swing layer weight", world.layer_weight(id, "upper")?);

        // The head follows the lantern while it is in front (the limits
        // let it go once it is behind); at rest the right hand goes to the
        // post's knob.
        if look_on {
            world.set_look_at(id, Some(LookAt::at(LANTERN)))?;
            let reach = (speed == 0.0).then(|| HandIk::to_point(KNOB));
            world.set_hand_ik(id, Hand::Right, reach)?;
        }

        let input = &frame.input;
        if input.pressed(Key::I) {
            ik_on = !ik_on;
            world.set_foot_ik(id, ik_on.then(FootIk::default))?;
            eprintln!("characters: foot IK {}", if ik_on { "on" } else { "off" });
        }
        if input.pressed(Key::B) {
            blend_on = !blend_on;
            world.set_animation_blend(id, if blend_on { 0.2 } else { 0.0 })?;
            eprintln!(
                "characters: blending {}",
                if blend_on { "on" } else { "off" }
            );
        }
        if input.pressed(Key::L) {
            swing_layer = !swing_layer;
            swing_on = true;
            eprintln!(
                "characters: swings {}",
                if swing_layer {
                    "on the upper-body layer"
                } else {
                    "as whole-body clips"
                }
            );
        }
        if input.pressed(Key::K) {
            look_on = !look_on;
            if !look_on {
                world.set_look_at(id, None)?;
                world.set_hand_ik(id, Hand::Right, None)?;
            }
            eprintln!(
                "characters: look-at and hand reach {}",
                if look_on { "on" } else { "off" }
            );
        }
        if input.mouse_down(MouseButton::Right) {
            cam_yaw += input.look_delta(0.15).0;
        }
        let at = Vec3::new(x, ground_y + 0.9, 0.0);
        if close {
            world.look_orbit(at + Vec3::Y * 0.35, 2.6, cam_yaw, -4.0);
        } else if side {
            world.look_orbit(at, 4.5, cam_yaw, -4.0);
        } else {
            world.look_orbit(at, 5.5, cam_yaw, -14.0);
        }
        Ok(())
    })
}
