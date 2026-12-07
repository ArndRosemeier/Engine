//! Eyes up close: a wet cornea over an iris with depth, blinks, small darts,
//! a gaze that leads the head.
//!
//! A firefly drifts in front of a character's face. The eyes rest on it
//! and get there first; the head follows, slower (look-at). Between moves
//! the eyes make the small darts eyes make, the lids blink (with a blink
//! morph) and the upper lids follow the eyes down. The eyes are drawn with
//! [`SurfaceLook::eye`]: the iris lies under the cornea, so it shifts as
//! the view moves, with a dark ring around it, a wet highlight, and the
//! lids' shade on the white.
//!
//! - E: eye look and eye life on or off, to compare.
//! - Right mouse + move: turn the camera.
//!
//! `EYES_VIEW=face|close|side` picks a camera (`face` the whole face,
//! `close` the eyes only, `side` three quarters); `EYES_TARGET=camera`
//! looks at the viewer instead of the firefly; `EYES_BLINK_AT=2.5` blinks
//! at that second; `EYES_OFF=1` starts with
//! plain eyes that hold still; `EYES_AT=2.5` starts that many seconds in;
//! `EYES_MODEL=<path.glb>` shows another character (a MetaHuman export:
//! eye joints, a blink morph, one iris per eye texture).
use engine::prelude::*;
use std::sync::Arc;

const CHARACTER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../model_viewer/assets/character.glb"
);

fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// The firefly's path in front of the face: slow loops left and right, up
/// and down, near and far, with a pause now and then for the darts to show.
fn firefly(face: Vec3, t: f32) -> Vec3 {
    let hold = (t * 0.35).sin().abs().powf(0.4);
    let s = t * 0.55;
    face + Vec3::new(
        0.55 * (s * 1.3).sin() * hold,
        0.22 * (s * 2.1 + 0.6).sin() - 0.05,
        0.75 + 0.25 * (s * 0.8).cos(),
    )
}

fn load(path: &str) -> EngineResult<AnimatedModel> {
    let dir = std::path::Path::new(path)
        .parent()
        .map_or_else(|| ".".into(), |p| p.to_path_buf());
    // The default model lives in another example's folder.
    let base = if path == CHARACTER {
        concat!(env!("CARGO_MANIFEST_DIR"), "/..").into()
    } else {
        dir
    };
    AnimatedModel::load_with(path, base, &EngineLimits::default())
}

/// The model with its surface looks: skin, hair, and eyes (or plain eyes).
fn dress(path: &str, eyes: bool) -> EngineResult<AnimatedModel> {
    let mut model = load(path)?;
    let wet = setting("EYES_WET")
        .and_then(|w| w.parse().ok())
        .unwrap_or(2.0);
    let depth = setting("EYES_DEPTH")
        .and_then(|w| w.parse().ok())
        .unwrap_or(0.0025);
    let makehuman = path == CHARACTER;
    // EYES_HIDE=<material prefix>: leave a part out, to see what is behind it.
    if let Some(hide) = setting("EYES_HIDE") {
        model
            .meshes
            .retain(|m| !m.material.starts_with(hide.as_str()));
    }
    for skin in ["body", "head", "skin"] {
        model.set_look(skin, SurfaceLook::skin());
    }
    model.set_look("hair", SurfaceLook::hair());
    if makehuman {
        // Its fringe hides an eye: this is a portrait of the eyes.
        model.meshes.retain(|m| !m.material.starts_with("hair"));
        // MakeHuman's eyes are meshes on the head: give them joints.
        model.rig_eyes("eyes")?;
        if eyes {
            model.set_look(
                "eyes",
                SurfaceLook::eye(EyeLook::makehuman().wet(wet).depth(depth)),
            );
        }
    } else if eyes {
        // MetaHuman: eyeL and eyeR, one iris in the middle of each texture
        // (not "eyebrows", which also start with "eye").
        // Its eyes come out of the export low on detail, with a damaged
        // map (the iris is a jagged star): rebuild it from their shape.
        if setting("EYES_KEEP_UVS").is_none() {
            model.repair_eyes("eyeL", [0.5, 0.5])?;
            model.repair_eyes("eyeR", [0.5, 0.5])?;
        }
        let look = SurfaceLook::eye(EyeLook::default().wet(wet).depth(depth));
        model.set_look("eyeL", look);
        model.set_look("eyeR", look);
    }
    Ok(model)
}

fn main() -> EngineResult<()> {
    let path = setting("EYES_MODEL").unwrap_or_else(|| CHARACTER.to_string());
    let lively = Arc::new(dress(&path, true)?);
    let plain = Arc::new(dress(&path, false)?);
    let view = setting("EYES_VIEW").unwrap_or_else(|| "face".into());
    let at_camera = setting("EYES_TARGET").as_deref() == Some("camera");
    let blink_at = setting("EYES_BLINK_AT").and_then(|t| t.parse::<f32>().ok());
    let mut on = setting("EYES_OFF").as_deref() != Some("1");
    let mut time = setting("EYES_AT")
        .and_then(|t| t.parse::<f32>().ok())
        .unwrap_or(0.0);
    let mut cam_yaw = if view == "side" { 130.0 } else { 90.0 };
    let mut hero = None;
    let mut fly = None;
    let mut fly_lamp = None;
    let mut rest = None;
    let mut turned = 0.0f32;

    Engine::run("eyes", move |world, frame| {
        world.set_vsync(false);
        if frame.first {
            world.set_quality(Quality::High);
            world.set_physical_sky(Some(PhysicalSky::at_hour(16.0)));
            let ground = world.spawn(Mesh::box_at(
                Vec3::new(0.0, -0.5, 0.0),
                Vec3::new(30.0, 1.0, 30.0),
                rgb(92, 104, 70),
            )?);
            world.add_body(ground, Body::fixed())?;
            // A wall behind, so the face is seen against something calm.
            world.spawn(Mesh::box_at(
                Vec3::new(0.0, 1.6, -1.6),
                Vec3::new(6.0, 3.2, 0.3),
                rgb(120, 110, 98),
            )?);
            let model = if on { lively.clone() } else { plain.clone() };
            let id = world.spawn_animated_shared(model, Place::default())?;
            world.configure_animation(id, AnimationProfile::new().idle("idle"))?;
            world.set_locomotion(id, Locomotion::Idle)?;
            hero = Some(id);
            let glow = world.spawn(Shape::ball(Vec3::ZERO, 0.012, rgb(255, 220, 140))?);
            fly = Some(glow);
            fly_lamp =
                Some(world.add_lamp(Lamp::point(Vec3::ZERO, rgb(255, 210, 140), 0.6, 3.0))?);
        }
        let (Some(id), Some(glow)) = (hero, fly) else {
            return Ok(());
        };
        let before = time;
        time += frame.dt;

        if frame.input.pressed(Key::E) {
            on = !on;
            let model = if on { lively.clone() } else { plain.clone() };
            world.set_animated_model(id, model)?;
            if !on {
                world.set_eyes(id, None)?;
                world.set_look_at(id, None)?;
            }
            eprintln!("eyes: {}", if on { "on" } else { "off" });
        }

        // The face: between the eyes.
        let head = world.bone_transform(id, "head")?;
        let eye_pos = |name: &str| {
            world
                .bone_transform(id, name)
                .ok()
                .map(|m| m.w_axis.truncate())
        };
        let face = match (
            eye_pos("eye_l").or_else(|| eye_pos("FACIAL_L_Eye")),
            eye_pos("eye_r").or_else(|| eye_pos("FACIAL_R_Eye")),
        ) {
            (Some(a), Some(b)) => (a + b) * 0.5,
            _ => head.transform_point3(Vec3::ZERO) + Vec3::new(0.0, 0.1, 0.08),
        };
        let p = firefly(face, time);
        // What the eyes rest on: the firefly, or the viewer.
        let target = if at_camera { world.camera().eye() } else { p };
        world.set_place(glow, Place::new(p.x, p.y, p.z))?;
        if let Some(lamp) = fly_lamp {
            world.set_lamp_position(lamp, p)?;
        }
        if on {
            // The eyes rest on the firefly; the head follows, slower.
            world.set_eyes(id, Some(Eyes::new().look_at(target)))?;
            world.set_look_at(id, Some(LookAt::at(target).weight(0.7).response(3.0)))?;
        }

        // A blink on cue (for pictures of one).
        if let Some(t) = blink_at {
            if on && before < t && t <= time {
                world.blink(id)?;
            }
        }

        // How far the eyes turned inside the head since the start.
        if let Ok(eye) = world
            .bone_transform(id, "eye_l")
            .or_else(|_| world.bone_transform(id, "FACIAL_L_Eye"))
        {
            let rot = |m: Mat4| m.to_scale_rotation_translation().1;
            let rel = rot(head).inverse() * rot(eye);
            let start = *rest.get_or_insert(rel);
            turned = turned.max(rel.angle_between(start).to_degrees());
        }
        if let Some(r) = world.eyes(id) {
            world.report("blinks", r.blinks);
            world.report("darts", r.darts);
            world.report("lids", r.lids);
            world.report("eye joints", r.eye_joints as u32);
            world.report("blink morphs", r.blink_morphs as u32);
            if time > 4.0 {
                world.check("the eyes darted", r.darts > 0);
                world.check("the model has two eyes to turn", r.eye_joints == 2);
                if r.blink_morphs > 0 {
                    world.check("the eyes blinked", r.blinks > 0);
                }
            }
        }
        world.report("eye turn in the head (deg)", turned);
        if on && time > 4.0 {
            world.check("the eyes turned in the head", turned > 3.0);
        }

        if frame.input.mouse_down(MouseButton::Right) {
            cam_yaw += frame.input.look_delta(0.15).0;
        }
        match view.as_str() {
            "close" => world.look_orbit(face, 0.55, cam_yaw, -2.0),
            "side" => world.look_orbit(face - Vec3::Y * 0.03, 0.8, cam_yaw, -3.0),
            _ => world.look_orbit(face - Vec3::Y * 0.04, 0.8, cam_yaw, -2.0),
        }
        // A portrait lens (narrow, like a long lens on a face).
        world.set_camera_lens(if view == "close" { 14.0 } else { 24.0 }, 0.02);
        Ok(())
    })
}
