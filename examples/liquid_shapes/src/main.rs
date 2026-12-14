//! Liquid shapes ([`FxLiquid`]): a body of water made of blobs that melt
//! into one another, shaded like the lakes (bent view through it, colour by
//! depth, sky and sun on its skin, foam where it churns).
//!
//! A water spirit rises out of its pool on a meadow, sways and strikes
//! with one arm every few seconds; beside it a ball of green slime. The
//! camera circles slowly.
//!
//! `ENGINE_LIQUID_VIEW=near` parks the camera close by.
use engine::prelude::*;

/// Where the spirit stands.
const SPIRIT: Vec3 = Vec3::new(0.0, 0.0, 0.0);

/// The spirit's blobs at time `t`: pool, column, chest, head, two arms.
fn spirit(t: f32) -> Vec<LiquidBlob> {
    let sway = Vec3::new((t * 0.9).sin() * 0.08, 0.0, (t * 0.7).cos() * 0.06);
    // A strike every four seconds: the right arm reaches forward.
    let k = (t % 4.0) / 4.0;
    let strike = if k > 0.7 {
        ((k - 0.7) / 0.3 * std::f32::consts::PI).sin()
    } else {
        0.0
    };
    let base = SPIRIT;
    let chest = base + Vec3::new(0.0, 1.35, 0.0) + sway + Vec3::Z * strike * 0.25;
    let head = chest + Vec3::new(0.0, 0.5, 0.06) + sway * 0.6;
    let shoulder_l = chest + Vec3::new(-0.38, 0.12, 0.0);
    let shoulder_r = chest + Vec3::new(0.38, 0.12, 0.0);
    let hand_l = shoulder_l
        + Vec3::new(
            -0.35 + (t * 1.3).sin() * 0.05,
            -0.75 + (t * 1.1).cos() * 0.05,
            0.15,
        );
    let rest_r = shoulder_r + Vec3::new(0.35, -0.75, 0.15);
    let reach_r = shoulder_r + Vec3::new(0.15, 0.05, 1.5);
    let hand_r = rest_r.lerp(reach_r, strike);
    vec![
        // The pool it rises from: a wide, flat lens on the ground.
        LiquidBlob::capsule(
            base + Vec3::new(-0.55, 0.05, 0.0),
            base + Vec3::new(0.55, 0.05, 0.0),
            0.32,
            0.32,
        ),
        LiquidBlob::capsule(
            base + Vec3::new(0.0, 0.05, -0.5),
            base + Vec3::new(0.0, 0.05, 0.5),
            0.3,
            0.3,
        ),
        // The column, thin at the waist and swelling into the chest.
        LiquidBlob::capsule(base + Vec3::Y * 0.2, chest - Vec3::Y * 0.3, 0.42, 0.22),
        LiquidBlob::capsule(chest - Vec3::Y * 0.3, chest + Vec3::Y * 0.1, 0.24, 0.36),
        LiquidBlob::ball(head, 0.2),
        LiquidBlob::capsule(shoulder_l, hand_l, 0.17, 0.11),
        LiquidBlob::capsule(shoulder_r, hand_r, 0.17, 0.11 + strike * 0.05),
        LiquidBlob::ball(hand_r, 0.13 + strike * 0.05),
    ]
}

fn main() -> EngineResult<()> {
    let near = std::env::var("ENGINE_LIQUID_VIEW").is_ok_and(|v| v == "near");
    let mut water: Option<FxLiquidId> = None;
    let settings = Settings::default().window(1280, 720);
    Engine::run_with_settings("liquid_shapes", settings, move |world, frame| {
        world.set_vsync(false);
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(16.5)));
            let ground = world.spawn(Shape::box_at(
                (0.0, 0.0, 0.0),
                (60.0, 0.2, 60.0),
                rgb(84, 112, 58),
            )?);
            world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;
            // Things to see through the water.
            for (i, x) in [-2.5f32, -1.2, 1.3, 2.6].iter().enumerate() {
                let c = [
                    rgb(190, 60, 40),
                    rgb(230, 200, 70),
                    rgb(70, 90, 180),
                    rgb(220, 220, 215),
                ][i];
                let post = world.spawn(Shape::box_at((0.0, 0.0, 0.0), (0.3, 2.4, 0.3), c)?);
                world.set_place(post, Place::new(*x, 1.2, -2.2))?;
            }
            water = Some(world.fx_liquids_mut().spawn(FxLiquid {
                blobs: spirit(0.0),
                blend: 0.28,
                ripple: 0.025,
                detail: 4.0,
                flow: Vec3::Y * 0.7,
                foam: 0.45,
                ..FxLiquid::water()
            })?);
            world.fx_liquids_mut().spawn(
                FxLiquid::water()
                    .blob(LiquidBlob::ball((3.2, 0.45, 0.8), 0.5))
                    .blob(LiquidBlob::ball((3.6, 0.25, 1.2), 0.3))
                    .color(rgb(90, 190, 60))
                    .absorption((2.2, 0.6, 2.4))
                    .ripple(0.03, 3.0)
                    .flow((0.0, 0.15, 0.0))
                    .foam(0.0)
                    .glow((0.05, 0.25, 0.04)),
            )?;
        }
        let t = frame.time;
        if let Some(id) = water {
            if let Some(l) = world.fx_liquids_mut().get_mut(id) {
                l.blobs = spirit(t);
            }
        }
        let (dist, pitch) = if near { (4.2, 10.0) } else { (7.0, 16.0) };
        let yaw = 60.0 + t * 6.0;
        world.look_orbit(Vec3::new(0.8, 1.0, 0.0), dist, yaw, pitch);
        world.check(
            "the liquids stay in the world",
            world.fx_liquids().len() == 2,
        );
        world.report("liquids", world.fx_liquids().len());
        Ok(())
    })
}
