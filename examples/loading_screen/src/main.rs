//! A loading screen that keeps moving on its own thread while the game
//! loads in big blocking steps.
//!
//! The game shows a loading screen (`world.show_loading`) on its first
//! frame, then loads a little town of blocks in ten steps that each hold
//! the main thread for 0.4 s (a stand-in for decoding, generating and
//! spawning). The screen is painted and presented by its own thread, so
//! its rings keep turning through every step; then it fades out over the
//! finished town (`world.hide_loading`). The checks read
//! `world.loading_stats()`: the screen never waited as long as one step.

use engine::egui::{pos2, vec2, Align2, Color32, LayerId, Stroke};
use engine::platform::time::Duration;
use engine::prelude::*;

/// Loading steps, and how long each one holds the main thread.
const STEPS: u32 = 10;
const STEP: Duration = Duration::from_millis(400);

/// The screen: turning rings round a pale light, a line of text, a bar.
/// It runs on the screen's own thread, so it uses only what it is given.
fn paint(ui: &UiFrame, f: &LoadingFrame) {
    let ctx = ui.ctx();
    let screen = ctx.screen_rect();
    let painter = ctx.layer_painter(LayerId::background());
    let a = (f.alpha * 255.0) as u8;
    painter.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(14, 16, 38, a));
    let c = screen.center();
    let r = screen.height() * 0.32;
    for i in 0..12 {
        let k = i as f32 / 12.0;
        let radius = r * (1.0 - k * 0.8);
        let turn = f.time * (0.4 + k) + k * 5.0;
        let arc: Vec<_> = (0..=24)
            .map(|j| {
                let t = turn + j as f32 / 24.0 * 4.0;
                c + vec2(t.cos(), t.sin()) * radius
            })
            .collect();
        painter.line(
            arc,
            Stroke::new(
                3.0_f32,
                Color32::from_rgba_unmultiplied(220, 190, 120, (a as f32 * (0.3 + 0.7 * k)) as u8),
            ),
        );
    }
    painter.circle_filled(
        c,
        r * 0.12,
        Color32::from_rgba_unmultiplied(250, 240, 210, a),
    );
    // The words in the skin's lettering, the bar under them.
    let skin = ui.skin(f.skin, f.time);
    skin.label_faded(
        pos2(c.x, screen.bottom() - 90.0),
        Align2::CENTER_CENTER,
        "Building the town...",
        "title",
        f.alpha,
    );
    let left = pos2(c.x - 150.0, screen.bottom() - 60.0);
    painter.line_segment(
        [left, left + vec2(300.0, 0.0)],
        Stroke::new(2.0_f32, Color32::from_gray(70)),
    );
    painter.line_segment(
        [left, left + vec2(300.0 * f.progress, 0.0)],
        Stroke::new(2.0_f32, Color32::from_rgb(232, 196, 120)),
    );
}

/// Ten rows of blocks, one row per step.
fn load_step(world: &mut World, step: u32) -> EngineResult<()> {
    let z = step as f32 * 3.0 - 15.0;
    for i in 0..10 {
        let x = i as f32 * 3.0 - 13.5;
        let h = 1.0 + ((i * 7 + step * 3) % 5) as f32;
        let block = world.spawn(Shape::box_at(
            (0.0, h * 0.5, 0.0),
            (2.0, h, 2.0),
            rgb(170, 150, 130),
        )?);
        world.set_place(block, Place::new(x, 0.0, z))?;
    }
    // The heavy part of a real step (decoding, generating) holds the thread.
    std::thread::sleep(STEP);
    Ok(())
}

fn main() -> EngineResult<()> {
    let settings = Settings::default().window(1280, 720).vsync(false);
    let mut step = 0u32;
    // Work another thread does while the screen is up (the main thread has
    // nothing to do but wait for it, so its frames are quick).
    let mut worker: Option<std::thread::JoinHandle<()>> = None;
    let mut loaded_at: Option<f32> = None;
    let mut frames_after = 0u32;
    Engine::run_with_settings("loading screen", settings, move |world, frame| {
        if frame.first {
            world.show_loading(LoadingScreen::new(paint).clear(rgb(14, 16, 38)));
            world.set_physical_sky(Some(PhysicalSky::at_hour(16.0)));
            let ground = world.spawn(Shape::box_at(
                (0.0, -0.1, 0.0),
                (60.0, 0.2, 60.0),
                rgb(90, 120, 70),
            )?);
            world.set_place(ground, Place::new(0.0, 0.0, 0.0))?;
        }
        world.look_orbit(Vec3::ZERO, 40.0, 30.0, -25.0);
        // The screen starts once this frame ends: load from the next one on.
        if frame.first {
            return Ok(());
        }
        if step < STEPS {
            load_step(world, step)?;
            step += 1;
            world.set_loading_progress(step as f32 / STEPS as f32);
            if step == STEPS {
                worker = Some(std::thread::spawn(|| {
                    std::thread::sleep(Duration::from_millis(1500))
                }));
            }
        } else if let Some(w) = worker.take_if(|w| w.is_finished()) {
            let _ = w.join();
            let stats = world.loading_stats();
            world.report("loading_frames", stats.frames);
            world.report("loading_longest_gap_s", stats.longest_gap_s);
            // It kept moving: several frames per step, and never a wait as
            // long as one step (the main thread was busy for 4 s).
            world.check(
                "the loading screen kept showing frames",
                stats.frames >= STEPS * 4,
            );
            world.check(
                "the loading screen never waited for a loading step",
                stats.longest_gap_s < STEP.as_secs_f32(),
            );
            world.hide_loading(0.6);
            loaded_at = Some(frame.time);
        }
        if loaded_at.is_none() {
            world.check(
                "the loading screen is up while loading",
                world.loading_shown(),
            );
        } else {
            world.check(
                "the loading screen is gone once loaded",
                !world.loading_shown(),
            );
            frames_after += 1;
            // A verify run counts only these frames: it ends on the town.
            world.report("frames_after_loading", frames_after);
        }
        Ok(())
    })
}
