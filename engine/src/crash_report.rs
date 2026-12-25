//! A file and a message when the run stops because the engine cannot go
//! on (the GPU driver reset, a worker thread panicked, GPU memory ran
//! out).
//!
//! Without it the window just closes: the one line on stderr is gone with
//! the console, and Windows logs only "nvlddmkm 153". The report keeps
//! what is needed to tell one stop from another: the error, the GPU and
//! driver, the versions, where the camera was, and the last frames'
//! timings, which the engine keeps in memory all the time (a few KB).

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// About four seconds at 60 frames a second.
const FRAMES_KEPT: usize = 240;

/// One frame's main-thread timings, in milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FrameTimes {
    pub frame: u32,
    pub dt: f32,
    pub update: f32,
    pub anim: f32,
    pub sync: f32,
    pub render: f32,
    pub between: f32,
}

/// The last frames' timings.
#[derive(Default)]
pub(crate) struct FrameRing(VecDeque<FrameTimes>);

impl FrameRing {
    pub fn push(&mut self, times: FrameTimes) {
        if self.0.len() == FRAMES_KEPT {
            self.0.pop_front();
        }
        self.0.push_back(times);
    }
}

/// What the report says besides the error and the frames.
pub(crate) struct Context<'a> {
    pub program: &'a str,
    pub gpu: Option<crate::gpu_info::GpuInfo>,
    pub camera_eye: glam::Vec3,
    pub window: (u32, u32),
    pub frame: u32,
    /// How long the frame that stopped had run (ms).
    pub last_frame_ms: f32,
    pub loading_screen: bool,
    pub env_overrides: &'a [String],
}

/// The report's text.
pub(crate) fn text(error: &str, ctx: &Context, frames: &FrameRing) -> String {
    let mut out = String::new();
    let secs = crate::platform::time::SystemTime::now()
        .duration_since(crate::platform::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = writeln!(out, "{} stopped: {error}", ctx.program);
    let _ = writeln!(out);
    let _ = writeln!(out, "time (unix seconds): {secs}");
    let _ = writeln!(out, "engine: {}", crate::version::version());
    match &ctx.gpu {
        Some(g) => {
            let _ = writeln!(
                out,
                "gpu: {} ({}), driver {} {}",
                g.name, g.backend, g.driver, g.driver_info
            );
        }
        None => {
            let _ = writeln!(out, "gpu: not known yet");
        }
    }
    let _ = writeln!(
        out,
        "os: {} {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let _ = writeln!(out, "window: {} x {}", ctx.window.0, ctx.window.1);
    let e = ctx.camera_eye;
    let _ = writeln!(out, "camera: {:.1} {:.1} {:.1}", e.x, e.y, e.z);
    let _ = writeln!(
        out,
        "frame {}, which had run {:.0} ms{}",
        ctx.frame,
        ctx.last_frame_ms,
        if ctx.loading_screen {
            " (loading screen up)"
        } else {
            ""
        }
    );
    if !ctx.env_overrides.is_empty() {
        let _ = writeln!(out, "ENGINE_* set: {}", ctx.env_overrides.join(", "));
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "last frames (ms): frame dt update anim sync render between"
    );
    for f in frames.0.iter().rev() {
        let _ = writeln!(
            out,
            "{} {:.1} {:.1} {:.1} {:.1} {:.1} {:.1}",
            f.frame, f.dt, f.update, f.anim, f.sync, f.render, f.between
        );
    }
    out
}

/// Write the report into `dir` as `crash-<unix seconds>.txt`.
pub(crate) fn write(dir: &Path, text: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let secs = crate::platform::time::SystemTime::now()
        .duration_since(crate::platform::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let path = dir.join(format!("crash-{secs}.txt"));
    std::fs::write(&path, text)?;
    Ok(path)
}

/// Tell the player in a message box (Windows; elsewhere stderr is the
/// place). Not in verify runs or with `ENGINE_NO_DIALOGS=1`, so test loops
/// never wait for a click.
pub(crate) fn tell_player(title: &str, message: &str) {
    if crate::env::verify_run() || crate::env::flag("ENGINE_NO_DIALOGS", false) {
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            MessageBoxW, MB_ICONERROR, MB_OK, MB_SETFOREGROUND,
        };
        let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
        let (t, m) = (wide(title), wide(message));
        // SAFETY: both strings are NUL-terminated UTF-16 that live across the call.
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                m.as_ptr(),
                t.as_ptr(),
                MB_OK | MB_ICONERROR | MB_SETFOREGROUND,
            );
        }
    }
    #[cfg(not(windows))]
    let _ = (title, message);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn a_report_names_the_error_gpu_place_and_last_frames_newest_first() {
        let mut ring = FrameRing::default();
        for frame in 0..300 {
            ring.push(FrameTimes {
                frame,
                dt: 16.0,
                render: if frame == 299 { 1007.0 } else { 9.0 },
                ..Default::default()
            });
        }
        let ctx = Context {
            program: "game",
            gpu: Some(crate::gpu_info::GpuInfo {
                name: "Test GPU".into(),
                vendor: 0x10DE,
                driver: "NVIDIA".into(),
                driver_info: "610.88".into(),
                backend: "Vulkan".into(),
            }),
            camera_eye: glam::Vec3::new(1.0, 2.0, 3.0),
            window: (3840, 2160),
            frame: 300,
            last_frame_ms: 1008.0,
            loading_screen: false,
            env_overrides: &[],
        };
        let t = text("GPU: device lost", &ctx, &ring);
        assert!(t.starts_with("game stopped: GPU: device lost"));
        assert!(t.contains("Test GPU (Vulkan), driver NVIDIA 610.88"));
        assert!(t.contains("camera: 1.0 2.0 3.0"));
        let rows: Vec<&str> = t
            .lines()
            .skip_while(|l| !l.starts_with("last frames"))
            .skip(1)
            .collect();
        assert_eq!(rows.len(), FRAMES_KEPT);
        assert!(rows[0].starts_with("299 16.0"), "{}", rows[0]);
        assert!(rows[0].contains("1007.0"));
    }
}
