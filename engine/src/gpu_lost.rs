//! Whether the driver has reset the graphics card and taken the device away.
//!
//! The loss shows on whichever thread asks the driver for something next. It
//! is said there once (`renderer_setup.rs`); every wgpu error after it only
//! follows from it and is let pass, and [`crate::app`] stops the run at the
//! start of its next frame, with a crash report. Without this the first such
//! error panicked and took the program down before the report was written.

use std::sync::Mutex;

static WHY: Mutex<Option<String>> = Mutex::new(None);

/// The device is gone, and why (the first word counts).
pub(crate) fn tell(why: String) {
    WHY.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert(why);
}

/// Why the device was lost, if it was.
pub(crate) fn why() -> Option<String> {
    WHY.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// What wgpu does with an error nobody asked for: it stops the program, as
/// wgpu's own handler does, but not for what a lost device brings with it.
#[track_caller]
pub(crate) fn uncaptured(error: wgpu::Error) {
    if why().is_none() {
        panic!("wgpu error: {error}\n");
    }
}
