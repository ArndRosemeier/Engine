//! A panic on any thread but the main one stops the game with an error.
//!
//! Without this a worker that panics (a shader a GPU driver refuses while
//! pipelines compile in the background, a loader that hits a bug) just
//! ends, and whatever waits for its work waits forever: the window sits on
//! the loading screen with nothing said. The panic hook remembers the
//! first such panic and [`crate::app`] stops the run with it at the start
//! of the next frame.

use std::sync::Mutex;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Once;

static FIRST: Mutex<Option<String>> = Mutex::new(None);
#[cfg(not(target_arch = "wasm32"))]
static INSTALL: Once = Once::new();

/// Start watching (once per process; chains the hook that was set before).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn watch() {
    INSTALL.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let thread = crate::platform::thread::current();
            let name = thread.name().unwrap_or("unnamed");
            if name != "main" {
                let message = info
                    .payload()
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| info.payload().downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic".into());
                let at = info
                    .location()
                    .map(|l| format!(" at {l}"))
                    .unwrap_or_default();
                let mut first = FIRST.lock().unwrap_or_else(|e| e.into_inner());
                if first.is_none() {
                    *first = Some(format!("thread '{name}' panicked{at}: {message}"));
                }
            }
            previous(info);
        }));
    });
}

/// The first panic on a thread other than the main one, if any.
pub(crate) fn first() -> Option<String> {
    FIRST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn a_worker_panic_is_remembered() {
        watch();
        // seam-ok: a test's own thread
        let _ = crate::platform::thread::Builder::new()
            .name("engine-test-worker".into())
            .spawn(|| panic!("shader refused"))
            .expect("spawn")
            .join();
        let why = first().expect("the panic is remembered");
        assert!(
            why.contains("engine-test-worker") && why.contains("shader refused"),
            "{why}"
        );
    }
}
