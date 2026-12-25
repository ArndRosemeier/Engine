//! The display's refresh rate, asked on a background thread.
//!
//! Asking Windows for a monitor's display mode (`EnumDisplaySettingsExW`,
//! behind `MonitorHandle::refresh_rate_millihertz`) goes to the display
//! driver and waits for it: a few milliseconds on a good day, seconds while
//! a display changes mode (a monitor waking, another program switching
//! resolution, a driver hiccup). The frame loop wants the rate twice a
//! second, so it hands the monitor to this thread and reads the last
//! answer, never waiting for one.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::sync::Arc;
use winit::monitor::MonitorHandle;

pub(super) struct DisplayWatch {
    ask: Option<SyncSender<MonitorHandle>>,
    /// The last answer in millihertz, 0 while there is none.
    millihertz: Arc<AtomicU32>,
}

impl DisplayWatch {
    pub(super) fn start() -> Self {
        let (ask, questions) = sync_channel::<MonitorHandle>(1);
        let millihertz = Arc::new(AtomicU32::new(0));
        let answer = Arc::clone(&millihertz);
        let started = crate::parallel::spawn_service("display watch", move || {
            for monitor in questions {
                let mhz = monitor.refresh_rate_millihertz().unwrap_or(0);
                answer.store(mhz, Ordering::Relaxed);
            }
        });
        let ask = match started {
            Ok(_) => Some(ask),
            // A page is paced by the browser.
            Err(_) if crate::platform::WEB => None,
            Err(e) => {
                eprintln!(
                    "[engine] display watch thread could not start ({e}): the refresh rate is unknown, frames are not paced to it"
                );
                None
            }
        };
        Self { ask, millihertz }
    }

    /// Ask for `monitor`'s rate; a question still being answered is enough.
    pub(super) fn ask(&self, monitor: MonitorHandle) {
        if let Some(ask) = &self.ask {
            match ask.try_send(monitor) {
                Ok(()) | Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {}
            }
        }
    }

    /// The last known refresh rate in hertz.
    pub(super) fn refresh_hz(&self) -> Option<f32> {
        let mhz = self.millihertz.load(Ordering::Relaxed);
        (mhz > 0).then(|| mhz as f32 / 1000.0)
    }
}
