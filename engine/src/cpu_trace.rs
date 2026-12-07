//! `ENGINE_CPU_TRACE=1`: every two seconds, print where the CPU time of a
//! frame went (game update, each world tick, renderer sync and drawing),
//! as average and worst milliseconds per frame, biggest first.

use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct CpuTrace {
    spans: HashMap<&'static str, (f64, f32)>,
    frames: u32,
    frame_ms: f64,
    frame_max: f32,
    since: f32,
}

impl CpuTrace {
    pub(crate) fn from_env() -> Option<Self> {
        std::env::var("ENGINE_CPU_TRACE")
            .ok()
            .filter(|v| !v.trim().is_empty() && v.trim() != "0")
            .map(|_| Self::default())
    }

    pub(crate) fn add(&mut self, name: &'static str, ms: f32) {
        let e = self.spans.entry(name).or_insert((0.0, 0.0));
        e.0 += f64::from(ms);
        e.1 = e.1.max(ms);
    }

    /// End of a frame that took `frame_ms` of wall time.
    pub(crate) fn end_frame(&mut self, frame_ms: f32) {
        self.frames += 1;
        self.frame_ms += f64::from(frame_ms);
        self.frame_max = self.frame_max.max(frame_ms);
        self.since += frame_ms / 1000.0;
        if self.since < 2.0 {
            return;
        }
        let n = f64::from(self.frames.max(1));
        let mut rows: Vec<_> = self
            .spans
            .iter()
            .map(|(name, (sum, max))| (*name, sum / n, *max))
            .filter(|(_, avg, max)| *avg >= 0.05 || *max >= 1.0)
            .collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut text = format!(
            "cpu trace: {} frames, frame {:.2} ms avg, {:.1} max (ms per frame: avg / max)\n",
            self.frames,
            self.frame_ms / n,
            self.frame_max
        );
        for (name, avg, max) in rows {
            text.push_str(&format!("  {name:<22} {avg:>6.2} / {max:>6.1}\n"));
        }
        eprint!("{text}");
        *self = Self::default();
    }
}

/// Spans a part of the engine collects for the trace, taken by the app.
#[derive(Debug, Default)]
pub(crate) struct Spans {
    pub(crate) on: bool,
    list: Vec<(&'static str, f32)>,
}

impl Spans {
    pub(crate) fn mark(&mut self, name: &'static str, since: &mut std::time::Instant) {
        if self.on {
            let now = std::time::Instant::now();
            self.list
                .push((name, (now - *since).as_secs_f32() * 1000.0));
            *since = now;
        }
    }

    /// A span measured elsewhere.
    pub(crate) fn note(&mut self, name: &'static str, ms: f32) {
        if self.on {
            self.list.push((name, ms));
        }
    }

    pub(crate) fn take(&mut self) -> Vec<(&'static str, f32)> {
        std::mem::take(&mut self.list)
    }
}

/// CPU time the calling thread has used so far, in milliseconds. The
/// difference over a stretch of code, set against its wall time, says
/// whether a slow stretch worked or waited (for another thread, a lock,
/// the GPU driver, or a core). `None` where the system gives no such clock.
pub(crate) fn thread_cpu_ms() -> Option<f64> {
    #[cfg(windows)]
    {
        Some(thread_cycles()? as f64 / cycles_per_ms())
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: writes the calling thread's CPU clock into `ts`.
        let ok = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } == 0;
        ok.then(|| ts.tv_sec as f64 * 1000.0 + ts.tv_nsec as f64 / 1.0e6)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// CPU time all threads of this process have used so far, in
/// milliseconds: over a frame, how many cores the game kept busy.
pub(crate) fn process_cpu_ms() -> Option<f64> {
    #[cfg(windows)]
    {
        let mut cycles = 0_u64;
        // SAFETY: reads this process's cycle count into `cycles`.
        let ok = unsafe {
            QueryProcessCycleTime(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                &mut cycles,
            )
        } != 0;
        ok.then(|| cycles as f64 / cycles_per_ms())
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: writes this process's CPU clock into `ts`.
        let ok = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) } == 0;
        ok.then(|| ts.tv_sec as f64 * 1000.0 + ts.tv_nsec as f64 / 1.0e6)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// The machine's CPU time so far, all processes: (busy, total) summed over
/// its processors, in any unit. Two readings a second apart give how busy
/// the machine was (other programs included). `None` where not known.
pub(crate) fn machine_cpu() -> Option<(f64, f64)> {
    #[cfg(windows)]
    {
        let (mut idle, mut kernel, mut user) = ([0_u32; 2], [0_u32; 2], [0_u32; 2]);
        // SAFETY: three FILETIMEs (two u32s each, low part first) are written.
        let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } != 0;
        let t = |f: [u32; 2]| ((u64::from(f[1]) << 32) | u64::from(f[0])) as f64;
        // (Kernel time includes idle time.)
        let total = t(kernel) + t(user);
        ok.then(|| (total - t(idle), total))
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn QueryThreadCycleTime(thread: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
    fn QueryProcessCycleTime(process: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
    fn GetSystemTimes(idle: *mut [u32; 2], kernel: *mut [u32; 2], user: *mut [u32; 2]) -> i32;
}

/// Processor cycles the calling thread has run for.
#[cfg(windows)]
fn thread_cycles() -> Option<u64> {
    let mut cycles = 0_u64;
    // SAFETY: reads the calling thread's cycle count into `cycles`.
    let ok = unsafe {
        QueryThreadCycleTime(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            &mut cycles,
        )
    } != 0;
    ok.then_some(cycles)
}

/// How many cycles a thread gets through in a millisecond of running:
/// measured once over three short busy stretches, the fastest taken (one
/// that lost its core for a moment measures too few).
#[cfg(windows)]
fn cycles_per_ms() -> f64 {
    static RATE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *RATE.get_or_init(|| {
        let mut best = 0.0_f64;
        for _ in 0..3 {
            let (c0, t0) = (thread_cycles().unwrap_or(0), std::time::Instant::now());
            while t0.elapsed().as_micros() < 2000 {
                std::hint::spin_loop();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let cycles = thread_cycles().unwrap_or(0).saturating_sub(c0);
            best = best.max(cycles as f64 / ms);
        }
        best.max(1.0)
    })
}

#[cfg(test)]
mod tests {
    /// A busy stretch shows as CPU time, a sleep does not.
    #[test]
    #[ignore = "full"]
    fn thread_cpu_time_counts_work_not_waiting() {
        let Some(start) = super::thread_cpu_ms() else {
            return;
        };
        let t = std::time::Instant::now();
        while t.elapsed().as_millis() < 30 {
            std::hint::spin_loop();
        }
        let worked = super::thread_cpu_ms().unwrap() - start;
        std::thread::sleep(std::time::Duration::from_millis(30));
        let slept = super::thread_cpu_ms().unwrap() - start - worked;
        assert!(worked > 15.0, "worked {worked} ms");
        assert!(slept < 5.0, "slept {slept} ms");
    }
}
