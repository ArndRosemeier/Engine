//! `ENGINE_CPU_TRACE=1`: every two seconds, print where the CPU time of a
//! frame went (game update, each world tick, renderer sync and drawing),
//! as average and worst milliseconds per frame, biggest first.

use crate::fast_map::HashMap;

#[derive(Default)]
pub(crate) struct CpuTrace {
    spans: HashMap<&'static str, (f64, f32)>,
    /// The game's own parts (`World::hitch_span`), listed as "game: <name>".
    game: HashMap<String, (f64, f32)>,
    /// Numbers that are not times (the change meter): sum and most per frame.
    counts: Vec<(&'static str, f64, f64)>,
    frames: u32,
    frame_ms: f64,
    frame_max: f32,
    since: f32,
}

impl CpuTrace {
    pub(crate) fn from_env() -> Option<Self> {
        let on = crate::env::flag("ENGINE_CPU_TRACE", false);
        if on {
            match crate::parallel::frame_cores() {
                Some(c) => eprintln!(
                    "cpu trace: the frame's threads keep to one hardware thread per core \
                     ({} of {} logical processors)",
                    c.count(),
                    c.of
                ),
                None => eprintln!("cpu trace: the frame's threads use every logical processor"),
            }
        }
        on.then(Self::default)
    }

    pub(crate) fn add(&mut self, name: &'static str, ms: f32) {
        let e = self.spans.entry(name).or_insert((0.0, 0.0));
        e.0 += f64::from(ms);
        e.1 = e.1.max(ms);
    }

    /// A part of the game's update, named by the game (`World::hitch_span`).
    pub(crate) fn add_game(&mut self, name: &str, ms: f32) {
        let e = match self.game.get_mut(name) {
            Some(e) => e,
            None => self.game.entry(name.to_owned()).or_insert((0.0, 0.0)),
        };
        e.0 += f64::from(ms);
        e.1 = e.1.max(ms);
    }

    /// A number of this frame that is not a time, listed after the times
    /// as average and most per frame.
    pub(crate) fn add_count(&mut self, name: &'static str, value: f64) {
        match self.counts.iter_mut().find(|(n, _, _)| *n == name) {
            Some(e) => {
                e.1 += value;
                e.2 = e.2.max(value);
            }
            None => self.counts.push((name, value, value)),
        }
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
            .map(|(name, (sum, max))| (std::borrow::Cow::Borrowed(*name), sum / n, *max))
            .chain(self.game.iter().map(|(name, (sum, max))| {
                (
                    std::borrow::Cow::Owned(format!("game: {name}")),
                    sum / n,
                    *max,
                )
            }))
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
        text.push_str(&counts_text(&self.counts, n));
        eprint!("{text}");
        *self = Self::default();
    }
}

/// The trace's lines for numbers that are not times: average and most per
/// frame over `frames` frames, in the order they were first given.
fn counts_text(counts: &[(&'static str, f64, f64)], frames: f64) -> String {
    counts
        .iter()
        .map(|(name, sum, max)| format!("  {name:<22} {:>8.1} / {max:>8.1}\n", sum / frames))
        .collect()
}

/// Spans a part of the engine collects for the trace, taken by the app.
#[derive(Debug, Default)]
pub(crate) struct Spans {
    pub(crate) on: bool,
    /// `ENGINE_CPU_TRACE` itself is on: its summaries go to the console.
    /// A hitch log alone measures the spans but prints nothing, so a game
    /// that keeps a hitch log has a quiet terminal.
    pub(crate) print: bool,
    list: Vec<(&'static str, f32)>,
}

impl Spans {
    pub(crate) fn mark(&mut self, name: &'static str, since: &mut crate::platform::time::Instant) {
        if self.on {
            let now = crate::platform::time::Instant::now();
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

thread_local! {
    /// On the main thread from its second frame on: the files it has read
    /// since they were last taken, with the time each took.
    static MAIN_THREAD_LOADS: std::cell::RefCell<Option<Vec<(String, f32)>>> =
        const { std::cell::RefCell::new(None) };
    /// Loads inside loads count once (an effect file reads its sounds).
    static LOAD_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// From now on, a file this thread loads goes into the hitch log by name:
/// called on the main thread once setup (the first frame) is over, when
/// reading and decoding a file stops a frame.
pub(crate) fn watch_main_thread_loads() {
    MAIN_THREAD_LOADS.with(|l| {
        l.borrow_mut().get_or_insert_with(Vec::new);
    });
}

/// The loads since the last call: what was read, and how long it took.
pub(crate) fn take_main_thread_loads() -> Vec<(String, f32)> {
    MAIN_THREAD_LOADS.with(|l| {
        l.borrow_mut()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    })
}

/// Times one file load (see [`load_watch`]) until it is dropped.
pub(crate) struct LoadWatch(
    Option<(
        &'static str,
        std::path::PathBuf,
        crate::platform::time::Instant,
    )>,
);

/// Hold the result while loading `path`: on a thread that is watched
/// ([`watch_main_thread_loads`]) a load of a millisecond or more is noted
/// as "`what` `file` read on the main thread", and the hitch log shows it
/// when that frame was slow. Costs nothing on other threads.
pub(crate) fn load_watch(what: &'static str, path: &std::path::Path) -> LoadWatch {
    let watched = MAIN_THREAD_LOADS.with(|l| l.borrow().is_some());
    if !watched {
        return LoadWatch(None);
    }
    let depth = LOAD_DEPTH.with(|d| d.replace(d.get() + 1));
    // (An inner load is part of the outer one's time; it still counts down.)
    let path = if depth == 0 {
        path.to_path_buf()
    } else {
        Default::default()
    };
    LoadWatch(Some((what, path, crate::platform::time::Instant::now())))
}

impl Drop for LoadWatch {
    fn drop(&mut self) {
        let Some((what, path, since)) = self.0.take() else {
            return;
        };
        let depth = LOAD_DEPTH.with(|d| {
            d.set(d.get().saturating_sub(1));
            d.get()
        });
        let ms = since.elapsed().as_secs_f32() * 1000.0;
        if depth == 0 && ms >= 1.0 {
            let file = path
                .file_name()
                .unwrap_or(path.as_os_str())
                .to_string_lossy();
            let note = format!("{what} {file} read on the main thread");
            MAIN_THREAD_LOADS.with(|l| {
                if let Some(list) = l.borrow_mut().as_mut() {
                    list.push((note, ms));
                }
            });
        }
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
            let (c0, t0) = (
                thread_cycles().unwrap_or(0),
                crate::platform::time::Instant::now(),
            );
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
    /// Numbers that are not times are listed as average and most per frame.
    #[test]
    #[ignore = "full"]
    fn counts_are_listed_as_average_and_most() {
        let text = super::counts_text(&[("changes: parts", 30.0, 20.0)], 3.0);
        assert_eq!(text, "  changes: parts             10.0 /     20.0\n");
    }

    /// Only a watched thread notes its loads, slow ones only, and a load
    /// inside a load is part of the outer one.
    #[test]
    #[ignore = "full"]
    fn a_watched_thread_names_the_files_it_loads() {
        use super::{load_watch, take_main_thread_loads, watch_main_thread_loads};
        let slow =
            || crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(3));
        // seam-ok: a test's own thread
        crate::platform::thread::spawn(move || {
            let path = std::path::Path::new("models/orc.glb");
            {
                let _watch = load_watch("model", path);
                slow();
            }
            assert!(take_main_thread_loads().is_empty(), "not watched yet");
            watch_main_thread_loads();
            {
                let _quick = load_watch("sound", std::path::Path::new("click.wav"));
            }
            {
                let _outer = load_watch("effect", std::path::Path::new("fx/bolt.json"));
                let _inner = load_watch("sound", std::path::Path::new("fx/bolt.wav"));
                slow();
            }
            {
                let _watch = load_watch("model", path);
                slow();
            }
            let loads = take_main_thread_loads();
            let names: Vec<&str> = loads.iter().map(|l| l.0.as_str()).collect();
            assert_eq!(
                names,
                [
                    "effect bolt.json read on the main thread",
                    "model orc.glb read on the main thread"
                ]
            );
            assert!(loads.iter().all(|l| l.1 >= 3.0));
            assert!(take_main_thread_loads().is_empty(), "taken once");
        })
        .join()
        .unwrap();
    }

    /// A busy stretch shows as CPU time, a sleep does not.
    #[test]
    #[ignore = "full"]
    fn thread_cpu_time_counts_work_not_waiting() {
        let Some(start) = super::thread_cpu_ms() else {
            return;
        };
        let t = crate::platform::time::Instant::now();
        while t.elapsed().as_millis() < 30 {
            std::hint::spin_loop();
        }
        let worked = super::thread_cpu_ms().unwrap() - start;
        crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(30));
        let slept = super::thread_cpu_ms().unwrap() - start - worked;
        assert!(worked > 15.0, "worked {worked} ms");
        assert!(slept < 5.0, "slept {slept} ms");
    }
}
