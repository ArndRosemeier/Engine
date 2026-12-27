//! Build several things at once on all cores.
//!
//! Generating trees, rocks and textures is the slow part of starting a
//! scene. `build_all` runs those calls side by side:
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f() -> EngineResult<()> {
//! let species = [TreeSpecies::Oak, TreeSpecies::Pine, TreeSpecies::Birch];
//! let trees = build_all(&species, |&s| tree_model(s, 0))?;
//! # Ok(())
//! # }
//! ```

use crate::error::EngineResult;
use rayon::prelude::*;

pub use crate::platform::thread::JoinHandle;

/// The threads that loops over all cores run on are there. Only a page has to
/// start them itself.
pub(crate) fn ready() {
    #[cfg(target_arch = "wasm32")]
    crate::platform::thread::begin();
}

/// Run `make` for every item on all cores and return the results in the
/// items' order. If any call fails, one of the errors is returned. Asked for
/// by a background thread, the cores work at its low priority
/// ([`shared_out`]).
pub fn build_all<I, T, F>(items: &[I], make: F) -> EngineResult<Vec<T>>
where
    I: Sync,
    T: Send,
    F: Fn(&I) -> EngineResult<T> + Sync + Send,
{
    shared_out(|| items.par_iter().map(make).collect())
}

/// The threads that share out a frame's own work (animation, recording
/// draws, LOD assignment), with the thread that asks: [`frame_map`],
/// [`frame_each`], [`beside_frame`].
///
/// Not a rayon pool, on purpose. A rayon thread that waits (for work, or
/// for a part another thread took) yields its core between looks, and on
/// Windows a yield hands the core to any thread ready there, a background
/// worker of lower priority too, which keeps it until the next clock tick
/// or two. The frame then stood still for 15 or 33 ms behind one thread,
/// every few seconds while the world streamed. Here nothing yields: idle
/// threads sleep, the asking thread works too and never waits for a
/// thread that has not started, so a late thread costs nothing.
pub(crate) struct FramePool {
    shared: std::sync::Arc<FrameShared>,
    /// One caller at a time; another finds it taken and works alone.
    submit: std::sync::Mutex<()>,
    workers: usize,
}

struct FrameShared {
    state: std::sync::Mutex<FrameState>,
    /// A job was published.
    work: std::sync::Condvar,
    /// The last thread left a job.
    done: std::sync::Condvar,
}

#[derive(Default)]
struct FrameState {
    job: Option<FrameJob>,
    /// Counts published jobs, so a thread joins each one once.
    generation: u64,
    /// Threads inside the published job now.
    active: usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

/// What the workers run: borrowed from the caller's stack, which outlives
/// every use (see [`FramePool::run`]).
#[derive(Clone, Copy)]
struct FrameJob(*const (dyn Fn() + Sync));
// SAFETY: the closure is `Sync`, and the pointer is only used while the
// publishing call keeps it alive.
unsafe impl Send for FrameJob {}

thread_local! {
    /// This thread is inside a frame job, or is a background worker: work
    /// it starts runs right here.
    static IN_FRAME_JOB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// This thread is a background worker ([`shared_out`] asks).
    static BACKGROUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Clears the published job and waits for the threads inside it, also
/// when the caller's own part panics.
struct FrameJobEnd<'a>(&'a FrameShared);

impl Drop for FrameJobEnd<'_> {
    fn drop(&mut self) {
        IN_FRAME_JOB.with(|f| f.set(false));
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.job = None;
        if state.active == 0 {
            return;
        }
        let since = POOL_TRACE_ON
            .load(std::sync::atomic::Ordering::Relaxed)
            .then(crate::platform::time::Instant::now);
        while state.active > 0 {
            state = self.0.done.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        drop(state);
        if let Some(since) = since {
            POOL_TRACE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .waited_ms += since.elapsed().as_secs_f32() * 1000.0;
        }
    }
}

/// What the frame's threads cost the thread that asked, for the hitch log.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PoolTrace {
    /// How long callers waited, their own part done, for parts other
    /// threads had in progress.
    pub(crate) waited_ms: f32,
    /// The longest stay of one thread in one shared job, and how much of it
    /// that thread was on a CPU (where the system tells).
    pub(crate) slowest_ms: f32,
    pub(crate) slowest_on_cpu_ms: Option<f32>,
}

static POOL_TRACE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static POOL_TRACE: std::sync::Mutex<PoolTrace> = std::sync::Mutex::new(PoolTrace {
    waited_ms: 0.0,
    slowest_ms: 0.0,
    slowest_on_cpu_ms: None,
});

/// Collect a [`PoolTrace`] from now on (or stop).
pub(crate) fn set_pool_trace(on: bool) {
    POOL_TRACE_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The trace since the last call.
pub(crate) fn take_pool_trace() -> PoolTrace {
    std::mem::take(&mut *POOL_TRACE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Mark the calling thread as one of the frame's threads (the main thread,
/// the drawing thread, the frame pools' workers). Two things follow.
///
/// Priority: it runs one step above normal (Windows), so no thread that
/// loads or builds, in the game or in another program, takes its core for
/// a time slice (15 to 30 ms, a visible hitch) while all cores are busy.
/// `ENGINE_FRAME_PRIORITY=normal` leaves the priority alone.
///
/// Cores: it keeps to one hardware thread of every core
/// ([`frame_cores`]), so two of the frame's threads never share a core.
pub(crate) fn frame_thread() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on =
        *ON.get_or_init(|| crate::env::text("ENGINE_FRAME_PRIORITY").as_deref() != Some("normal"));
    #[cfg(windows)]
    if on {
        // SAFETY: changes only the current thread's scheduling priority.
        unsafe {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
            };
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
    #[cfg(not(windows))]
    let _ = on;
    #[cfg(windows)]
    if let Some(cores) = frame_cores() {
        // SAFETY: changes only where the current thread may run; the mask
        // names processors this process is allowed on.
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
            SetThreadAffinityMask(GetCurrentThread(), cores.mask);
        }
    }
}

/// The fewest cores a machine needs before the frame's threads keep to one
/// hardware thread each: the drawing thread, the game's thread and their
/// helpers are up to eight, and on fewer cores than six they would crowd
/// (six is what was measured).
const FRAME_CORES_AT_LEAST: u32 = 6;

/// Where the frame's threads run: one hardware thread of every core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameCores {
    /// One bit per logical processor the frame's threads may use.
    pub mask: usize,
    /// The logical processors this process may use in all.
    pub of: u32,
}

impl FrameCores {
    /// The cores the frame's threads share.
    pub(crate) fn count(&self) -> u32 {
        self.mask.count_ones()
    }
}

/// One hardware thread of every core, for a machine whose cores are the
/// logical processors in `cores` (one mask per core) and a process allowed
/// on `allowed`. `None` when nothing is gained or too little is left: no
/// core has two hardware threads this process may use, or fewer than
/// [`FRAME_CORES_AT_LEAST`] cores.
fn one_thread_per_core(cores: &[usize], allowed: usize) -> Option<FrameCores> {
    let mut mask = 0usize;
    let mut shared = false;
    for core in cores {
        let usable = core & allowed;
        if usable == 0 {
            continue;
        }
        shared |= usable.count_ones() > 1;
        mask |= 1 << usable.trailing_zeros();
    }
    (shared && mask.count_ones() >= FRAME_CORES_AT_LEAST).then_some(FrameCores {
        mask,
        of: allowed.count_ones(),
    })
}

/// The processors the frame's threads keep to, `None` where they use every
/// one (see [`one_thread_per_core`]; systems other than Windows; more than
/// 64 logical processors; `ENGINE_FRAME_OWN_CORES=0`).
///
/// Why: two busy threads on the two hardware threads of one core each run
/// at about two thirds of their speed. The system places a thread on the
/// second hardware thread of a busy core even while other cores are idle,
/// and with the drawing thread beside the game that cost every part of
/// the game update and of the drawing a third (measured on a six-core
/// machine with twelve hardware threads: 6.4 ms of game update against
/// 4.5 ms). Threads that load and build are not kept off: they use every
/// hardware thread, at their lower priority.
pub(crate) fn frame_cores() -> Option<FrameCores> {
    static CORES: std::sync::OnceLock<Option<FrameCores>> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        if !crate::env::flag("ENGINE_FRAME_OWN_CORES", true) {
            return None;
        }
        let (cores, allowed) = machine_cores()?;
        one_thread_per_core(&cores, allowed)
    })
}

/// The machine's cores (the logical processors of each as a mask) and the
/// processors this process is allowed on. `None` when the system does not
/// say, or has more logical processors than a mask holds.
#[cfg(windows)]
fn machine_cores() -> Option<(Vec<usize>, usize)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformation, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::{
        GetActiveProcessorGroupCount, GetCurrentProcess, GetProcessAffinityMask,
    };
    // SAFETY: the calls fill buffers of the sizes passed; the second call
    // gets a buffer of the size the first asked for.
    unsafe {
        // Masks are per group of 64: with more groups a mask names only a part.
        if GetActiveProcessorGroupCount() != 1 {
            return None;
        }
        let (mut allowed, mut system) = (0usize, 0usize);
        if GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) == 0 {
            return None;
        }
        let mut bytes = 0u32;
        GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes);
        let each = std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
        let count = bytes as usize / each;
        if count == 0 {
            return None;
        }
        let mut info: Vec<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> = Vec::with_capacity(count);
        let mut bytes = (count * each) as u32;
        if GetLogicalProcessorInformation(info.as_mut_ptr(), &mut bytes) == 0 {
            return None;
        }
        info.set_len((bytes as usize / each).min(count));
        let cores = info
            .iter()
            .filter(|i| i.Relationship == RelationProcessorCore)
            .map(|i| i.ProcessorMask)
            .collect();
        Some((cores, allowed))
    }
}

/// Not read on other systems: there the frame's threads use every
/// processor (nothing was measured, and a thread started later would
/// inherit the limit).
#[cfg(not(windows))]
fn machine_cores() -> Option<(Vec<usize>, usize)> {
    None
}

impl FramePool {
    /// A pool with `workers` threads beside the caller's own.
    pub(crate) fn new(workers: usize) -> Self {
        let shared = std::sync::Arc::new(FrameShared {
            state: std::sync::Mutex::new(FrameState::default()),
            work: std::sync::Condvar::new(),
            done: std::sync::Condvar::new(),
        });
        let mut started = 0;
        for i in 0..workers {
            let shared = std::sync::Arc::clone(&shared);
            let spawned = crate::platform::thread::Builder::new()
                .name(format!("engine-frame-{i}"))
                .spawn(move || frame_worker(&shared));
            // A thread the system refuses is one fewer helper, not an error.
            started += usize::from(spawned.is_ok());
        }
        Self {
            shared,
            submit: std::sync::Mutex::new(()),
            workers: started,
        }
    }

    /// Threads that can work at once, the caller's included.
    pub(crate) fn threads(&self) -> usize {
        self.workers + 1
    }

    /// Run `here` on this thread while the pool's threads each run
    /// `beside` once, and return when all of them are out of it. `here`
    /// calls `beside` itself where the work is shared. Inside a frame job,
    /// or while another thread uses the pool, only `here` runs: `beside`
    /// must be work that `here` completes alone.
    pub(crate) fn run<R>(&self, beside: &(dyn Fn() + Sync), here: impl FnOnce() -> R) -> R {
        if self.workers == 0 || IN_FRAME_JOB.with(|f| f.get()) {
            return here();
        }
        let _one_caller = match self.submit.try_lock() {
            Ok(guard) => guard,
            // A caller that panicked left nothing behind: the lock guards no data.
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return here(),
        };
        // SAFETY: only the lifetime changes. Workers take the pointer under
        // the state lock while `job` is set, counting themselves in
        // `active`; `FrameJobEnd` unsets it and waits for `active` to reach
        // zero before this call returns or unwinds, so `beside` is alive
        // whenever a worker calls it.
        let job = FrameJob(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
                beside,
            )
        });
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.job = Some(job);
            state.generation += 1;
            // One left behind when the caller's own part panicked first.
            state.panic = None;
        }
        self.shared.work.notify_all();
        IN_FRAME_JOB.with(|f| f.set(true));
        let out = {
            let _end = FrameJobEnd(&self.shared);
            here()
        };
        let panic = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .panic
            .take();
        if let Some(panic) = panic {
            std::panic::resume_unwind(panic);
        }
        out
    }
}

fn frame_worker(shared: &FrameShared) {
    IN_FRAME_JOB.with(|f| f.set(true));
    frame_thread();
    let mut seen = 0;
    let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let job = match state.job {
            Some(job) if state.generation != seen => job,
            _ => {
                state = shared.work.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            }
        };
        seen = state.generation;
        state.active += 1;
        drop(state);
        let traced = POOL_TRACE_ON
            .load(std::sync::atomic::Ordering::Relaxed)
            .then(|| {
                (
                    crate::platform::time::Instant::now(),
                    crate::cpu_trace::thread_cpu_ms(),
                )
            });
        // SAFETY: `active` was raised under the lock while the job was
        // published, so its closure lives until it is lowered again below.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job.0)() }));
        if let Some((since, cpu)) = traced {
            let ms = since.elapsed().as_secs_f32() * 1000.0;
            let on_cpu = cpu
                .zip(crate::cpu_trace::thread_cpu_ms())
                .map(|(a, b)| (b - a) as f32);
            let mut trace = POOL_TRACE.lock().unwrap_or_else(|e| e.into_inner());
            if ms > trace.slowest_ms {
                trace.slowest_ms = ms;
                trace.slowest_on_cpu_ms = on_cpu;
            }
        }
        state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(panic) = ran {
            state.panic.get_or_insert(panic);
        }
        state.active -= 1;
        if state.active == 0 {
            shared.done.notify_all();
        }
    }
}

thread_local! {
    /// Set on the drawing thread (see `crate::draw_thread`).
    static DRAW_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Frames are drawn beside the game: two threads use the frame's threads.
static POOL_SHARED_OUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Mark the calling thread as the drawing thread: [`frame_pool`] gives it
/// the drawing side's threads.
pub(crate) fn on_draw_thread() {
    DRAW_THREAD.with(|d| d.set(true));
}

/// Share the frame's threads out between the game's thread and the
/// drawing thread, each with a pool of its own, so neither finds the pool
/// taken by the other and works alone. Call it before the first frame of
/// a run that draws beside the game.
pub(crate) fn share_out_frame_pool() {
    POOL_SHARED_OUT.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The threads either side gets when the pool is shared out: the two
/// callers are threads themselves, the rest is halved (the game's side
/// gets the odd one).
fn shared_out_workers(cores: usize) -> (usize, usize) {
    let rest = cores.clamp(1, 8).saturating_sub(2);
    (rest.div_ceil(2), rest / 2)
}

/// The frame's own pool: up to seven threads beside the main one. In a run
/// that draws beside the game ([`share_out_frame_pool`]) the game's thread
/// and the drawing thread each get their half.
pub(crate) fn frame_pool() -> &'static FramePool {
    static POOL: std::sync::OnceLock<FramePool> = std::sync::OnceLock::new();
    static GAME: std::sync::OnceLock<FramePool> = std::sync::OnceLock::new();
    static DRAW: std::sync::OnceLock<FramePool> = std::sync::OnceLock::new();
    let cores = || crate::platform::thread::available_parallelism().map_or(4, |n| n.get());
    if !POOL_SHARED_OUT.load(std::sync::atomic::Ordering::Relaxed) {
        return POOL.get_or_init(|| FramePool::new(cores().clamp(1, 8) - 1));
    }
    if DRAW_THREAD.with(|d| d.get()) {
        DRAW.get_or_init(|| FramePool::new(shared_out_workers(cores()).1))
    } else {
        GAME.get_or_init(|| FramePool::new(shared_out_workers(cores()).0))
    }
}

struct Shared<T>(*mut T);
// SAFETY: every user hands each index to exactly one thread.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    /// # Safety
    /// `i` is inside the allocation and no other thread uses item `i`.
    unsafe fn at(&self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// Call `work(state, i)` for every `i` below `n`, shared out over the
/// frame's threads and this one; each thread makes its own `state` with
/// `init` (scratch buffers). Returns when every call has returned. A
/// panic in a call is passed on.
pub(crate) fn frame_each_in<S>(
    pool: &FramePool,
    n: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize) + Sync,
) {
    if n == 0 {
        return;
    }
    // Small parts, so a thread that starts late or is slower takes less.
    let part = (n / (pool.threads() * 8)).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let share = || {
        let mut state = None;
        loop {
            let start = next.fetch_add(part, std::sync::atomic::Ordering::Relaxed);
            if start >= n {
                break;
            }
            let state = state.get_or_insert_with(&init);
            for i in start..(start + part).min(n) {
                work(state, i);
            }
        }
    };
    if n == 1 {
        share();
    } else {
        pool.run(&share, share);
    }
}

/// [`frame_each_in`] on the frame's own pool.
pub(crate) fn frame_each<S>(
    n: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize) + Sync,
) {
    frame_each_in(frame_pool(), n, init, work);
}

/// `make` for every item on the frame's threads and this one; the results
/// in the items' order.
pub(crate) fn frame_map<T: Sync, R: Send>(items: &[T], make: impl Fn(&T) -> R + Sync) -> Vec<R> {
    frame_map_in(frame_pool(), items, make)
}

pub(crate) fn frame_map_in<T: Sync, R: Send>(
    pool: &FramePool,
    items: &[T],
    make: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let n = items.len();
    let mut out: Vec<R> = Vec::with_capacity(n);
    let slots = Shared(out.as_mut_ptr());
    // SAFETY: each index below `n` (the capacity) is written once, by the
    // one thread that took it.
    frame_each_in(
        pool,
        n,
        || (),
        |(), i| unsafe { slots.at(i).write(make(&items[i])) },
    );
    // SAFETY: `frame_each_in` returned, so all `n` items are written (had a
    // call panicked it would have unwound, leaving the length at zero).
    unsafe { out.set_len(n) };
    out
}

/// [`frame_map`] for items taken by value.
pub(crate) fn frame_map_vec<T: Send, R: Send>(
    mut items: Vec<T>,
    make: impl Fn(T) -> R + Sync,
) -> Vec<R> {
    let n = items.len();
    // The items are moved out one by one below; the vector only frees.
    // SAFETY: zero is within the length.
    unsafe { items.set_len(0) };
    let from = Shared(items.as_mut_ptr());
    let mut out: Vec<R> = Vec::with_capacity(n);
    let slots = Shared(out.as_mut_ptr());
    // SAFETY: each index below `n` is read once and written once, by the
    // one thread that took it.
    frame_each(
        n,
        || (),
        |(), i| unsafe { slots.at(i).write(make(from.at(i).read())) },
    );
    // SAFETY: as in `frame_map_in`.
    unsafe { out.set_len(n) };
    out
}

/// `work(state, i, item)` for every item, each thread with its own
/// `state` from `init`.
pub(crate) fn frame_each_mut<T: Send, S>(
    items: &mut [T],
    init: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize, &mut T) + Sync,
) {
    let all = Shared(items.as_mut_ptr());
    // SAFETY: each index is inside the slice and goes to one thread.
    frame_each(items.len(), init, |state, i| {
        work(state, i, unsafe { &mut *all.at(i) })
    });
}

/// Run `job` on a frame thread while `main` runs here, and return both
/// results once both are done.
///
/// For work a frame needs every frame beside the calls that must stay on
/// the main thread (the ones that take `&mut World`): stepping a traffic
/// or crowd simulation while the last step's result is handed to the
/// world. The frame threads are idle while the game's closure runs, so
/// `job` starts at once; if none has taken it when `main` is done, it runs
/// here. A thread started for it each frame can wait many milliseconds for
/// a core when background workers keep them all busy, and the frame waits
/// with it.
///
/// ```
/// # use engine::parallel::beside_frame;
/// let mut cars = vec![1.0_f32, 2.0, 3.0];
/// let (furthest, drawn) = beside_frame(
///     || {
///         cars.iter_mut().for_each(|c| *c += 0.5);
///         cars.iter().copied().fold(0.0, f32::max)
///     },
///     || "the main thread's own work",
/// );
/// assert_eq!((furthest, drawn), (3.5, "the main thread's own work"));
/// ```
///
/// Both closures have finished when this returns, so they may borrow from
/// the caller. A panic in either is passed on.
pub fn beside_frame<A, B>(job: impl FnOnce() -> A + Send, main: impl FnOnce() -> B) -> (A, B)
where
    A: Send,
{
    beside_in(frame_pool(), job, main)
}

fn beside_in<A: Send, B>(
    pool: &FramePool,
    job: impl FnOnce() -> A + Send,
    main: impl FnOnce() -> B,
) -> (A, B) {
    let job = std::sync::Mutex::new(Some(job));
    let made = std::sync::Mutex::new(None);
    // Whoever gets to the job first runs it, once.
    let take = || {
        let job = job.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(job) = job {
            let a = job();
            *made.lock().unwrap_or_else(|e| e.into_inner()) = Some(a);
        }
    };
    let here = pool.run(&take, || {
        let here = main();
        take();
        here
    });
    let made = made.into_inner().unwrap_or_else(|e| e.into_inner());
    (made.expect("the job ran before the pool returned"), here)
}

/// The threads for the engine's own work that runs over many frames
/// (terrain chunks, voxel ground sampling). They run at a lower priority
/// and are not rayon's global pool: a job there holds a core at the
/// frame's own priority, and the frame's threads (and any `par_iter` the
/// main thread starts on the global pool) then wait behind it for a whole
/// time slice, about 30 ms on Windows, every time the ground streams.
///
/// On a page without threads its work runs between frames.
pub(crate) fn background_pool() -> &'static Workers {
    static POOL: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    POOL.get_or_init(|| low_priority_pool("engine-background"))
}

/// Threads of low priority a part of the engine keeps for itself.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) type Workers = rayon::ThreadPool;
#[cfg(target_arch = "wasm32")]
pub(crate) type Workers = crate::platform::thread::Pool;

/// `threads` of low priority, named `name` and a number.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn workers(name: &'static str, threads: usize) -> Workers {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(move |i| format!("{name}-{i}"))
        .start_handler(|_| lower_thread_priority())
        .build()
        .expect("build a pool of background threads")
}
#[cfg(target_arch = "wasm32")]
pub(crate) use crate::platform::thread::pool as workers;

/// What the frame's threads and startup threads do with the graphics card
/// (recording bundles, making pipelines). In a browser its objects belong to
/// the thread that made them, so there it is done here, one after another.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod gpu {
    pub(crate) use super::{frame_map as map, frame_map_vec as map_vec, spawn_background as spawn};
    pub(crate) use crate::platform::thread::{scope, ScopedJoinHandle};
}
#[cfg(target_arch = "wasm32")]
pub(crate) mod gpu {
    pub(crate) use crate::platform::thread::here::{scope, ScopedJoinHandle};

    pub(crate) fn map<T, R>(items: &[T], make: impl Fn(&T) -> R) -> Vec<R> {
        items.iter().map(make).collect()
    }

    pub(crate) fn map_vec<T, R>(items: Vec<T>, make: impl Fn(T) -> R) -> Vec<R> {
        items.into_iter().map(make).collect()
    }

    /// Between two frames.
    pub(crate) fn spawn<T: 'static>(
        _: impl Into<String>,
        work: impl FnOnce() -> T + 'static,
    ) -> std::io::Result<super::JoinHandle<T>> {
        Ok(super::JoinHandle::later(work))
    }
}

fn low_priority_pool(name: &'static str) -> Workers {
    let cores = crate::platform::thread::available_parallelism().map_or(4, |n| n.get());
    workers(name, cores.saturating_sub(2).max(1))
}

/// Runs `work` on threads of low priority and waits for its result: every
/// `rayon` loop inside (`par_iter`, `join`) is shared out over them. A
/// background [`Job`] that loops over all cores does it in here. On its own
/// thread the loops would go to rayon's global pool, whose threads hold
/// their cores against the frame's. (They are not the threads that stream
/// the ground and the sky: seconds of loading would keep those waiting.)
///
/// ```
/// use rayon::prelude::*;
/// let squares: Vec<u32> =
///     engine::parallel::on_background_threads(|| (0..4u32).into_par_iter().map(|i| i * i).collect());
/// assert_eq!(squares, [0, 1, 4, 9]);
/// ```
pub fn on_background_threads<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    static POOL: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    POOL.get_or_init(|| low_priority_pool("engine-loading"))
        .install(work)
}

/// Runs `work`, whose `rayon` loops are shared out over the threads that fit
/// whoever asks: a background thread's over those of low priority
/// ([`on_background_threads`]), anybody else's over rayon's global pool.
///
/// The frame has loops of its own on the global pool (it reads the ground's
/// voxels there). A background job that fills that pool lets the frame wait
/// until its own items come to an end: a second and more while a world
/// loads. So whatever a frame and a loading thread may both call puts its
/// loops in here.
pub fn shared_out<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    ready();
    // (On a pool's own thread the loops stay in that pool.)
    if BACKGROUND.with(|b| b.get()) && rayon::current_thread_index().is_none() {
        return on_background_threads(work);
    }
    work()
}

/// Mark the calling thread as a background worker: call it first thing in
/// a thread that builds or loads things over many frames (meshes, plans,
/// textures). It lowers the thread's priority, so the frame's own threads
/// always win the cores. Without it a busy machine lets a build hold a
/// core for a whole time slice (up to ~15 ms on Windows) while the frame
/// waits. The engine's own streaming workers are marked the same way.
pub fn background_thread() {
    lower_thread_priority();
}

/// Start `work` on a new thread named `name`, marked as a background
/// worker ([`background_thread`]) before it runs, so it can never hold a
/// core the frame needs. Use it for every thread that builds or loads
/// things while the game plays; [`Job`] wraps it for one result.
///
/// The work must come to an end: a page without threads runs it between two
/// frames.
pub fn spawn_background<T: Send + 'static>(
    name: impl Into<String>,
    work: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<crate::platform::thread::JoinHandle<T>> {
    #[cfg(target_arch = "wasm32")]
    return crate::platform::thread::spawn_job(name.into(), move || {
        background_thread();
        work()
    });
    #[cfg(not(target_arch = "wasm32"))]
    spawn_service(name, work)
}

/// A background thread that may live as long as the program, waiting for
/// things to do. An error on a page without threads: the caller does without
/// one there.
pub(crate) fn spawn_service<T: Send + 'static>(
    name: impl Into<String>,
    work: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<crate::platform::thread::JoinHandle<T>> {
    crate::platform::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            background_thread();
            work()
        })
}

/// One result being made on a background thread ([`spawn_background`]),
/// picked up later without waiting: [`Job::poll`] each frame, or
/// [`Job::wait`] where waiting is right (a verify run, a loading screen).
///
/// A job whose thread dies without a result (a panic) says so with an
/// error naming the job, never quietly.
pub struct Job<T> {
    name: String,
    result: std::sync::mpsc::Receiver<T>,
}

impl<T> std::fmt::Debug for Job<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job").field("name", &self.name).finish()
    }
}

impl<T: Send + 'static> Job<T> {
    /// Starts `work` on its own background thread named `name`.
    pub fn start(
        name: impl Into<String>,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> std::io::Result<Self> {
        let name = name.into();
        let (tx, result) = std::sync::mpsc::channel();
        spawn_background(name.clone(), move || {
            // (Whoever wanted the result may be gone by now.)
            let _ = tx.send(work());
        })?;
        Ok(Self { name, result })
    }

    /// The job's name (its thread's name).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `None` while the work runs; then its result once. An error when the
    /// thread stopped without one.
    pub fn poll(&self) -> Option<Result<T, String>> {
        use std::sync::mpsc::TryRecvError;
        match self.result.try_recv() {
            Ok(v) => Some(Ok(v)),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err(self.lost())),
        }
    }

    /// Waits for the result.
    pub fn wait(self) -> Result<T, String> {
        // On a page the work may wait for its turn: now.
        #[cfg(target_arch = "wasm32")]
        loop {
            if let Some(result) = self.poll() {
                return result;
            }
            if !crate::platform::thread::run_waiting(Default::default()) {
                return crate::platform::thread::wait(&self.result).ok_or_else(|| self.lost());
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.result.recv().map_err(|_| self.lost())
    }

    fn lost(&self) -> String {
        format!(
            "the background job '{}' stopped without a result",
            self.name
        )
    }
}

/// A thread that did other work before starts anew.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub(crate) fn fresh_thread() {
    IN_FRAME_JOB.with(|f| f.set(false));
    BACKGROUND.with(|b| b.set(false));
}

/// Lower the calling thread's priority, for background workers (world
/// streaming). Frame work then always wins the cores: on a busy machine
/// the OS would otherwise let a streaming job hold a core for a whole time
/// slice (up to ~15 ms on Windows) while the frame waits on it.
pub(crate) fn lower_thread_priority() {
    // Work a background thread shares out stays on it: the frame's own
    // threads are for the frame.
    IN_FRAME_JOB.with(|f| f.set(true));
    BACKGROUND.with(|b| b.set(true));
    #[cfg(windows)]
    // SAFETY: changes only the current thread's scheduling priority.
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    #[cfg(target_os = "linux")]
    // SAFETY: on Linux a thread id names one thread; this sets its nice value.
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 10);
    }
}

/// Values made on the [`background_pool`] the first time they are asked
/// for, one per key: work a frame should not wait for (a model's vertex
/// data, a crowd's baked clips). [`Beside::ready`] says whether the value
/// is there yet; the caller draws without it until it is. In a verify run
/// (and a screenshot run) the value is made at once, so the same program
/// gives the same frames every time.
pub(crate) struct Beside<K, T> {
    slots: crate::fast_map::HashMap<K, BesideSlot<T>>,
}

impl<K, T> std::fmt::Debug for Beside<K, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Beside({} values)", self.slots.len())
    }
}

enum BesideSlot<T> {
    // (In a mutex only so the renderer that holds it stays Sync.)
    Making(std::sync::Mutex<std::sync::mpsc::Receiver<T>>),
    Made(T),
}

impl<K: std::hash::Hash + Eq, T: Send + 'static> Beside<K, T> {
    pub(crate) fn new() -> Self {
        Self {
            slots: crate::fast_map::HashMap::default(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn contains(&self, key: &K) -> bool {
        self.slots.contains_key(key)
    }

    /// Whether the value for `key` is made; the first call starts `make`.
    /// A `make` that panics stops the game with its message (the pool's
    /// panic handler), so a value is never silently missing.
    pub(crate) fn ready(&mut self, key: K, make: impl FnOnce() -> T + Send + 'static) -> bool {
        let at_once = crate::verify::steady_frames() || crate::env::is_set("ENGINE_SCREENSHOT");
        let slot = self.slots.entry(key).or_insert_with(|| {
            if at_once {
                return BesideSlot::Made(make());
            }
            let (tx, rx) = std::sync::mpsc::channel();
            background_pool().spawn(move || {
                // (Whoever asked may be gone by now: then nobody wants it.)
                let _ = tx.send(make());
            });
            BesideSlot::Making(std::sync::Mutex::new(rx))
        });
        Self::poll_slot(slot)
    }

    /// Check existing work without capturing a fresh copy of the input.
    pub(crate) fn poll(&mut self, key: &K) -> bool {
        self.slots.get_mut(key).is_some_and(Self::poll_slot)
    }

    fn poll_slot(slot: &mut BesideSlot<T>) -> bool {
        if let BesideSlot::Making(rx) = slot {
            let got = rx.get_mut().unwrap_or_else(|e| e.into_inner()).try_recv();
            match got {
                Ok(value) => *slot = BesideSlot::Made(value),
                Err(std::sync::mpsc::TryRecvError::Empty) => return false,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    panic!("a value made on a background thread was lost (its maker panicked)")
                }
            }
        }
        true
    }

    /// A made value, left where it is (`None` while it is being made or
    /// unknown).
    pub(crate) fn made(&self, key: &K) -> Option<&T> {
        match self.slots.get(key)? {
            BesideSlot::Made(value) => Some(value),
            BesideSlot::Making(_) => None,
        }
    }

    /// Takes a made value out (`None` while it is being made or unknown).
    pub(crate) fn take(&mut self, key: &K) -> Option<T> {
        if !matches!(self.slots.get(key)?, BesideSlot::Made(_)) {
            return None;
        }
        match self.slots.remove(key)? {
            BesideSlot::Made(value) => Some(value),
            BesideSlot::Making(_) => unreachable!("checked above"),
        }
    }

    /// Forgets the keys `keep` says no (made or still being made).
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&K) -> bool) {
        self.slots.retain(|k, _| keep(k));
    }

    /// Count unwanted jobs against a caller's limit until they finish.
    pub(crate) fn retain_or_pending(&mut self, mut keep: impl FnMut(&K) -> bool) {
        self.slots
            .retain(|k, slot| keep(k) || !Self::poll_slot(slot));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn frame_threads_get_one_hardware_thread_of_every_core() {
        // Six cores of two hardware threads each (0,1 | 2,3 | ...).
        let six: Vec<usize> = (0..6).map(|c| 0b11 << (2 * c)).collect();
        let cores = one_thread_per_core(&six, 0xFFF).expect("six shared cores");
        assert_eq!((cores.mask, cores.count(), cores.of), (0x555, 6, 12));
        // Eight such cores and eight small ones with one thread each.
        let mut mixed: Vec<usize> = (0..8).map(|c| 0b11 << (2 * c)).collect();
        mixed.extend((16..24).map(|bit| 1usize << bit));
        let cores = one_thread_per_core(&mixed, 0xFF_FFFF).expect("mixed cores");
        assert_eq!((cores.mask, cores.count()), (0xFF_5555, 16));
        // Nothing to gain: no core has two hardware threads ...
        let single: Vec<usize> = (0..8).map(|bit| 1usize << bit).collect();
        assert_eq!(one_thread_per_core(&single, 0xFF), None);
        // ... or the process is already kept to one of each.
        assert_eq!(one_thread_per_core(&six, 0x555), None);
        // Too little left: four cores, or a process allowed on three.
        assert_eq!(one_thread_per_core(&six[..4], 0xFF), None);
        assert_eq!(one_thread_per_core(&six, 0x3F), None);
        // A process kept off the first hardware threads uses the second.
        let cores = one_thread_per_core(&six, 0xFFE).expect("six cores");
        assert_eq!(cores.mask, 0x556);
        assert_eq!(cores.mask & !0xFFE, 0, "only allowed processors");
    }

    #[test]
    #[ignore = "full"]
    fn a_value_made_beside_the_frame_arrives_and_is_taken_once() {
        let mut beside: Beside<u32, Vec<u32>> = Beside::new();
        let start = crate::platform::time::Instant::now();
        while !beside.ready(7, || (0..1000).collect()) {
            assert!(start.elapsed().as_secs() < 20, "never made");
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(1));
        }
        // Asking again does not make it again.
        assert!(beside.ready(7, || panic!("made twice")));
        assert_eq!(beside.take(&7).map(|v| v.len()), Some(1000));
        assert!(beside.take(&7).is_none());
        // Forgotten keys are dropped, made or not.
        beside.ready(8, || vec![1]);
        beside.retain(|k| *k != 8);
        assert!(beside.take(&8).is_none());
    }

    use super::*;

    #[test]
    #[ignore = "full"]
    fn a_job_hands_back_its_result_or_says_it_was_lost() {
        let job = Job::start("test sum", || 2 + 2).unwrap();
        assert_eq!(job.wait(), Ok(4));
        let lost = Job::<u32>::start("test lost", || panic!("no result")).unwrap();
        let err = loop {
            if let Some(r) = lost.poll() {
                break r.unwrap_err();
            }
            crate::platform::thread::yield_now();
        };
        assert!(err.contains("test lost"), "{err}");
    }
    use crate::error::EngineError;

    #[test]
    fn a_job_beside_the_frame_borrows_and_runs_on_a_frame_thread() {
        let pool = FramePool::new(2);
        let mut total = 0_u64;
        let main_thread = crate::platform::thread::current().id();
        let (started, wait) = std::sync::mpsc::channel();
        let (other, here) = beside_in(
            &pool,
            || {
                started.send(()).expect("the main half waits");
                total = (1..=100).sum();
                crate::platform::thread::current().id()
            },
            || {
                // The main half is still busy when a frame thread starts.
                wait.recv_timeout(crate::platform::time::Duration::from_secs(5))
                    .expect("a frame thread took the job");
                crate::platform::thread::current().id()
            },
        );
        assert_eq!(total, 5050);
        assert_eq!(here, main_thread, "the main half stays on the caller");
        assert_ne!(other, main_thread, "the job ran on a frame thread");
        // A main half that is done first runs the job itself (no thread at
        // all here).
        let alone = FramePool::new(0);
        assert_eq!(beside_in(&alone, || 2, || 1), (2, 1));
    }

    /// The frame's loops: every item once, results in order, whatever
    /// thread took which part.
    #[test]
    fn frame_work_is_shared_out_once_and_in_order() {
        let pool = FramePool::new(3);
        assert_eq!(pool.threads(), 4);
        let items: Vec<u32> = (0..1000).collect();
        for _ in 0..50 {
            let out = frame_map_in(&pool, &items, |&i| i * 2);
            assert_eq!(out, (0..1000).map(|i| i * 2).collect::<Vec<_>>());
        }
        let hits: Vec<std::sync::atomic::AtomicU32> =
            (0..257).map(|_| Default::default()).collect();
        let states = std::sync::atomic::AtomicU32::new(0);
        frame_each_in(
            &pool,
            hits.len(),
            || states.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            |_, i| {
                hits[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            },
        );
        assert!(hits
            .iter()
            .all(|h| h.load(std::sync::atomic::Ordering::Relaxed) == 1));
        let states = states.into_inner();
        assert!((1..=4).contains(&states), "one state per thread: {states}");
        // Work started inside frame work runs right there, to the end.
        let nested = frame_map_in(&pool, &items[..64], |&i| {
            frame_map_in(&pool, &items[..8], |&k| k + i)
                .iter()
                .sum::<u32>()
        });
        assert_eq!(nested[3], 28 + 8 * 3);
        // By value, and through `&mut`.
        let words: Vec<String> = (0..300).map(|i| i.to_string()).collect();
        let lens = frame_map_vec(words, |w| w.len());
        assert_eq!(lens.iter().sum::<usize>(), 10 + 90 * 2 + 200 * 3);
        let mut grown = vec![1_u64; 300];
        frame_each_mut(&mut grown, || (), |(), i, v| *v += i as u64);
        assert_eq!(grown[299], 300);
        // A background worker keeps its work to itself.
        let background = crate::platform::thread::spawn(move || {
            lower_thread_priority();
            let here = crate::platform::thread::current().id();
            let threads = frame_map_in(&pool, &items, |_| crate::platform::thread::current().id());
            threads.into_iter().all(|t| t == here)
        });
        assert!(background.join().expect("the background thread ran"));
    }

    /// The frame's threads really take part, a panic on any of them reaches
    /// the caller and the pool lives on, and a second caller does not wait
    /// for the first: it works alone.
    #[test]
    #[ignore = "full"]
    fn frame_threads_take_part_pass_panics_on_and_a_second_caller_works_alone() {
        let pool = FramePool::new(3);
        let items: Vec<u32> = (0..64).collect();
        let failed = std::panic::catch_unwind(|| {
            frame_map_in(&pool, &items, |&i| {
                assert!(i != 61, "item failed");
                i
            })
        });
        assert!(failed.is_err());
        let alone = FramePool::new(0);
        let failed =
            std::panic::catch_unwind(|| beside_in(&alone, || -> u8 { panic!("job failed") }, || 1));
        assert!(failed.is_err());
        let failed = std::panic::catch_unwind(|| {
            let (started, wait) = std::sync::mpsc::channel::<()>();
            beside_in(
                &FramePool::new(1),
                move || -> u8 {
                    let _started = started;
                    panic!("job failed")
                },
                // Returns once the job dropped its end, panicking.
                move || {
                    wait.recv_timeout(crate::platform::time::Duration::from_secs(5))
                        .is_err()
                },
            )
        });
        assert!(failed.is_err(), "a frame thread's panic reaches the caller");
        // The pool that saw a panic still shares work out.
        let threads = frame_map_in(&pool, &items, |_| {
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(2));
            crate::platform::thread::current().id()
        });
        let distinct: crate::fast_map::HashSet<_> = threads.into_iter().collect();
        assert!(distinct.len() > 1, "only {} thread worked", distinct.len());
        crate::platform::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..200 {
                        let out = frame_map_in(&pool, &items, |&i| i + 1);
                        assert_eq!(out.iter().sum::<u32>(), 64 * 65 / 2);
                    }
                });
            }
        });
    }

    /// Jobs over many frames run on low-priority threads of their own, so
    /// the frame never waits a time slice behind one (a 30 ms stutter).
    #[test]
    fn background_jobs_run_on_low_priority_threads_of_their_own() {
        let (tx, rx) = std::sync::mpsc::channel();
        background_pool().spawn(move || {
            let name = crate::platform::thread::current().name().map(str::to_owned);
            #[cfg(target_os = "linux")]
            // SAFETY: reads the calling thread's nice value.
            let nice = unsafe {
                let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
                libc::getpriority(libc::PRIO_PROCESS, tid)
            };
            #[cfg(not(target_os = "linux"))]
            let nice = 10;
            tx.send((name, nice, rayon::current_thread_index()))
                .expect("the test waits");
        });
        let (name, nice, index) = rx
            .recv_timeout(crate::platform::time::Duration::from_secs(5))
            .expect("the job ran");
        assert!(name.is_some_and(|n| n.starts_with("engine-background-")));
        assert!(nice >= 10, "nice {nice}");
        assert!(index.is_some());
        // Not rayon's global threads (the name says so above).
    }

    /// The frame waits for its own loops on rayon's global pool: a loading
    /// thread that filled it held one frame for 1.3 s behind Solvane's title.
    #[test]
    fn a_loading_threads_loops_stay_off_the_frames_pool() {
        let names = || {
            let name = |_: &u32| Ok(crate::platform::thread::current().name().map(str::to_owned));
            let names = build_all(&(0..64).collect::<Vec<u32>>(), name).unwrap();
            names.into_iter().flatten().collect::<Vec<String>>()
        };
        let of_loading = |n: &String| n.starts_with("engine-loading");
        let loaded = spawn_background("load", names).unwrap().join().unwrap();
        assert!(loaded.len() == 64 && loaded.iter().all(of_loading));
        assert!(!names().iter().any(of_loading));
    }

    #[test]
    fn keeps_order_and_reports_errors() {
        let items: Vec<u32> = (0..100).collect();
        let out = build_all(&items, |&i| Ok(i * 2)).unwrap();
        assert_eq!(out, (0..100).map(|i| i * 2).collect::<Vec<_>>());
        let failed = build_all(&items, |&i| {
            if i == 57 {
                Err(EngineError::InvalidValue("bad".into()))
            } else {
                Ok(i)
            }
        });
        assert!(failed.is_err());
    }
}
