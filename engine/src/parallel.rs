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

/// Run `make` for every item on all cores and return the results in the
/// items' order. If any call fails, one of the errors is returned.
pub fn build_all<I, T, F>(items: &[I], make: F) -> EngineResult<Vec<T>>
where
    I: Sync,
    T: Send,
    F: Fn(&I) -> EngineResult<T> + Sync + Send,
{
    items.par_iter().map(make).collect()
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
            .then(std::time::Instant::now);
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

/// Give the calling thread the frame's priority: the main thread and the
/// frame's own threads run one step above normal (Windows), so no thread
/// that loads or builds, in the game or in another program, takes their
/// core for a time slice (15 to 30 ms, a visible hitch) while all cores
/// are busy. `ENGINE_FRAME_PRIORITY=normal` leaves the priority alone.
pub(crate) fn frame_thread_priority() {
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
            let spawned = std::thread::Builder::new()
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
    frame_thread_priority();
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
            .then(|| (std::time::Instant::now(), crate::cpu_trace::thread_cpu_ms()));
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
    let cores = || std::thread::available_parallelism().map_or(4, |n| n.get());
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
pub(crate) fn background_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        rayon::ThreadPoolBuilder::new()
            .num_threads(cores.saturating_sub(2).max(1))
            .thread_name(|i| format!("engine-background-{i}"))
            .start_handler(|_| lower_thread_priority())
            .build()
            .expect("build the background thread pool")
    })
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
pub fn spawn_background<T: Send + 'static>(
    name: impl Into<String>,
    work: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<T>> {
    std::thread::Builder::new()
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
        self.result.recv().map_err(|_| self.lost())
    }

    fn lost(&self) -> String {
        format!(
            "the background job '{}' stopped without a result",
            self.name
        )
    }
}

/// Lower the calling thread's priority, for background workers (world
/// streaming). Frame work then always wins the cores: on a busy machine
/// the OS would otherwise let a streaming job hold a core for a whole time
/// slice (up to ~15 ms on Windows) while the frame waits on it.
pub(crate) fn lower_thread_priority() {
    // Work a background thread shares out stays on it: the frame's own
    // threads are for the frame.
    IN_FRAME_JOB.with(|f| f.set(true));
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
    slots: std::collections::HashMap<K, BesideSlot<T>>,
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
            slots: std::collections::HashMap::new(),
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
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "full"]
    fn a_value_made_beside_the_frame_arrives_and_is_taken_once() {
        let mut beside: Beside<u32, Vec<u32>> = Beside::new();
        let start = std::time::Instant::now();
        while !beside.ready(7, || (0..1000).collect()) {
            assert!(start.elapsed().as_secs() < 20, "never made");
            std::thread::sleep(std::time::Duration::from_millis(1));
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
            std::thread::yield_now();
        };
        assert!(err.contains("test lost"), "{err}");
    }
    use crate::error::EngineError;

    #[test]
    fn a_job_beside_the_frame_borrows_and_runs_on_a_frame_thread() {
        let pool = FramePool::new(2);
        let mut total = 0_u64;
        let main_thread = std::thread::current().id();
        let (started, wait) = std::sync::mpsc::channel();
        let (other, here) = beside_in(
            &pool,
            || {
                started.send(()).expect("the main half waits");
                total = (1..=100).sum();
                std::thread::current().id()
            },
            || {
                // The main half is still busy when a frame thread starts.
                wait.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("a frame thread took the job");
                std::thread::current().id()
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
        let background = std::thread::spawn(move || {
            lower_thread_priority();
            let here = std::thread::current().id();
            let threads = frame_map_in(&pool, &items, |_| std::thread::current().id());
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
                    wait.recv_timeout(std::time::Duration::from_secs(5))
                        .is_err()
                },
            )
        });
        assert!(failed.is_err(), "a frame thread's panic reaches the caller");
        // The pool that saw a panic still shares work out.
        let threads = frame_map_in(&pool, &items, |_| {
            std::thread::sleep(std::time::Duration::from_millis(2));
            std::thread::current().id()
        });
        let distinct: std::collections::HashSet<_> = threads.into_iter().collect();
        assert!(distinct.len() > 1, "only {} thread worked", distinct.len());
        std::thread::scope(|scope| {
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
            let name = std::thread::current().name().map(str::to_owned);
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
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the job ran");
        assert!(name.is_some_and(|n| n.starts_with("engine-background-")));
        assert!(nice >= 10, "nice {nice}");
        assert!(index.is_some());
        // Not rayon's global threads (the name says so above).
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
