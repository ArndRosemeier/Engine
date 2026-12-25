//! The threads of a page built with shared memory. Each is a Web Worker
//! with the program's own memory. The page starts them when it is asked to
//! (`tools/web_threads.js`): it never waits, and the engine runs in a worker
//! of its own beside it, so both may wait for each other's work the way a
//! native program does.
//!
//! A worker takes some tens of milliseconds to start, a native thread far
//! less. So one that is done stays for the next piece of work.

pub(crate) use std::thread::sleep;

use super::JoinHandle;
use std::collections::VecDeque;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use wasm_bindgen::prelude::*;

type Work = Box<dyn FnOnce() + Send>;

#[wasm_bindgen]
extern "C" {
    /// `engineThreads.start` of `tools/web_threads.js`: a new worker that
    /// calls [`engine_thread`] with `work`.
    #[wasm_bindgen(js_namespace = engineThreads, js_name = start, catch)]
    fn start_worker(memory: JsValue, work: usize, called: &str) -> Result<(), JsValue>;
}

/// Threads that keep waiting for more work. Any more end with theirs.
const KEPT: usize = 16;

#[derive(Default)]
struct Idle {
    todo: VecDeque<Work>,
    threads: usize,
}

static IDLE: Mutex<Idle> = Mutex::new(Idle {
    todo: VecDeque::new(),
    threads: 0,
});
static TODO: Condvar = Condvar::new();

fn idle() -> std::sync::MutexGuard<'static, Idle> {
    IDLE.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a worker runs: the page's script calls it. Not for programs.
#[doc(hidden)]
#[wasm_bindgen]
pub fn engine_thread(work: usize) {
    // SAFETY: `start` made the address from this very box for this one call.
    let first = unsafe { Box::from_raw(work as *mut Work) };
    first();
    loop {
        let next = {
            let mut idle = idle();
            if idle.threads >= KEPT {
                break;
            }
            idle.threads += 1;
            loop {
                if let Some(work) = idle.todo.pop_front() {
                    idle.threads -= 1;
                    break work;
                }
                idle = TODO.wait(idle).unwrap_or_else(|e| e.into_inner());
            }
        };
        crate::parallel::fresh_thread();
        next();
    }
    super::super::memory::thread_ends();
}

/// Runs `work` on a thread that is free, or on a new one.
fn start(called: &str, work: Work) -> io::Result<()> {
    {
        let mut idle = idle();
        if idle.threads > idle.todo.len() {
            idle.todo.push_back(work);
            TODO.notify_one();
            return Ok(());
        }
    }
    // What only the engine's own thread can ask the page for.
    super::super::web::begin();
    super::super::files::begin();
    let work = Box::into_raw(Box::new(work));
    start_worker(wasm_bindgen::memory(), work as usize, called).map_err(|e| {
        // SAFETY: no worker was started that could take it.
        drop(unsafe { Box::from_raw(work) });
        io::Error::other(format!("no worker '{called}': {e:?}"))
    })
}

/// Rayon's own threads. (It would start `std`'s, and there are none.) Before
/// anything loops over all cores, once.
pub(crate) fn begin() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(start_rayon);
}

fn start_rayon() {
    let threads = available_parallelism().map_or(1, |n| n.get());
    let made = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .spawn_handler(|t| start(&format!("engine-rayon-{}", t.index()), Box::new(|| t.run())))
        .build_global();
    if let Err(e) = made {
        eprintln!("[engine] rayon's loops run on one core ({e}): one ran before `World::new` or `Engine::run`");
    }
}

pub(crate) use rayon::ThreadPool as Pool;

pub(crate) fn pool(name: &'static str, threads: usize) -> Pool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .start_handler(|_| crate::parallel::background_thread())
        .spawn_handler(|t| start(&format!("{name}-{}", t.index()), Box::new(|| t.run())))
        .build()
        .expect("build a pool of background threads")
}

/// The processor's threads, as far as the browser tells.
pub(crate) fn available_parallelism() -> io::Result<NonZeroUsize> {
    static CORES: OnceLock<NonZeroUsize> = OnceLock::new();
    Ok(*CORES.get_or_init(|| {
        let told = js_sys::Reflect::get(&js_sys::global(), &"navigator".into())
            .and_then(|n| js_sys::Reflect::get(&n, &"hardwareConcurrency".into()));
        let told = told.ok().and_then(|n| n.as_f64()).unwrap_or(4.0);
        NonZeroUsize::new(told as usize).unwrap_or(NonZeroUsize::MIN)
    }))
}

pub(crate) fn wait<T>(result: &Receiver<T>) -> Option<T> {
    result.recv().ok()
}

/// A thread for work that comes to an end.
pub(crate) fn spawn_job<T: Send + 'static>(
    name: String,
    work: impl FnOnce() -> T + Send + 'static,
) -> io::Result<JoinHandle<T>> {
    Builder::new().name(name).spawn(work)
}

/// `std::thread::Builder`.
#[derive(Debug, Default)]
pub(crate) struct Builder {
    name: Option<String>,
}

impl Builder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn name(self, name: String) -> Self {
        Self { name: Some(name) }
    }

    pub(crate) fn spawn<T: Send + 'static>(
        self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> io::Result<JoinHandle<T>> {
        let (handle, work) = JoinHandle::of(work);
        start(
            self.name.as_deref().unwrap_or("engine-thread"),
            Box::new(work),
        )?;
        Ok(handle)
    }
}

/// `std::thread::scope`.
pub(crate) fn scope<'env, R>(work: impl for<'s> FnOnce(&'s Scope<'s, 'env>) -> R) -> R {
    let scope = Scope {
        open: Arc::default(),
        _scope: PhantomData,
        _env: PhantomData,
    };
    // (A panic stops the whole program on a page: nothing unwinds past
    // this wait.)
    let result = work(&scope);
    let mut open = scope.open.0.lock().unwrap_or_else(|e| e.into_inner());
    while *open > 0 {
        open = scope.open.1.wait(open).unwrap_or_else(|e| e.into_inner());
    }
    result
}

#[derive(Debug)]
pub(crate) struct Scope<'scope, 'env: 'scope> {
    /// Threads still at work, and the call when one is done.
    open: Arc<(Mutex<usize>, Condvar)>,
    _scope: PhantomData<&'scope mut &'scope ()>,
    _env: PhantomData<&'env mut &'env ()>,
}

impl<'scope> Scope<'scope, '_> {
    pub(crate) fn spawn<T: Send + 'scope>(
        &'scope self,
        work: impl FnOnce() -> T + Send + 'scope,
    ) -> ScopedJoinHandle<'scope, T> {
        let (handle, work) = JoinHandle::of(work);
        let open = self.open.clone();
        *open.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        let work: Box<dyn FnOnce() + Send + 'scope> = Box::new(move || {
            work();
            *open.0.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
            open.1.notify_all();
        });
        // SAFETY: only the lifetime changes. `scope` returns when `open` is
        // back at zero, which this work brings about as its last act, after
        // everything it borrowed is let go of.
        let work = unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'scope>, Work>(work) };
        start("engine-scope", work).expect("start a thread");
        ScopedJoinHandle(handle, PhantomData)
    }
}

#[derive(Debug)]
pub(crate) struct ScopedJoinHandle<'scope, T>(JoinHandle<T>, PhantomData<&'scope ()>);

impl<T> ScopedJoinHandle<'_, T> {
    pub(crate) fn join(self) -> super::Result<T> {
        self.0.join()
    }
}
