//! A page's `std::thread`.
//!
//! A page has one thread, unless it was built with shared memory
//! (`tools/web.py`, `target_feature = "atomics"`): then its threads are
//! `workers`. In both, what belongs to the graphics card stays on the
//! engine's own thread: what can wait ([`later`]) runs between frames
//! ([`run_waiting`]), what is waited for right away ([`here`]) runs where it
//! is asked for.
//!
//! With one thread all background work goes these two ways. A thread that
//! lives on is refused then, and its callers do without.

#[cfg(target_feature = "atomics")]
#[path = "workers.rs"]
mod kind;
#[cfg(not(target_feature = "atomics"))]
#[path = "one_thread.rs"]
mod kind;

pub(crate) use kind::*;

pub(crate) use std::thread::Result;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Mutex;
use web_time::{Duration, Instant};

thread_local! {
    static WAITING: RefCell<VecDeque<Box<dyn FnOnce()>>> = const { RefCell::new(VecDeque::new()) };
}

/// Runs `work` on this thread between two frames, after what already waits.
pub(crate) fn later(work: impl FnOnce() + 'static) {
    WAITING.with(|w| w.borrow_mut().push_back(Box::new(work)));
}

/// Runs waiting work until `budget` is spent, one piece at least. False when
/// nothing waited.
pub(crate) fn run_waiting(budget: Duration) -> bool {
    let began = Instant::now();
    let mut ran = false;
    // (Taken out first: work may ask for more work.)
    while let Some(work) = WAITING.with(|w| w.borrow_mut().pop_front()) {
        work();
        ran = true;
        if began.elapsed() >= budget {
            break;
        }
    }
    ran
}

/// One result of work that is done elsewhere, or waits for its turn here.
#[derive(Debug)]
pub struct JoinHandle<T> {
    // (In a mutex only so its holder stays Sync, as with a real thread's.)
    result: Mutex<(Receiver<T>, Option<T>)>,
}

impl<T: 'static> JoinHandle<T> {
    /// [`later`], with the result to pick up.
    pub(crate) fn later(work: impl FnOnce() -> T + 'static) -> Self {
        let (handle, work) = Self::of(work);
        later(work);
        handle
    }
}

impl<T> JoinHandle<T> {
    /// The handle of `work`, and the work to be run somewhere.
    fn of(work: impl FnOnce() -> T) -> (Self, impl FnOnce()) {
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = Self {
            result: Mutex::new((rx, None)),
        };
        // (Whoever wanted the result may be gone by then.)
        (handle, move || drop(tx.send(work())))
    }

    /// Whether the work has run.
    pub fn is_finished(&self) -> bool {
        let mut slot = self.result.lock().unwrap_or_else(|e| e.into_inner());
        if slot.1.is_none() {
            slot.1 = match slot.0.try_recv() {
                Ok(v) => Some(v),
                Err(TryRecvError::Empty) => return false,
                Err(TryRecvError::Disconnected) => return true,
            };
        }
        true
    }

    /// The result, waited for. What waits for its turn on this thread runs
    /// first: the work may be there.
    pub fn join(self) -> Result<T> {
        while !self.is_finished() && run_waiting(Duration::ZERO) {}
        let (rx, there) = self.result.into_inner().unwrap_or_else(|e| e.into_inner());
        there
            .or_else(|| wait(&rx))
            .ok_or_else(|| Box::new("the work stopped without a result") as Box<_>)
    }
}

/// `std::thread::scope`, each part run in turn where it is asked for.
pub(crate) mod here {
    use super::Result;
    use std::marker::PhantomData;

    pub(crate) fn scope<R>(work: impl FnOnce(&Scope<'_>) -> R) -> R {
        work(&Scope(PhantomData))
    }

    #[derive(Debug)]
    pub(crate) struct Scope<'a>(PhantomData<&'a ()>);

    impl Scope<'_> {
        pub(crate) fn spawn<T>(&self, work: impl FnOnce() -> T) -> ScopedJoinHandle<'_, T> {
            ScopedJoinHandle(work(), PhantomData)
        }
    }

    #[derive(Debug)]
    pub(crate) struct ScopedJoinHandle<'a, T>(T, PhantomData<&'a ()>);

    impl<T> ScopedJoinHandle<'_, T> {
        pub(crate) fn join(self) -> Result<T> {
            Ok(self.0)
        }
    }
}
