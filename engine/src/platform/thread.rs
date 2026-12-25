//! A page's stand-in for `std::thread`. What is waited for right away
//! (`scope`) runs where it is asked for. What can wait ([`later`]) runs
//! between frames ([`run_waiting`]). A thread that lives on is refused, and
//! its callers do without.

pub(crate) use std::thread::Result;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Mutex;
use web_time::{Duration, Instant};

type Work = Box<dyn FnOnce()>;

thread_local! {
    static WAITING: RefCell<VecDeque<Work>> = const { RefCell::new(VecDeque::new()) };
}

/// Runs `work` between two frames, after what already waits.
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

/// The background workers' place: their work waits for its turn.
#[derive(Debug)]
pub(crate) struct Pool;

impl Pool {
    pub(crate) fn spawn(&self, work: impl FnOnce() + Send + 'static) {
        later(work);
    }

    pub(crate) fn install<R>(&self, work: impl FnOnce() -> R) -> R {
        work()
    }

    pub(crate) fn current_num_threads(&self) -> usize {
        1
    }
}

/// Nothing can wait on a page: the frame goes on.
pub(crate) fn sleep(_: Duration) {}

pub(crate) fn available_parallelism() -> io::Result<NonZeroUsize> {
    Ok(NonZeroUsize::MIN)
}

/// One result of work that waits for its turn.
#[derive(Debug)]
pub struct JoinHandle<T> {
    // (In a mutex only so its holder stays Sync, as with a real thread's.)
    result: Mutex<(Receiver<T>, Option<T>)>,
}

impl<T: 'static> JoinHandle<T> {
    /// [`later`], with the result to pick up.
    pub(crate) fn later(work: impl FnOnce() -> T + 'static) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        later(move || {
            // (Whoever wanted the result may be gone by now.)
            let _ = tx.send(work());
        });
        Self {
            result: Mutex::new((rx, None)),
        }
    }
}

impl<T> JoinHandle<T> {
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

    /// The result. Runs what waits until this work has had its turn.
    pub fn join(self) -> Result<T> {
        while !self.is_finished() && run_waiting(Duration::ZERO) {}
        let slot = self.result.into_inner().unwrap_or_else(|e| e.into_inner());
        slot.1
            .ok_or_else(|| Box::new("the work stopped without a result") as Box<_>)
    }
}

/// Refuses: a page has no thread to give.
#[derive(Debug, Default)]
pub(crate) struct Builder;

impl Builder {
    pub(crate) fn new() -> Self {
        Self
    }

    pub(crate) fn name(self, _: String) -> Self {
        self
    }

    pub(crate) fn spawn<T>(self, _: impl FnOnce() -> T) -> io::Result<JoinHandle<T>> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "a page has no threads",
        ))
    }
}

/// `std::thread::scope`, each part run in turn where it is asked for.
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
