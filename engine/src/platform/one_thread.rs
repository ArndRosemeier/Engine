//! A page without shared memory: there is this thread and no other.

pub(crate) use super::here::scope;

use super::{later, JoinHandle};
use std::io;
use std::num::NonZeroUsize;
use std::sync::mpsc::Receiver;
use web_time::Duration;

/// Nothing to get ready.
pub(crate) fn begin() {}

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

pub(crate) fn pool(_: &'static str, _: usize) -> Pool {
    Pool
}

/// Nothing can wait on a page: the frame goes on.
pub(crate) fn sleep(_: Duration) {}

pub(crate) fn available_parallelism() -> io::Result<NonZeroUsize> {
    Ok(NonZeroUsize::MIN)
}

/// Whoever would send it had its turn before.
pub(crate) fn wait<T>(_: &Receiver<T>) -> Option<T> {
    None
}

/// Work that must come to an end: between frames.
pub(crate) fn spawn_job<T: Send + 'static>(
    _: String,
    work: impl FnOnce() -> T + Send + 'static,
) -> io::Result<JoinHandle<T>> {
    Ok(JoinHandle::later(work))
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
