use alloc::{boxed::Box, vec::Vec};

use crate::lock::{rank, Mutex};

/// A pool of free [`wgpu_hal::CommandEncoder`]s, owned by a `Device`.
///
/// Each encoder in this list is in the "closed" state.
///
/// Since a raw [`CommandEncoder`][ce] is itself a pool for allocating
/// raw [`CommandBuffer`][cb]s, this is a pool of pools.
///
/// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
/// [ce]: hal::CommandEncoder
/// [cb]: hal::Api::CommandBuffer
///
/// Engine patch: the pool lets go of encoders it has not needed for a while
/// (see [`Pool::release`]). A driver keeps the memory an encoder's commands
/// once took for as long as the encoder lives, and every submit that waits
/// for the GPU holds one, so a loading screen's thousands of uploads left
/// gigabytes of RAM with the driver for the rest of the run.
pub(crate) struct CommandAllocator {
    free_encoders: Mutex<Pool<Box<dyn hal::DynCommandEncoder>>>,
}

/// Released encoders after which the pool looks at what it did not need:
/// about a second of play.
const WINDOW: u32 = 1024;

/// How many encoders go for each one that comes back, so that no frame
/// pays for a whole loading screen's.
const FREED_AT_ONCE: usize = 2;

/// Free encoders, the last one released taken first, so the ones at the
/// front are those nobody needs.
struct Pool<T> {
    free: Vec<T>,
    /// The fewest that lay free at any moment of this window.
    idle: usize,
    released: u32,
    /// Encoders at the front still to be let go of.
    surplus: usize,
}

impl<T> Pool<T> {
    const fn new() -> Self {
        Self {
            free: Vec::new(),
            idle: 0,
            released: 0,
            surplus: 0,
        }
    }

    fn acquire(&mut self) -> Option<T> {
        let encoder = self.free.pop();
        self.idle = self.idle.min(self.free.len());
        self.surplus = self.surplus.min(self.free.len());
        encoder
    }

    /// Takes `encoder` back and returns the ones to destroy for it: those
    /// that lay unused through the whole of the last window.
    fn release(&mut self, encoder: T) -> impl Iterator<Item = T> {
        self.free.push(encoder);
        self.released += 1;
        if self.released == WINDOW {
            self.surplus = self.idle;
            self.idle = self.free.len();
            self.released = 0;
        }
        let gone = self.surplus.min(FREED_AT_ONCE);
        self.surplus -= gone;
        self.idle = self.idle.saturating_sub(gone);
        let gone: Vec<T> = self.free.drain(..gone).collect();
        gone.into_iter()
    }
}

impl CommandAllocator {
    pub(crate) fn new() -> Self {
        Self {
            free_encoders: Mutex::new(rank::COMMAND_ALLOCATOR_FREE_ENCODERS, Pool::new()),
        }
    }

    /// Return a fresh [`wgpu_hal::CommandEncoder`] in the "closed" state.
    ///
    /// If we have free encoders in the pool, take one of those. Otherwise,
    /// create a new one on `device`.
    ///
    /// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
    pub(crate) fn acquire_encoder(
        &self,
        device: &dyn hal::DynDevice,
        queue: &dyn hal::DynQueue,
    ) -> Result<Box<dyn hal::DynCommandEncoder>, hal::DeviceError> {
        let mut free_encoders = self.free_encoders.lock();
        match free_encoders.acquire() {
            Some(encoder) => Ok(encoder),
            None => unsafe {
                let hal_desc = hal::CommandEncoderDescriptor { label: None, queue };
                let encoder = device.create_command_encoder(&hal_desc)?;
                live::made();
                Ok(encoder)
            },
        }
    }

    /// Add `encoder` back to the free pool.
    pub(crate) fn release_encoder(&self, encoder: Box<dyn hal::DynCommandEncoder>) {
        // (Destroyed after the lock is let go.)
        let gone = self.free_encoders.lock().release(encoder);
        for encoder in gone {
            drop(encoder);
            live::destroyed();
        }
    }
}

impl Drop for CommandAllocator {
    fn drop(&mut self) {
        // (They go with the pool.)
        for _ in &self.free_encoders.lock().free {
            live::destroyed();
        }
    }
}

/// How many encoders live on every device, now and at most, for
/// `live_report::command_encoders`.
pub(crate) mod live {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static MOST: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn made() {
        let now = LIVE.fetch_add(1, Relaxed) + 1;
        MOST.fetch_max(now, Relaxed);
    }

    pub(super) fn destroyed() {
        LIVE.fetch_sub(1, Relaxed);
    }

    #[cfg(feature = "std")]
    pub(crate) fn counts() -> (usize, usize) {
        (LIVE.load(Relaxed), MOST.load(Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes `n` encoders at once and gives them back, `times` times;
    /// returns how many were made.
    fn frames(pool: &mut Pool<u32>, n: usize, times: usize) -> usize {
        let mut made = 0;
        for _ in 0..times {
            let mut held = Vec::new();
            for _ in 0..n {
                held.push(pool.acquire().unwrap_or_else(|| {
                    made += 1;
                    0
                }));
            }
            for e in held {
                pool.release(e).for_each(drop);
            }
        }
        made
    }

    #[test]
    fn a_loading_screens_encoders_go_and_a_steady_frame_makes_none() {
        let mut pool = Pool::new();
        assert_eq!(frames(&mut pool, 3000, 1), 3000);
        frames(&mut pool, 12, 400);
        assert!(pool.free.len() < 40, "{} kept", pool.free.len());
        assert_eq!(frames(&mut pool, 12, 1000), 0);
        assert!(pool.free.len() >= 12);
    }
}
