//! Memory for a page with threads.
//!
//! The one `std` has there serves one thread at a time and lets the others
//! spin, so many threads that build a world mostly wait for each other. Here
//! every thread keeps a few free blocks of each small size for itself and
//! goes to the shared store for a batch of them now and then. Large blocks
//! come from `std` as before, with a lock that sleeps.
//!
//! What was cut into small blocks once stays small blocks, for any thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr::null_mut;
use std::sync::{Mutex, MutexGuard};

/// The program's memory: see the module.
pub(crate) struct Threads;

/// Block sizes: four to each doubling, all a multiple of 16.
const SIZES: [usize; 40] = {
    let mut sizes = [0; 40];
    let mut i = 0;
    while i < 4 {
        sizes[i] = 16 * (i + 1);
        i += 1;
    }
    while i < sizes.len() {
        sizes[i] = (64 << ((i - 4) / 4)) / 4 * (5 + (i - 4) % 4);
        i += 1;
    }
    sizes
};
const LARGEST: usize = SIZES[SIZES.len() - 1];
/// What is taken from `std` at a time and cut up.
const SPAN: usize = 64 * 1024;
const ALIGN: usize = 16;

/// The place in [`SIZES`] for a layout, `None` when it is a large one.
fn class(layout: &Layout) -> Option<usize> {
    let size = layout.size();
    if size > LARGEST || layout.align() > ALIGN {
        return None;
    }
    if size <= 64 {
        return Some(size.saturating_sub(1) / 16);
    }
    // 64 < size: which doubling, and which quarter of it.
    let doubling = (size - 1).ilog2() as usize;
    let quarter = (size - 1 - (1 << doubling)) >> (doubling - 2);
    Some(4 + (doubling - 6) * 4 + quarter)
}

/// Blocks that move between a thread and the store at a time.
fn batch(class: usize) -> usize {
    (16 * 1024 / SIZES[class]).clamp(2, 64)
}

/// Free blocks, each holding the address of the next.
#[derive(Clone, Copy)]
struct Chain {
    first: *mut u8,
    blocks: usize,
}

impl Chain {
    const NONE: Self = Self {
        first: null_mut(),
        blocks: 0,
    };

    /// # Safety
    /// `block` is free, at least 16 bytes long and in no chain.
    unsafe fn push(&mut self, block: *mut u8) {
        block.cast::<*mut u8>().write(self.first);
        self.first = block;
        self.blocks += 1;
    }

    fn pop(&mut self) -> Option<*mut u8> {
        if self.first.is_null() {
            return None;
        }
        let block = self.first;
        // SAFETY: `push` wrote the next address there, and nobody writes to
        // a block in a chain.
        self.first = unsafe { block.cast::<*mut u8>().read() };
        self.blocks -= 1;
        Some(block)
    }
}

/// The free blocks of one size that no thread keeps, and the rest of the
/// span that is being cut up.
struct Store {
    free: Chain,
    rest: *mut u8,
    left: usize,
}
// SAFETY: free memory, used behind the lock alone.
unsafe impl Send for Store {}

static STORES: [Mutex<Store>; SIZES.len()] = [const {
    Mutex::new(Store {
        free: Chain::NONE,
        rest: null_mut(),
        left: 0,
    })
}; SIZES.len()];
static LARGE: Mutex<()> = Mutex::new(());

thread_local! {
    static OWN: [Cell<Chain>; SIZES.len()] = const { [const { Cell::new(Chain::NONE) }; SIZES.len()] };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A batch of free blocks from the store, `NONE` when memory has run out.
fn fetch(class: usize) -> Chain {
    let mut store = lock(&STORES[class]);
    let mut got = Chain::NONE;
    while got.blocks < batch(class) {
        let block = store.free.pop().unwrap_or_else(|| {
            if store.left < SIZES[class] {
                let _one = lock(&LARGE);
                // SAFETY: the layout has a size, and a valid alignment.
                store.rest =
                    unsafe { System.alloc(Layout::from_size_align_unchecked(SPAN, ALIGN)) };
                store.left = if store.rest.is_null() { 0 } else { SPAN };
            }
            if store.left < SIZES[class] {
                return null_mut();
            }
            let block = store.rest;
            store.left -= SIZES[class];
            // SAFETY: inside the span, or its end.
            store.rest = unsafe { block.add(SIZES[class]) };
            block
        });
        if block.is_null() {
            break;
        }
        // SAFETY: a free block that just left the store.
        unsafe { got.push(block) };
    }
    got
}

/// Gives `blocks` of a thread's own back to the store.
fn give(class: usize, own: &mut Chain, blocks: usize) {
    let mut store = lock(&STORES[class]);
    for _ in 0..blocks {
        let Some(block) = own.pop() else { break };
        // SAFETY: a free block that just left its chain.
        unsafe { store.free.push(block) };
    }
}

/// Gives back what the calling thread keeps, before it ends.
pub(crate) fn thread_ends() {
    OWN.with(|own| {
        for (class, chain) in own.iter().enumerate() {
            let mut all = chain.replace(Chain::NONE);
            let blocks = all.blocks;
            give(class, &mut all, blocks);
        }
    });
}

// SAFETY: a block goes to one caller at a time: it is in one chain, or in
// use. Its size and alignment are those of its class, which `alloc` and
// `dealloc` both read from the layout.
unsafe impl GlobalAlloc for Threads {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(class) = class(&layout) else {
            let _one = lock(&LARGE);
            return System.alloc(layout);
        };
        OWN.with(|own| {
            let mut chain = own[class].get();
            if chain.first.is_null() {
                chain = fetch(class);
            }
            let block = chain.pop().unwrap_or(null_mut());
            own[class].set(chain);
            block
        })
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        let Some(class) = class(&layout) else {
            let _one = lock(&LARGE);
            return System.dealloc(block, layout);
        };
        OWN.with(|own| {
            let mut chain = own[class].get();
            chain.push(block);
            if chain.blocks > 2 * batch(class) {
                give(class, &mut chain, batch(class));
            }
            own[class].set(chain);
        });
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if class(&layout).is_none() {
            let _one = lock(&LARGE);
            return System.alloc_zeroed(layout);
        }
        let block = self.alloc(layout);
        if !block.is_null() {
            block.write_bytes(0, layout.size());
        }
        block
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let new = Layout::from_size_align_unchecked(size, layout.align());
        match (class(&layout), class(&new)) {
            (None, None) => {
                let _one = lock(&LARGE);
                System.realloc(block, layout, size)
            }
            (Some(a), Some(b)) if a == b => block,
            _ => {
                let moved = self.alloc(new);
                if !moved.is_null() {
                    moved.copy_from_nonoverlapping(block, layout.size().min(size));
                    self.dealloc(block, layout);
                }
                moved
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, 8).unwrap()
    }

    #[test]
    fn a_block_is_as_large_as_asked_and_not_much_larger() {
        assert!(SIZES.windows(2).all(|w| w[0] < w[1]), "{SIZES:?}");
        assert!(SIZES.iter().all(|s| s % ALIGN == 0), "{SIZES:?}");
        for size in 1..=LARGEST {
            let c = class(&layout(size)).unwrap();
            assert!(
                SIZES[c] >= size && (c == 0 || SIZES[c - 1] < size),
                "{size}"
            );
        }
        assert_eq!(class(&layout(LARGEST + 1)), None);
        assert_eq!(class(&Layout::from_size_align(64, 64).unwrap()), None);
    }

    /// Threads that hand blocks to each other never get one that is in use.
    #[test]
    fn a_block_has_one_owner() {
        let fill = |i: usize, size: usize| (i.wrapping_mul(31) ^ size) as u8;
        let (tx, rx) = std::sync::mpsc::channel::<(usize, usize, usize)>();
        let rx = Mutex::new(rx);
        std::thread::scope(|s| {
            for t in 0..4 {
                let (tx, rx) = (tx.clone(), &rx);
                s.spawn(move || {
                    for i in 0..5000usize {
                        let size = 1 + (i * 7919 + t * 104_729) % (LARGEST * 5 / 4);
                        // SAFETY: each block is used within its size and
                        // freed once, by whoever takes it from the channel.
                        unsafe {
                            let mut block = Threads.alloc(layout(size));
                            assert_eq!(block as usize % 8, 0);
                            block.write_bytes(fill(i, size), size);
                            let mut now = size;
                            if i % 3 == 0 {
                                now = size / 2 + 1;
                                block = Threads.realloc(block, layout(size), now);
                            }
                            tx.send((block as usize, now, fill(i, size) as usize))
                                .unwrap();
                            let (block, size, with) = lock(rx).recv().unwrap();
                            let bytes = std::slice::from_raw_parts(block as *const u8, size);
                            assert!(bytes.iter().all(|b| *b as usize == with));
                            Threads.dealloc(block as *mut u8, layout(size));
                        }
                    }
                    thread_ends();
                });
            }
        });
    }
}
