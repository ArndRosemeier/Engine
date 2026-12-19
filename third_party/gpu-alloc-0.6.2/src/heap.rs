/// Engine patch: device memory held by every allocator in the process
/// (dedicated objects and the chunks blocks are cut from), see
/// [`device_memory_held`].
static HELD: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Engine patch: bytes of device memory all allocators hold now. Less what
/// the buffers and textures in it take, it is the room lost in chunks.
pub fn device_memory_held() -> u64 {
    HELD.load(core::sync::atomic::Ordering::Relaxed)
}

#[derive(Debug)]
pub(crate) struct Heap {
    size: u64,
    used: u64,
    allocated: u128,
    deallocated: u128,
}

impl Heap {
    pub(crate) fn new(size: u64) -> Self {
        Heap {
            size,
            used: 0,
            allocated: 0,
            deallocated: 0,
        }
    }

    pub(crate) fn size(&mut self) -> u64 {
        self.size
    }

    pub(crate) fn alloc(&mut self, size: u64) {
        HELD.fetch_add(size, core::sync::atomic::Ordering::Relaxed);
        self.used += size;
        self.allocated += u128::from(size);
    }

    pub(crate) fn dealloc(&mut self, size: u64) {
        HELD.fetch_sub(size, core::sync::atomic::Ordering::Relaxed);
        self.used -= size;
        self.deallocated += u128::from(size);
    }
}
