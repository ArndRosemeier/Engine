//! C++'s `new` and `delete` on Rust's memory: a page has no C++ library.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};

/// Room before each block for its size, which `delete` is not told.
const HEAD: usize = 16;

fn layout(size: usize) -> Layout {
    Layout::from_size_align(size + HEAD, HEAD).expect("a block that fits in memory")
}

#[unsafe(no_mangle)]
extern "C" fn _Znwm(size: usize) -> *mut u8 {
    let layout = layout(size);
    // SAFETY: the layout is never empty, and the head is inside the block.
    unsafe {
        let block = alloc(layout);
        if block.is_null() {
            handle_alloc_error(layout);
        }
        block.cast::<usize>().write(size);
        block.add(HEAD)
    }
}

/// # Safety
/// `at` is null or came from [`_Znwm`] and is given back once.
#[unsafe(no_mangle)]
unsafe extern "C" fn _ZdlPv(at: *mut u8) {
    if at.is_null() {
        return;
    }
    // SAFETY: see above; the head holds the size it was made with.
    unsafe {
        let block = at.sub(HEAD);
        let size = block.cast::<usize>().read();
        dealloc(block, layout(size));
    }
}
