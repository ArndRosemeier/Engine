//! Not in the original wgpu: a JavaScript object that may be named from every
//! thread and used on one.
//!
//! In a page with threads (`target_feature = "atomics"`) each thread has its
//! own JavaScript world. A handle such as `GpuBuffer` is a number in the table
//! of the thread that made it: on another thread the same number is another
//! object. The original leaves every wgpu type without `Send` and `Sync`
//! there, so not even a struct with a buffer in it can be read by a second
//! thread. `Held` lets it cross and checks the thread where the object itself
//! is used: a use elsewhere is a panic with a clear message, never another
//! object. One that is dropped elsewhere is kept until its own thread comes by
//! ([`free_returned`]).
//!
//! Without threads it is the object alone, at no cost.

#[cfg(not(target_feature = "atomics"))]
mod imp {
    #[derive(Debug)]
    #[repr(transparent)]
    pub struct Held<T>(T);

    impl<T> Held<T> {
        pub fn new(value: T) -> Self {
            Self(value)
        }
    }

    impl<T> core::ops::Deref for Held<T> {
        type Target = T;
        fn deref(&self) -> &T {
            &self.0
        }
    }

    impl<T> core::ops::DerefMut for Held<T> {
        fn deref_mut(&mut self) -> &mut T {
            &mut self.0
        }
    }

    pub fn free_returned() {}
}

#[cfg(target_feature = "atomics")]
mod imp {
    extern crate std;

    use alloc::{boxed::Box, vec::Vec};
    use core::{any::Any, mem::ManuallyDrop};
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            Mutex,
        },
        thread_local,
    };

    /// The calling thread, as the address of something it alone has.
    fn here() -> usize {
        thread_local!(static MARK: u8 = const { 0 });
        MARK.with(|m| core::ptr::from_ref(m) as usize)
    }

    pub struct Held<T: 'static> {
        value: ManuallyDrop<T>,
        thread: usize,
    }

    // SAFETY: the value is reached only through `value` and `drop`, and both
    // look at the thread first.
    unsafe impl<T> Send for Held<T> {}
    // SAFETY: as above.
    unsafe impl<T> Sync for Held<T> {}

    impl<T> Held<T> {
        pub fn new(value: T) -> Self {
            Self {
                value: ManuallyDrop::new(value),
                thread: here(),
            }
        }

        #[track_caller]
        fn check(&self) {
            assert!(
                self.thread == here(),
                "a graphics object ({}) was used on another thread than the one that made it: \
                 in a browser all graphics calls belong to one thread",
                core::any::type_name::<T>()
            );
        }
    }

    impl<T> core::fmt::Debug for Held<T> {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str(core::any::type_name::<T>())
        }
    }

    impl<T> core::ops::Deref for Held<T> {
        type Target = T;
        #[track_caller]
        fn deref(&self) -> &T {
            self.check();
            &self.value
        }
    }

    impl<T> core::ops::DerefMut for Held<T> {
        #[track_caller]
        fn deref_mut(&mut self) -> &mut T {
            self.check();
            &mut self.value
        }
    }

    impl<T> Drop for Held<T> {
        fn drop(&mut self) {
            // SAFETY: taken once, here.
            let value = unsafe { ManuallyDrop::take(&mut self.value) };
            if self.thread == here() {
                drop(value);
                return;
            }
            RETURNED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Returned(self.thread, Box::new(value)));
            ANY_RETURNED.store(true, Ordering::Release);
        }
    }

    /// An object on its way back to the thread it belongs to.
    struct Returned(
        usize,
        #[expect(dead_code, reason = "held to be dropped")] Box<dyn Any>,
    );
    // SAFETY: only dropped, and that on its own thread.
    unsafe impl Send for Returned {}

    static RETURNED: Mutex<Vec<Returned>> = Mutex::new(Vec::new());
    static ANY_RETURNED: AtomicBool = AtomicBool::new(false);

    /// Drops what other threads let go of and this one made.
    pub fn free_returned() {
        if !ANY_RETURNED.swap(false, Ordering::Acquire) {
            return;
        }
        let mine: Vec<Returned> = {
            let mut all = RETURNED.lock().unwrap_or_else(|e| e.into_inner());
            let (mine, others) = all.drain(..).partition(|r| r.0 == here());
            *all = others;
            if !all.is_empty() {
                ANY_RETURNED.store(true, Ordering::Release);
            }
            mine
        };
        drop(mine);
    }
}

pub use imp::{free_returned, Held};
