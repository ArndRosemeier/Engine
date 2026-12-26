//! What a native program and a browser page do differently: threads, time
//! and files, under one name for both.
//!
//! In a native build every name here is the one in `std`, re-exported, so
//! it costs nothing. In a web build (`tools/web.py`, target
//! `wasm32-unknown-unknown`) the same names are a page's own way:
//!
//! - [`time`]: `Instant` and `SystemTime` (those of `std` stop the program
//!   on a page).
//! - [`files`]: the program's files, fetched before it starts, and what it
//!   writes, kept in the browser for the next visit.
//! - `thread`: a page's threads are Web Workers that share the program's
//!   memory ([`THREADS`]). Built without them, background work runs between
//!   frames, a few milliseconds at a time (`parallel::spawn_background`).
//!
//! A program that uses these instead of `std::time` and `std::fs` runs both
//! ways from one source. The engine's own build refuses the `std` names.

pub mod files;
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
mod memory;
#[cfg(target_arch = "wasm32")]
pub(crate) mod speaker;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use std::thread;
#[cfg(target_arch = "wasm32")]
pub(crate) mod thread;
#[cfg(target_arch = "wasm32")]
pub(crate) mod web;

/// Clocks: `std::time` in a native build, the browser's clock on a page.
pub mod time {
    pub use web_time::{Duration, Instant, SystemTime, UNIX_EPOCH};
}

/// Whether this is a web build.
pub const WEB: bool = cfg!(target_arch = "wasm32");

/// Whether there are threads: always in a native build, on a page when it was
/// built with them (`tools/web.py` does unless told otherwise).
pub const THREADS: bool = !WEB || cfg!(target_feature = "atomics");

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[global_allocator]
static MEMORY: memory::Threads = memory::Threads;

/// A line for the developer: standard error in a native build, the browser's
/// console on a page (where `println!` and `eprintln!` go nowhere).
pub fn log(text: impl std::fmt::Display) {
    eprintln!("{text}");
}
