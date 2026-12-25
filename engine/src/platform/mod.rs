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
//! - `thread`: a page has one thread. Background work runs between frames, a
//!   few milliseconds at a time (`parallel::spawn_background`).
//!
//! A program that uses these instead of `std::time` and `std::fs` runs both
//! ways from one source. The engine's own build refuses the `std` names.

pub mod files;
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

/// A line for the developer: standard error in a native build, the browser's
/// console on a page (where `println!` and `eprintln!` go nowhere).
pub fn log(text: impl std::fmt::Display) {
    eprintln!("{text}");
}
