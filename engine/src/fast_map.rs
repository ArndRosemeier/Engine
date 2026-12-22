//! The engine's hash maps and sets: the standard ones with a quick hasher.
//!
//! The engine looks up entities, meshes and grid cells by small numbers,
//! many thousands of times a frame. The standard library's own hasher
//! (SipHash) guards against strangers who choose the keys to slow a server
//! down; nobody does that to a game, and it costs more than the lookup
//! itself. These use the compiler's hasher (`rustc-hash`), a multiplication
//! or two per key. It is not seeded either, so walking a map built the same
//! way gives the same order in every run.
//!
//! Use these for every map and set (`clippy.toml` refuses the standard
//! ones in this workspace). Make an empty one with `HashMap::default()`, a
//! sized one with [`map_with_capacity`] or [`set_with_capacity`]. Where the
//! order matters to anything that is seen or saved, sort or use a
//! `BTreeMap`: an order that repeats is still not a meaningful one.
#![allow(clippy::disallowed_types)] // the one place that names the standard ones

pub use rustc_hash::FxBuildHasher as FastHasher;
pub use std::collections::hash_map::Entry;

/// A hash map with the engine's quick hasher (see the module docs).
pub type HashMap<K, V> = std::collections::HashMap<K, V, FastHasher>;

/// A hash set with the engine's quick hasher (see the module docs).
pub type HashSet<T> = std::collections::HashSet<T, FastHasher>;

/// An empty map with room for `n` entries.
pub fn map_with_capacity<K, V>(n: usize) -> HashMap<K, V> {
    HashMap::with_capacity_and_hasher(n, FastHasher)
}

/// An empty set with room for `n` items.
pub fn set_with_capacity<T>(n: usize) -> HashSet<T> {
    HashSet::with_capacity_and_hasher(n, FastHasher)
}
