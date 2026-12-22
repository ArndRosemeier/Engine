//! Geometry and placement plans shared by clients, tools and servers.
//! Keep rendering, I/O and mutable world state outside this crate.

pub mod angle;
pub mod ease;
pub mod flat;
pub mod great_tree;
mod real;
pub mod rng;
pub mod srgb;

pub use real::Real;

/// One bit per texture set for rules that select painted ground layers.
pub type GroundLayerMask = u128;

/// Shared palette capacity for ground planners and the renderer.
pub const MAX_GROUND_LAYERS: usize = GroundLayerMask::BITS as usize;
