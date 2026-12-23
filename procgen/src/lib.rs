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

/// How many texture sets the ground can be painted with: the paint's weights
/// and the scatter rules' masks hold this many.
pub const MAX_GROUND_LAYERS: usize = GroundLayerMask::BITS as usize;

/// How many texture sets the ground can hold in all. Those past
/// [`MAX_GROUND_LAYERS`] are never painted on the land: they line caves and
/// dungeons, each place its own box. (The renderer's table of them has to fit
/// a 64 KiB uniform.)
pub const MAX_GROUND_SETS: usize = 224;
