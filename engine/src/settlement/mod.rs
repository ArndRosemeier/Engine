//! Settlements: towns, villages and hamlets planned on the land, and the
//! buildings, fixtures and props that fill them.
//!
//! A port of AssetGenerator's `@futuremagic/settlement` (TypeScript), kept
//! pure: planning runs without a window, in workers and tests. The same seed
//! plans the same town every time.

pub mod building;
mod burrow;
pub mod camp;
pub mod clip;
pub mod crescent;
pub mod draw;
pub mod dress;
pub mod farmland;
pub mod fixtures;
#[cfg(test)]
mod flicker_tests;
pub mod fortress;
pub mod geom2;
pub mod ground;
pub mod harbour;
pub mod interior;
pub mod life;
pub mod livestock;
pub mod lots;
pub mod perches;
mod pieces;
pub mod rng;
pub mod signpost;
pub mod solids;
pub mod streets;
pub mod town;
pub mod town_wall;
mod wares;
pub mod wet;
