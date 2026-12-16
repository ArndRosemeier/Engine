//! Procedural spans and ribs in local metres. Build and prepare on a worker.
//! The caller decides which pieces are structural and which are ornament.

mod sweep;
mod walkway;

pub use sweep::{sweep, Section};
pub use walkway::Walkway;

use crate::{ground_probe::GroundMesh, PreparedMesh};

/// An immutable floor query for a prepared structural mesh. Uses the same
/// triangle index as foot placement, before the mesh needs to be spawned.
/// Index the deck separately from any decorative rails, caps or lamps.
#[derive(Debug)]
pub struct FloorIndex(GroundMesh);

impl FloorIndex {
    /// Returns None for meshes without upward faces. No physics world required.
    pub fn new(mesh: &PreparedMesh) -> Option<Self> {
        GroundMesh::build(&mesh.built).map(Self)
    }

    /// Highest upward face inside the inclusive local height window. Use a
    /// small window around the feet to stay on the same level at crossings.
    /// This is a geometric query. Navigation still decides slope and clearance.
    pub fn height_at(&self, x: f32, z: f32, low: f32, high: f32) -> Option<f32> {
        self.0.height_at(x, z, low, high)
    }
}

fn invalid(message: &str) -> crate::EngineError {
    crate::EngineError::InvalidValue(message.into())
}

#[cfg(test)]
mod tests;
