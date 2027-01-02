//! The long lists that describe a water's cells to the card: which cells meet
//! at a corner, who is linked with whom, where the sea begins. A window of
//! 384 m has 150 thousand cells, and its lists take tens of milliseconds to
//! make, so the thread that makes the window makes them too
//! ([`Water::prepare_tables`]). Each list says which state of the water it was
//! made from: a water that changed since makes its lists anew.

use super::gpu_sim::{boundary_lists, GpuBoundary, GpuLinkData, TileLayout};
use super::sim::Water;
use std::sync::Arc;

/// What follows from the cells and their links.
pub(crate) struct Topology {
    rev: u64,
    /// See [`Water::render_corners`].
    pub corners: Vec<[u32; 16]>,
    /// See [`Water::render_edge_cells`].
    pub edge_cells: Vec<u32>,
    pub layout: TileLayout,
    /// Links by cell, column starts, link groups and the tile of each cell.
    pub adjacency: Vec<u32>,
    pub links: Vec<GpuLinkData>,
}

/// What follows from the sea and the open edges, too.
pub(crate) struct Shore {
    rev: (u64, u64),
    /// Per column the cell that holds the sea, where waves break.
    pub sea_cells: Vec<u32>,
    pub boundary: Vec<GpuBoundary>,
    pub statics: Vec<[f32; 4]>,
}

#[derive(Clone, Default)]
pub(crate) struct Tables {
    topology: Option<Arc<Topology>>,
    shore: Option<Arc<Shore>>,
}

impl Water {
    /// Make the lists for the card now, on this thread.
    pub(crate) fn prepare_tables(&mut self) {
        self.tables = Tables {
            topology: Some(self.topology_tables()),
            shore: Some(self.shore_tables()),
        };
    }

    /// The lists made before, or new ones if the cells changed since.
    pub(crate) fn topology_tables(&self) -> Arc<Topology> {
        if let Some(t) = (self.tables.topology.as_ref()).filter(|t| t.rev == self.topology_rev) {
            return t.clone();
        }
        let layout = TileLayout::new(self);
        Arc::new(Topology {
            rev: self.topology_rev,
            corners: self.render_corners(),
            edge_cells: self.render_edge_cells(),
            adjacency: layout.adjacency(self),
            links: GpuLinkData::of(self),
            layout,
        })
    }

    /// The lists made before, or new ones if the cells or the sea changed.
    pub(crate) fn shore_tables(&self) -> Arc<Shore> {
        let rev = (self.topology_rev, self.boundary_rev);
        if let Some(s) = (self.tables.shore.as_ref()).filter(|s| s.rev == rev) {
            return s.clone();
        }
        let (boundary, statics) = boundary_lists(self);
        Arc::new(Shore {
            rev,
            sea_cells: match (self.sea(), &self.surf) {
                (Some(sea), Some(_)) => super::surf::sea_cells(self, sea.level),
                _ => Vec::new(),
            },
            boundary,
            statics,
        })
    }
}
