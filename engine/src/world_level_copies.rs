//! The copies in RAM that LOD levels leave the card for and come back from
//! (see `world_lod_residency.rs`).
//!
//! With [`super::CpuMeshes::Release`] a level's mesh is stored small
//! ([`StoredMesh`], packed on a background thread) for as long as the level
//! lives; with `Keep` the mesh as built moves here while it is parked and
//! back into its entity after.

use super::{EntityId, World};
use crate::fast_map::{HashMap, HashSet};
use crate::ground_probe::GroundMesh;
use crate::mesh::BuiltMesh;
use crate::render::gpu_mesh::PackedMesh;
use crate::render::stored_mesh::StoredMesh;
use glam::Vec3;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Meshes being stored at one time: each holds its mesh twice meanwhile.
const STORING_AT_ONCE: usize = 24;

#[derive(Clone, Debug)]
pub(crate) enum LevelCopy {
    Whole(Arc<BuiltMesh>),
    Stored(Arc<StoredMesh>),
}

impl LevelCopy {
    pub(crate) fn vertex_count(&self) -> usize {
        match self {
            Self::Whole(m) => m.vertex_count(),
            Self::Stored(m) => m.vertex_count(),
        }
    }

    pub(crate) fn index_count(&self) -> usize {
        match self {
            Self::Whole(m) => m.index_count(),
            Self::Stored(m) => m.index_count(),
        }
    }

    /// Ready for the card (slow: call it off the main thread).
    pub(crate) fn packed(&self) -> PackedMesh {
        match self {
            Self::Whole(m) => PackedMesh::new(m),
            Self::Stored(m) => m.unpack(),
        }
    }

    pub(crate) fn ground(&self) -> Option<GroundMesh> {
        match self {
            Self::Whole(m) => GroundMesh::build(m),
            Self::Stored(m) => m.ground(),
        }
    }

    /// Centre and radius of the sphere round it (radius -1: empty).
    pub(crate) fn sphere(&self) -> (Vec3, f32) {
        match self {
            Self::Whole(m) => super::world_ground::sphere(m),
            Self::Stored(m) => m.bounds().map_or((Vec3::ZERO, -1.0), |b| {
                ((b.min + b.max) * 0.5, (b.max - b.min).length() * 0.5)
            }),
        }
    }
}

/// Mutate only via its methods: a parked level always has a copy.
#[derive(Debug)]
pub(crate) struct LevelCopies {
    copies: HashMap<EntityId, LevelCopy>,
    parked: HashSet<EntityId>,
    /// Released levels whose copy is still whole, the first first.
    to_store: BTreeSet<EntityId>,
    /// Those of them being packed now.
    on_the_way: Vec<EntityId>,
    storing: crate::parallel::Beside<EntityId, Option<StoredMesh>>,
}

impl LevelCopies {
    pub(crate) fn new() -> Self {
        Self {
            copies: HashMap::default(),
            parked: HashSet::default(),
            to_store: BTreeSet::new(),
            on_the_way: Vec::new(),
            storing: crate::parallel::Beside::new(),
        }
    }

    pub(crate) fn get(&self, id: EntityId) -> Option<&LevelCopy> {
        self.copies.get(&id)
    }

    pub(crate) fn is_parked(&self, id: EntityId) -> bool {
        self.parked.contains(&id)
    }

    /// Levels parked now, and their vertices.
    pub(crate) fn parked(&self) -> (usize, usize) {
        let vertices = |id| self.copies.get(id).map_or(0, LevelCopy::vertex_count);
        (self.parked.len(), self.parked.iter().map(vertices).sum())
    }

    /// Takes in a level's mesh. `small`: its entity let go of it for good,
    /// so it is stored small in the background.
    pub(crate) fn insert(&mut self, id: EntityId, mesh: BuiltMesh, small: bool) {
        self.copies.insert(id, LevelCopy::Whole(Arc::new(mesh)));
        if small {
            self.to_store.insert(id);
        }
    }

    pub(crate) fn park(&mut self, id: EntityId) {
        debug_assert!(self.copies.contains_key(&id));
        self.parked.insert(id);
    }

    pub(crate) fn unpark(&mut self, id: EntityId) {
        self.parked.remove(&id);
    }

    /// Takes a level's whole mesh out again (for the entity it belongs to).
    pub(crate) fn take_whole(&mut self, id: EntityId) -> Option<BuiltMesh> {
        self.parked.remove(&id);
        match self.copies.remove(&id)? {
            // The packing job let go of its handle when it finished.
            LevelCopy::Whole(m) => Some(Arc::try_unwrap(m).unwrap_or_else(|m| (*m).clone())),
            LevelCopy::Stored(_) => unreachable!("only released levels are stored"),
        }
    }

    pub(crate) fn forget(&mut self, id: EntityId) {
        self.copies.remove(&id);
        self.parked.remove(&id);
        self.to_store.remove(&id);
        if self.on_the_way.contains(&id) {
            self.on_the_way.retain(|k| *k != id);
            self.storing.retain(|k| *k != id);
        }
    }

    /// Whether a pass over the copies has anything to store.
    pub(crate) fn storing(&self) -> bool {
        !(self.to_store.is_empty() && self.on_the_way.is_empty())
    }

    /// Stores whole copies small, a few at a time on background threads.
    pub(crate) fn store_some(&mut self) {
        while self.on_the_way.len() < STORING_AT_ONCE {
            let Some(next) = self.to_store.pop_first() else {
                break;
            };
            self.on_the_way.push(next);
        }
        for id in std::mem::take(&mut self.on_the_way) {
            let Some(LevelCopy::Whole(mesh)) = self.copies.get(&id).cloned() else {
                continue;
            };
            if !self
                .storing
                .ready(id, move || StoredMesh::of(PackedMesh::new(&mesh)))
            {
                self.on_the_way.push(id);
                continue;
            }
            if let Some(Some(small)) = self.storing.take(&id) {
                let whole = self.copies.insert(id, LevelCopy::Stored(Arc::new(small)));
                // (Letting go of a mesh takes a while: two dozen of them in
                // one frame were several milliseconds.)
                crate::parallel::background_pool().spawn(move || drop(whole));
            }
        }
    }

    /// Bytes the copies take in memory (the stored ones are in a file).
    pub(crate) fn bytes(&self) -> usize {
        self.copies
            .values()
            .map(|c| match c {
                LevelCopy::Whole(m) => super::world_cpu_mesh::mesh_bytes(m),
                LevelCopy::Stored(m) => m.ram_bytes(),
            })
            .sum()
    }
}

impl World {
    /// Vertices and indices of a level, also while it is parked.
    pub(crate) fn level_size(&self, id: EntityId) -> (usize, usize) {
        if let Some(c) = self.level_copies.get(id) {
            return (c.vertex_count(), c.index_count());
        }
        self.entities
            .get(&id)
            .map_or((0, 0), |e| (e.vertex_count(), e.index_count()))
    }
}
