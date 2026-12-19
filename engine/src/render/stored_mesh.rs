//! A card-ready mesh kept small: its vertices and indices packed without
//! loss (meshoptimizer's codecs) and put away in a temporary file
//! ([`crate::spill`]), to be unpacked on a worker when the card needs them
//! again.
//!
//! A mesh in triangles takes over a hundred bytes a vertex, most of them
//! the same from one vertex to the next (a wall's surface, its colour).
//! Packed it takes a fraction, and unpacking is faster than packing the
//! mesh as built would be.

use super::frustum::Aabb;
use super::gpu_mesh::PackedMesh;
use crate::ground_probe::GroundMesh;
use crate::mesh::GpuVertex;
use crate::spill::Spilled;
use glam::Vec3;

pub(crate) struct StoredMesh {
    /// Packed vertices, then packed indices from `indices_at` on.
    packed: Spilled,
    indices_at: usize,
    vertex_count: usize,
    /// All indices, with the far shadow cut's.
    stored_indices: usize,
    /// What a draw needs to know, its lists empty.
    rest: PackedMesh,
}

impl std::fmt::Debug for StoredMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "StoredMesh({} vertices in {} bytes)",
            self.vertex_count,
            self.packed.len()
        )
    }
}

impl StoredMesh {
    /// `None` when the codec refuses the mesh (an empty one): keep it as it is.
    pub(crate) fn of(mut mesh: PackedMesh) -> Option<Self> {
        let vertices = std::mem::take(&mut mesh.vertices);
        let indices = std::mem::take(&mut mesh.indices);
        if vertices.is_empty() || indices.is_empty() {
            return None;
        }
        let mut packed = meshopt::encode_vertex_buffer(&vertices).ok()?;
        let indices_at = packed.len();
        packed.extend(meshopt::encode_index_sequence(&indices, vertices.len()).ok()?);
        Some(Self {
            packed: Spilled::keep(packed),
            indices_at,
            vertex_count: vertices.len(),
            stored_indices: indices.len(),
            rest: mesh,
        })
    }

    fn lists(&self) -> (Vec<GpuVertex>, Vec<u32>) {
        let damaged = "a packed mesh unpacks";
        let packed = self.packed.read();
        let (vertices, indices) = packed.split_at(self.indices_at);
        (
            meshopt::decode_vertex_buffer(vertices, self.vertex_count).expect(damaged),
            meshopt::decode_index_sequence(indices, self.stored_indices).expect(damaged),
        )
    }

    /// The mesh ready for the card, bit for bit as it was stored.
    pub(crate) fn unpack(&self) -> PackedMesh {
        let (vertices, indices) = self.lists();
        PackedMesh {
            vertices,
            indices,
            ..self.rest.clone()
        }
    }

    /// What feet stand on of it.
    pub(crate) fn ground(&self) -> Option<GroundMesh> {
        let (vertices, indices) = self.lists();
        let positions: Vec<Vec3> = vertices.iter().map(|v| v.position.into()).collect();
        GroundMesh::of(&positions, &indices[..self.index_count()])
    }

    pub(crate) fn bounds(&self) -> Option<&Aabb> {
        self.rest.local_box.as_ref()
    }

    pub(crate) fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    pub(crate) fn index_count(&self) -> usize {
        self.rest.index_count
    }

    /// Bytes it takes in the program's memory.
    pub(crate) fn ram_bytes(&self) -> usize {
        self.packed.ram_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn a_stored_mesh_comes_back_bit_for_bit_and_takes_less() {
        let ball = Shape::ball(Vec3::new(3.0, 1.0, 2.0), 1.5, rgb(90, 120, 70)).unwrap();
        let built = ball.prepare().built;
        let packed = PackedMesh::new(&built);
        let raw = std::mem::size_of_val(&packed.vertices[..]) + packed.indices.len() * 4;
        let stored = StoredMesh::of(PackedMesh::new(&built)).expect("not empty");
        assert!(stored.packed.len() * 3 < raw, "{stored:?} of {raw}");
        let back = stored.unpack();
        let bytes = |m: &PackedMesh| -> Vec<u8> {
            let mut all = bytemuck::cast_slice(&m.vertices).to_vec();
            all.extend_from_slice(bytemuck::cast_slice(&m.indices));
            all
        };
        assert!(bytes(&back) == bytes(&packed));
        assert_eq!(back.opaque_index_count, packed.opaque_index_count);
        assert_eq!(stored.index_count(), built.indices.len());
        assert!(stored.ground().is_some(), "its top is ground");
        assert!(StoredMesh::of(PackedMesh::new(&Default::default())).is_none());
    }
}
