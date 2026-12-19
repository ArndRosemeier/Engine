//! A card-ready mesh kept small in RAM: its vertices and indices packed
//! without loss (meshoptimizer's codecs), to be unpacked on a worker when
//! the card needs them again.
//!
//! A mesh in triangles takes over a hundred bytes a vertex, most of them
//! the same from one vertex to the next (a wall's surface, its colour).
//! Packed it takes a fraction, and unpacking is faster than packing the
//! mesh as built would be.

use super::frustum::Aabb;
use super::gpu_mesh::PackedMesh;
use crate::ground_probe::GroundMesh;
use crate::mesh::GpuVertex;
use glam::Vec3;

pub(crate) struct StoredMesh {
    vertices: Vec<u8>,
    indices: Vec<u8>,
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
            self.bytes()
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
        let mut small = Self {
            vertices: meshopt::encode_vertex_buffer(&vertices).ok()?,
            indices: meshopt::encode_index_sequence(&indices, vertices.len()).ok()?,
            vertex_count: vertices.len(),
            stored_indices: indices.len(),
            rest: mesh,
        };
        small.vertices.shrink_to_fit();
        small.indices.shrink_to_fit();
        Some(small)
    }

    fn lists(&self) -> (Vec<GpuVertex>, Vec<u32>) {
        let damaged = "a mesh packed in RAM unpacks";
        (
            meshopt::decode_vertex_buffer(&self.vertices, self.vertex_count).expect(damaged),
            meshopt::decode_index_sequence(&self.indices, self.stored_indices).expect(damaged),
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

    pub(crate) fn bytes(&self) -> usize {
        self.vertices.len() + self.indices.len()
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
        assert!(stored.bytes() * 3 < raw, "{} of {raw}", stored.bytes());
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
