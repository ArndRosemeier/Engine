//! How high and how low a far tile reaches in each small square of it.
//!
//! One box round a tile that holds a cliff fills the air before it from its
//! foot to its top. A lamp of a ship that flies there asks this instead, or
//! it would take the land to cast into the ship.

use crate::voxel_terrain::FarTileMesh;
use glam::{Vec2, Vec3};

/// Squares along one side of a tile: about its cells.
const SIDE: usize = 32;
/// A tile lower than this is told by its one box, in metres.
const TALL_M: f32 = 24.0;

/// The lowest and the highest point over each square of a tall far tile.
#[derive(Clone, Debug, engine_shelf::Keep)]
pub(crate) struct Relief {
    from: Vec2,
    square_m: f32,
    spans: Vec<[f32; 2]>,
}

impl Relief {
    /// None for a low tile, whose box says enough.
    pub(super) fn of(mesh: &FarTileMesh) -> Option<Self> {
        if mesh.indices.is_empty() || mesh.max.y - mesh.min.y < TALL_M {
            return None;
        }
        let at = |i: u32| {
            let v = &mesh.vertices[i as usize * 5..][..3];
            mesh.origin + Vec3::from_array([0, 1, 2].map(|k| f32::from_bits(v[k])))
        };
        let [x0, z0, x1, z1] = mesh.footprint;
        let mut relief = Self {
            from: Vec2::new(x0, z0),
            square_m: (x1 - x0) / SIDE as f32,
            spans: vec![[f32::INFINITY, f32::NEG_INFINITY]; SIDE * SIDE],
        };
        let mut highest = f32::NEG_INFINITY;
        for face in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [at(face[0]), at(face[1]), at(face[2])];
            let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
            highest = highest.max(hi.y);
            // (A face that ends at a square's edge is not in the next one; the
            // skirt along the far edges is in the last.)
            let edge = 1.0e-3 * relief.square_m;
            let from = (lo + edge).min(Vec3::new(x1 - edge, lo.y, z1 - edge));
            for i in relief.squares(from, (hi - edge).max(from)) {
                let [low, high] = &mut relief.spans[i];
                *low = low.min(lo.y);
                *high = high.max(hi.y);
            }
        }
        // What the shader raises over the ground (the far woods) is in the
        // tile's own box alone.
        let raised = (mesh.max.y - highest).max(0.0);
        for span in &mut relief.spans {
            span[1] += raised;
        }
        Some(relief)
    }

    /// The squares a box lies over.
    fn squares(&self, min: Vec3, max: Vec3) -> impl Iterator<Item = usize> {
        let square = |v: f32, from: f32| ((v - from) / self.square_m).floor();
        let range = |lo: f32, hi: f32, from: f32| {
            let end = SIDE as f32;
            square(lo, from).clamp(0.0, end) as usize
                ..(square(hi, from) + 1.0).clamp(0.0, end) as usize
        };
        let xs = range(min.x, max.x, self.from.x);
        range(min.z, max.z, self.from.y).flat_map(move |z| xs.clone().map(move |x| z * SIDE + x))
    }

    /// Whether any of the tile may be in this box.
    pub fn meets(&self, min: Vec3, max: Vec3) -> bool {
        self.squares(min, max).any(|i| {
            let [low, high] = self.spans[i];
            low <= max.y && high >= min.y
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_air_before_a_cliff_is_free_and_every_point_of_the_land_is_found() {
        // A cliff 800 m high along the middle of a tile 256 m wide.
        let (n, cell) = (16, 16.0);
        let w = n + 3;
        let heights: Vec<f32> = (0..w * w)
            .map(|i| if i % w > w / 2 { 800.0 } else { 0.0 })
            .collect();
        let mesh = FarTileMesh::from_heights(512.0, -256.0, cell, n, &heights, 0.0, 26.0);
        let relief = Relief::of(&mesh).expect("a tall tile has a relief");
        let meets = |p: Vec3, room: f32| relief.meets(p - room, p + room);
        let ship = Vec3::new(512.0 + 90.0, 420.0, -126.0);
        assert!(ship.cmpge(mesh.min).all() && ship.cmple(mesh.max).all());
        assert!(!meets(ship, 20.0), "a ship before the cliff is clear of it");
        assert!(meets(ship + Vec3::X * 40.0, 20.0), "and one in it is not");
        for face in mesh.indices.chunks_exact(3) {
            let p = (face.iter())
                .map(|&i| {
                    let v = &mesh.vertices[i as usize * 5..][..3];
                    mesh.origin + Vec3::from_array([0, 1, 2].map(|k| f32::from_bits(v[k])))
                })
                .sum::<Vec3>()
                / 3.0;
            assert!(meets(p, 0.1), "{p} is not found");
        }
        let flat = FarTileMesh::from_heights(0.0, 0.0, 16.0, 16, &[3.0; 361], 0.0, 4.0);
        assert!(Relief::of(&flat).is_none(), "a low tile keeps its one box");
    }
}
