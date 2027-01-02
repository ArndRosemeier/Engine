//! The edges of cliffs in the coarse land one sees from afar.
//!
//! Its corners stand on a grid, and an edge that crosses the grid at a slant
//! came out in teeth as high as the wall falls in half a cell. So the corner
//! nearest to an edge moves onto it, by half a cell at the most.

use glam::Vec2;

/// Steps in which an edge is looked for, in cells, and how many to each side.
const STEP: f32 = 0.125;
const WAYS: usize = 5;
/// How far a corner moves at the most, in cells: half of one, and what keeps
/// an edge half way between two corners from falling to neither.
const FAR: f32 = 0.52;
/// Steps over which a bend is measured.
const OVER: usize = 3;

/// How far each corner of a grid `w` wide moves onto an edge by it; `heights`
/// are then those of the new places. A corner by inland water stays.
/// What it finds hangs on the land alone, so tiles agree at their border.
pub(super) fn find(
    w: usize,
    cell: f32,
    heights: &mut [f32],
    levels: &[Option<f32>],
    place: impl Fn(usize, usize) -> (f32, f32),
    height: &dyn Fn(Vec2) -> f32,
) -> Vec<Vec2> {
    let mut moved = vec![Vec2::ZERO; w * w];
    let grid = heights.to_vec();
    for z in 0..w {
        for x in 0..w {
            let here = Vec2::from(place(x, z));
            let by = |dx: isize, dz: isize| {
                let (i, j) = (x.checked_add_signed(dx), z.checked_add_signed(dz));
                match (i.filter(|i| *i < w), j.filter(|j| *j < w)) {
                    (Some(i), Some(j)) => grid[j * w + i],
                    _ => height(here + Vec2::new(dx as f32, dz as f32) * cell),
                }
            };
            let h = grid[z * w + x];
            // The outermost corners only lean the normals of those beside
            // them. Where they lie level with their neighbours in the grid
            // the land outside it is not asked, which over plains and sea
            // would be a third more heights for every tile.
            if x == 0 || z == 0 || x == w - 1 || z == w - 1 {
                let (i, j) = (x.clamp(1, w - 2), z.clamp(1, w - 2));
                let beside = [grid[j * w + i], grid[z * w + i], grid[j * w + x]];
                if beside.iter().all(|b| (b - h).abs() < cell * 0.5) {
                    continue;
                }
            }
            let (l, r, d, u) = (by(-1, 0), by(1, 0), by(0, -1), by(0, 1));
            let bend = (l + r - 2.0 * h).abs().max((d + u - 2.0 * h).abs());
            if bend < cell {
                continue;
            }
            let wet = |i: usize, j: usize| levels[j * w + i].is_some();
            let (i1, j1) = ((x + 1).min(w - 1), (z + 1).min(w - 1));
            if (z.saturating_sub(1)..=j1).any(|j| (x.saturating_sub(1)..=i1).any(|i| wet(i, j))) {
                continue;
            }
            let Some(down) = Vec2::new(r - l, u - d).try_normalize() else {
                continue;
            };
            let all: [f32; 2 * (WAYS + OVER) + 1] = std::array::from_fn(|k| {
                let t = (k as f32 - (WAYS + OVER) as f32) * STEP;
                height(here + down * t * cell)
            });
            let bends: [f32; 2 * WAYS + 1] =
                std::array::from_fn(|k| (all[k] + all[k + 2 * OVER] - 2.0 * all[k + OVER]).abs());
            let best = (0..bends.len()).fold(0, |b, k| if bends[k] > bends[b] { k } else { b });
            if best == 0 || best == bends.len() - 1 || bends[best] < cell * 0.5 {
                continue;
            }
            let (a, b, c) = (bends[best - 1], bends[best], bends[best + 1]);
            let fine = (0.5 * (a - c) / (a - 2.0 * b + c).min(-1e-3)).clamp(-0.5, 0.5);
            let t = (best as f32 - WAYS as f32 + fine) * STEP;
            // Farther off the edge is another corner's.
            if t.abs() > FAR {
                continue;
            }
            let by = down * t * cell;
            moved[z * w + x] = by;
            heights[z * w + x] = height(here + by);
        }
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall 200 m high that crosses the grid at a slant.
    #[test]
    fn the_edge_of_a_far_cliff_has_no_teeth() {
        let (w, cell) = (40usize, 8.0f32);
        let out = Vec2::new(0.17, 1.0).normalize();
        let height =
            |p: Vec2| 200.0 * (1.0 - ((p.dot(out) - 150.0) / (2.0 * cell)).clamp(0.0, 1.0));
        let place = |x: usize, z: usize| (x as f32 * cell, z as f32 * cell);
        let mut heights: Vec<f32> = (0..w * w)
            .map(|i| height(place(i % w, i / w).into()))
            .collect();
        let moved = find(w, cell, &mut heights, &vec![None; w * w], place, &height);
        // In each column some corner stands on the upper edge, and some on the lower.
        for x in 1..w - 1 {
            for edge in [150.0, 150.0 + 2.0 * cell] {
                let off = (0..w)
                    .map(|z| ((Vec2::from(place(x, z)) + moved[z * w + x]).dot(out) - edge).abs())
                    .fold(f32::MAX, f32::min);
                assert!(
                    off < 0.08 * cell,
                    "column {x}: {off} m from the edge at {edge}"
                );
            }
        }
        assert!(moved.iter().all(|m| m.length() <= 0.53 * cell));
    }

    /// At 0 and above the shader takes the green of the whole tile's corners:
    /// a meadow between woods got a dark middle with hard edges.
    #[test]
    fn a_fully_green_corner_keeps_a_green_of_its_own() {
        let (n, w) = (2, 5);
        let mesh = crate::voxel_terrain::FarTileMesh::from_heights_and_cover(
            0.0,
            0.0,
            8.0,
            n,
            &vec![1.0; w * w],
            Some(&vec![1.0; w * w]),
            0.0,
            0.0,
        );
        for v in mesh.vertices.chunks(5) {
            assert!(((v[4] >> 16) as u16 as i16) < 0);
        }
    }
}
