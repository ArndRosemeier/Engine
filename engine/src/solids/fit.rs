//! Boxes that stand in for a mesh: what is drawn is what stops a walker.
//!
//! Boxes written by hand beside a model go stale or are never written, and
//! then one walks through a thing that looks solid. [`fit`] reads them off the
//! model itself, so nobody has to know its measures twice.

use crate::mesh::BuiltMesh;
use crate::place::Place;
use glam::{BVec3, IVec3, Vec3};
use std::collections::BTreeMap;

/// A box in its model's own space. See [`fit`].
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct FittedBox {
    pub center: Vec3,
    pub half: Vec3,
}

impl FittedBox {
    /// Where the box is when its model stands at `place`, as
    /// [`World::add_collider_box`](crate::world::World::add_collider_box) takes
    /// it: its middle and turn, and half its size.
    pub fn at(&self, place: &Place) -> (Place, Vec3) {
        let p = place.to_matrix().transform_point3(self.center);
        let turned = Place {
            position: p,
            scale: 1.0,
            stretch: Vec3::ONE,
            ..*place
        };
        let half = self.half * place.scale * place.stretch;
        (turned, half.abs())
    }
}

/// The least a box is thick (m): a sheet still stops a walker.
const THIN_M: f32 = 0.04;

/// Boxes round everything `mesh` shows, in its own space: its surface is cut
/// into cubes of `cell` metres, each shrunk to what lies in it, and cubes side
/// by side that make one box become one. A post gives a slim box or two, a
/// hall gives its walls and leaves its rooms and doorways open.
///
/// `cell` is how far the boxes may stand off a slanted or rounded face, and
/// what must stay open has to be wider than two of them: 0.15 to 0.25 m for
/// furniture and rooms, more for a hulk. See-through parts and plants that
/// swing are left out. Cheap enough for a loading thread, not for a frame.
pub fn fit(mesh: &BuiltMesh, cell: f32) -> Vec<FittedBox> {
    assert!(cell.is_finite() && cell > 0.0, "a cell of {cell} m");
    let mut cells: BTreeMap<[i32; 3], (Vec3, Vec3)> = BTreeMap::new();
    for t in firm_triangles(mesh) {
        cut(t, cell, &mut |c, lo, hi| {
            let own = cells
                .entry(c.to_array())
                .or_insert((Vec3::INFINITY, Vec3::NEG_INFINITY));
            *own = (own.0.min(lo), own.1.max(hi));
        });
    }
    let slack = cell * 0.25;
    let mut out = Vec::new();
    while let Some((&first, &start)) = cells.iter().next() {
        // Grow along one axis after the other: up first, so posts and walls
        // become upright boxes.
        let (mut lo, mut hi) = start;
        let mut size = IVec3::ONE;
        cells.remove(&first);
        for axis in [1, 0, 2] {
            loop {
                let mut from = IVec3::from(first);
                from[axis] += size[axis];
                let mut layer = size;
                layer[axis] = 1;
                let keys: Vec<[i32; 3]> = block(from, layer).collect();
                let Some(boxes) = (keys.iter())
                    .map(|k| cells.get(k).copied())
                    .collect::<Option<Vec<_>>>()
                else {
                    break;
                };
                let (a, b) = boxes
                    .iter()
                    .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), (l, h)| {
                        (a.min(*l), b.max(*h))
                    });
                // Side by side only when their sides line up: a step or a
                // slant keeps its own shape.
                let mut across = BVec3::TRUE;
                across.set(axis, false);
                let same = |x: Vec3, y: Vec3| {
                    let d = (x - y).abs().cmple(Vec3::splat(slack));
                    (d | !across).all()
                };
                if !(same(a, lo) && same(b, hi)) || a[axis] - hi[axis] > slack {
                    break;
                }
                (lo, hi) = (lo.min(a), hi.max(b));
                size[axis] += 1;
                for k in &keys {
                    cells.remove(k);
                }
            }
        }
        out.push(FittedBox {
            center: (lo + hi) * 0.5,
            half: ((hi - lo) * 0.5).max(Vec3::splat(THIN_M * 0.5)),
        });
    }
    out
}

fn block(from: IVec3, size: IVec3) -> impl Iterator<Item = [i32; 3]> {
    (0..size.x).flat_map(move |x| {
        (0..size.y)
            .flat_map(move |y| (0..size.z).map(move |z| (from + IVec3::new(x, y, z)).to_array()))
    })
}

/// The triangles a body can bump into: no glass, no leaves, nothing that
/// swings in the wind or the current.
pub(crate) fn firm_triangles(mesh: &BuiltMesh) -> impl Iterator<Item = [Vec3; 3]> + '_ {
    use crate::render::gpu_mesh::{vertex_may_discard_depth, vertex_sways};
    let soft = |i: u32| {
        let i = i as usize;
        let s = mesh.surface_overrides.at_or(i, mesh.surface);
        let alpha = mesh.colors.get(i).map_or(1.0, |c| c.w);
        vertex_sways(s.profile) || vertex_may_discard_depth(alpha, s.profile)
    };
    let opaque = mesh.opaque_index_count.min(mesh.indices.len());
    mesh.indices[..opaque].chunks_exact(3).filter_map(move |t| {
        let corners = [t[0], t[1], t[2]];
        if corners.iter().any(|i| soft(*i)) {
            return None;
        }
        let p = corners.map(|i| mesh.positions[i as usize]);
        p.iter().all(|p| p.is_finite()).then_some(p)
    })
}

/// Calls `f` with every cell of a lattice of `cell` metres the triangle
/// passes through, and the box round its part in there.
pub(crate) fn cut(t: [Vec3; 3], cell: f32, f: &mut impl FnMut(IVec3, Vec3, Vec3)) {
    // (A face on the seam of two cells counts for one of them.)
    let index = |x: f32| (x / cell).floor() as i32;
    let slab = |poly: &[Vec3], axis: usize, side: f32, at: f32| -> Vec<Vec3> {
        let mut out = Vec::with_capacity(poly.len() + 1);
        for (k, &a) in poly.iter().enumerate() {
            let b = poly[(k + 1) % poly.len()];
            let (da, db) = ((a[axis] - at) * side, (b[axis] - at) * side);
            if da >= 0.0 {
                out.push(a);
            }
            if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                out.push(a.lerp(b, da / (da - db)));
            }
        }
        out
    };
    let range = |poly: &[Vec3], axis: usize| {
        let (lo, hi) = (poly.iter()).fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p[axis]), hi.max(p[axis]))
        });
        let a = index(lo);
        // What ends on a seam does not reach into the next cell.
        let b = index(hi);
        let b = if b > a && hi <= b as f32 * cell {
            b - 1
        } else {
            b
        };
        a..=b
    };
    let part = |poly: &[Vec3], axis: usize, k: i32| {
        let low = slab(poly, axis, 1.0, k as f32 * cell);
        slab(&low, axis, -1.0, (k + 1) as f32 * cell)
    };
    for x in range(&t, 0) {
        let across = part(&t, 0, x);
        if across.is_empty() {
            continue;
        }
        for y in range(&across, 1) {
            let up = part(&across, 1, y);
            if up.is_empty() {
                continue;
            }
            for z in range(&up, 2) {
                let own = part(&up, 2, z);
                if own.is_empty() {
                    continue;
                }
                let (lo, hi) = own
                    .iter()
                    .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| {
                        (lo.min(*p), hi.max(*p))
                    });
                f(IVec3::new(x, y, z), lo, hi);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;
    use crate::mesh::{Mesh, Shape};

    fn grey() -> crate::color::Color {
        rgb(120, 120, 120)
    }

    /// Whether a ball of `r` at `p` touches one of the boxes.
    fn hit(boxes: &[FittedBox], p: Vec3, r: f32) -> bool {
        (boxes.iter()).any(|b| ((p - b.center).abs() - b.half).max(Vec3::ZERO).length() < r)
    }

    #[test]
    fn a_plain_box_is_one_box_or_its_six_sides() {
        let post = Shape::box_at((0.05, 0.6, 0.05), (0.1, 1.2, 0.1), grey()).unwrap();
        let boxes = fit(&post.build(), 0.25);
        assert_eq!(boxes.len(), 1, "{boxes:?}");
        assert!((boxes[0].half - Vec3::new(0.05, 0.6, 0.05)).length() < 1e-4);
        assert!((boxes[0].center - Vec3::new(0.05, 0.6, 0.05)).length() < 1e-4);
    }

    /// A room of four walls with a doorway: its shell stops, its middle and
    /// its door do not. The boxes go with the place the room stands at.
    #[test]
    fn a_room_keeps_its_doorway_open() {
        let mut room = Mesh::new();
        for (at, size) in [
            ((-2.0, 1.2, 0.0), (0.1, 2.4, 4.0)),
            ((2.0, 1.2, 0.0), (0.1, 2.4, 4.0)),
            ((0.0, 1.2, 2.0), (4.0, 2.4, 0.1)),
            ((-1.3, 1.2, -2.0), (1.4, 2.4, 0.1)),
            ((1.3, 1.2, -2.0), (1.4, 2.4, 0.1)),
        ] {
            room.add_box(at, size, grey()).unwrap();
        }
        let boxes = fit(&room.build(), 0.25);
        assert!(boxes.len() < 40, "{}", boxes.len());
        for y in [0.2, 1.0, 2.0] {
            assert!(!hit(&boxes, Vec3::new(0.0, y, 0.0), 1.0));
            assert!(!hit(&boxes, Vec3::new(0.0, y, -2.0), 0.55), "the doorway");
            for p in [(-2.0, 0.7), (2.0, -1.0), (0.4, 2.0), (1.2, -2.0)] {
                assert!(hit(&boxes, Vec3::new(p.0, y, p.1), 0.02), "{p:?}");
            }
        }
        let place = Place::new(10.0, 1.0, 5.0)
            .with_yaw_deg(90.0)
            .with_scale(2.0);
        let wall = FittedBox {
            center: Vec3::new(0.0, 1.0, 2.0),
            half: Vec3::new(1.0, 1.0, 0.1),
        };
        let (at, half) = wall.at(&place);
        // Yaw 90 turns +Z to +X.
        assert!(
            (at.position - Vec3::new(14.0, 3.0, 5.0)).length() < 1e-4,
            "{at:?}"
        );
        assert_eq!((half, at.scale), (Vec3::new(2.0, 2.0, 0.2), 1.0));
    }

    /// Weed that swings and glass are no wall.
    #[test]
    fn what_gives_way_gets_no_box() {
        let mut weed = Shape::box_at((0.0, 1.0, 0.0), (0.1, 2.0, 0.1), grey()).unwrap();
        weed.sway_in_current(|p| p.y * 0.1);
        assert!(fit(&weed.build(), 0.25).is_empty());
    }
}
