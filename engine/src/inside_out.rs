//! Finds closed bodies whose faces look inwards: a rock, a block or a jar
//! drawn inside out. From the front one looks through it onto the far side
//! of its shell, as into a hollow.
//!
//! It happens when a builder's frame is mirrored (`right` to the left of
//! the way it takes for ahead): every face then runs the other way round.
//! No eye is needed to find it. The faces of a closed body add up to the
//! room inside, and that is below zero when they look in.
//!
//! - In a scene: [`World::find_inside_out`](crate::world::World::find_inside_out).
//! - Of one mesh, in a test:
//!
//! ```
//! use engine::prelude::*;
//! let stone = Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), rgb(90, 90, 90)).unwrap().build();
//! assert!(engine::inside_out::find(&stone).is_empty());
//! ```
//!
//! The wall of a hollow inside a solid thing (a thick jar's inner side, a
//! bubble in a model) looks in rightly, and nobody sees it: a body that
//! stands inside the rest of its own mesh is left out.
//!
//! What is meant to be seen from inside (the dome of a sky, a cave made as
//! one shell) is reported too: leave it out by name.

use crate::fast_map::HashMap;
use crate::floating::pieces;
use crate::mesh::BuiltMesh;
use glam::{IVec3, Vec3};
use std::fmt;

/// Shells with less room inside than a cube this wide (m) are left out.
const LEAST_M: f64 = 0.01;

/// One closed body that is drawn inside out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shell {
    pub lo: Vec3,
    pub hi: Vec3,
    pub triangles: usize,
    /// How much of its piece looks the wrong way (0 to 1, by surface).
    pub share: f32,
    /// The mesh it is part of (an index into [`InsideOutReport::sources`]).
    pub source: u32,
}

impl Shell {
    pub fn centre(&self) -> Vec3 {
        (self.lo + self.hi) * 0.5
    }
}

/// What [`World::find_inside_out`](crate::world::World::find_inside_out) found.
#[derive(Clone, Debug, Default)]
pub struct InsideOutReport {
    /// Biggest first.
    pub shells: Vec<Shell>,
    pub sources: Vec<String>,
    /// What was left out, and why.
    pub notes: Vec<String>,
}

impl InsideOutReport {
    pub fn source_name(&self, source: u32) -> &str {
        (self.sources.get(source as usize)).map_or("?", String::as_str)
    }
}

impl fmt::Display for InsideOutReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} bodies are drawn from the wrong side",
            self.shells.len()
        )?;
        for note in &self.notes {
            write!(f, "\n  note: {note}")?;
        }
        for s in self.shells.iter().take(25) {
            let name = self.source_name(s.source);
            write!(
                f,
                "\n  {:.2} at {:.2}, {} triangles of {name}",
                s.hi - s.lo,
                s.centre(),
                s.triangles
            )?;
        }
        Ok(())
    }
}

/// The closed bodies of `mesh` that are inside out, where they stand in it.
pub fn find(mesh: &BuiltMesh) -> Vec<Shell> {
    turned(mesh, false)
}

/// [`find`] for a mesh that stands `mirrored` (stretched by a negative
/// number), which turns every face round once more.
pub(crate) fn turned(mesh: &BuiltMesh, mirrored: bool) -> Vec<Shell> {
    let out = if mirrored { -1.0 } else { 1.0 };
    pieces(mesh, true)
        .into_iter()
        .filter(|p| p.corners.len() >= 12 && closed(mesh, &p.corners))
        .filter(|p| room(mesh, &p.corners) * f64::from(out) < -LEAST_M.powi(3))
        .filter(|p| !both_sides_of_a_sheet(mesh, &p.corners))
        .filter(|p| !in_a_solid(mesh, &p.corners, out))
        .map(|p| Shell {
            lo: p.lo,
            hi: p.hi,
            triangles: p.corners.len() / 3,
            share: 1.0,
            source: 0,
        })
        .collect()
}

/// The room inside a closed body (m³), below zero where its faces look in.
/// Counted in `f64`: a sail drawn from both sides has none, and in `f32` what
/// its hundreds of faces leave over by rounding looks like some.
fn room(mesh: &BuiltMesh, corners: &[u32]) -> f64 {
    let at = |i: u32| mesh.positions[i as usize].as_dvec3();
    let middle = at(corners[0]);
    let cone = |t: &[u32]| {
        let [a, b, c] = [0, 1, 2].map(|k| at(t[k]) - middle);
        a.dot(b.cross(c)) / 6.0
    };
    corners.chunks_exact(3).map(cone).sum()
}

/// A leaf, a web or a sail drawn from both sides. Where a patch of it is not
/// quite flat and each side is halved along its own diagonal, the two enclose
/// a sliver: four triangles over the same four corners. A sheet is made of
/// nothing but such patches, and of triangles with their own back.
fn both_sides_of_a_sheet(mesh: &BuiltMesh, corners: &[u32]) -> bool {
    let face = |mut f: [IVec3; 3]| {
        f.sort_unstable_by_key(|p| p.to_array());
        f
    };
    let mut faces: HashMap<[IVec3; 3], u32> = HashMap::default();
    let mut across: HashMap<[IVec3; 2], Vec<IVec3>> = HashMap::default();
    let tris: Vec<[IVec3; 3]> = corners
        .chunks_exact(3)
        .map(|t| [0, 1, 2].map(|k| spot(mesh, t[k])))
        .collect();
    for &[a, b, c] in &tris {
        *faces.entry(face([a, b, c])).or_default() += 1;
        for (from, to, tip) in [(a, b, c), (b, c, a), (c, a, b)] {
            across.entry([from, to]).or_default().push(tip);
        }
    }
    // A single patch may be a chip of stone, which has room inside. Nothing
    // solid is made of many.
    let thin = |[a, b, c, d]: [IVec3; 4]| {
        let [b, c, d] = [b, c, d].map(|p| (p - a).as_dvec3());
        let edges = [b, c, d, c - b, d - c, b - d];
        let size = edges.iter().fold(0.0, |m: f64, e| m.max(e.length()));
        tris.len() > 4 || b.dot(c.cross(d)).abs() / 6.0 < size.powi(3) * 0.03
    };
    tris.iter().all(|&[a, b, c]| {
        // The other side halves the patch the other way, to a fourth corner that
        // lies across one of this triangle's edges.
        let tips = [[b, a], [c, b], [a, c]];
        let mut tips = tips.iter().filter_map(|e| across.get(e)).flatten();
        faces[&face([a, b, c])] > 1
            || tips.any(|&d| {
                let rest = [[a, b, d], [b, c, d], [a, c, d]];
                rest.iter().all(|&f| faces.contains_key(&face(f))) && thin([a, b, c, d])
            })
    })
}

/// A corner's place, to a tenth of a millimetre: where two faces meet they
/// often have a point each.
fn spot(mesh: &BuiltMesh, i: u32) -> IVec3 {
    (mesh.positions[i as usize] * 1e4).round().as_ivec3()
}

/// Does this body stand inside the rest of its mesh? The other faces then
/// cover the whole view from a point on it, all with their backs to it.
fn in_a_solid(mesh: &BuiltMesh, corners: &[u32], out: f32) -> bool {
    let point = |t: &[u32]| [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
    // The middle of a face: a corner may lie on another body.
    let [a, b, c] = point(corners);
    let eye = (a + b + c) / 3.0;
    let cover = |tris: &[u32]| -> f64 {
        let seen = tris
            .chunks_exact(3)
            .map(|t| view_share(point(t).map(|p| p - eye)));
        seen.sum()
    };
    let own = &corners[3..]; // its first face is seen edge on
    let all = cover(&mesh.indices) - view_share([a - eye, b - eye, c - eye]);
    (all - cover(own)) * f64::from(out) > 0.5
}

/// How much of the whole view a triangle takes up (1 = all of it), above
/// zero when its back is seen.
fn view_share([a, b, c]: [Vec3; 3]) -> f64 {
    let [a, b, c] = [a, b, c].map(|p| p.as_dvec3());
    let (la, lb, lc) = (a.length(), b.length(), c.length());
    let below = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    a.dot(b.cross(c)).atan2(below) / std::f64::consts::TAU
}

/// Is every edge walked as often one way as the other? Only then do the
/// faces close, and the room inside means something.
fn closed(mesh: &BuiltMesh, corners: &[u32]) -> bool {
    let key = |i: u32| spot(mesh, i).to_array();
    let mut walked: HashMap<[IVec3; 2], i32> = HashMap::default();
    for t in corners.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (key(a), key(b));
            let (edge, way) = if a < b { ([a, b], 1) } else { ([b, a], -1) };
            if a != b {
                *walked.entry(edge.map(IVec3::from_array)).or_default() += way;
            }
        }
    }
    walked.values().all(|&n| n == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;
    use crate::mesh::{Mesh, Shape};
    use crate::place::Place;
    use crate::world::{World, WorldScan};

    /// A block standing at `x`, its faces out or in.
    fn block(mesh: &mut Mesh, x: f32, out: bool) {
        cube(mesh, Vec3::X * x, 1.0, out);
    }

    fn cube(mesh: &mut Mesh, lo: Vec3, size: f32, out: bool) {
        let p = [0, 1, 2, 3, 4, 5, 6, 7].map(|k: u32| {
            let bit = |b: u32| (k >> b & 1) as f32;
            mesh.add_point(lo + Vec3::new(bit(0), bit(1), bit(2)) * size)
                .unwrap()
        });
        for [a, b, c, d] in [
            [1, 3, 7, 5],
            [0, 4, 6, 2],
            [2, 6, 7, 3],
            [0, 1, 5, 4],
            [4, 5, 7, 6],
            [0, 2, 3, 1],
        ] {
            let mut f = [p[a], p[b], p[c], p[d]];
            if !out {
                f.reverse();
            }
            mesh.add_quad(f[0], f[1], f[2], f[3]).unwrap();
        }
    }

    #[test]
    #[ignore = "full"]
    fn the_wall_of_a_hollow_in_a_solid_thing_is_no_fault() {
        let mut mesh = Mesh::new();
        block(&mut mesh, 0.0, true);
        cube(&mut mesh, Vec3::splat(0.2), 0.6, false);
        assert_eq!(find(&mesh.build()), []);
        // Beside the block it is one.
        cube(&mut mesh, Vec3::new(3.0, 0.2, 0.2), 0.6, false);
        assert_eq!(find(&mesh.build()).len(), 1);
    }

    /// A sail 12 m wide that bellies, far from the middle of its mesh.
    #[test]
    #[ignore = "full"]
    fn a_sheet_drawn_from_both_sides_has_no_inside() {
        for other_diagonal in [false, true] {
            let mut mesh = Mesh::new();
            for back in [false, true] {
                let mut p = |i: u32, k: u32| {
                    let (x, y) = (i as f32 * 0.5, k as f32 * 0.6);
                    let belly = (x * 3.1).sin() * (y * 2.5).cos() * 0.4;
                    mesh.add_point(Vec3::new(40.3 + x, y, belly)).unwrap()
                };
                let p: Vec<[_; 10]> = (0..25)
                    .map(|i| std::array::from_fn(|k| p(i, k as u32)))
                    .collect();
                for (i, k) in (0..24).flat_map(|i| (0..9).map(move |k| (i, k))) {
                    let [a, b, c, d] = [p[i][k], p[i + 1][k], p[i + 1][k + 1], p[i][k + 1]];
                    let mut half = |a, b, c| {
                        let [a, b, c] = if back { [a, c, b] } else { [a, b, c] };
                        mesh.add_triangle(a, b, c).unwrap();
                    };
                    if back && other_diagonal {
                        half(a, b, d);
                        half(b, c, d);
                    } else {
                        half(a, b, c);
                        half(a, c, d);
                    }
                }
            }
            assert_eq!(find(&mesh.build()), []);
        }
    }

    #[test]
    #[ignore = "full"]
    fn only_the_block_whose_faces_look_in_is_found() {
        let mut mesh = Mesh::new();
        block(&mut mesh, 0.0, true);
        block(&mut mesh, 5.0, false);
        // An open sheet has no inside.
        let p = [(9., 0.), (10., 0.), (10., 1.), (9., 1.)]
            .map(|(x, y)| mesh.add_point((x, y, 0.)).unwrap());
        mesh.add_quad(p[0], p[1], p[2], p[3]).unwrap();
        let built = mesh.build();
        let found = find(&built);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].centre(), Vec3::new(5.5, 0.5, 0.5));
        // Standing mirrored, it is the other one.
        assert_eq!(turned(&built, true)[0].centre(), Vec3::new(0.5, 0.5, 0.5));

        let mut world = World::new();
        let id = world.spawn(mesh);
        world.set_place(id, Place::new(100., 0., 0.)).unwrap();
        world.spawn(Shape::ball((0., 0., 0.), 1., rgb(90, 90, 90)).unwrap());
        let report = world.find_inside_out(&WorldScan::default());
        assert_eq!(report.shells.len(), 1, "{report}");
        assert_eq!(report.shells[0].centre(), Vec3::new(105.5, 0.5, 0.5));
    }
}
