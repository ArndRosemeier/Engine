//! Finds strips and sheets that are drawn from the wrong side: the rim of a
//! pool, a kerb, a ribbon whose faces run the other way round. From above
//! one looks straight through it.
//!
//! [`inside_out`](crate::inside_out) asks for the room inside a body, so it
//! needs a closed one. An open one gives itself away by the sky: a face that
//! looks down with nothing above it shows its back to everybody who looks
//! down at it. The underside of a solid thing has that thing's own top above.
//!
//! [`behind`](crate::behind) finds larger backs of any kind from where people
//! stand. This one needs no eyes and finds the narrow ones.
//!
//! In a scene: [`World::find_turned_over`](crate::world::World::find_turned_over).

use crate::fast_map::HashMap;
use crate::floating::pieces;
use crate::inside_out::Shell;
use crate::mesh::BuiltMesh;
use glam::{Mat4, Vec3};

/// Less than this much of a piece turned over (m²) is left out.
const LEAST_M2: f32 = 0.02;
/// Less than this share of a piece is an overhang of its relief (a fold of a
/// curtain, a ledge in a rock face), not a piece turned over.
const LEAST_SHARE: f32 = 0.12;
/// How steeply a face looks down before it counts.
const DOWN: f32 = -0.35;
/// What lies on a face, or its own other side, covers it.
const TOUCHING_M: f32 = 0.03;
/// Cells along the longer side of a mesh's box, seen from above.
const CELLS: f32 = 48.0;

/// The triangles of a mesh where it stands, sorted by the place below them.
pub(crate) struct Seen {
    tris: Vec<[Vec3; 3]>,
    cells: HashMap<[i32; 2], Vec<u32>>,
    cell_m: f32,
}

impl Seen {
    pub fn new(mesh: &BuiltMesh, stands: Mat4) -> Self {
        let at = |i: u32| stands.transform_point3(mesh.positions[i as usize]);
        let tris: Vec<[Vec3; 3]> = mesh
            .indices
            .chunks_exact(3)
            .filter(|t| t.iter().all(|&i| (i as usize) < mesh.positions.len()))
            .map(|t| [0, 1, 2].map(|k| at(t[k])))
            .filter(|t| t.iter().all(|p| p.is_finite()))
            .collect();
        let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let points = tris.iter().flatten();
        let (lo, hi) = points.fold(start, |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let cell_m = ((hi - lo).x.max((hi - lo).z) / CELLS).max(0.05);
        let mut cells: HashMap<[i32; 2], Vec<u32>> = HashMap::default();
        for (n, [a, b, c]) in tris.iter().enumerate() {
            let cell = |p: Vec3| [p.x, p.z].map(|v| (v / cell_m).floor() as i32);
            let (from, to) = (cell(a.min(*b).min(*c)), cell(a.max(*b).max(*c)));
            for x in from[0]..=to[0] {
                for z in from[1]..=to[1] {
                    cells.entry([x, z]).or_default().push(n as u32);
                }
            }
        }
        Self {
            tris,
            cells,
            cell_m,
        }
    }

    /// Whether anything of the mesh is over `p`. `own`: the face `p` is on.
    pub fn covers(&self, p: Vec3, own: Option<[Vec3; 3]>) -> bool {
        let cell = [p.x, p.z].map(|v| (v / self.cell_m).floor() as i32);
        let near = self.cells.get(&cell).into_iter().flatten();
        near.map(|&n| self.tris[n as usize])
            .any(|t| Some(t) != own && over(t, p).is_some_and(|y| y > p.y - TOUCHING_M))
    }
}

/// How high a triangle is above or below `p`, where it is.
fn over([a, b, c]: [Vec3; 3], p: Vec3) -> Option<f32> {
    let side = |a: Vec3, b: Vec3| (b.x - a.x) * (p.z - a.z) - (b.z - a.z) * (p.x - a.x);
    let (u, v, w) = (side(b, c), side(c, a), side(a, b));
    let all = u + v + w;
    let inside = all.abs() > 1e-9 && [u, v, w].iter().all(|s| s * all >= 0.0);
    inside.then(|| (u * a.y + v * b.y + w * c.y) / all)
}

/// A piece that is drawn from below only.
pub(crate) struct Turned {
    /// Its open faces: the middle of each and its size (m²).
    open: Vec<(Vec3, f32)>,
    /// The size of all its faces.
    all_m2: f32,
}

impl Turned {
    /// What of it `covered` leaves open, if one can see that much.
    pub fn shell(&self, mut covered: impl FnMut(Vec3) -> bool) -> Option<Shell> {
        let open: Vec<_> = (self.open.iter()).filter(|(p, _)| !covered(*p)).collect();
        let area: f32 = open.iter().map(|(_, m2)| m2).sum();
        let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (lo, hi) = (open.iter()).fold(start, |(lo, hi), (p, _)| (lo.min(*p), hi.max(*p)));
        let triangles = open.len();
        (area > LEAST_M2).then_some(Shell {
            lo,
            hi,
            triangles,
            share: area / self.all_m2,
            source: 0,
        })
    }
}

/// The pieces of `mesh`, standing at `stands`, whose undersides lie open.
pub(crate) fn turned_over(mesh: &BuiltMesh, stands: Mat4) -> Vec<Turned> {
    // What is see-through is drawn from both sides.
    let solid;
    let mesh = if mesh.opaque_index_count < mesh.indices.len() {
        let mut part = mesh.clone();
        part.indices.truncate(mesh.opaque_index_count);
        solid = part;
        &solid
    } else {
        mesh
    };
    let at = |i: u32| stands.transform_point3(mesh.positions[i as usize]);
    let turn = stands.determinant().signum();
    let mut seen = None;
    let mut out = vec![];
    for piece in pieces(mesh, true) {
        let mut open = vec![];
        let mut all_m2 = 0.0;
        for t in piece.corners.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| at(t[k]));
            let twice = (b - a).cross(c - a) * turn;
            all_m2 += twice.length() * 0.5;
            if twice.y >= DOWN * twice.length() || twice.length() < 1e-7 {
                continue;
            }
            let seen = seen.get_or_insert_with(|| Seen::new(mesh, stands));
            let middle = (a + b + c) / 3.0;
            let looks = [
                middle,
                middle.lerp(a, 0.7),
                middle.lerp(b, 0.7),
                middle.lerp(c, 0.7),
            ];
            if looks.iter().all(|&p| !seen.covers(p, Some([a, b, c]))) {
                open.push((middle, twice.length() * 0.5));
            }
        }
        let turned = Turned { open, all_m2 };
        if turned
            .shell(|_| false)
            .is_some_and(|s| s.share > LEAST_SHARE)
        {
            out.push(turned);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::color::rgb;
    use crate::mesh::{Mesh, Shape};
    use crate::place::Place;
    use crate::world::{World, WorldScan};
    use glam::Vec3;

    /// The top and the near side of a kerb, without the rest.
    fn kerb(turned: bool) -> Mesh {
        let mut mesh = Mesh::new();
        let ring = |x: f32| [(0.0, 0.0), (0.2, 0.0), (0.2, 0.3)].map(|(y, z)| Vec3::new(x, y, z));
        let [a, b] = [ring(0.0), ring(2.0)].map(|r| r.map(|p| mesh.add_point(p).unwrap()));
        for k in 0..2 {
            let quad = [a[k], a[k + 1], b[k + 1], b[k]];
            let [p, q, r, s] = if turned {
                [quad[3], quad[2], quad[1], quad[0]]
            } else {
                quad
            };
            mesh.add_quad(p, q, r, s).unwrap();
        }
        mesh
    }

    #[test]
    fn a_kerb_drawn_from_below_is_found_and_a_covered_one_is_not() {
        let found = |turned: bool, lid: bool| {
            let mut world = World::new();
            let id = world.spawn(kerb(turned));
            world.set_name(id, "kerb");
            if lid {
                let lid = Shape::box_at((1.0, 0.5, 0.0), (3.0, 0.1, 2.0), rgb(90, 90, 90));
                world.spawn(lid.unwrap());
            }
            world.find_turned_over(&WorldScan::default(), &|_| false)
        };
        let right = found(false, false).shells.len();
        let turned = found(true, false);
        assert_ne!(right, turned.shells.len(), "one of the two is turned over");
        let bad = if right > 0 {
            found(false, false)
        } else {
            turned
        };
        assert_eq!(bad.source_name(bad.shells[0].source), "kerb");
        assert!(
            found(right == 0, true).shells.is_empty(),
            "nobody looks at it from above"
        );
    }

    #[test]
    fn a_fold_that_leans_over_is_no_fault() {
        // A curtain of rock, 4 m high, with one narrow fold leaning out.
        let mut mesh = Mesh::new();
        let section = [(0.0, 0.0), (2.0, 0.0), (2.05, 0.12), (4.0, 0.12)];
        let row = |x: f32| section.map(|(y, z)| Vec3::new(x, y, z));
        let [a, b] = [row(0.0), row(3.0)].map(|r| r.map(|p| mesh.add_point(p).unwrap()));
        for k in 0..3 {
            mesh.add_quad(a[k], b[k], b[k + 1], a[k + 1]).unwrap();
        }
        let mut world = World::new();
        world.spawn(mesh);
        let found = world.find_turned_over(&WorldScan::default(), &|_| false);
        assert!(found.shells.is_empty(), "{:?}", found.shells);
    }

    #[test]
    fn solid_things_and_sheets_with_two_sides_are_fine() {
        let mut world = World::new();
        let grey = rgb(90, 90, 90);
        world.spawn(Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), grey).unwrap());
        let ball = world.spawn(Shape::ball((0.0, 0.0, 0.0), 0.5, grey).unwrap());
        world
            .set_place(ball, Place::new(4.0, 2.0, 0.0).with_pitch_deg(40.0))
            .unwrap();
        let mut leaf = Mesh::new();
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let [a, b, c, d] = corners.map(|(x, z)| leaf.add_point((x, 3.0, z)).unwrap());
        leaf.add_quad(a, b, c, d).unwrap();
        leaf.add_quad(d, c, b, a).unwrap();
        world.spawn(leaf);
        assert!(world
            .find_turned_over(&WorldScan::default(), &|_| false)
            .shells
            .is_empty());
    }
}
