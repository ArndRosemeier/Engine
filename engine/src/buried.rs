//! What lies inside something solid, where nobody can look: for the finders
//! of faults ([`crate::zfight`]), which would otherwise list faces pressed
//! against a floor or built into a wall. The same tree tells what a line of
//! sight meets first ([`crate::behind`]).

use crate::zfight::Tri;
use glam::{DVec3, Vec3};

/// Triangles in a leaf.
const LEAF: usize = 6;

struct Node {
    lo: Vec3,
    hi: Vec3,
    /// A leaf's triangles, or where its two halves are.
    kind: Kind,
}

enum Kind {
    Leaf { start: u32, end: u32 },
    Halves { left: Box<Node>, right: Box<Node> },
}

/// A triangle's corners, and its place in the list it came from.
type Face = ([Vec3; 3], u32);

/// What a line of sight meets first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Met {
    /// How far along the line (m, for a direction of length 1).
    pub distance: f32,
    /// Index of the triangle in the list the tree was made from.
    pub tri: usize,
    /// The line comes from behind the face.
    pub back: bool,
}

/// The triangles of a scene, ready to ask whether a place is inside a solid.
pub(crate) struct Solids {
    origin: DVec3,
    tris: Vec<Face>,
    root: Option<Node>,
}

impl Solids {
    pub fn new(tris: &[Tri]) -> Self {
        let origin = tris.first().map_or(DVec3::ZERO, |t| t.p[0]);
        let mut tris: Vec<Face> = (tris.iter().zip(0..))
            .map(|(t, k)| (t.p.map(|p| (p - origin).as_vec3()), k))
            .collect();
        let root = (!tris.is_empty()).then(|| build(&mut tris, 0));
        Self { origin, tris, root }
    }

    /// Whether everything one could see `at` from, in front of a face with
    /// the normal `n`, is inside closed shapes: straight out and slanting to
    /// four sides, a line leaves more shapes than it enters. Sheets drawn on
    /// both sides cancel out.
    pub fn bury(&self, at: DVec3, n: DVec3) -> bool {
        let from = (at - self.origin).as_vec3();
        let n = n.as_vec3();
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        // Uneven, so that a line seldom runs along an edge.
        [
            Vec3::new(0.013, 0.007, 1.0),
            Vec3::new(0.91, 0.17, 1.0),
            Vec3::new(-0.83, 0.23, 1.0),
            Vec3::new(0.19, 0.87, 1.0),
            Vec3::new(-0.11, -0.93, 1.0),
        ]
        .into_iter()
        .all(|d| self.leaves(from, (u * d.x + v * d.y + n * d.z).normalize()) > 0)
    }

    /// How many more shapes a line leaves than it enters.
    fn leaves(&self, from: Vec3, dir: Vec3) -> i32 {
        let mut count = 0;
        self.along(from, dir, f32::INFINITY, |_, _, back| {
            count += if back { 1 } else { -1 };
            f32::INFINITY
        });
        count
    }

    /// The first face a line of sight from `at` meets within `reach` metres.
    /// Of two faces back to back in one place it is the one facing `at`,
    /// which is the one drawn.
    pub fn first(&self, at: DVec3, dir: Vec3, reach: f32) -> Option<Met> {
        /// Two sides of one sheet are no farther apart than this (m).
        const SHEET: f32 = 0.002;
        let mut best: Option<Met> = None;
        self.along(
            (at - self.origin).as_vec3(),
            dir,
            reach,
            |distance, tri, back| {
                let nearer = best.is_none_or(|b| match (b.back, back) {
                    (true, false) => distance <= b.distance + SHEET,
                    (false, true) => distance < b.distance - SHEET,
                    _ => distance < b.distance,
                });
                if nearer {
                    best = Some(Met {
                        distance,
                        tri: tri as usize,
                        back,
                    });
                }
                best.map_or(reach, |b| b.distance + SHEET)
            },
        );
        best
    }

    /// Calls `met` with every triangle a line passes within `reach`: how far
    /// along, which one, and whether through its back. `met` says how far to
    /// look from then on.
    fn along(
        &self,
        from: Vec3,
        dir: Vec3,
        mut reach: f32,
        mut met: impl FnMut(f32, u32, bool) -> f32,
    ) {
        let Some(root) = &self.root else { return };
        let inv = dir.recip();
        let mut open = vec![root];
        while let Some(node) = open.pop() {
            let (a, b) = ((node.lo - from) * inv, (node.hi - from) * inv);
            let enter = a.min(b).max_element().max(0.0);
            if a.max(b).min_element() < enter || enter > reach {
                continue;
            }
            match &node.kind {
                Kind::Halves { left, right } => open.extend([&**left, &**right]),
                Kind::Leaf { start, end } => {
                    for (t, k) in &self.tris[*start as usize..*end as usize] {
                        if let Some((far, back)) = crossing(from, dir, t) {
                            if far <= reach {
                                reach = met(far, *k, back);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// How far along a line passes through a triangle, and whether through its
/// back (it comes out of a shape); `None` where it misses.
fn crossing(from: Vec3, dir: Vec3, [a, b, c]: &[Vec3; 3]) -> Option<(f32, bool)> {
    let (ab, ac) = (*b - *a, *c - *a);
    let p = dir.cross(ac);
    let det = ab.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let s = from - *a;
    let u = s.dot(p) / det;
    let q = s.cross(ab);
    let v = dir.dot(q) / det;
    let t = ac.dot(q) / det;
    let hit = u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0;
    hit.then_some((t, det < 0.0))
}

fn build(tris: &mut [Face], start: usize) -> Node {
    let (lo, hi) = tris
        .iter()
        .flat_map(|(t, _)| t)
        .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| {
            (lo.min(*p), hi.max(*p))
        });
    if tris.len() <= LEAF {
        let end = (start + tris.len()) as u32;
        return Node {
            lo,
            hi,
            kind: Kind::Leaf {
                start: start as u32,
                end,
            },
        };
    }
    let size = hi - lo;
    let axis = (0..3)
        .max_by(|a, b| size[*a].total_cmp(&size[*b]))
        .unwrap_or(0);
    let half = tris.len() / 2;
    let middle = |(t, _): &Face| t[0][axis] + t[1][axis] + t[2][axis];
    tris.select_nth_unstable_by(half, |a, b| middle(a).total_cmp(&middle(b)));
    let (l, r) = tris.split_at_mut(half);
    let (left, right) = if half > 4096 {
        rayon::join(|| build(l, start), || build(r, start + half))
    } else {
        (build(l, start), build(r, start + half))
    };
    Node {
        lo,
        hi,
        kind: Kind::Halves {
            left: Box::new(left),
            right: Box::new(right),
        },
    }
}
