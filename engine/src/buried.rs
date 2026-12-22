//! What lies inside something solid, where nobody can look: for the finders
//! of faults ([`crate::zfight`]), which would otherwise list faces pressed
//! against a floor or built into a wall.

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

/// The triangles of a scene, ready to ask whether a place is inside a solid.
pub(crate) struct Solids {
    origin: DVec3,
    tris: Vec<[Vec3; 3]>,
    root: Option<Node>,
}

impl Solids {
    pub fn new(tris: &[Tri]) -> Self {
        let origin = tris.first().map_or(DVec3::ZERO, |t| t.p[0]);
        let mut tris: Vec<[Vec3; 3]> = (tris.iter())
            .map(|t| t.p.map(|p| (p - origin).as_vec3()))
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
        let Some(root) = &self.root else { return 0 };
        let inv = dir.recip();
        let mut count = 0;
        let mut open = vec![root];
        while let Some(node) = open.pop() {
            let (a, b) = ((node.lo - from) * inv, (node.hi - from) * inv);
            if a.max(b).min_element() < a.min(b).max_element().max(0.0) {
                continue;
            }
            match &node.kind {
                Kind::Halves { left, right } => open.extend([&**left, &**right]),
                Kind::Leaf { start, end } => {
                    for t in &self.tris[*start as usize..*end as usize] {
                        count += crossing(from, dir, t);
                    }
                }
            }
        }
        count
    }
}

/// 1 where the line passes through the back of a triangle (it comes out of a
/// shape), -1 through its front, 0 where it misses.
fn crossing(from: Vec3, dir: Vec3, [a, b, c]: &[Vec3; 3]) -> i32 {
    let (ab, ac) = (*b - *a, *c - *a);
    let p = dir.cross(ac);
    let det = ab.dot(p);
    if det.abs() < 1e-12 {
        return 0;
    }
    let s = from - *a;
    let u = s.dot(p) / det;
    let q = s.cross(ab);
    let v = dir.dot(q) / det;
    let t = ac.dot(q) / det;
    if u < 0.0 || v < 0.0 || u + v > 1.0 || t <= 0.0 {
        return 0;
    }
    if det > 0.0 {
        -1
    } else {
        1
    }
}

fn build(tris: &mut [[Vec3; 3]], start: usize) -> Node {
    let (lo, hi) = tris
        .iter()
        .flatten()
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
    let middle = |t: &[Vec3; 3]| t[0][axis] + t[1][axis] + t[2][axis];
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
