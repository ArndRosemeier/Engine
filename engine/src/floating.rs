//! Finds things that hang in the air: a stone beside its wall, a lamp off
//! its bracket, a rock over a dip in the ground.
//!
//! A scene is cut into bodies: every connected piece of a mesh that stands
//! once, and every copy of an instanced model as a whole. A body is held
//! when it touches the ground, or touches a body that is held. What is left
//! hangs in the air, and touching leftovers are reported together as one
//! [`Island`].
//!
//! - **In a running app, no code:** `ENGINE_FLOATING=1` (or a radius in
//!   metres) prints what hangs round the camera and marks it with cyan
//!   posts, the way `ENGINE_ZFIGHT` does for flicker.
//! - **In code:** [`World::find_floating`](crate::world::World::find_floating).
//! - **In a test, without a window:** a [`FloatCheck`]:
//!
//! ```
//! use engine::floating::FloatCheck;
//! use engine::prelude::*;
//!
//! let table = Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), rgb(90, 70, 50)).unwrap();
//! let mut check = FloatCheck::on_level(0.0);
//! check.add("table", &table, Place::default());
//! check.add("cup", &Shape::ball((0.0, 1.05, 0.0), 0.05, rgb(200, 200, 200)).unwrap(), Place::default());
//! check.run().assert_clean();
//!
//! check.add("lost cup", &Shape::ball((0.0, 1.5, 0.0), 0.05, rgb(200, 200, 200)).unwrap(), Place::default());
//! assert_eq!(check.run().islands.len(), 1);
//! ```
//!
//! The finder cannot know what floats on purpose (a wisp, a rune, a flame).
//! Shining things are reported apart ([`Island::glows`]) and do not make a
//! report unclean; the rest is for the caller to leave out by name.

use crate::fast_map::HashMap;
use crate::mesh::{BuiltMesh, Mesh};
use crate::place::Place;
use crate::platform::time::{Duration, Instant};
use glam::{DVec3, IVec3, Mat4, Vec3};
use rayon::prelude::*;
use std::fmt;
use std::sync::{Arc, OnceLock};

/// How near is "touching", and how small is too small to matter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Bodies closer than this (m) hold each other.
    pub touch: f32,
    /// A body this near the ground (m) stands on it.
    pub ground: f32,
    /// Islands smaller than this across (m) are not reported.
    pub min_size: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            touch: 0.02,
            ground: 0.06,
            min_size: 0.05,
        }
    }
}

/// How far from an island its nearest neighbour is looked for (m).
const NEAREST_M: f32 = 0.6;
/// How far under an island the ground is looked for (m).
const DROP_M: f32 = 30.0;
/// Surfaces brighter than this shine by themselves (flames, runes).
const GLOW: f32 = 1.0;

/// Whether a world position is inside the ground.
pub type Solid<'a> = dyn Fn(Vec3) -> bool + Sync + 'a;

/// Things that hang together, and in the air.
#[derive(Clone, Debug)]
pub struct Island {
    pub lo: Vec3,
    pub hi: Vec3,
    /// How many bodies it is made of, and their triangles.
    pub bodies: usize,
    pub triangles: usize,
    /// Distinct sources (indices into [`FloatReport::sources`]).
    pub sources: Vec<u32>,
    /// How far the nearest other body is, when within 0.6 m.
    pub nearest: Option<f32>,
    /// How far down the ground is, when within 30 m.
    pub drop: Option<f32>,
    /// All of it shines by itself: a flame, a rune, a wisp.
    pub glows: bool,
}

impl Island {
    pub fn centre(&self) -> Vec3 {
        (self.lo + self.hi) * 0.5
    }

    /// Longest side of its box (m).
    pub fn size(&self) -> f32 {
        (self.hi - self.lo).max_element()
    }
}

/// What a check found.
#[derive(Clone, Debug, Default)]
pub struct FloatReport {
    /// Bodies checked.
    pub bodies: usize,
    /// Biggest first.
    pub islands: Vec<Island>,
    pub sources: Vec<String>,
    /// What was left out, and why.
    pub notes: Vec<String>,
    pub elapsed: Duration,
}

impl FloatReport {
    /// Islands that do not shine by themselves.
    pub fn hanging(&self) -> impl Iterator<Item = &Island> {
        self.islands.iter().filter(|i| !i.glows)
    }

    pub fn is_clean(&self) -> bool {
        self.hanging().next().is_none()
    }

    pub fn source_name(&self, source: u32) -> &str {
        self.sources
            .get(source as usize)
            .map(String::as_str)
            .unwrap_or("?")
    }

    /// The headline and up to `max` islands, one per line.
    pub fn summary(&self, max: usize) -> String {
        let hanging = self.hanging().count();
        let mut s = format!(
            "floating: {} bodies checked in {:.0} ms, {} hang in the air ({} more shine by themselves)",
            self.bodies,
            self.elapsed.as_secs_f64() * 1000.0,
            hanging,
            self.islands.len() - hanging,
        );
        for note in &self.notes {
            s.push_str(&format!("\n  note: {note}"));
        }
        for i in self.hanging().take(max) {
            let (c, d) = (i.centre(), i.hi - i.lo);
            let names: Vec<&str> = (i.sources.iter().take(3))
                .map(|k| self.source_name(*k))
                .collect();
            s.push_str(&format!(
                "\n  at ({:.2}, {:.2}, {:.2})  {:.2} x {:.2} x {:.2} m  {}  {}  {}{}",
                c.x,
                c.y,
                c.z,
                d.x,
                d.y,
                d.z,
                match i.nearest {
                    Some(n) => format!("{n:.2} m off its neighbour"),
                    None => "nothing near".into(),
                },
                match i.drop {
                    Some(h) => format!("{h:.2} m over the ground"),
                    None => "no ground under it".into(),
                },
                names.join(" + "),
                if i.bodies > 1 {
                    format!("  ({} bodies)", i.bodies)
                } else {
                    String::new()
                },
            ));
        }
        if hanging > max {
            s.push_str(&format!("\n  ... and {} more", hanging - max));
        }
        s
    }

    /// Panics with the biggest islands if anything hangs in the air. For tests.
    #[track_caller]
    pub fn assert_clean(&self) {
        if !self.is_clean() {
            panic!("{}", self.summary(12));
        }
    }
}

impl fmt::Display for FloatReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary(25))
    }
}

/// One mesh standing somewhere.
pub(crate) struct Standing<'a> {
    pub mesh: &'a BuiltMesh,
    pub transform: Mat4,
    pub source: u32,
    /// Look at its connected pieces one by one (a copy of an instanced
    /// model is one body: its leaves need not touch their twigs).
    pub split: bool,
    pub glows: bool,
}

/// The triangles of one connected piece of a mesh, in the mesh's own space.
pub(crate) struct Piece {
    /// Corner indices, three a triangle.
    pub corners: Vec<u32>,
    /// Its points, the lowest first (what stands on the ground is low).
    points: Vec<u32>,
    pub lo: Vec3,
    pub hi: Vec3,
}

impl Piece {
    fn new(mesh: &BuiltMesh, corners: Vec<u32>) -> Self {
        let mut points = corners.clone();
        points.sort_unstable();
        points.dedup();
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for &i in &points {
            let p = mesh.positions[i as usize];
            lo = lo.min(p);
            hi = hi.max(p);
        }
        points.sort_by(|a, b| {
            let y = |i: &u32| mesh.positions[*i as usize].y;
            y(a).total_cmp(&y(b))
        });
        Self {
            corners,
            points,
            lo,
            hi,
        }
    }
}

/// The pieces of `mesh`: triangles that share a corner position. `split`
/// off gives the whole mesh as one.
pub(crate) fn pieces(mesh: &BuiltMesh, split: bool) -> Vec<Piece> {
    let good: Vec<u32> = mesh
        .indices
        .chunks_exact(3)
        .filter(|t| {
            t.iter().all(|&i| {
                mesh.positions
                    .get(i as usize)
                    .is_some_and(|p| p.is_finite())
            })
        })
        .flatten()
        .copied()
        .collect();
    if good.is_empty() {
        return Vec::new();
    }
    if !split {
        return vec![Piece::new(mesh, good)];
    }
    let mut at: HashMap<IVec3, u32> = HashMap::default();
    let mut parent: Vec<u32> = (0..mesh.positions.len() as u32).collect();
    for &i in &good {
        // A tenth of a millimetre: corners meant to be one point.
        let key = (mesh.positions[i as usize] * 1e4).round().as_ivec3();
        let first = *at.entry(key).or_insert(i);
        join(&mut parent, first, i);
    }
    for t in good.chunks_exact(3) {
        join(&mut parent, t[0], t[1]);
        join(&mut parent, t[0], t[2]);
    }
    let mut order: HashMap<u32, usize> = HashMap::default();
    let mut lists: Vec<Vec<u32>> = Vec::new();
    for t in good.chunks_exact(3) {
        let root = root(&mut parent, t[0]);
        let k = *order.entry(root).or_insert_with(|| {
            lists.push(Vec::new());
            lists.len() - 1
        });
        lists[k].extend_from_slice(t);
    }
    lists.into_iter().map(|l| Piece::new(mesh, l)).collect()
}

fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

fn join(parent: &mut [u32], a: u32, b: u32) {
    let (a, b) = (root(parent, a), root(parent, b));
    if a != b {
        parent[b as usize] = a;
    }
}

type Tri = [Vec3; 3];

/// One body of the scene, relative to the check's origin.
struct Body<'a> {
    standing: &'a Standing<'a>,
    piece: Arc<Vec<Piece>>,
    index: usize,
    lo: Vec3,
    hi: Vec3,
    shape: OnceLock<Shape>,
}

/// A body's triangles where they stand, with a grid to look them up.
struct Shape {
    tris: Vec<Tri>,
    cell: f32,
    grid: HashMap<IVec3, Vec<u32>>,
}

/// Triangles reaching over more cells than this go in the grid's open list.
const WIDE: i32 = 64;

impl Shape {
    fn new(tris: Vec<Tri>, size: f32) -> Self {
        let cell = (size / 24.0).clamp(0.15, 8.0);
        let mut grid: HashMap<IVec3, Vec<u32>> = HashMap::default();
        for (k, t) in tris.iter().enumerate() {
            let (lo, hi) = tri_box(t);
            let (a, b) = (cell_of(lo, cell), cell_of(hi, cell));
            let n = b - a + IVec3::ONE;
            if n.x.saturating_mul(n.y).saturating_mul(n.z) > WIDE {
                grid.entry(IVec3::MAX).or_default().push(k as u32);
                continue;
            }
            for_cells(a, b, |c| grid.entry(c).or_default().push(k as u32));
        }
        Self { tris, cell, grid }
    }

    /// Calls `f` with every triangle that may reach into the box until it
    /// returns true; whether it did. A triangle may come more than once.
    fn any_near(&self, lo: Vec3, hi: Vec3, mut f: impl FnMut(&Tri) -> bool) -> bool {
        let mut look = |list: &Vec<u32>| {
            list.iter().any(|&k| {
                let t = &self.tris[k as usize];
                let (a, b) = tri_box(t);
                a.cmple(hi).all() && b.cmpge(lo).all() && f(t)
            })
        };
        if self.grid.get(&IVec3::MAX).is_some_and(&mut look) {
            return true;
        }
        let (a, b) = (cell_of(lo, self.cell), cell_of(hi, self.cell));
        let n = (b - a + IVec3::ONE).as_i64vec3();
        if n.x * n.y * n.z > self.grid.len() as i64 {
            return (self.grid.iter())
                .any(|(c, list)| c.cmpge(a).all() && c.cmple(b).all() && look(list));
        }
        for x in a.x..=b.x {
            for y in a.y..=b.y {
                for z in a.z..=b.z {
                    if self.grid.get(&IVec3::new(x, y, z)).is_some_and(&mut look) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Whether `p` is inside this (closed) shape: a ray crosses it an odd
    /// number of times.
    fn holds(&self, p: Vec3) -> bool {
        // Askew, so it does not run along edges of things built square.
        let dir = Vec3::new(0.137, 0.971, 0.194).normalize();
        let hits = (self.tris.iter())
            .filter(|t| pierces(p, p + dir * 1e4, t))
            .count();
        hits % 2 == 1
    }
}

fn cell_of(p: Vec3, cell: f32) -> IVec3 {
    (p / cell).floor().as_ivec3()
}

fn for_cells(a: IVec3, b: IVec3, mut f: impl FnMut(IVec3)) {
    for x in a.x..=b.x {
        for y in a.y..=b.y {
            for z in a.z..=b.z {
                f(IVec3::new(x, y, z));
            }
        }
    }
}

fn tri_box(t: &Tri) -> (Vec3, Vec3) {
    (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]))
}

impl Body<'_> {
    fn points(&self) -> impl Iterator<Item = u32> + '_ {
        self.piece[self.index].points.iter().copied()
    }

    fn to_world(&self, origin: DVec3) -> impl Fn(u32) -> Vec3 + '_ {
        let m = self.standing.transform.as_dmat4();
        move |i| {
            let p = self.standing.mesh.positions[i as usize].as_dvec3();
            (m.transform_point3(p) - origin).as_vec3()
        }
    }

    fn shape(&self, origin: DVec3) -> &Shape {
        self.shape.get_or_init(|| {
            let at = self.to_world(origin);
            let tris = (self.piece[self.index].corners.chunks_exact(3))
                .map(|t| [at(t[0]), at(t[1]), at(t[2])])
                .collect();
            Shape::new(tris, (self.hi - self.lo).max_element())
        })
    }

    fn near(&self, other: &Body, reach: f32) -> bool {
        (self.lo - reach).cmple(other.hi).all() && (self.hi + reach).cmpge(other.lo).all()
    }

    fn touches(&self, other: &Body, origin: DVec3, reach: f32) -> bool {
        // Walk the smaller one's triangles through the larger one's grid.
        let (a, b) = (self.shape(origin), other.shape(origin));
        let (a, b) = if a.tris.len() <= b.tris.len() {
            (a, b)
        } else {
            (b, a)
        };
        a.tris.iter().any(|t| {
            let (lo, hi) = tri_box(t);
            b.any_near(lo - reach, hi + reach, |u| within(t, u, reach))
        })
    }

    /// Whether one holds the other: they touch, or one is wholly inside the
    /// other (closed) one, where nobody sees that they do not.
    fn joins(&self, other: &Body, origin: DVec3, reach: f32) -> bool {
        self.touches(other, origin, reach)
            || self.inside(other, origin)
            || other.inside(self, origin)
    }

    /// Wholly inside `other`; for bodies that do not touch.
    fn inside(&self, other: &Body, origin: DVec3) -> bool {
        other.lo.cmple(self.lo).all()
            && other.hi.cmpge(self.hi).all()
            && (self.shape(origin).tris.first()).is_some_and(|t| other.shape(origin).holds(t[0]))
    }

    /// The distance to `other`, if under `reach`.
    fn distance(&self, other: &Body, origin: DVec3, reach: f32) -> Option<f32> {
        let mut best = reach;
        let b = other.shape(origin);
        for t in &self.shape(origin).tris {
            let (lo, hi) = tri_box(t);
            b.any_near(lo - best, hi + best, |u| {
                best = best.min(tri_distance(t, u));
                false
            });
        }
        (best < reach).then_some(best)
    }
}

/// Whether the segment `a`..`b` goes through the triangle.
fn pierces(a: Vec3, b: Vec3, t: &Tri) -> bool {
    let (e1, e2, d) = (t[1] - t[0], t[2] - t[0], b - a);
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-12 {
        return false;
    }
    let s = a - t[0];
    let u = s.dot(h) / det;
    let q = s.cross(e1);
    let v = d.dot(q) / det;
    let w = e2.dot(q) / det;
    u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&w)
}

fn within(a: &Tri, b: &Tri, reach: f32) -> bool {
    tri_distance(a, b) <= reach
}

fn tri_distance(a: &Tri, b: &Tri) -> f32 {
    let mut best = f32::INFINITY;
    for i in 0..3 {
        let (p, q) = (a[i], a[(i + 1) % 3]);
        let (r, s) = (b[i], b[(i + 1) % 3]);
        if pierces(p, q, b) || pierces(r, s, a) {
            return 0.0;
        }
        best = best.min(point_triangle(p, b)).min(point_triangle(r, a));
        for j in 0..3 {
            best = best.min(segments(p, q, b[j], b[(j + 1) % 3]));
        }
    }
    best
}

/// Distance from a point to a triangle (Ericson, Real-Time Collision
/// Detection, 5.1.5).
fn point_triangle(p: Vec3, t: &Tri) -> f32 {
    let [a, b, c] = *t;
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return p.distance(a);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return p.distance(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return p.distance(a + ab * (d1 / (d1 - d3)));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return p.distance(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return p.distance(a + ac * (d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        return p.distance(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let sum = va + vb + vc;
    if sum.abs() < 1e-20 {
        // A sliver without area: its edges are what there is of it.
        return p.distance(a).min(p.distance(b)).min(p.distance(c));
    }
    p.distance(a + ab * (vb / sum) + ac * (vc / sum))
}

/// Distance between the segments `p`..`q` and `r`..`s`.
fn segments(p: Vec3, q: Vec3, r: Vec3, s: Vec3) -> f32 {
    let (d1, d2, w) = (q - p, s - r, p - r);
    let (a, e, f) = (d1.length_squared(), d2.length_squared(), d2.dot(w));
    let (t, u);
    if a <= 1e-12 && e <= 1e-12 {
        return p.distance(r);
    }
    if a <= 1e-12 {
        t = 0.0;
        u = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(w);
        if e <= 1e-12 {
            u = 0.0;
            t = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let den = a * e - b * b;
            let t0 = if den > 1e-12 {
                ((b * f - c * e) / den).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let u0 = (b * t0 + f) / e;
            u = u0.clamp(0.0, 1.0);
            t = if u0 == u {
                t0
            } else {
                ((b * u - c) / a).clamp(0.0, 1.0)
            };
        }
    }
    (p + d1 * t).distance(r + d2 * u)
}

/// Whether the ground is within `reach` of `p`.
fn at_ground(solid: &Solid, p: Vec3, reach: f32) -> bool {
    solid(p)
        || [
            Vec3::NEG_Y,
            Vec3::Y,
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Z,
            Vec3::NEG_Z,
        ]
        .into_iter()
        .any(|d| solid(p + d * reach))
}

/// Longest step between two looks at the ground along an edge (m).
const EDGE_STEP: f32 = 0.5;

fn stands(body: &Body, origin: DVec3, solid: &Solid, reach: f32) -> bool {
    let at = body.to_world(origin);
    let world = |p: Vec3| (p.as_dvec3() + origin).as_vec3();
    if body.points().any(|i| at_ground(solid, world(at(i)), reach)) {
        return true;
    }
    // A long beam may lie across a rise with both ends in the air.
    let small = (body.hi - body.lo).max_element() <= EDGE_STEP;
    !small
        && (body.piece[body.index].corners.chunks_exact(3)).any(|t| {
            let p = [at(t[0]), at(t[1]), at(t[2])];
            (0..3).any(|k| {
                let (a, b) = (p[k], p[(k + 1) % 3]);
                let n = (a.distance(b) / EDGE_STEP).ceil() as usize;
                (1..n).any(|s| at_ground(solid, world(a.lerp(b, s as f32 / n as f32)), reach))
            })
        })
}

/// Cells of the broad search (m).
const BROAD: f32 = 4.0;

/// Where every body is, to find who is near whom.
struct Broad {
    cells: HashMap<IVec3, Vec<u32>>,
    /// Bodies over very many cells.
    wide: Vec<u32>,
}

impl Broad {
    fn new(bodies: &[Body]) -> Self {
        let mut cells: HashMap<IVec3, Vec<u32>> = HashMap::default();
        let mut wide = Vec::new();
        for (k, b) in bodies.iter().enumerate() {
            let (lo, hi) = (cell_of(b.lo, BROAD), cell_of(b.hi, BROAD));
            let n = (hi - lo + IVec3::ONE).as_i64vec3();
            if n.x * n.y * n.z > 512 {
                wide.push(k as u32);
            } else {
                for_cells(lo, hi, |c| cells.entry(c).or_default().push(k as u32));
            }
        }
        Self { cells, wide }
    }

    fn near(&self, bodies: &[Body], k: usize, reach: f32) -> Vec<u32> {
        let b = &bodies[k];
        let (lo, hi) = (cell_of(b.lo - reach, BROAD), cell_of(b.hi + reach, BROAD));
        let n = (hi - lo + IVec3::ONE).as_i64vec3();
        let mut out: Vec<u32> = if n.x * n.y * n.z > 4096 {
            (0..bodies.len() as u32).collect()
        } else {
            let mut out = self.wide.clone();
            for_cells(lo, hi, |c| {
                if let Some(list) = self.cells.get(&c) {
                    out.extend_from_slice(list);
                }
            });
            out.sort_unstable();
            out.dedup();
            out
        };
        out.retain(|&o| o as usize != k && b.near(&bodies[o as usize], reach));
        out
    }
}

/// What hangs in the air among `standing`. `origin`: about the middle of it
/// (distances are measured from there, so they stay exact far out).
pub(crate) fn find(
    standing: &[Standing],
    origin: DVec3,
    solid: &Solid,
    opt: &Options,
) -> FloatReport {
    let started = Instant::now();
    // The pieces of each mesh once, however many copies stand about.
    type Key = (usize, bool);
    let key = |s: &Standing| -> Key { (std::ptr::from_ref(s.mesh) as usize, s.split) };
    let mut meshes: HashMap<Key, &BuiltMesh> = HashMap::default();
    for s in standing {
        meshes.insert(key(s), s.mesh);
    }
    let cut: HashMap<Key, Arc<Vec<Piece>>> = meshes
        .into_par_iter()
        .map(|(k, m)| (k, Arc::new(pieces(m, k.1))))
        .collect();
    let bodies: Vec<Body> = standing
        .iter()
        .flat_map(|s| {
            let piece = &cut[&key(s)];
            let m = s.transform.as_dmat4();
            (0..piece.len()).map(move |index| {
                let p = &piece[index];
                let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
                for c in 0..8 {
                    let pick = |bit: usize, a: f32, b: f32| if c >> bit & 1 == 0 { a } else { b };
                    let corner = Vec3::new(
                        pick(0, p.lo.x, p.hi.x),
                        pick(1, p.lo.y, p.hi.y),
                        pick(2, p.lo.z, p.hi.z),
                    );
                    let q = (m.transform_point3(corner.as_dvec3()) - origin).as_vec3();
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
                Body {
                    standing: s,
                    piece: piece.clone(),
                    index,
                    lo,
                    hi,
                    shape: OnceLock::new(),
                }
            })
        })
        .collect();

    let mut held: Vec<bool> = bodies
        .par_iter()
        .map(|b| stands(b, origin, solid, opt.ground))
        .collect();
    let broad = Broad::new(&bodies);
    let mut loose: Vec<(usize, Vec<u32>)> = (0..bodies.len())
        .into_par_iter()
        .filter(|&k| !held[k])
        .map(|k| (k, broad.near(&bodies, k, opt.touch)))
        .collect();
    // Wave after wave: what touches something held is held. `new` marks
    // the bodies held since the last wave, the only ones worth a look.
    let mut new = held.clone();
    loop {
        let caught: Vec<usize> = loose
            .par_iter()
            .filter(|(k, near)| {
                near.iter().any(|&o| {
                    new[o as usize] && bodies[*k].joins(&bodies[o as usize], origin, opt.touch)
                })
            })
            .map(|(k, _)| *k)
            .collect();
        if caught.is_empty() {
            break;
        }
        new.fill(false);
        for k in caught {
            held[k] = true;
            new[k] = true;
        }
        loose.retain(|(k, _)| !held[*k]);
    }

    // Leftovers that touch are one island.
    let mut parent: Vec<u32> = (0..bodies.len() as u32).collect();
    let links: Vec<(u32, u32)> = loose
        .par_iter()
        .flat_map_iter(|(k, near)| {
            let (k, bodies, held) = (*k, &bodies, &held);
            near.iter()
                .filter(move |&&o| {
                    (o as usize) > k
                        && !held[o as usize]
                        && bodies[k].joins(&bodies[o as usize], origin, opt.touch)
                })
                .map(move |&o| (k as u32, o))
        })
        .collect();
    for (a, b) in links {
        join(&mut parent, a, b);
    }
    let mut groups: std::collections::BTreeMap<u32, Vec<usize>> = Default::default();
    for (k, _) in &loose {
        groups
            .entry(root(&mut parent, *k as u32))
            .or_default()
            .push(*k);
    }
    let mut islands: Vec<Island> = groups
        .into_values()
        .collect::<Vec<_>>()
        .par_iter()
        .filter_map(|group| island(group, &bodies, &broad, origin, solid, opt))
        .collect();
    islands.sort_by(|a, b| b.size().total_cmp(&a.size()));
    FloatReport {
        bodies: bodies.len(),
        islands,
        sources: Vec::new(),
        notes: Vec::new(),
        elapsed: started.elapsed(),
    }
}

/// The report of one group of loose bodies, unless it is too small.
fn island(
    group: &[usize],
    bodies: &[Body],
    broad: &Broad,
    origin: DVec3,
    solid: &Solid,
    opt: &Options,
) -> Option<Island> {
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let (mut lowest, mut triangles) = (Vec3::INFINITY, 0);
    let mut sources: Vec<u32> = Vec::new();
    for &k in group {
        let shape = bodies[k].shape(origin);
        triangles += shape.tris.len();
        for p in shape.tris.iter().flatten() {
            lo = lo.min(*p);
            hi = hi.max(*p);
            if p.y < lowest.y {
                lowest = *p;
            }
        }
        sources.push(bodies[k].standing.source);
    }
    if (hi - lo).max_element() < opt.min_size {
        return None;
    }
    sources.sort_unstable();
    sources.dedup();
    let mut nearest: Option<f32> = None;
    // Enough of a big group to say how far off it is.
    for &k in group.iter().take(64) {
        for o in broad.near(bodies, k, NEAREST_M) {
            if group.contains(&(o as usize)) {
                continue;
            }
            let reach = nearest.unwrap_or(NEAREST_M);
            if let Some(d) = bodies[k].distance(&bodies[o as usize], origin, reach) {
                nearest = Some(d);
            }
        }
    }
    let foot = (lowest.as_dvec3() + origin).as_vec3();
    let drop = (0..(DROP_M / 0.05) as usize)
        .map(|s| s as f32 * 0.05)
        .find(|d| solid(foot - Vec3::Y * *d));
    let world = |p: Vec3| (p.as_dvec3() + origin).as_vec3();
    Some(Island {
        lo: world(lo),
        hi: world(hi),
        bodies: group.len(),
        triangles,
        sources,
        nearest,
        drop,
        glows: group.iter().all(|&k| bodies[k].standing.glows),
    })
}

/// Whether a mesh shines by itself.
pub(crate) fn shines(mesh: &BuiltMesh) -> bool {
    mesh.surface.emission > GLOW
        || (!mesh.surface_overrides.is_empty()
            && (0..mesh.positions.len())
                .all(|i| mesh.surface_overrides.at_or(i, mesh.surface).emission > GLOW))
}

/// Collects meshes over a ground and checks them together. No window or GPU
/// needed. See the [module](self) for an example.
pub struct FloatCheck {
    meshes: Vec<(BuiltMesh, Mat4)>,
    sources: Vec<String>,
    solid: Box<Solid<'static>>,
    options: Options,
}

impl FloatCheck {
    /// Over ground that is solid where `solid` says so.
    pub fn new(solid: impl Fn(Vec3) -> bool + Sync + 'static) -> Self {
        Self {
            meshes: Vec::new(),
            sources: Vec::new(),
            solid: Box::new(solid),
            options: Options::default(),
        }
    }

    /// Over level ground at height `y`.
    pub fn on_level(y: f32) -> Self {
        Self::new(move |p| p.y <= y)
    }

    pub fn options(mut self, options: Options) -> Self {
        self.options = options;
        self
    }

    pub fn add(&mut self, name: impl Into<String>, mesh: &Mesh, place: Place) {
        self.add_built(name, mesh.build(), place.to_matrix());
    }

    pub fn add_built(&mut self, name: impl Into<String>, mesh: BuiltMesh, transform: Mat4) {
        self.meshes.push((mesh, transform));
        self.sources.push(name.into());
    }

    pub fn run(&self) -> FloatReport {
        let standing: Vec<Standing> = (self.meshes.iter().enumerate())
            .map(|(k, (mesh, transform))| Standing {
                mesh,
                transform: *transform,
                source: k as u32,
                split: true,
                glows: shines(mesh),
            })
            .collect();
        let origin =
            (self.meshes.first()).map_or(DVec3::ZERO, |(_, m)| m.w_axis.truncate().as_dvec3());
        let mut report = find(&standing, origin, &*self.solid, &self.options);
        report.sources = self.sources.clone();
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;
    use crate::mesh::Shape as Make;

    fn cube(at: (f32, f32, f32), size: f32) -> Mesh {
        Make::box_at(at, (size, size, size), rgb(120, 120, 120)).unwrap()
    }

    #[test]
    fn a_stack_stands_and_a_stone_beside_it_hangs() {
        let mut c = FloatCheck::on_level(0.0);
        for k in 0..5 {
            c.add(
                "stack",
                &cube((0.0, 0.5 + k as f32, 0.0), 1.0),
                Place::default(),
            );
        }
        c.run().assert_clean();
        // One mesh, two pieces: the second 10 cm off the stack.
        let mut both = cube((0.0, 5.5, 0.0), 1.0);
        both.append_translated(&cube((0.0, 0.0, 0.0), 0.5), Vec3::new(0.85, 5.5, 0.0))
            .unwrap();
        c.add("ledge", &both, Place::default());
        let r = c.run();
        assert_eq!(r.islands.len(), 1, "{r}");
        let i = &r.islands[0];
        assert!((i.size() - 0.5).abs() < 1e-3 && !i.glows, "{r}");
        assert!((i.nearest.unwrap() - 0.1).abs() < 1e-3, "{r}");
        assert!((i.drop.unwrap() - 5.25).abs() < 0.06, "{r}");
        assert_eq!(r.source_name(i.sources[0]), "ledge");
    }

    #[test]
    fn crossing_beams_hold_each_other_without_a_shared_corner() {
        let mut c = FloatCheck::on_level(0.0);
        let beam = |size| Make::box_at((0.0, 0.0, 0.0), size, rgb(90, 70, 50)).unwrap();
        c.add("post", &beam((0.2, 4.0, 0.2)), Place::new(0.0, 2.0, 0.0));
        c.add("arm", &beam((6.0, 0.1, 0.1)), Place::new(1.0, 3.0, 0.0));
        // Hangs from the arm's far end.
        c.add("lamp", &beam((0.3, 0.3, 0.3)), Place::new(3.8, 2.8, 0.0));
        c.run().assert_clean();
        c.add("bird", &beam((0.3, 0.3, 0.3)), Place::new(3.8, 3.8, 0.0));
        assert_eq!(c.run().hanging().count(), 1);
    }

    #[test]
    fn a_beam_over_a_ridge_lies_on_it() {
        let c = |lift: f32| {
            let mut c = FloatCheck::new(|p: Vec3| p.y <= 1.0 - p.x.abs());
            let beam = Make::box_at((0.0, 0.0, 0.0), (8.0, 0.1, 0.1), rgb(90, 70, 50)).unwrap();
            c.add("beam", &beam, Place::new(0.0, 1.05 + lift, 0.0));
            c.run()
        };
        c(0.0).assert_clean();
        assert!(!c(0.3).is_clean());
    }

    #[test]
    fn what_is_inside_a_block_is_held_by_it_and_a_flame_is_told_apart() {
        let mut c = FloatCheck::on_level(0.0);
        c.add("block", &cube((0.0, 1.0, 0.0), 2.0), Place::default());
        c.add("core", &cube((0.1, 1.1, 0.0), 0.4), Place::default());
        let r = c.run();
        assert!(r.is_clean() && r.islands.is_empty(), "{r}");
        // What hangs takes along what is inside it.
        c.add("crate", &cube((5.0, 1.0, 0.0), 1.0), Place::default());
        c.add("ware", &cube((5.0, 1.0, 0.0), 0.4), Place::default());
        let r = c.run();
        assert!(r.islands.len() == 1 && r.islands[0].bodies == 2, "{r}");
        let mut c = FloatCheck::on_level(0.0);
        let mut flame = cube((0.0, 3.0, 0.0), 0.3);
        flame.set_surface_material(crate::mesh::SurfaceMaterial {
            emission: 3.0,
            ..crate::mesh::SurfaceMaterial::DEFAULT
        });
        c.add("flame", &flame, Place::default());
        let r = c.run();
        assert!(r.is_clean() && r.islands.len() == 1, "{r}");
    }

    #[test]
    fn exact_far_from_the_origin() {
        let mut c = FloatCheck::on_level(40.0);
        let far = |x: f32, y: f32| Place::new(9000.0 + x, 40.0 + y, -7000.0);
        c.add("foot", &cube((0.0, 0.0, 0.0), 1.0), far(0.0, 0.5));
        c.add("near", &cube((0.0, 0.0, 0.0), 1.0), far(0.0, 1.5));
        c.add("off", &cube((0.0, 0.0, 0.0), 1.0), far(0.0, 2.6));
        let r = c.run();
        assert_eq!(r.islands.len(), 1, "{r}");
        assert!((r.islands[0].nearest.unwrap() - 0.1).abs() < 5e-3, "{r}");
    }
}
