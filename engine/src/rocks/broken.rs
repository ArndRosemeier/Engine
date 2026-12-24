//! Broken rock: a loose stone cut from planes, so its faces are flat and
//! its edges sharp. A block parts along its bed and two joints, loses its
//! corners to a few larger breaks and its edges to many small chips, and a
//! lower bed or two stands a hand's breadth out of its side.
use super::{noise3, Rng, RockShape};
use glam::Vec3;

/// How a shape breaks. Lengths in metres at the natural size.
struct Breaks {
    /// Half sizes between the two beds and the two pairs of joints.
    size: [f32; 3],
    /// How many corners went, and the share of the reach each took.
    corners: (u32, u32),
    deep: (f32, f32),
    /// How many small chips along the edges.
    chips: u32,
    chip: (f32, f32),
    /// Beds that stand out of its sides, lower than its top.
    beds: u32,
    /// How far the bed lies out of level.
    tip: f32,
    /// How far each side leans in or out by itself: no two are parallel.
    lean: f32,
    /// Share of the height below the ground.
    buried: f32,
    /// How far a face is out of true.
    rough: f32,
}

impl Breaks {
    fn of(shape: RockShape) -> Self {
        match shape {
            RockShape::Slab => Self {
                size: [0.95, 0.34, 0.7],
                corners: (3, 5),
                deep: (0.08, 0.28),
                chips: 18,
                chip: (0.01, 0.045),
                beds: 2,
                tip: 0.2,
                lean: 0.24,
                buried: 0.2,
                rough: 0.024,
            },
            RockShape::Spire => Self {
                size: [0.5, 1.55, 0.46],
                corners: (3, 5),
                deep: (0.08, 0.3),
                chips: 18,
                chip: (0.012, 0.06),
                beds: 2,
                tip: 0.2,
                lean: 0.13,
                buried: 0.1,
                rough: 0.022,
            },
            RockShape::Block | RockShape::Boulder => Self {
                size: [0.74, 0.68, 0.64],
                corners: (3, 5),
                deep: (0.12, 0.34),
                chips: 20,
                chip: (0.012, 0.06),
                beds: 2,
                tip: 0.34,
                lean: 0.24,
                buried: 0.15,
                rough: 0.028,
            },
        }
    }
}

/// Points closer than this are one.
const SAME_M: f32 = 1e-3;

/// How deep the stone goes on below the ground line.
const ROOT_M: f32 = 0.12;

/// One cut: what lies within `p.dot(n) <= d` stays.
#[derive(Clone, Copy)]
struct Plane {
    n: Vec3,
    d: f32,
}

/// An edge: its ends and the way out between its two faces.
struct Edge {
    ends: [Vec3; 2],
    out: Vec3,
}

/// A closed convex piece as its flat faces, each a ring of points
/// counter-clockwise seen from outside.
struct Piece {
    faces: Vec<Vec<Vec3>>,
    normals: Vec<Vec3>,
}

impl Piece {
    /// A cube far larger than any rock, to cut from.
    fn uncut() -> Self {
        let mut piece = Self {
            faces: vec![],
            normals: vec![],
        };
        for (axis, u) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
            for n in [axis, -axis] {
                let v = n.cross(u);
                piece.normals.push(n);
                piece.faces.push(
                    [n + u + v, n - u + v, n - u - v, n + u - v]
                        .map(|p| p * 6.0)
                        .to_vec(),
                );
            }
        }
        piece
    }

    fn cut(&mut self, plane: Plane) {
        let over = |p: Vec3| p.dot(plane.n) - plane.d;
        if !self.faces.iter().flatten().any(|&p| over(p) > 0.1 * SAME_M) {
            return;
        }
        let (mut faces, mut normals, mut rim) = (vec![], vec![], vec![]);
        for (ring, normal) in self.faces.iter().zip(&self.normals) {
            let mut kept: Vec<Vec3> = vec![];
            for (i, &a) in ring.iter().enumerate() {
                let b = ring[(i + 1) % ring.len()];
                let (ha, hb) = (over(a), over(b));
                if ha <= 0.0 {
                    kept.push(a);
                }
                if (ha <= 0.0) != (hb <= 0.0) {
                    let at = a + (b - a) * (ha / (ha - hb));
                    kept.push(at);
                    rim.push(at);
                }
            }
            if tidy(&mut kept) {
                faces.push(kept);
                normals.push(*normal);
            }
        }
        // The new face, its rim put in order round its middle.
        let middle = rim.iter().sum::<Vec3>() / rim.len().max(1) as f32;
        let u = plane.n.any_orthonormal_vector();
        let v = plane.n.cross(u);
        let angle = |p: &Vec3| (*p - middle).dot(v).atan2((*p - middle).dot(u));
        rim.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
        if tidy(&mut rim) {
            faces.push(rim);
            normals.push(plane.n);
        }
        (self.faces, self.normals) = (faces, normals);
    }

    /// How far it goes out along `n`.
    fn reach(&self, n: Vec3) -> f32 {
        self.faces
            .iter()
            .flatten()
            .map(|p| p.dot(n))
            .fold(f32::MIN, f32::max)
    }

    /// One of the edges a chip can come off, by a roll in 0..1: long enough,
    /// and not on the underside.
    fn open_edge(&self, roll: f32) -> Option<Edge> {
        let mut sides: Vec<(usize, [Vec3; 2])> = vec![];
        for (face, ring) in self.faces.iter().enumerate() {
            let next = ring.iter().cycle().skip(1);
            sides.extend(ring.iter().zip(next).map(|(&a, &b)| (face, [a, b])));
        }
        let start = (roll * sides.len() as f32) as usize;
        let from_there = sides.iter().cycle().skip(start).take(sides.len());
        from_there
            .filter(|(_, ends)| ends[0].distance(ends[1]) > 0.12)
            .find_map(|&(face, ends)| {
                let middle = ends[0] + ends[1];
                let same = |s: &&(usize, [Vec3; 2])| {
                    s.0 != face
                        && (s.1[0] + s.1[1]).distance_squared(middle) < 16.0 * SAME_M * SAME_M
                };
                let &(other, _) = sides.iter().find(same)?;
                let out =
                    (self.normals[face] + self.normals[other]).normalize_or(self.normals[face]);
                (out.y > -0.3).then_some(Edge { ends, out })
            })
    }

    /// Take the edge off: a cut across the way out, `deep` below it.
    fn chip(&mut self, edge: &Edge, aside: Vec3, deep: f32) {
        let n = (edge.out + aside).normalize_or(edge.out);
        let middle = (edge.ends[0] + edge.ends[1]).dot(n) * 0.5;
        // Where a tip stands out past the edge, or the cut runs across a long
        // one, only their end goes.
        let d = (middle - deep).max(self.reach(n) - 2.0 * deep);
        self.cut(Plane { n, d });
    }
}

/// Points that fell together become one; is it still a face?
fn tidy(ring: &mut Vec<Vec3>) -> bool {
    ring.dedup_by(|a, b| a.distance(*b) < SAME_M);
    while ring.len() > 1 && ring[0].distance(ring[ring.len() - 1]) < SAME_M {
        ring.pop();
    }
    ring.len() > 2
}

/// A flat-shaded face of the finished stone.
pub(super) struct Broken {
    pub pos: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

/// The stone of `shape` with its ground at 0. The chips are left off and
/// the faces left whole at detail 0; from there the longest side of a
/// triangle halves with each step.
pub(super) fn broken(shape: RockShape, rng: &mut Rng, nseed: u32, detail: u32) -> Broken {
    let rule = Breaks::of(shape);
    let mut out = Broken {
        pos: vec![],
        normals: vec![],
        tris: vec![],
    };
    let longest = if detail == 0 {
        f32::MAX
    } else {
        1.6 * 0.5f32.powi(detail as i32)
    };
    for piece in pieces(&rule, rng, detail > 0) {
        for ring in &piece.faces {
            face(&mut out, ring, longest, |p| {
                p + askew(nseed, p) * rule.rough
            });
        }
    }
    out
}

/// How a point stands out of its flat face, the same for every face that
/// meets there, so the stone stays closed.
fn askew(seed: u32, p: Vec3) -> Vec3 {
    let wave = |k: f32, salt: u32| {
        let at = |axis: u32| noise3(seed ^ (salt + axis), p * k);
        Vec3::new(at(1), at(2), at(3))
    };
    wave(2.0, 0x100) + wave(5.5, 0x200) * 0.6 + wave(13.0, 0x300) * 0.3
}

fn pieces(rule: &Breaks, rng: &mut Rng, chips: bool) -> Vec<Piece> {
    let aside = |rng: &mut Rng, by: f32| {
        Vec3::new(rng.range(-by, by), rng.range(-by, by), rng.range(-by, by))
    };
    let mut size = || rng.range(0.85, 1.15);
    let s = Vec3::from_array(rule.size) * Vec3::new(size(), size(), size());
    // The bed, nearly level, and two joints that cross askew.
    let tip = rule.tip;
    let bed = Vec3::new(rng.range(-tip, tip), 1.0, rng.range(-tip, tip)).normalize();
    let first = Vec3::new(1.0, rng.range(-0.12, 0.12), 0.0).normalize();
    let across = rng.range(1.15, 1.75);
    let second = Vec3::new(across.cos(), rng.range(-0.12, 0.12), across.sin()).normalize();
    let sides = [
        (bed, s.y, 0.05),
        (first, s.x, rule.lean),
        (second, s.z, rule.lean),
    ];
    let mut planes = vec![];
    for (axis, half, by) in sides {
        for n in [axis, -axis] {
            let n = (n + aside(rng, by)).normalize();
            planes.push(Plane {
                n,
                d: half * rng.range(0.9, 1.08),
            });
        }
    }
    let mut whole = Piece::uncut();
    planes.iter().for_each(|p| whole.cut(*p));
    for k in 0..rng.int(rule.corners.0, rule.corners.1) {
        let mut side = || if rng.float() < 0.5 { -1.0 } else { 1.0 };
        let (x, z) = (side(), side());
        // The first takes a shoulder off the top, whose outline against the
        // sky is otherwise that of a crate.
        let (across, up) = if k == 0 { (0.1, 0.6) } else { (0.35, -0.15) };
        let n = first * x * rng.range(0.35, 1.0) / s.x
            + second * z * rng.range(across, 1.0) / s.z
            + bed * rng.range(up, up + 1.0) / s.y;
        let n = n.normalize();
        let reach = whole.reach(n);
        whole.cut(Plane {
            n,
            d: reach * (1.0 - rng.range(rule.deep.0, rule.deep.1)),
        });
    }
    let mut all = vec![whole];
    for _ in 0..rule.beds {
        let (out, top) = (rng.int(2, 5) as usize, rng.range(0.0, 0.7));
        let mut lower = Piece::uncut();
        for (i, plane) in planes.iter().enumerate() {
            let d = match i {
                0 => s.y * top,
                _ if i == out => plane.d + rng.range(0.07, 0.18),
                _ => plane.d * rng.range(0.6, 0.93),
            };
            lower.cut(Plane {
                n: (plane.n + aside(rng, 0.05)).normalize(),
                d,
            });
        }
        all.push(lower);
    }
    for piece in &mut all {
        for _ in 0..rule.chips {
            // Rolled with or without chips: the same stone at every detail.
            let roll = rng.float();
            let by = aside(rng, 0.35);
            let deep = rng.range(rule.chip.0, rule.chip.1);
            if !chips {
                continue;
            }
            if let Some(edge) = piece.open_edge(roll) {
                piece.chip(&edge, by, deep);
            }
        }
    }
    bed_in(&mut all, rule.buried);
    all
}

/// Sink the stone into the ground, which is then at 0, and cut off what
/// nobody ever sees.
fn bed_in(all: &mut [Piece], buried: f32) {
    let points = all.iter().flat_map(|p| p.faces.iter().flatten());
    let (low, high) = points.fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p.y), h.max(p.y)));
    let ground = low + (high - low) * buried;
    for piece in all {
        piece.cut(Plane {
            n: -Vec3::Y,
            d: ROOT_M - ground,
        });
        piece.faces.iter_mut().flatten().for_each(|p| p.y -= ground);
    }
}

/// Lay one face: divided until no side is longer than `longest` (each side
/// by its own length alone, so two faces divide the edge they share alike),
/// every point put where `place` has it, shaded by its own triangles only.
fn face(out: &mut Broken, ring: &[Vec3], longest: f32, place: impl Fn(Vec3) -> Vec3) {
    let middle = ring.iter().sum::<Vec3>() / ring.len() as f32;
    let mut todo: Vec<[Vec3; 3]> = if ring.len() == 3 || longest == f32::MAX {
        (1..ring.len() - 1)
            .map(|i| [ring[0], ring[i], ring[i + 1]])
            .collect()
    } else {
        (0..ring.len())
            .map(|i| [middle, ring[i], ring[(i + 1) % ring.len()]])
            .collect()
    };
    // The points of this face as they lay before they were put in place.
    let start = out.pos.len();
    let mut flat: Vec<Vec3> = vec![];
    let mut index = |p: Vec3, out: &mut Broken| {
        let known = flat.iter().position(|q| q.distance_squared(p) < 1e-8);
        (start
            + known.unwrap_or_else(|| {
                flat.push(p);
                out.pos.push(place(p));
                out.normals.push(Vec3::ZERO);
                flat.len() - 1
            })) as u32
    };
    while let Some([a, b, c]) = todo.pop() {
        let sides = [a.distance(b), b.distance(c), c.distance(a)];
        let long = (0..3)
            .max_by(|&i, &k| sides[i].total_cmp(&sides[k]))
            .unwrap_or(0);
        if sides[long] > longest {
            let [a, b, c] = [[a, b, c], [b, c, a], [c, a, b]][long];
            let half = (a + b) * 0.5;
            todo.extend([[a, half, c], [half, b, c]]);
            continue;
        }
        let ids = [a, b, c].map(|p| index(p, out));
        let [a, b, c] = ids.map(|i| out.pos[i as usize]);
        let n = (b - a).cross(c - a);
        ids.iter().for_each(|&i| out.normals[i as usize] += n);
        out.tris.push(ids);
    }
    for n in &mut out.normals[start..] {
        *n = n.normalize_or(Vec3::Y);
    }
}
