//! What a city is known by: a harbour with its boats, the great church of
//! its old town, and a garden on tall columns over its middle square.
//!
//! Each is built once, of small faces; a cube of the city takes those whose
//! middles lie in it.
use super::facade::{paint, quad, Parts};
use super::plan::{CityPlan, Plant, PlantKind, Zone};
use super::shape;
use crate::color::Color;
use crate::error::EngineResult;
use crate::pieces::PieceCube;
use crate::rng::SplitMix64;
use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// What a face is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stuff {
    Ceramic,
    Stone,
    Metal,
    Tiles,
    Paving,
    Green,
}

struct Face {
    at: [Vec3; 4],
    stuff: Stuff,
    color: Color,
    /// Stands in, far off, for something too thin to be seen there.
    far: bool,
}

/// One work, in the city's own metres.
pub struct Work {
    faces: Vec<Face>,
    pub lo: Vec3,
    pub hi: Vec3,
}

/// Where something is built: its own x along `way`, z to its side.
#[derive(Clone, Copy)]
struct Spot {
    at: Vec3,
    way: Vec2,
}

impl Spot {
    fn to(&self, p: Vec3) -> Vec3 {
        let q = self.way * p.x + self.way.perp() * p.z;
        self.at + Vec3::new(q.x, p.y, q.y)
    }
    fn turn(&self, p: Vec3) -> Vec3 {
        self.to(p) - self.at
    }
}

const LIME: [u8; 3] = [226, 208, 176];
const DARK: [u8; 3] = [30, 34, 42];
const WHITE: [u8; 3] = [240, 240, 236];

/// A builder at a spot.
struct Site<'a> {
    on: Spot,
    faces: &'a mut Vec<Face>,
}

impl Site<'_> {
    /// Four corners in its own metres, seen from where `from` points.
    fn face(&mut self, stuff: Stuff, c: [u8; 3], at: [[f32; 3]; 4], from: [f32; 3]) {
        let p = at.map(Vec3::from);
        let way = (p[2] - p[0]).cross(p[3] - p[1]);
        let order = if way.dot(Vec3::from(from)) >= 0.0 {
            [0, 1, 2, 3]
        } else {
            // A corner drawn to a point stays at the same end.
            [1, 0, 3, 2]
        };
        self.faces.push(Face {
            at: order.map(|i| self.on.to(p[i])),
            stuff,
            color: paint(c, 1.0),
            far: false,
        });
    }

    /// A thin post: four sides near by, two crossed wider ones far off.
    fn mast(&mut self, c: [u8; 3], [x, z]: [f32; 2], [y0, y1]: [f32; 2], half: f32) {
        self.cuboid(
            Stuff::Ceramic,
            c,
            [x - half, y0, z - half],
            [x + half, y1, z + half],
        );
        let (from, w) = (self.faces.len(), 0.3);
        for n in [-1.0f32, 1.0] {
            let p = |s: f32, y: f32| [x + s, y, z];
            self.face(
                Stuff::Ceramic,
                c,
                [p(-w, y0), p(w, y0), p(w, y1), p(-w, y1)],
                [0.0, 0.0, n],
            );
            let p = |s: f32, y: f32| [x, y, z + s];
            self.face(
                Stuff::Ceramic,
                c,
                [p(-w, y0), p(w, y0), p(w, y1), p(-w, y1)],
                [n, 0.0, 0.0],
            );
        }
        for f in &mut self.faces[from..] {
            f.far = true;
        }
    }

    /// A box without a floor.

    fn cuboid(&mut self, stuff: Stuff, c: [u8; 3], lo: [f32; 3], hi: [f32; 3]) {
        let ([a, b, d], [x, y, z]) = (lo, hi);
        self.face(
            stuff,
            c,
            [[a, y, d], [x, y, d], [x, y, z], [a, y, z]],
            [0.0, 1.0, 0.0],
        );
        for (u, n) in [(a, -1.0), (x, 1.0)] {
            self.face(
                stuff,
                c,
                [[u, b, d], [u, b, z], [u, y, z], [u, y, d]],
                [n, 0.0, 0.0],
            );
        }
        for (v, n) in [(d, -1.0), (z, 1.0)] {
            self.face(
                stuff,
                c,
                [[a, b, v], [x, b, v], [x, y, v], [a, y, v]],
                [0.0, 0.0, n],
            );
        }
    }

    /// A round body: radii at heights, `sides` corners round `(x, z)`.
    fn round(
        &mut self,
        stuff: Stuff,
        c: [u8; 3],
        [x, z]: [f32; 2],
        sides: u32,
        rings: &[[f32; 2]],
    ) {
        for i in 0..sides {
            let a = |k: u32| (k as f32 + 0.5) / sides as f32 * TAU;
            let (a0, a1) = (Vec2::from_angle(a(i)), Vec2::from_angle(a(i + 1)));
            for w in rings.windows(2) {
                let ([y0, r0], [y1, r1]) = (w[0], w[1]);
                let p = |d: Vec2, r: f32, y: f32| [x + d.x * r, y, z + d.y * r];
                let out = a0 + a1;
                // Flat rings look up or down, walls out.
                let up = (r0 - r1).signum() * f32::from(u8::from((y1 - y0).abs() < 0.01)) * 9.0;
                self.face(
                    stuff,
                    c,
                    [p(a0, r0, y0), p(a1, r0, y0), p(a1, r1, y1), p(a0, r1, y1)],
                    [out.x, up, out.y],
                );
            }
        }
    }

    /// A window with a pointed head on a wall that looks along z (`n` its
    /// side), or along x if `turned`.
    fn lancet(
        &mut self,
        [s, y]: [f32; 2],
        [wide, high]: [f32; 2],
        wall: f32,
        n: f32,
        turned: bool,
    ) {
        let w = wall + n * 0.06;
        let p = |s: f32, y: f32| if turned { [w, y, s] } else { [s, y, w] };
        let from = if turned { [n, 0.0, 0.0] } else { [0.0, 0.0, n] };
        let (a, b, h) = (s - wide * 0.5, s + wide * 0.5, y + high - wide * 0.9);
        self.face(
            Stuff::Metal,
            DARK,
            [p(a, y), p(b, y), p(b, h), p(a, h)],
            from,
        );
        let (c, k) = (y + high, wide * 0.2);
        let m = h + (c - h) * 0.62;
        self.face(
            Stuff::Metal,
            DARK,
            [p(a, h), p(b, h), p(b - k, m), p(a + k, m)],
            from,
        );
        self.face(
            Stuff::Metal,
            DARK,
            [p(a + k, m), p(b - k, m), p(s, c), p(s, c)],
            from,
        );
    }

    /// Two slopes along x with gables at both ends.
    fn gabled(&mut self, [a, b]: [f32; 2], half: f32, top: f32, rise: f32, turned: bool) {
        let p = |s: f32, y: f32, o: f32| if turned { [o, y, s] } else { [s, y, o] };
        let many = ((b - a) / 9.0).ceil().max(1.0) as u32;
        for i in 0..many {
            let s = |k: u32| a + (b - a) * k as f32 / many as f32;
            let (s0, s1) = (s(i), s(i + 1));
            for n in [-1.0f32, 1.0] {
                let low = top - 0.5;
                let o = n * (half + 0.5);
                self.face(
                    Stuff::Tiles,
                    [214, 190, 174],
                    [
                        p(s0, low, o),
                        p(s1, low, o),
                        p(s1, top + rise, 0.0),
                        p(s0, top + rise, 0.0),
                    ],
                    p(0.0, 1.0, n),
                );
            }
        }
        for (s, n) in [(a + 0.2, -1.0), (b - 0.2, 1.0)] {
            self.face(
                Stuff::Stone,
                LIME,
                [
                    p(s, top, -half),
                    p(s, top, half),
                    p(s, top + rise, 0.0),
                    p(s, top + rise, 0.0),
                ],
                p(n, 0.0, 0.0),
            );
        }
    }
}

fn work(faces: Vec<Face>) -> Option<Work> {
    let all = || faces.iter().flat_map(|f| f.at);
    let lo = all().fold(Vec3::MAX, Vec3::min);
    let hi = all().fold(Vec3::MIN, Vec3::max);
    (!faces.is_empty()).then_some(Work { faces, lo, hi })
}

impl Work {
    pub fn near(&self, lo: Vec3, hi: Vec3) -> bool {
        self.lo.cmplt(hi).all() && self.hi.cmpgt(lo).all()
    }

    /// Adds what of it lies in a cube and is large enough to show there.
    pub fn draw(&self, cube: &PieceCube, parts: &mut Parts) -> EngineResult<()> {
        let (lo, hi) = (cube.min, cube.max());
        let least = if cube.level == 0 {
            0.0
        } else {
            cube.size / 420.0
        };
        for f in self.faces.iter().filter(|f| cube.level > 0 || !f.far) {
            let mid = f.at.iter().sum::<Vec3>() * 0.25;
            if !(mid.cmpge(lo).all() && mid.cmplt(hi).all()) {
                continue;
            }
            let (u, v) = (f.at[1] - f.at[0], f.at[3] - f.at[0]);
            let (w, h) = (u.length().max(f.at[2].distance(f.at[3])), v.length());
            if w.max(h) < least {
                continue;
            }
            // Tiles are laid by their own rows, the rest by metres.
            let k = if f.stuff == Stuff::Tiles {
                1.0 / 3.6
            } else {
                1.0
            };
            let uv = [[0.0, 0.0], [w * k, 0.0], [w * k, h * k], [0.0, h * k]];
            let mesh = match f.stuff {
                Stuff::Ceramic => &mut parts.ceramic,
                Stuff::Stone => &mut parts.stone,
                Stuff::Metal => &mut parts.metal,
                Stuff::Tiles => &mut parts.tiles,
                Stuff::Paving => &mut parts.paving,
                Stuff::Green => &mut parts.green,
            };
            quad(mesh, f.at.map(|p| p - lo), uv, f.color)?;
        }
        Ok(())
    }
}

/// A church in the old manner: nave, aisles, transept, a round choir, two
/// towers with spires, and arches that lean on its walls. `long` metres.
pub fn church(at: Vec3, way: Vec2, long: f32) -> Option<Work> {
    use Stuff::{Metal, Stone, Tiles};
    let mut faces = Vec::new();
    let k = long / 84.0;
    let mut s = Site {
        on: Spot { at, way },
        faces: &mut faces,
    };
    let (west, east) = (-38.0 * k, 30.0 * k);
    let (nave, aisle) = (6.0 * k, 12.0 * k);
    let (high, low) = (21.0 * k, 10.0 * k);
    let sink = -2.0;
    // Nave and choir walls, aisles with roofs that lean on them.
    let bays = 9;
    let bay = (east - west) / bays as f32;
    for i in 0..bays {
        let (x0, x1) = (west + bay * i as f32, west + bay * (i + 1) as f32);
        let x = (x0 + x1) * 0.5;
        for n in [-1.0f32, 1.0] {
            let z = nave * n;
            let out = [0.0, 0.0, n];
            s.face(
                Stone,
                LIME,
                [[x0, low, z], [x1, low, z], [x1, high, z], [x0, high, z]],
                out,
            );
            s.lancet([x, low + 4.4 * k], [2.6 * k, 6.0 * k], z, n, false);
            let o = aisle * n;
            s.face(
                Stone,
                LIME,
                [[x0, sink, o], [x1, sink, o], [x1, low, o], [x0, low, o]],
                out,
            );
            s.lancet([x, 2.2 * k], [2.3 * k, 6.0 * k], o, n, false);
            s.face(
                Tiles,
                [206, 182, 168],
                [
                    [x0, low - 0.3, o + n * 0.4],
                    [x1, low - 0.3, o + n * 0.4],
                    [x1, low + 3.6 * k, z],
                    [x0, low + 3.6 * k, z],
                ],
                [0.0, 1.0, n],
            );
            // A pier with a pinnacle, and the arch from it to the nave.
            let (p0, p1) = (x0 - 0.55 * k, x0 + 0.55 * k);
            let (z0, z1) = (o.min(o + n * 2.2 * k), o.max(o + n * 2.2 * k));
            let pier = low + 4.5 * k;
            s.cuboid(Stone, LIME, [p0, sink, z0], [p1, pier, z1]);
            let mid = o + n * 1.1 * k;
            s.round(
                Stone,
                LIME,
                [x0, mid],
                4,
                &[[pier, 0.8 * k], [pier + 3.4 * k, 0.02]],
            );
            for (d, from) in [(0.0, 1.0f32), (-1.1 * k, -1.0)] {
                let (a, b) = (pier - 0.8 * k + d, high - 3.0 * k + d);
                s.face(
                    Stone,
                    LIME,
                    [[p0, a, mid], [p1, a, mid], [p1, b, z], [p0, b, z]],
                    [0.0, from, 0.0],
                );
            }
            for (x, from) in [(p0, -1.0f32), (p1, 1.0)] {
                let (a, b) = (pier - 0.8 * k, high - 3.0 * k);
                let d = 1.1 * k;
                s.face(
                    Stone,
                    LIME,
                    [[x, a - d, mid], [x, b - d, z], [x, b, z], [x, a, mid]],
                    [from, 0.0, 0.0],
                );
            }
        }
    }
    s.gabled([west, east], nave, high, 9.0 * k, false);
    // The transept crosses it.
    let (c, arm, across) = (west + bay * 6.0, 6.0 * k, 19.0 * k);
    for n in [-1.0f32, 1.0] {
        let x = c + arm * n;
        for side in [-1.0f32, 1.0] {
            let (a, b) = (nave * side, across * side);
            s.face(
                Stone,
                LIME,
                [[x, sink, a], [x, sink, b], [x, high, b], [x, high, a]],
                [n, 0.0, 0.0],
            );
            s.lancet(
                [(a + b) * 0.5, low + 2.0 * k],
                [2.6 * k, 8.0 * k],
                x,
                n,
                true,
            );
        }
        let z = across * n;
        s.face(
            Stone,
            LIME,
            [
                [c - arm, sink, z],
                [c + arm, sink, z],
                [c + arm, high, z],
                [c - arm, high, z],
            ],
            [0.0, 0.0, n],
        );
        for (o, w, h) in [(0.0, 3.0, 13.0), (-3.6, 1.9, 10.0), (3.6, 1.9, 10.0)] {
            s.lancet([c + o * k, 5.0 * k], [w * k, h * k], z, n, false);
        }
    }
    s.gabled([-across, across], arm, high, 9.0 * k, true);
    // The choir ends round, under a roof drawn to a point.
    let sides = 7;
    for i in 0..sides {
        let a = |j: i32| Vec2::from_angle(-PI * 0.5 + PI * j as f32 / sides as f32);
        let (d, e) = (a(i), a(i + 1));
        let out = d + e;
        for (r, from, to) in [(aisle, sink, low), (nave, low, high)] {
            let p = |d: Vec2, y: f32| [east + d.x * r, y, d.y * r];
            s.face(
                Stone,
                LIME,
                [p(d, from), p(e, from), p(e, to), p(d, to)],
                [out.x, 0.0, out.y],
            );
            // A dark pane in each side.
            let q = |t: f32, y: f32| {
                let v = d.lerp(e, t) * (r + 0.07);
                [east + v.x, y, v.y]
            };
            let (y0, y1) = (from.max(0.0) + (to - from) * 0.25, to - (to - from) * 0.15);
            s.face(
                Metal,
                DARK,
                [q(0.33, y0), q(0.67, y0), q(0.67, y1), q(0.33, y1)],
                [out.x, 0.0, out.y],
            );
        }
        let p = |d: Vec2, r: f32, y: f32| [east + d.x * r, y, d.y * r];
        let tone = [206, 182, 168];
        s.face(
            Tiles,
            tone,
            [
                p(d, aisle + 0.4, low - 0.3),
                p(e, aisle + 0.4, low - 0.3),
                p(e, nave, low + 3.6 * k),
                p(d, nave, low + 3.6 * k),
            ],
            [out.x, 2.0, out.y],
        );
        let tip = [east, high + 9.0 * k, 0.0];
        s.face(
            Tiles,
            tone,
            [
                p(d, nave + 0.5, high - 0.4),
                p(e, nave + 0.5, high - 0.4),
                tip,
                tip,
            ],
            [out.x, 2.0, out.y],
        );
    }
    // The west front: two towers, a rose and three doors between them.
    let (t, tower) = (4.4 * k, 44.0 * k);
    for n in [-1.0f32, 1.0] {
        let (x, z) = (west - 1.0 * k, n * 8.6 * k);
        for (y0, y1, r) in [(sink, 15.0, 1.0), (15.0, 29.0, 0.95), (29.0, 44.0, 0.88)] {
            let y0 = if y0 < 0.0 { y0 } else { y0 * k };
            s.cuboid(
                Stone,
                LIME,
                [x - t * r, y0, z - t * r],
                [x + t * r, y1 * k, z + t * r],
            );
            let (h, base) = ((y1 * k - y0.max(0.0)) * 0.66, y0.max(0.0) + 2.6 * k);
            for o in [-1.7 * k, 1.7 * k] {
                for m in [-1.0f32, 1.0] {
                    s.lancet([x + o, base], [1.7 * k, h], z + t * r * m, m, false);
                    s.lancet([z + o, base], [1.7 * k, h], x + t * r * m, m, true);
                }
            }
            // A ledge between the storeys.
            let (q, y) = (t * r + 0.35 * k, y1 * k);
            s.cuboid(Stone, WHITE, [x - q, y - 0.6 * k, z - q], [x + q, y, z + q]);
        }
        for (a, b) in [(-1.0f32, -1.0f32), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let o = t * 0.8;
            s.round(
                Stone,
                LIME,
                [x + a * o, z + b * o],
                4,
                &[
                    [tower, 0.9 * k],
                    [tower + 3.0 * k, 0.8 * k],
                    [tower + 8.0 * k, 0.02],
                ],
            );
        }
        s.round(
            Stone,
            [214, 198, 170],
            [x, z],
            8,
            &[
                [tower, t * 0.84],
                [tower + 5.0 * k, t * 0.8],
                [tower + 18.0 * k, t * 0.45],
                [tower + 34.0 * k, 0.05],
            ],
        );
    }
    let front = west - 2.0 * k;
    let (z, top) = (4.4 * k, high + 1.0 * k);
    s.face(
        Stone,
        LIME,
        [
            [front, sink, -z],
            [front, sink, z],
            [front, top, z],
            [front, top, -z],
        ],
        [-1.0, 0.0, 0.0],
    );
    s.lancet([0.0, 0.0], [4.0 * k, 9.0 * k], front, -1.0, true);
    for i in 0..12 {
        let p = |j: i32, r: f32| {
            let d = Vec2::from_angle(j as f32 / 12.0 * TAU) * r * k;
            [front - 0.08, 15.0 * k + d.y, d.x]
        };
        let middle = [front - 0.08, 15.0 * k, 0.0];
        s.face(
            Metal,
            DARK,
            [p(i, 3.4), p(i + 1, 3.4), middle, middle],
            [-1.0, 0.0, 0.0],
        );
        let (a, b, c, d) = (p(i, 3.4), p(i + 1, 3.4), p(i + 1, 3.9), p(i, 3.9));
        s.face(Stone, WHITE, [a, b, c, d], [-1.0, 0.0, 0.0]);
    }
    work(faces)
}

/// A garden on columns that open like trumpets, `high` over the ground.
pub fn sky_garden(
    at: Vec3,
    way: Vec2,
    half: Vec2,
    high: f32,
    seed: u64,
) -> Option<(Work, Vec<Plant>)> {
    use Stuff::{Ceramic, Green, Metal, Paving};
    let mut faces = Vec::new();
    let on = Spot { at, way };
    let mut s = Site {
        on,
        faces: &mut faces,
    };
    let warm = [196, 160, 120];
    let ring = shape::rounded(Vec2::ZERO, half, half.y * 0.8, Vec2::X, 9);
    let n = ring.len();
    let p = |q: Vec2, k: f32, y: f32| [q.x * k, high + y, q.y * k];
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        let out = a + b;
        let side = [out.x, 0.0, out.y];
        // A thin rim, a rail of glass, a belly of wood that rises to it.
        s.face(
            Ceramic,
            WHITE,
            [
                p(a, 1.0, -0.9),
                p(b, 1.0, -0.9),
                p(b, 1.0, 0.5),
                p(a, 1.0, 0.5),
            ],
            side,
        );
        s.face(
            Metal,
            [120, 136, 146],
            [
                p(a, 0.992, 0.5),
                p(b, 0.992, 0.5),
                p(b, 0.992, 1.5),
                p(a, 0.992, 1.5),
            ],
            side,
        );
        for (stuff, c, k0, k1, y) in [
            (Ceramic, WHITE, 1.0, 0.97, 0.5),
            (Paving, [222, 214, 200], 0.97, 0.84, 0.3),
            (Green, [168, 178, 140], 0.84, 0.42, 0.42),
            (Paving, [222, 214, 200], 0.42, 0.0, 0.3),
        ] {
            s.face(
                stuff,
                c,
                [p(a, k0, y), p(b, k0, y), p(b, k1, y), p(a, k1, y)],
                [0.0, 1.0, 0.0],
            );
        }
        for (k0, k1, y0, y1) in [
            (1.0, 0.7, -0.9, -2.6),
            (0.7, 0.35, -2.6, -3.4),
            (0.35, 0.0, -3.4, -3.6),
        ] {
            s.face(
                Ceramic,
                warm,
                [p(a, k0, y0), p(b, k0, y0), p(b, k1, y1), p(a, k1, y1)],
                [0.0, -1.0, 0.0],
            );
        }
    }
    let legs = [(-0.66, 0.42), (-0.24, 0.55), (0.24, 0.55), (0.66, 0.42)];
    for (x, z) in legs.into_iter().flat_map(|(x, z)| [(x, z), (x, -z)]) {
        let mut rings = Vec::new();
        for i in 0..=10 {
            let t = i as f32 / 10.0;
            rings.push([
                -1.5 + (high - 1.0) * t,
                1.1 + 5.4 * t.powi(5) + 0.9 * (1.0 - t).powi(4),
            ]);
        }
        s.round(Ceramic, WHITE, [x * half.x, z * half.y], 14, &rings);
    }
    // The lift up, in glass.
    let lift = [0.0, half.y * 0.55];
    s.round(
        Metal,
        [70, 84, 94],
        [0.0, 0.0],
        12,
        &[[high + 0.3, 3.4], [high + 4.4, 3.4], [high + 4.4, 0.0]],
    );
    s.round(
        Metal,
        [92, 108, 118],
        lift,
        12,
        &[[-1.0, 2.2], [high + 3.6, 2.2], [high + 3.6, 0.0]],
    );
    let mut rng = SplitMix64::new(seed);
    let mut plants = Vec::new();
    let many = ((half.x + half.y) * 0.55) as u32;
    for i in 0..many {
        let d = Vec2::from_angle(i as f32 / many as f32 * TAU);
        let k = rng.range(0.5, 0.78);
        // Out to the rim of the rounded deck, never over it.
        let edge = half
            * (d.x.abs().powi(3) + d.y.abs().powi(3))
                .powf(-1.0 / 3.0)
                .min(1.12);
        let q = d * edge * k;
        plants.push(Plant {
            kind: if i % 3 == 0 {
                PlantKind::ParkTree
            } else {
                PlantKind::Shrub
            },
            at: on.at + on.turn(Vec3::new(q.x, high + 0.4, q.y)),
            scale: if i % 3 == 0 {
                rng.range(0.4, 0.58)
            } else {
                rng.range(0.7, 1.1)
            },
            yaw_deg: rng.range(0.0, 360.0),
        });
    }
    Some((work(faces)?, plants))
}

/// A hull from a pointed bow (+x) to a square stern, its deck, and the edge
/// of the deck's height where the cabin stands.
fn hull(s: &mut Site, long: f32, wide: f32, free: f32, c: [u8; 3], deck: [u8; 3]) {
    const N: usize = 8;
    let at = |i: usize| {
        let t = i as f32 / N as f32;
        let x = -long * 0.5 + long * t;
        let half = wide
            * 0.5
            * (1.0 - t.powf(3.2)).max(0.0).powf(0.72)
            * (0.86 + 0.14 * (t * 4.0).min(1.0));
        (x, half, free * (1.0 + 0.45 * t * t))
    };
    for i in 0..N {
        let ((x0, h0, y0), (x1, h1, y1)) = (at(i), at(i + 1));
        for n in [-1.0f32, 1.0] {
            let low = 0.72;
            s.face(
                Stuff::Ceramic,
                c,
                [
                    [x0, -0.5, h0 * low * n],
                    [x1, -0.5, h1 * low * n],
                    [x1, y1, h1 * n],
                    [x0, y0, h0 * n],
                ],
                [0.1, 0.0, n],
            );
        }
        s.face(
            Stuff::Paving,
            deck,
            [
                [x0, y0 - 0.06, -h0],
                [x1, y1 - 0.06, -h1],
                [x1, y1 - 0.06, h1],
                [x0, y0 - 0.06, h0],
            ],
            [0.0, 1.0, 0.0],
        );
    }
    let (x, h, y) = at(0);
    s.face(
        Stuff::Ceramic,
        c,
        [
            [x, -0.5, -h * 0.72],
            [x, -0.5, h * 0.72],
            [x, y, h],
            [x, y, -h],
        ],
        [-1.0, 0.0, 0.0],
    );
}

/// A house on a deck: dark glass all round between a low wall and its roof.
fn cabin(s: &mut Site, [x0, x1]: [f32; 2], half: f32, [y0, y1]: [f32; 2], c: [u8; 3]) {
    let mid = y0 + (y1 - y0) * 0.35;
    let rake = (y1 - y0) * 0.5;
    s.cuboid(Stuff::Ceramic, c, [x0, y0, -half], [x1, mid, half]);
    let top = y1 - 0.14;
    let inner = half * 0.94;
    for n in [-1.0f32, 1.0] {
        s.face(
            Stuff::Metal,
            DARK,
            [
                [x0, mid, inner * n],
                [x1 - 0.1, mid, inner * n],
                [x1 - rake, top, inner * 0.94 * n],
                [x0 + 0.2, top, inner * 0.94 * n],
            ],
            [0.0, 0.0, n],
        );
    }
    for (a, b, n) in [(x0, x0 + 0.2, -1.0), (x1 - 0.1, x1 - rake, 1.0)] {
        s.face(
            Stuff::Metal,
            DARK,
            [
                [a, mid, -inner],
                [a, mid, inner],
                [b, top, inner * 0.94],
                [b, top, -inner * 0.94],
            ],
            [n, 0.0, 0.0],
        );
    }
    s.cuboid(
        Stuff::Ceramic,
        c,
        [x0 - 0.3, top, -half],
        [x1 - rake + 0.3, y1, half],
    );
}

fn sailing_boat(s: &mut Site, long: f32, rng: &mut SplitMix64) {
    let c = [
        [240, 240, 236],
        [232, 234, 236],
        [38, 58, 92],
        [150, 44, 40],
    ][rng.int(0, 3) as usize];
    hull(s, long, long * 0.3, long * 0.085, c, [188, 152, 108]);
    let y = long * 0.085;
    cabin(
        s,
        [-long * 0.12, long * 0.2],
        long * 0.085,
        [y, y + long * 0.06 + 0.3],
        WHITE,
    );
    let (x, high) = (long * 0.1, long * 1.25);
    s.mast([232, 234, 236], [x, 0.0], [y, high], 0.09);
    // The boom with its sail furled on it.
    let b = y + long * 0.13;
    s.cuboid(
        Stuff::Ceramic,
        [236, 230, 216],
        [x - long * 0.42, b, -0.16],
        [x - 0.1, b + 0.34, 0.16],
    );
    s.cuboid(
        Stuff::Metal,
        [206, 208, 210],
        [x - 0.05, high * 0.66, -long * 0.08],
        [x + 0.05, high * 0.66 + 0.06, long * 0.08],
    );
}

fn motor_boat(s: &mut Site, long: f32) {
    let (wide, free) = (long * 0.27, long * 0.085 + 0.25);
    hull(s, long, wide, free, WHITE, [196, 166, 126]);
    let y = free;
    cabin(
        s,
        [-long * 0.3, long * 0.26],
        wide * 0.4,
        [y, y + 1.2 + long * 0.045],
        WHITE,
    );
    if long > 15.0 {
        let y = y + 1.2 + long * 0.045;
        cabin(
            s,
            [-long * 0.24, long * 0.15],
            wide * 0.34,
            [y, y + 1.9],
            WHITE,
        );
    }
    if long > 28.0 {
        let y = y + 3.1 + long * 0.045;
        cabin(
            s,
            [-long * 0.15, long * 0.05],
            wide * 0.25,
            [y, y + 1.9],
            WHITE,
        );
    }
}

/// The harbour a city by the sea has in front of its quay: in the straight
/// plan, where it begins (x: the quay), its middle and half its width along
/// the quay, and how far out it goes.
#[derive(Clone, Copy, Debug)]
pub struct Harbour {
    pub quay: f32,
    pub middle: f32,
    pub half: f32,
    pub out: f32,
}

/// Moles, a light at the way in, jetties and boats.
pub fn harbour(plan: &CityPlan, h: Harbour, seed: u64) -> Vec<Work> {
    use Stuff::{Ceramic, Metal, Paving, Stone};
    let mut rng = SplitMix64::new(seed);
    let mut works = Vec::new();
    let spot = |u: Vec2, to: Vec2| {
        let p = plan.bend(u);
        Spot {
            at: Vec3::new(p.x, 0.0, p.y),
            way: (plan.bend(u + to) - p).normalize_or(Vec2::X),
        }
    };
    let (x, out) = (h.quay, h.quay + h.out);
    let (a, b) = (h.middle - h.half, h.middle + h.half);
    // The long mole bends round the basin; the short one leaves a way in.
    let long = [
        [x - 4.0, a],
        [x + h.out * 0.72, a],
        [out, a + h.half * 0.35],
        [out, b - h.half * 0.32],
    ];
    let short = [[x - 4.0, b], [x + h.out * 0.7, b]];
    for line in [&long[..], &short[..]] {
        let mut faces = Vec::new();
        for w in line.windows(2) {
            let (p, q) = (Vec2::from(w[0]), Vec2::from(w[1]));
            let far = p.distance(q);
            let many = (far / 11.0).ceil() as u32;
            let t = (q - p) / far;
            for i in 0..many {
                let step = far / many as f32;
                let mut s = Site {
                    on: spot(p + t * step * (i as f32 + 0.5), t),
                    faces: &mut faces,
                };
                // Over its neighbours' ends where it bends.
                let l = step * 0.5 + 0.9;
                let (deep, top, half) = (-6.5, 2.7, 4.2);
                let stone = [198, 188, 170];
                s.face(
                    Paving,
                    [224, 217, 204],
                    [
                        [-l, top, -half],
                        [l, top, -half],
                        [l, top, half],
                        [-l, top, half],
                    ],
                    [0.0, 1.0, 0.0],
                );
                for n in [-1.0f32, 1.0] {
                    s.face(
                        Stone,
                        stone,
                        [
                            [-l, deep, (half + 2.0) * n],
                            [l, deep, (half + 2.0) * n],
                            [l, top, half * n],
                            [-l, top, half * n],
                        ],
                        [0.0, 0.0, n],
                    );
                    let e = l * n;
                    s.face(
                        Stone,
                        stone,
                        [
                            [e, deep, -half - 2.0],
                            [e, deep, half + 2.0],
                            [e, top, half],
                            [e, top, -half],
                        ],
                        [n, 0.0, 0.0],
                    );
                }
                // Its wall against the sea: on the right of its way.
                let side = if line.len() > 2 { -1.0 } else { 1.0 };
                let (z0, z1) = ((half - 0.8) * side, half * side);
                s.cuboid(
                    Stone,
                    stone,
                    [-l, top, z0.min(z1)],
                    [l, top + 1.2, z0.max(z1)],
                );
                if i % 3 == 1 {
                    s.cuboid(
                        Metal,
                        [70, 72, 76],
                        [-0.07, top, -half * side * 0.8 - 0.07],
                        [0.07, top + 4.4, -half * side * 0.8 + 0.07],
                    );
                }
            }
        }
        // A light at its end.
        let end = Vec2::from(line[line.len() - 1]);
        let high = if line.len() > 2 { 17.0 } else { 7.0 };
        let mut s = Site {
            on: spot(end, Vec2::X),
            faces: &mut faces,
        };
        s.round(
            Stone,
            [206, 198, 182],
            [0.0, 0.0],
            16,
            &[[-6.5, 8.0], [2.8, 6.4], [2.8, 0.0]],
        );
        s.round(
            Ceramic,
            WHITE,
            [0.0, 0.0],
            14,
            &[[2.8, 2.1], [high * 0.5, 1.5], [high, 1.35]],
        );
        s.round(
            Ceramic,
            WHITE,
            [0.0, 0.0],
            14,
            &[
                [high, 1.35],
                [high, 2.2],
                [high + 0.3, 2.2],
                [high + 0.3, 1.1],
            ],
        );
        s.round(
            Metal,
            DARK,
            [0.0, 0.0],
            10,
            &[[high + 0.3, 1.1], [high + 2.2, 1.1]],
        );
        s.round(
            Ceramic,
            [172, 52, 44],
            [0.0, 0.0],
            14,
            &[[high + 2.2, 1.4], [high + 3.4, 0.05]],
        );
        works.extend(work(faces));
    }
    // Jetties out from the quay, with boats on both sides.
    let mut z = a + 42.0;
    while z < b - 30.0 {
        let long = h.out * rng.range(0.42, 0.52);
        let mut faces = Vec::new();
        let many = (long / 9.0).ceil() as u32;
        for i in 0..many {
            let step = long / many as f32;
            let mut s = Site {
                on: spot(Vec2::new(x + 3.0 + step * (i as f32 + 0.5), z), Vec2::X),
                faces: &mut faces,
            };
            let l = step * 0.5;
            s.cuboid(Paving, [190, 160, 122], [-l, -0.3, -1.3], [l, 0.62, 1.3]);
            for n in [-1.0f32, 1.0] {
                s.cuboid(
                    Metal,
                    [96, 98, 100],
                    [l - 0.4, -5.0, 1.35 * n - 0.15],
                    [l - 0.1, 2.0, 1.35 * n + 0.15],
                );
            }
        }
        for n in [-1.0f32, 1.0] {
            let mut at = x + 12.0;
            while at < x + long - 3.0 {
                let size = rng.range(8.5, 15.5);
                let beam = size * 0.31;
                at += beam * 0.5;
                if rng.chance(0.87) {
                    // Its stern to the jetty.
                    let mut s = Site {
                        on: spot(Vec2::new(at, z + n * (1.9 + size * 0.5)), Vec2::Y * n),
                        faces: &mut faces,
                    };
                    if rng.chance(0.62) {
                        sailing_boat(&mut s, size, &mut rng);
                    } else {
                        motor_boat(&mut s, size);
                    }
                }
                at += beam * 0.5 + 1.1;
            }
        }
        works.extend(work(faces));
        z += 44.0;
    }
    // The large ones lie along the long mole.
    let mut z = a + h.half * 0.35 + 30.0;
    while z < b - h.half * 0.32 - 24.0 {
        let size = rng.range(26.0, 46.0);
        let mut faces = Vec::new();
        let mut s = Site {
            on: spot(Vec2::new(out - 7.2 - size * 0.135, z), Vec2::Y),
            faces: &mut faces,
        };
        motor_boat(&mut s, size);
        works.extend(work(faces));
        z += size + 9.0;
    }
    works
}

/// The works of a city, and what grows on them.
pub fn all(plan: &CityPlan) -> (Vec<Work>, Vec<Plant>) {
    let (mut works, mut plants) = (Vec::new(), Vec::new());
    let seed = u64::from(plan.spec().seed);
    for b in plan.blocks().iter().filter(|b| b.zone == Zone::Square) {
        let (way, long, _) = b.ring.long_way();
        let u = plan.straighten(b.middle);
        let way = (plan.bend(u + way * 10.0) - plan.bend(u - way * 10.0)).normalize_or(Vec2::X);
        let on = plan.stand(u) + Vec3::Y * 0.1;
        if plan.church == Some(b.seed) {
            works.extend(church(on, way, (long - 24.0).clamp(44.0, 88.0)));
        } else if b.far < 30.0 && long > 120.0 && plan.spec().skyline_m > 120.0 {
            let half = Vec2::new(58.0, 27.0);
            if let Some((w, p)) = sky_garden(on, way, half, 44.0, b.seed) {
                works.push(w);
                plants.extend(p);
            }
        }
    }
    if let Some(h) = plan.harbour() {
        works.extend(harbour(plan, h, seed ^ 0x8A7B));
    }
    (works, plants)
}
