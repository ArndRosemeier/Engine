//! The parts the ship is fitted out with. Each is modelled once; every room
//! is filled with copies.
use crate::surfaces::{Looks, ENAMEL, GLOW, LOOKS, METAL, TREAD};
use engine::prelude::*;

/// Half the width of a corridor, and the height of a deck's rooms.
pub const AISLE: f32 = 1.8;
pub const HIGH: f32 = 3.0;
/// Walls are made in lengths of this.
pub const PANEL: f32 = 3.0;

fn ivory() -> Color {
    rgb(214, 202, 176)
}
fn bronze() -> Color {
    rgb(108, 92, 76)
}
fn steel() -> Color {
    rgb(150, 150, 148)
}
fn teal() -> Color {
    rgb(62, 102, 114)
}
fn ochre() -> Color {
    rgb(164, 120, 66)
}
fn iron() -> Color {
    rgb(70, 68, 66)
}
/// What the lamps of the ship give.
pub fn lamplight() -> Color {
    rgb(255, 236, 210)
}
fn warm() -> Color {
    rgb(255, 228, 192)
}

/// A part under construction: one mesh for each look.
pub struct Part {
    meshes: [Mesh; LOOKS],
}

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

impl Part {
    fn new() -> Self {
        Self {
            meshes: std::array::from_fn(|_| Mesh::new()),
        }
    }

    /// A flat face; the corners go round counter-clockwise seen from outside.
    fn face(&mut self, look: usize, corners: &[Vec3], color: Color) -> EngineResult<()> {
        let mesh = &mut self.meshes[look];
        let mut ids = Vec::with_capacity(corners.len());
        for c in corners {
            let id = mesh.add_point(*c)?;
            mesh.set_point_color(id, color)?;
            ids.push(id);
        }
        for i in 1..ids.len() - 1 {
            mesh.add_triangle(ids[0], ids[i], ids[i + 1])?;
        }
        Ok(())
    }

    /// A box with every edge broken by `bevel`.
    fn block(&mut self, look: usize, lo: Vec3, hi: Vec3, bevel: f32, c: Color) -> EngineResult<()> {
        let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        let b = bevel.min(half.min_element() * 0.8);
        let axes = [
            (Vec3::X, Vec3::Y, Vec3::Z),
            (Vec3::Y, Vec3::Z, Vec3::X),
            (Vec3::Z, Vec3::X, Vec3::Y),
        ];
        for (n, p, q) in axes {
            let (hn, hp, hq) = (half.dot(n), half.dot(p), half.dot(q));
            for s in [-1.0f32, 1.0] {
                // A side.
                let at = |a: f32, b: f32| mid + n * s * hn + p * s * a + q * b;
                let (a, e) = (hp - b, hq - b);
                self.face(look, &[at(-a, -e), at(a, -e), at(a, e), at(-a, e)], c)?;
                // The broken edge between this side and the next, along q.
                for t in [-1.0f32, 1.0] {
                    let on_n = |w: f32| mid + n * s * hn + p * t * (hp - b) + q * w;
                    let on_p = |w: f32| mid + n * s * (hn - b) + p * t * hp + q * w;
                    let mut edge = [on_n(-e), on_p(-e), on_p(e), on_n(e)];
                    if s * t < 0.0 {
                        edge.reverse();
                    }
                    self.face(look, &edge, c)?;
                }
            }
        }
        // The eight corners.
        for i in 0..8 {
            let s = v(
                if i & 1 == 0 { -1.0 } else { 1.0 },
                if i & 2 == 0 { -1.0 } else { 1.0 },
                if i & 4 == 0 { -1.0 } else { 1.0 },
            );
            let inner = half - Vec3::splat(b);
            let on = |k: Vec3| mid + s * (inner + k * b);
            let mut tri = [on(Vec3::X), on(Vec3::Y), on(Vec3::Z)];
            if s.x * s.y * s.z < 0.0 {
                tri.reverse();
            }
            self.face(look, &tri, c)?;
        }
        Ok(())
    }

    /// The outline `line` (x and y, the inside on its left) drawn along z.
    fn sweep(
        &mut self,
        look: usize,
        line: &[(f32, f32)],
        z: (f32, f32),
        c: Color,
    ) -> EngineResult<()> {
        for w in line.windows(2) {
            let (a, b) = (w[0], w[1]);
            let quad = [
                v(a.0, a.1, z.0),
                v(a.0, a.1, z.1),
                v(b.0, b.1, z.1),
                v(b.0, b.1, z.0),
            ];
            self.face(look, &quad, c)?;
        }
        Ok(())
    }

    /// A beam along a line in the x-y plane: `wide` in that plane, `deep`
    /// along z, its edges broken.
    fn beam(
        &mut self,
        look: usize,
        line: &[(f32, f32)],
        wide: f32,
        deep: f32,
        c: Color,
    ) -> EngineResult<()> {
        let at = |i: usize| Vec2::new(line[i].0, line[i].1);
        let side = |i: usize| -> Vec2 {
            let way = |a: usize, b: usize| (at(b) - at(a)).normalize_or_zero();
            let n = line.len();
            let (before, after) = (
                way(i.max(1) - 1, i.max(1)),
                way(i.min(n - 2), i.min(n - 2) + 1),
            );
            let m = (before + after).normalize_or(before);
            m.perp() / m.dot(before).max(0.5)
        };
        let b = (wide.min(deep) * 0.22).min(0.03);
        let (w, d) = (wide * 0.5, deep * 0.5);
        let ring = [
            (w - b, d),
            (w, d - b),
            (w, b - d),
            (w - b, -d),
            (b - w, -d),
            (-w, b - d),
            (-w, d - b),
            (b - w, d),
        ];
        let point = |i: usize, k: usize| {
            let (s, z) = ring[k % 8];
            let p = at(i) + side(i) * s;
            v(p.x, p.y, z)
        };
        for i in 0..line.len() - 1 {
            for k in 0..8 {
                let quad = [
                    point(i, k),
                    point(i, k + 1),
                    point(i + 1, k + 1),
                    point(i + 1, k),
                ];
                self.face(look, &quad, c)?;
            }
        }
        for (i, turn) in [(0, true), (line.len() - 1, false)] {
            let mut cap: Vec<Vec3> = (0..8).map(|k| point(i, k)).collect();
            if turn {
                cap.reverse();
            }
            self.face(look, &cap, c)?;
        }
        Ok(())
    }

    fn rod(
        &mut self,
        look: usize,
        from: Vec3,
        to: Vec3,
        radius: f32,
        c: Color,
    ) -> EngineResult<()> {
        let sides = if radius < 0.03 { 8 } else { 14 };
        let long = from.distance(to);
        let rod = Mesh::cylinder((from + to) * 0.5, to - from, radius, long, sides, c)?;
        self.meshes[look].append_translated(&rod, Vec3::ZERO)
    }

    fn turned(self, place: Place) -> EngineResult<Self> {
        self.copied(place, Color::WHITE)
    }

    fn copied(self, place: Place, light: Color) -> EngineResult<Self> {
        let m = place.to_matrix();
        let mut out = Self::new();
        for (from, to) in self.meshes.iter().zip(&mut out.meshes) {
            let built = from.build();
            let mut ids = Vec::with_capacity(built.positions.len());
            for (i, p) in built.positions.iter().enumerate() {
                let id = to.add_point(m.transform_point3(*p))?;
                let c = built.colors[i];
                to.set_point_color(
                    id,
                    Color {
                        r: c.x * light.r,
                        g: c.y * light.g,
                        b: c.z * light.b,
                        a: c.w,
                    },
                )?;
                to.set_point_normal(id, m.transform_vector3(built.normals[i]))?;
                ids.push(id);
            }
            for t in built.indices.chunks_exact(3) {
                to.add_triangle(ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize])?;
            }
        }
        Ok(out)
    }

    /// Every colour as the lamps would show it, for what shines by itself.
    fn lit_by(self, light: Color) -> EngineResult<Self> {
        self.copied(Place::default(), light)
    }

    fn join(&mut self, other: &Part, at: Vec3) -> EngineResult<()> {
        for (to, from) in self.meshes.iter_mut().zip(&other.meshes) {
            to.append_translated(from, at)?;
        }
        Ok(())
    }
}

// ---- The corridor. Its left wall stands at x = -AISLE and looks along +x. ----

/// The wall's outline from the floor up, from the plane of the wall.
const KICK: [(f32, f32); 7] = [
    (0.34, 0.0),
    (0.34, 0.1),
    (0.12, 0.52),
    (0.12, 2.3),
    (0.5, 2.68),
    (0.5, 2.78),
    (0.0, 2.78),
];

fn wall_line() -> Vec<(f32, f32)> {
    KICK.iter().rev().map(|(x, y)| (x - AISLE, *y)).collect()
}

/// Where a wall is cut across: its outline, filled, facing along z or back.
fn cheek(p: &mut Part, z: f32, along: bool) -> EngineResult<()> {
    for w in KICK.windows(2).filter(|w| w[1].1 > w[0].1) {
        let at = |x: f32, y: f32| v(x - AISLE, y, z);
        let (a, b) = (w[0], w[1]);
        let mut quad = [at(0.0, a.1), at(a.0, a.1), at(b.0, b.1), at(0.0, b.1)];
        if !along {
            quad.reverse();
        }
        p.face(ENAMEL, &quad, ivory())?;
    }
    Ok(())
}

/// What closes a corridor at the bow and the stern, facing +z.
fn bulkhead() -> EngineResult<Part> {
    let mut p = Part::new();
    p.block(
        ENAMEL,
        v(-AISLE, 0.0, 0.0),
        v(AISLE, 3.3, 0.2),
        0.01,
        ivory(),
    )?;
    p.block(
        ENAMEL,
        v(-AISLE, 0.84, 0.18),
        v(AISLE, 1.14, 0.23),
        0.01,
        ochre(),
    )?;
    let line = [
        (-0.8, 0.0),
        (-0.8, 2.0),
        (-0.5, 2.3),
        (0.5, 2.3),
        (0.8, 2.0),
        (0.8, 0.0),
    ];
    let mut frame = Part::new();
    frame.beam(METAL, &line, 0.16, 0.2, bronze())?;
    p.join(&frame, Vec3::Z * 0.24)?;
    p.block(
        ENAMEL,
        v(-0.72, 0.02, 0.2),
        v(0.72, 2.2, 0.26),
        0.02,
        teal(),
    )?;
    p.block(GLOW, v(-0.3, 2.45, 0.2), v(0.3, 2.53, 0.24), 0.01, warm())?;
    Ok(p)
}

/// A panel proud of the wall, between two heights and two places along it.
fn panel(p: &mut Part, y: (f32, f32), z: (f32, f32), c: Color) -> EngineResult<()> {
    let x = 0.12 - AISLE;
    p.block(
        ENAMEL,
        v(x - 0.02, y.0, z.0),
        v(x + 0.028, y.1, z.1),
        0.012,
        c,
    )?;
    for (y, z) in [(y.0, z.0), (y.1, z.0), (y.0, z.1), (y.1, z.1)] {
        let inward = |a: f32, lo: f32| if a == lo { 0.05 } else { -0.05 };
        let at = v(x + 0.026, y + inward(y, 0.56), z);
        let at = at + v(0.0, 0.0, if z < 0.0 { 0.05 } else { -0.05 });
        p.rod(METAL, at, at + Vec3::X * 0.007, 0.011, steel())?;
    }
    Ok(())
}

/// The light in the slope under the ceiling.
fn strip(p: &mut Part, z: (f32, f32)) -> EngineResult<()> {
    let at = |t: f32, out: f32| (0.12 + 0.38 * t + out - AISLE, 2.3 + 0.38 * t - out);
    let (a, b, c, d) = (at(0.3, 0.0), at(0.3, 0.03), at(0.72, 0.03), at(0.72, 0.0));
    p.sweep(METAL, &[d, c, b, a], z, bronze())?;
    let (b, c) = (at(0.36, 0.036), at(0.66, 0.036));
    p.sweep(GLOW, &[c, b], (z.0 + 0.06, z.1 - 0.06), warm())?;
    for z in [z.0, z.1] {
        let end = [at(0.3, 0.0), at(0.3, 0.03), at(0.72, 0.03), at(0.72, 0.0)];
        let mut end: Vec<Vec3> = end.iter().map(|(x, y)| v(*x, *y, z)).collect();
        if z > 0.0 {
            end.reverse();
        }
        p.face(METAL, &end, bronze())?;
    }
    Ok(())
}

fn rail(p: &mut Part, z: (f32, f32)) -> EngineResult<()> {
    let (x, y) = (0.27 - AISLE, 0.98);
    p.rod(ENAMEL, v(x, y, z.0), v(x, y, z.1), 0.032, teal())?;
    for end in [z.0 + 0.12, z.1 - 0.12] {
        p.rod(
            METAL,
            v(x, y, end - 0.045),
            v(x, y, end + 0.045),
            0.042,
            bronze(),
        )?;
        p.block(
            METAL,
            v(0.13 - AISLE, y - 0.05, end - 0.02),
            v(x, y - 0.015, end + 0.02),
            0.006,
            bronze(),
        )?;
        p.block(
            METAL,
            v(0.12 - AISLE, y - 0.11, end - 0.05),
            v(0.16 - AISLE, y + 0.06, end + 0.05),
            0.01,
            bronze(),
        )?;
    }
    Ok(())
}

const H: f32 = PANEL * 0.5;

/// Wall with panels, stripe and rail; `kind` chooses what else hangs on it.
fn wall(kind: usize) -> EngineResult<Part> {
    let mut p = Part::new();
    p.sweep(ENAMEL, &wall_line(), (-H, H), ivory())?;
    strip(&mut p, (-H + 0.16, H - 0.16))?;
    let x = 0.15 - AISLE;
    let edges = [-H + 0.14, -0.02, 0.02, H - 0.14];
    for (a, b) in [(edges[0], edges[1]), (edges[2], edges[3])] {
        panel(&mut p, (0.56, 0.82), (a, b), ivory())?;
        panel(&mut p, (1.16, 2.26), (a, b), ivory())?;
        p.block(ENAMEL, v(x - 0.05, 0.84, a), v(x, 1.14, b), 0.012, ochre())?;
    }
    match kind {
        0 => {
            rail(&mut p, (-H + 0.25, H - 0.25))?;
            // A vent.
            p.block(
                METAL,
                v(x - 0.01, 1.7, 0.35),
                v(x + 0.02, 2.1, 0.95),
                0.01,
                steel(),
            )?;
            for i in 0..9 {
                let y = 1.735 + i as f32 * 0.039;
                p.block(
                    METAL,
                    v(x + 0.01, y, 0.39),
                    v(x + 0.035, y + 0.018, 0.91),
                    0.005,
                    iron(),
                )?;
            }
        }
        1 => {
            // A call box with its lamp, a hatch with a latch, a bottle.
            p.block(
                ENAMEL,
                v(x, 1.36, -0.86),
                v(x + 0.07, 1.64, -0.68),
                0.015,
                steel(),
            )?;
            p.block(
                GLOW,
                v(x + 0.06, 1.59, -0.79),
                v(x + 0.078, 1.61, -0.75),
                0.004,
                rgb(40, 255, 90),
            )?;
            for i in 0..5 {
                let y = 1.4 + i as f32 * 0.024;
                p.block(
                    METAL,
                    v(x + 0.06, y, -0.83),
                    v(x + 0.075, y + 0.01, -0.71),
                    0.003,
                    iron(),
                )?;
            }
            p.block(
                ENAMEL,
                v(x, 1.3, 0.3),
                v(x + 0.03, 2.05, 0.95),
                0.014,
                ivory(),
            )?;
            p.block(
                METAL,
                v(x + 0.02, 1.62, 0.36),
                v(x + 0.065, 1.74, 0.4),
                0.008,
                iron(),
            )?;
            for y in [1.42, 1.93] {
                p.rod(
                    METAL,
                    v(x + 0.03, y - 0.05, 0.96),
                    v(x + 0.03, y + 0.05, 0.96),
                    0.014,
                    steel(),
                )?;
            }
            let red = rgb(168, 24, 18);
            let (bx, bz) = (x + 0.1, -0.3);
            p.rod(ENAMEL, v(bx, 0.66, bz), v(bx, 1.14, bz), 0.075, red)?;
            p.rod(METAL, v(bx, 1.14, bz), v(bx, 1.2, bz), 0.03, iron())?;
            p.block(
                METAL,
                v(bx - 0.02, 1.2, bz - 0.02),
                v(bx + 0.11, 1.235, bz + 0.02),
                0.006,
                iron(),
            )?;
            for y in [0.76, 1.04] {
                p.block(
                    METAL,
                    v(x - 0.02, y, bz - 0.09),
                    v(bx + 0.085, y + 0.03, bz + 0.09),
                    0.006,
                    bronze(),
                )?;
            }
        }
        _ => {
            // Lockers and a bench.
            for i in 0..3 {
                let z = -H + 0.3 + i as f32 * 0.8;
                let paint = if i == 1 { teal() } else { steel() };
                p.block(
                    ENAMEL,
                    v(x, 1.3, z),
                    v(x + 0.2, 2.2, z + 0.76),
                    0.018,
                    paint,
                )?;
                p.block(
                    METAL,
                    v(x + 0.19, 1.62, z + 0.64),
                    v(x + 0.225, 1.8, z + 0.68),
                    0.008,
                    iron(),
                )?;
                for k in 0..4 {
                    let y = 2.0 + k as f32 * 0.035;
                    p.block(
                        METAL,
                        v(x + 0.19, y, z + 0.2),
                        v(x + 0.207, y + 0.015, z + 0.56),
                        0.003,
                        iron(),
                    )?;
                }
            }
            p.block(
                ENAMEL,
                v(x - 0.02, 0.42, -H + 0.3),
                v(x + 0.38, 0.5, H - 0.34),
                0.03,
                teal(),
            )?;
            for z in [-H + 0.45, H - 0.5] {
                p.block(
                    METAL,
                    v(x, 0.0, z),
                    v(x + 0.34, 0.42, z + 0.05),
                    0.01,
                    bronze(),
                )?;
            }
        }
    }
    Ok(p)
}

/// Half the width of a door and its height.
pub const DOOR: (f32, f32) = (0.6, 2.12);

fn door_wall() -> EngineResult<Part> {
    let mut p = Part::new();
    let (w, h) = (DOOR.0 + 0.16, DOOR.1 + 0.16);
    for z in [(-H, -w), (w, H)] {
        p.sweep(ENAMEL, &wall_line(), z, ivory())?;
        let (a, b) = (
            z.0 + if z.0 < 0.0 { 0.14 } else { 0.05 },
            z.1 - if z.0 < 0.0 { 0.05 } else { 0.14 },
        );
        panel(&mut p, (0.56, 0.82), (a, b), ivory())?;
        panel(&mut p, (1.16, 2.26), (a, b), ivory())?;
        p.block(
            ENAMEL,
            v(0.1 - AISLE, 0.84, a),
            v(0.15 - AISLE, 1.14, b),
            0.012,
            ochre(),
        )?;
        // The cut ends of the wall beside the door.
        let end = if z.0 < 0.0 { z.1 } else { z.0 };
        cheek(&mut p, end, z.0 < 0.0)?;
    }
    let over: Vec<(f32, f32)> = wall_line().into_iter().filter(|q| q.1 > 2.29).collect();
    p.sweep(ENAMEL, &over, (-w, w), ivory())?;
    strip(&mut p, (-H + 0.16, H - 0.16))?;
    // The frame: bronze, its corners cut, as deep as the wall.
    let (a, k) = (DOOR.0 + 0.08, 0.3);
    let line = [
        (-a, 0.0),
        (-a, h - 0.08 - k),
        (k - a, h - 0.08),
        (a - k, h - 0.08),
        (a, h - 0.08 - k),
        (a, 0.0),
    ];
    let mut frame = Part::new();
    frame.beam(METAL, &line, 0.16, 0.36, bronze())?;
    frame.beam(METAL, &line, 0.05, 0.42, steel())?;
    for s in [-1.0f32, 1.0] {
        // What the cut corners leave open.
        let tri = [
            v(s * w, h, 0.0),
            v(s * (w - k - 0.1), h, 0.0),
            v(s * w, h - k - 0.1, 0.0),
        ];
        for z in [-0.1, 0.1] {
            let mut tri = tri.map(|c| c + Vec3::Z * z);
            if (s > 0.0) != (z > 0.0) {
                tri.reverse();
            }
            frame.face(ENAMEL, &tri, ivory())?;
        }
    }
    p.join(
        &frame.turned(Place::new(0.02 - AISLE, 0.0, 0.0).with_yaw_deg(90.0))?,
        Vec3::ZERO,
    )?;
    // A plate for the door's number and its lamp.
    let x = 0.15 - AISLE;
    p.block(
        ENAMEL,
        v(x, 1.5, w + 0.16),
        v(x + 0.03, 1.66, w + 0.42),
        0.01,
        teal(),
    )?;
    p.block(
        GLOW,
        v(x + 0.02, 1.36, w + 0.27),
        v(x + 0.045, 1.4, w + 0.31),
        0.006,
        rgb(60, 255, 110),
    )?;
    Ok(p)
}

/// The leaf of a door in its frame, in the plane x = 0, z across.
fn leaf() -> EngineResult<Part> {
    let mut p = Part::new();
    let (w, h) = (DOOR.0 + 0.02, DOOR.1 + 0.03);
    let pane = (-0.2, 0.2, 1.38, 1.86);
    // Round the window.
    for (lo, hi) in [
        ((0.0, -w), (pane.2, w)),
        ((pane.3, -w), (h, w)),
        ((pane.2, -w), (pane.3, pane.0)),
        ((pane.2, pane.1), (pane.3, w)),
    ] {
        p.block(
            ENAMEL,
            v(-0.035, lo.0, lo.1),
            v(0.035, hi.0, hi.1),
            0.004,
            ivory(),
        )?;
    }
    for s in [-1.0f32, 1.0] {
        let x = |a: f32, b: f32| if s < 0.0 { (-b, -a) } else { (a, b) };
        let (a, b) = x(0.03, 0.045);
        p.block(
            ENAMEL,
            v(a, 0.84, -w + 0.03),
            v(b, 1.14, w - 0.03),
            0.006,
            ochre(),
        )?;
        p.block(
            ENAMEL,
            v(a, 0.14, -w + 0.1),
            v(b, 0.76, w - 0.1),
            0.01,
            ivory(),
        )?;
        let (a, b) = x(0.03, 0.06);
        for (lo, hi) in [
            ((pane.2 - 0.05, pane.0 - 0.05), (pane.2, pane.1 + 0.05)),
            ((pane.3, pane.0 - 0.05), (pane.3 + 0.05, pane.1 + 0.05)),
            ((pane.2, pane.0 - 0.05), (pane.3, pane.0)),
            ((pane.2, pane.1), (pane.3, pane.1 + 0.05)),
        ] {
            p.block(METAL, v(a, lo.0, lo.1), v(b, hi.0, hi.1), 0.008, bronze())?;
        }
        let (a, b) = x(0.04, 0.1);
        p.block(METAL, v(a, 1.0, 0.4), v(b, 1.28, 0.45), 0.012, steel())?;
    }
    // Dark glass.
    p.block(
        METAL,
        v(-0.01, pane.2, pane.0),
        v(0.01, pane.3, pane.1),
        0.001,
        rgb(12, 16, 18),
    )?;
    Ok(p)
}

/// The bronze rib between two lengths of wall.
fn rib() -> EngineResult<Part> {
    let mut p = Part::new();
    let side = [
        (0.4, 0.0),
        (0.4, 0.12),
        (0.19, 0.55),
        (0.19, 2.26),
        (0.52, 2.6),
        (0.62, 2.84),
    ];
    let mut line: Vec<(f32, f32)> = side.iter().map(|(x, y)| (x - AISLE, *y)).collect();
    line.extend(side.iter().rev().map(|(x, y)| (AISLE - x, *y)));
    p.beam(METAL, &line, 0.2, 0.2, bronze())?;
    p.beam(METAL, &line, 0.24, 0.07, rgb(96, 60, 36))?;
    for s in [-1.0f32, 1.0] {
        for y in [0.7, 1.1, 1.5, 1.9, 2.2] {
            for z in [-0.1, 0.1] {
                let at = v(s * (AISLE - 0.21), y, z);
                p.rod(METAL, at, at + Vec3::Z * z.signum() * 0.012, 0.016, steel())?;
            }
        }
    }
    Ok(p)
}

/// The deck of a corridor, `PANEL` long, its top at y = 0.
fn deck() -> EngineResult<Part> {
    let mut p = Part::new();
    for z in [-H, 0.0] {
        for (a, b) in [(-AISLE, -0.64), (0.64, AISLE)] {
            p.block(
                TREAD,
                v(a, -0.05, z + 0.006),
                v(b, 0.0, z + H - 0.006),
                0.006,
                Color::WHITE,
            )?;
        }
    }
    for z in [-H, -H / 3.0, H / 3.0] {
        let worn = rgb(124, 110, 96);
        p.block(
            METAL,
            v(-0.634, -0.05, z + 0.004),
            v(0.634, 0.004, z + H * 2.0 / 3.0 - 0.004),
            0.006,
            worn,
        )?;
    }
    p.block(
        METAL,
        v(-AISLE, -0.2, -H),
        v(AISLE, -0.06, H),
        0.001,
        iron(),
    )?;
    Ok(p)
}

/// What runs under the ceiling.
fn ceiling() -> EngineResult<Part> {
    let mut p = Part::new();
    let top = v(AISLE, HIGH + 0.3, H);
    p.block(METAL, v(-AISLE, HIGH + 0.22, -H), top, 0.001, iron())?;
    for z in [-H, 0.0] {
        p.block(
            ENAMEL,
            v(-0.55, 2.84, z + 0.1),
            v(0.55, 2.9, z + H - 0.03),
            0.015,
            rgb(200, 186, 156),
        )?;
        p.block(
            METAL,
            v(-0.2, 2.82, z + 0.5),
            v(0.2, 2.85, z + 0.9),
            0.008,
            steel(),
        )?;
        for i in 0..7 {
            let x = -0.16 + i as f32 * 0.05;
            p.block(
                METAL,
                v(x, 2.812, z + 0.53),
                v(x + 0.02, 2.83, z + 0.87),
                0.003,
                iron(),
            )?;
        }
    }
    let copper = rgb(136, 96, 70);
    for s in [-1.0f32, 1.0] {
        for (x, y, r, c) in [
            (0.72, 2.95, 0.07, copper),
            (0.9, 3.03, 0.055, steel()),
            (1.04, 2.9, 0.04, rgb(120, 116, 106)),
            (1.16, 3.06, 0.08, ivory()),
            (1.14, 2.84, 0.022, rgb(38, 64, 120)),
            (1.19, 2.85, 0.018, iron()),
            (1.235, 2.84, 0.022, rgb(38, 64, 120)),
        ] {
            let x = s * x;
            p.rod(METAL, v(x, y, -H), v(x, y, H), r, c)?;
            if r > 0.05 {
                p.rod(METAL, v(x, y, 0.6), v(x, y, 0.68), r + 0.018, iron())?;
            }
        }
        // The tray the cables lie in, and the beam all of it hangs on.
        for x in [1.1, 1.27] {
            p.block(
                METAL,
                v(s * x - 0.006, 2.79, -H),
                v(s * x + 0.006, 2.85, H),
                0.002,
                iron(),
            )?;
        }
        for i in 0..8 {
            let z = -H + 0.2 + i as f32 * 0.37;
            let (a, b) = (s * 1.1, s * 1.27);
            p.block(
                METAL,
                v(a.min(b), 2.79, z),
                v(a.max(b), 2.803, z + 0.025),
                0.002,
                iron(),
            )?;
        }
    }
    p.block(
        METAL,
        v(-AISLE, 3.1, -0.05),
        v(AISLE, 3.22, 0.05),
        0.01,
        bronze(),
    )?;
    Ok(p)
}

/// The side of a corridor that opens onto the hall: a rail to lean on, a
/// fascia, and a light under it for the deck below.
fn balcony() -> EngineResult<Part> {
    let mut p = Part::new();
    let x = -AISLE;
    p.block(
        ENAMEL,
        v(x - 0.16, -0.52, -H),
        v(x + 0.06, 0.1, H),
        0.03,
        ivory(),
    )?;
    p.block(
        ENAMEL,
        v(x - 0.19, -0.3, -H + 0.1),
        v(x - 0.15, -0.06, H - 0.1),
        0.012,
        ochre(),
    )?;
    p.block(
        METAL,
        v(x - 0.13, -0.56, -H + 0.3),
        v(x + 0.03, -0.51, H - 0.3),
        0.01,
        bronze(),
    )?;
    p.block(
        GLOW,
        v(x - 0.1, -0.575, -H + 0.36),
        v(x, -0.555, H - 0.36),
        0.004,
        warm(),
    )?;
    p.block(
        METAL,
        v(x - 0.06, 1.06, -H),
        v(x + 0.05, 1.11, H),
        0.018,
        bronze(),
    )?;
    for i in 0..4 {
        let y = 0.28 + i as f32 * 0.19;
        p.rod(ENAMEL, v(x, y, -H), v(x, y, H), 0.012, teal())?;
    }
    for z in [-H + 0.04, -H / 3.0, H / 3.0, H - 0.04] {
        p.block(
            ENAMEL,
            v(x - 0.025, 0.1, z - 0.025),
            v(x + 0.025, 1.06, z + 0.025),
            0.006,
            teal(),
        )?;
    }
    Ok(p)
}

// ---- Cabins: 6 m wide (z), from x = 0 at the door wall inwards to `deep`. ----

fn shell(deep: f32, window: bool) -> EngineResult<Part> {
    let mut p = Part::new();
    let (w, t) = (PANEL, 0.1);
    let floor = rgb(150, 138, 120);
    for i in 0..(deep / 1.5) as usize {
        for k in 0..4 {
            let (x, z) = (i as f32 * 1.5, k as f32 * 1.5 - w);
            p.block(
                TREAD,
                v(x + 0.005, -0.05, z + 0.005),
                v(x + 1.495, 0.0, z + 1.495),
                0.005,
                floor,
            )?;
        }
    }
    p.block(METAL, v(0.0, -0.2, -w), v(deep, -0.06, w), 0.001, iron())?;
    p.block(
        ENAMEL,
        v(0.0, HIGH, -w),
        v(deep, HIGH + 0.3, w),
        0.001,
        ivory(),
    )?;
    for s in [-1.0f32, 1.0] {
        let z = |a: f32, b: f32| if s < 0.0 { (-b, -a) } else { (a, b) };
        let (a, b) = z(w - t, w);
        p.block(ENAMEL, v(0.0, 0.0, a), v(deep, HIGH, b), 0.001, ivory())?;
        let (a, b) = z(w - t - 0.03, w - t + 0.01);
        let many = (deep / 1.5) as usize;
        for i in 0..many {
            let x = i as f32 * 1.5;
            p.block(
                ENAMEL,
                v(x + 0.08, 0.12, a),
                v(x + 1.46, 0.9, b),
                0.012,
                rgb(190, 176, 148),
            )?;
            p.block(
                ENAMEL,
                v(x + 0.08, 0.94, a),
                v(x + 1.46, 2.6, b),
                0.012,
                ivory(),
            )?;
        }
        let (a, b) = z(w - t - 0.12, w - t);
        p.block(
            METAL,
            v(0.1, 2.66, a),
            v(deep - 0.1, 2.8, b),
            0.02,
            bronze(),
        )?;
    }
    // The wall with the door in it, whose middle is at z = -1.5.
    let (d, h) = (DOOR.0 + 0.1, DOOR.1 + 0.08);
    for (lo, hi) in [
        ((0.0, -w), (HIGH, -1.5 - d)),
        ((0.0, -1.5 + d), (HIGH, w)),
        ((h, -1.5 - d), (HIGH, -1.5 + d)),
    ] {
        p.block(ENAMEL, v(0.0, lo.0, lo.1), v(t, hi.0, hi.1), 0.004, ivory())?;
    }
    p.block(
        ENAMEL,
        v(t - 0.01, 0.84, -1.5 + d + 0.05),
        v(t + 0.02, 1.14, w - t),
        0.01,
        teal(),
    )?;
    // The far wall, with a window to the outside in it or without.
    let (x0, x1) = (deep - 0.3, deep);
    let pane = if window {
        (-1.7, 1.7, 0.95, 2.25)
    } else {
        (0.0, 0.0, 1.0, 1.0)
    };
    for (lo, hi) in [
        ((0.0, -w), (pane.2, w)),
        ((pane.3, -w), (HIGH, w)),
        ((pane.2, -w), (pane.3, pane.0)),
        ((pane.2, pane.1), (pane.3, w)),
    ] {
        p.block(ENAMEL, v(x0, lo.0, lo.1), v(x1, hi.0, hi.1), 0.03, ivory())?;
    }
    if window {
        for (lo, hi) in [
            ((pane.2 - 0.1, pane.0 - 0.1), (pane.2 + 0.03, pane.1 + 0.1)),
            ((pane.3 - 0.03, pane.0 - 0.1), (pane.3 + 0.1, pane.1 + 0.1)),
            ((pane.2, pane.0 - 0.1), (pane.3, pane.0 + 0.03)),
            ((pane.2, pane.1 - 0.03), (pane.3, pane.1 + 0.1)),
            ((pane.2, -0.05), (pane.3, 0.05)),
        ] {
            p.block(
                METAL,
                v(x0 - 0.05, lo.0, lo.1),
                v(x1, hi.0, hi.1),
                0.02,
                bronze(),
            )?;
        }
    }
    // Beams and a duct under the ceiling.
    for i in 0..=(deep / 3.0) as usize {
        let x = (i as f32 * 3.0).clamp(0.16, deep - 0.4);
        p.block(
            METAL,
            v(x - 0.08, HIGH - 0.16, -w),
            v(x + 0.08, HIGH, w),
            0.02,
            bronze(),
        )?;
    }
    for (z, r, paint) in [
        (-2.5, 0.12, ivory()),
        (-2.22, 0.05, steel()),
        (2.56, 0.07, rgb(132, 96, 72)),
    ] {
        p.rod(
            METAL,
            v(0.0, HIGH - 0.24, z),
            v(deep, HIGH - 0.24, z),
            r,
            paint,
        )?;
        for i in 0..(deep / 1.5) as usize {
            let x = 0.9 + i as f32 * 1.5;
            p.rod(
                METAL,
                v(x, HIGH - 0.24, z),
                v(x + 0.06, HIGH - 0.24, z),
                r + 0.014,
                iron(),
            )?;
        }
    }
    if window {
        // Lockers by the door, a shelf with books, a rug.
        for i in 0..3 {
            let z = 0.1 + i as f32 * 0.62;
            p.block(
                ENAMEL,
                v(0.1, 0.06, z),
                v(0.58, 2.1, z + 0.6),
                0.02,
                rgb(176, 164, 140),
            )?;
            p.block(
                METAL,
                v(0.57, 1.0, z + 0.5),
                v(0.6, 1.2, z + 0.53),
                0.008,
                iron(),
            )?;
            for k in 0..5 {
                let y = 1.75 + k as f32 * 0.04;
                p.block(
                    METAL,
                    v(0.57, y, z + 0.12),
                    v(0.586, y + 0.016, z + 0.42),
                    0.003,
                    iron(),
                )?;
            }
            p.block(
                ENAMEL,
                v(0.575, 1.5, z + 0.16),
                v(0.588, 1.6, z + 0.38),
                0.003,
                ochre(),
            )?;
        }
        p.block(
            ENAMEL,
            v(2.0, 1.72, -2.9),
            v(4.6, 1.76, -2.62),
            0.01,
            rgb(112, 76, 50),
        )?;
        let spines = [
            teal(),
            ochre(),
            rgb(112, 40, 32),
            ivory(),
            rgb(50, 60, 84),
            rgb(84, 92, 66),
        ];
        for i in 0..30 {
            let x = 2.06 + i as f32 * 0.058;
            let tall = 0.19 + 0.05 * ((i * 7 % 5) as f32) / 4.0;
            let paint = spines[i * 5 % 6];
            p.block(
                ENAMEL,
                v(x, 1.76, -2.86),
                v(x + 0.046, 1.76 + tall, -2.68),
                0.005,
                paint,
            )?;
        }
        p.block(
            ENAMEL,
            v(1.4, 0.0, -0.9),
            v(3.9, 0.014, 0.9),
            0.006,
            rgb(104, 52, 38),
        )?;
        p.block(
            ENAMEL,
            v(1.52, 0.0, -0.78),
            v(3.78, 0.018, 0.78),
            0.006,
            rgb(168, 140, 96),
        )?;
        p.block(
            ENAMEL,
            v(1.62, 0.0, -0.68),
            v(3.68, 0.022, 0.68),
            0.006,
            rgb(44, 78, 78),
        )?;
    }
    // Two lights in the ceiling.
    for x in [deep * 0.27, deep * 0.73] {
        p.block(
            METAL,
            v(x - 0.5, HIGH - 0.07, -0.2),
            v(x + 0.5, HIGH + 0.01, 0.2),
            0.02,
            bronze(),
        )?;
        p.block(
            GLOW,
            v(x - 0.44, HIGH - 0.082, -0.14),
            v(x + 0.44, HIGH - 0.06, 0.14),
            0.006,
            warm(),
        )?;
    }
    Ok(p)
}

/// A bunk against a wall, its head at z = 0 and its side at x = 0.
fn bunk() -> EngineResult<Part> {
    let mut p = Part::new();
    for y in [0.42, 1.62] {
        p.block(
            ENAMEL,
            v(0.0, y - 0.1, 0.0),
            v(0.95, y, 2.1),
            0.02,
            rgb(190, 176, 148),
        )?;
        p.block(
            ENAMEL,
            v(0.04, y, 0.05),
            v(0.9, y + 0.14, 2.05),
            0.05,
            rgb(206, 200, 186),
        )?;
        p.block(
            ENAMEL,
            v(0.02, y + 0.03, 0.62),
            v(0.93, y + 0.17, 2.07),
            0.05,
            teal(),
        )?;
        p.block(
            ENAMEL,
            v(0.14, y + 0.13, 0.1),
            v(0.8, y + 0.25, 0.5),
            0.05,
            rgb(226, 222, 210),
        )?;
        p.block(
            GLOW,
            v(0.03, y + 0.72, 0.2),
            v(0.06, y + 0.76, 0.6),
            0.008,
            warm(),
        )?;
    }
    for (x, z) in [(0.03, 0.03), (0.92, 0.03), (0.03, 2.07), (0.92, 2.07)] {
        p.rod(METAL, v(x, 0.0, z), v(x, 2.05, z), 0.025, bronze())?;
    }
    for i in 0..5 {
        let y = 0.35 + i as f32 * 0.3;
        p.rod(METAL, v(0.94, y, 1.65), v(0.94, y, 2.05), 0.014, steel())?;
    }
    for i in 0..2 {
        let z = 0.12 + i as f32 * 0.96;
        p.block(
            ENAMEL,
            v(0.05, 0.02, z),
            v(0.93, 0.3, z + 0.92),
            0.015,
            ivory(),
        )?;
        p.block(
            METAL,
            v(0.92, 0.15, z + 0.36),
            v(0.95, 0.18, z + 0.56),
            0.006,
            steel(),
        )?;
    }
    Ok(p)
}

/// A desk with a screen, and a stool.
fn desk() -> EngineResult<Part> {
    let mut p = Part::new();
    p.block(
        ENAMEL,
        v(0.0, 0.72, 0.0),
        v(0.7, 0.77, 1.5),
        0.012,
        rgb(120, 78, 48),
    )?;
    p.block(
        ENAMEL,
        v(0.02, 0.0, 0.02),
        v(0.66, 0.72, 0.45),
        0.012,
        ivory(),
    )?;
    for i in 0..3 {
        let y = 0.05 + i as f32 * 0.225;
        p.block(
            ENAMEL,
            v(0.65, y, 0.05),
            v(0.68, y + 0.2, 0.42),
            0.008,
            rgb(190, 176, 148),
        )?;
        p.block(
            METAL,
            v(0.675, y + 0.13, 0.17),
            v(0.7, y + 0.15, 0.3),
            0.004,
            bronze(),
        )?;
    }
    for x in [0.06, 0.64] {
        p.rod(METAL, v(x, 0.0, 1.44), v(x, 0.72, 1.44), 0.02, bronze())?;
    }
    p.block(METAL, v(0.06, 1.0, 0.55), v(0.1, 1.42, 1.25), 0.012, iron())?;
    p.block(
        GLOW,
        v(0.097, 1.03, 0.58),
        v(0.103, 1.39, 1.22),
        0.002,
        rgb(16, 62, 66),
    )?;
    // What the screen shows: lines of text and a chart.
    for i in 0..9 {
        let y = 1.345 - i as f32 * 0.032;
        let long = 0.12 + 0.2 * ((i * 5 % 7) as f32) / 6.0;
        p.block(
            GLOW,
            v(0.1, y, 0.88 - long),
            v(0.105, y + 0.012, 0.88),
            0.001,
            rgb(120, 210, 190),
        )?;
        let tall = 0.05 + 0.18 * ((i * 4 % 9) as f32) / 8.0;
        let z = 0.93 + i as f32 * 0.029;
        p.block(
            GLOW,
            v(0.1, 1.08, z),
            v(0.105, 1.08 + tall, z + 0.018),
            0.001,
            rgb(220, 150, 50),
        )?;
    }
    p.rod(METAL, v(0.08, 0.77, 0.9), v(0.08, 1.02, 0.9), 0.02, iron())?;
    p.block(ENAMEL, v(0.3, 0.77, 0.7), v(0.46, 0.79, 1.1), 0.005, iron())?;
    p.block(
        ENAMEL,
        v(0.28, 0.77, 0.16),
        v(0.5, 0.82, 0.4),
        0.006,
        ochre(),
    )?;
    p.block(
        ENAMEL,
        v(0.3, 0.82, 0.18),
        v(0.5, 0.85, 0.38),
        0.006,
        rgb(120, 30, 24),
    )?;
    p.rod(
        ENAMEL,
        v(0.5, 0.77, 1.3),
        v(0.5, 0.87, 1.3),
        0.04,
        rgb(220, 214, 200),
    )?;
    p.rod(METAL, v(1.05, 0.0, 0.9), v(1.05, 0.03, 0.9), 0.2, iron())?;
    p.rod(METAL, v(1.05, 0.0, 0.9), v(1.05, 0.44, 0.9), 0.028, steel())?;
    p.rod(ENAMEL, v(1.05, 0.44, 0.9), v(1.05, 0.5, 0.9), 0.19, teal())?;
    Ok(p)
}

fn crate_(paint: Color) -> EngineResult<Part> {
    let mut p = Part::new();
    let (w, h, d) = (0.55, 0.72, 0.4);
    p.block(ENAMEL, v(-w, 0.05, -d), v(w, h, d), 0.02, paint)?;
    for x in [0.05 - w, -w * 0.33, w * 0.33, w - 0.05] {
        p.block(
            METAL,
            v(x - 0.03, 0.03, -d - 0.02),
            v(x + 0.03, h + 0.02, d + 0.02),
            0.01,
            iron(),
        )?;
    }
    for z in [-d, d] {
        p.block(
            METAL,
            v(-w - 0.02, 0.0, z - 0.03),
            v(w + 0.02, 0.07, z + 0.03),
            0.01,
            iron(),
        )?;
        p.block(
            METAL,
            v(-w - 0.02, h - 0.14, z - 0.025),
            v(w + 0.02, h - 0.1, z + 0.025),
            0.01,
            iron(),
        )?;
        for x in [-0.36, 0.36] {
            p.block(
                METAL,
                v(x - 0.04, h - 0.24, z - 0.04),
                v(x + 0.04, h - 0.08, z + 0.04),
                0.008,
                steel(),
            )?;
        }
    }
    p.block(
        ENAMEL,
        v(-0.12, 0.3, d),
        v(0.12, 0.44, d + 0.008),
        0.003,
        rgb(226, 222, 210),
    )?;
    Ok(p)
}

/// Shelves 2.6 m long along z, their back at x = 0.
fn shelves() -> EngineResult<Part> {
    let mut p = Part::new();
    for z in [0.03, 1.3, 2.57] {
        for x in [0.03, 0.57] {
            p.block(
                METAL,
                v(x - 0.025, 0.0, z - 0.025),
                v(x + 0.025, 2.4, z + 0.025),
                0.005,
                bronze(),
            )?;
        }
    }
    let paints = [
        teal(),
        ochre(),
        rgb(92, 98, 74),
        steel(),
        rgb(150, 44, 30),
        ivory(),
    ];
    for i in 0..4usize {
        let y = 0.12 + i as f32 * 0.6;
        p.block(METAL, v(0.0, y - 0.03, 0.0), v(0.6, y, 2.6), 0.006, steel())?;
        for k in 0..6usize {
            let n = i * 7 + k * 5;
            let high = 0.2 + (n % 4) as f32 * 0.07;
            let z = 0.1 + k as f32 * 0.42;
            let paint = paints[n % paints.len()];
            if n % 9 == 4 {
                continue;
            }
            if n % 3 == 0 {
                p.rod(
                    ENAMEL,
                    v(0.3, y, z + 0.17),
                    v(0.3, y + high, z + 0.17),
                    0.15,
                    paint,
                )?;
                p.rod(
                    METAL,
                    v(0.3, y + high, z + 0.17),
                    v(0.3, y + high + 0.03, z + 0.17),
                    0.1,
                    iron(),
                )?;
            } else {
                p.block(
                    ENAMEL,
                    v(0.1, y, z),
                    v(0.52, y + high, z + 0.36),
                    0.015,
                    paint,
                )?;
                p.block(
                    METAL,
                    v(0.51, y + high * 0.6, z + 0.1),
                    v(0.535, y + high * 0.6 + 0.02, z + 0.26),
                    0.004,
                    iron(),
                )?;
            }
        }
    }
    Ok(p)
}

/// A machine: a tank on feet with its pipes, gauges and a wheel.
fn machine() -> EngineResult<Part> {
    let mut p = Part::new();
    p.block(METAL, v(-0.9, 0.0, -0.9), v(0.9, 0.16, 0.9), 0.03, iron())?;
    p.rod(
        ENAMEL,
        v(0.0, 0.3, 0.0),
        v(0.0, 2.0, 0.0),
        0.62,
        rgb(92, 116, 104),
    )?;
    p.rod(
        ENAMEL,
        v(0.0, 2.0, 0.0),
        v(0.0, 2.14, 0.0),
        0.5,
        rgb(92, 116, 104),
    )?;
    for y in [0.28, 1.1, 1.92] {
        p.rod(METAL, v(0.0, y, 0.0), v(0.0, y + 0.08, 0.0), 0.66, bronze())?;
    }
    for (x, z) in [(0.5, 0.5), (-0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)] {
        p.rod(METAL, v(x, 0.1, z), v(x, 0.4, z), 0.05, iron())?;
        p.rod(
            METAL,
            v(x * 1.5, 0.12, z),
            v(x * 1.5, HIGH, z),
            0.05,
            rgb(136, 96, 70),
        )?;
        p.rod(
            METAL,
            v(x * 0.9, 1.4, z),
            v(x * 1.5, 1.4, z),
            0.04,
            rgb(136, 96, 70),
        )?;
        p.rod(
            METAL,
            v(x * 1.5, 1.34, z),
            v(x * 1.5, 1.46, z),
            0.07,
            bronze(),
        )?;
    }
    for i in 0..3 {
        let y = 1.3 + i as f32 * 0.22;
        p.rod(METAL, v(0.6, y, 0.0), v(0.7, y, 0.0), 0.08, bronze())?;
        p.rod(
            GLOW,
            v(0.7, y, 0.0),
            v(0.705, y, 0.0),
            0.06,
            rgb(90, 84, 60),
        )?;
    }
    let hub = v(0.84, 0.8, 0.0);
    p.rod(METAL, v(0.6, 0.8, 0.0), hub, 0.025, steel())?;
    for i in 0..12 {
        let at = |i: i32| {
            let a = i as f32 * std::f32::consts::TAU / 12.0;
            hub + v(0.0, a.cos(), a.sin()) * 0.2
        };
        p.rod(ENAMEL, at(i), at(i + 1), 0.018, rgb(160, 30, 22))?;
        if i % 3 == 0 {
            p.rod(METAL, hub, at(i), 0.01, rgb(160, 30, 22))?;
        }
    }
    Ok(p)
}

/// A trough of earth, 2.6 m long along z.
fn trough() -> EngineResult<Part> {
    let mut p = Part::new();
    p.block(ENAMEL, v(-0.4, 0.0, -1.3), v(0.4, 0.55, 1.3), 0.04, ivory())?;
    p.block(
        ENAMEL,
        v(-0.35, 0.5, -1.25),
        v(0.35, 0.57, 1.25),
        0.01,
        rgb(46, 32, 22),
    )?;
    p.block(
        ENAMEL,
        v(-0.415, 0.24, -1.2),
        v(0.415, 0.36, 1.2),
        0.01,
        teal(),
    )?;
    p.block(
        METAL,
        v(-0.43, 0.5, -1.33),
        v(-0.33, 0.6, 1.33),
        0.015,
        bronze(),
    )?;
    p.block(
        METAL,
        v(0.33, 0.5, -1.33),
        v(0.43, 0.6, 1.33),
        0.015,
        bronze(),
    )?;
    Ok(p)
}

/// A flight of stairs along +x, from y = 0 at x = -4 to the next deck.
fn stairs(rise: f32) -> EngineResult<Part> {
    let mut p = Part::new();
    let many = 20;
    for i in 0..many {
        let (x, y) = (-4.0 + i as f32 * 0.4, (i + 1) as f32 * rise / many as f32);
        p.block(
            TREAD,
            v(x, y - 0.05, -1.1),
            v(x + 0.44, y, 1.1),
            0.008,
            Color::WHITE,
        )?;
        p.block(
            METAL,
            v(x - 0.005, y - 0.055, -1.1),
            v(x + 0.04, y + 0.004, 1.1),
            0.006,
            ochre(),
        )?;
    }
    for z in [-1.16, 1.16] {
        let mut side = Part::new();
        side.beam(
            ENAMEL,
            &[(-4.1, -0.1), (4.0, rise - 0.1)],
            0.3,
            0.08,
            ivory(),
        )?;
        side.beam(
            METAL,
            &[(-4.0, 1.0), (4.0, rise + 1.0)],
            0.06,
            0.06,
            bronze(),
        )?;
        side.beam(
            ENAMEL,
            &[(-4.0, 0.55), (4.0, rise + 0.55)],
            0.025,
            0.025,
            teal(),
        )?;
        for i in 0..6 {
            let (x, y) = (-3.9 + i as f32 * 1.56, i as f32 * rise / 5.13);
            side.block(
                ENAMEL,
                v(x - 0.02, y, -0.02),
                v(x + 0.02, y + 1.0, 0.02),
                0.004,
                teal(),
            )?;
        }
        p.join(&side, Vec3::Z * z)?;
    }
    Ok(p)
}

/// A crossing between the two corridors, 22.4 m along x: its floor with the
/// hole of the stairs from below, walls, ceiling with the hole to above.
fn crossing(half: f32, hole: bool) -> EngineResult<Part> {
    let mut p = Part::new();
    let w = PANEL;
    let plates = (half * 2.0 / 1.4) as usize;
    for i in 0..plates {
        let x = -half + i as f32 * 1.4;
        let mut plate = |z: (f32, f32)| -> EngineResult<()> {
            p.block(
                TREAD,
                v(x + 0.005, -0.05, z.0),
                v(x + 1.395, 0.0, z.1),
                0.005,
                Color::WHITE,
            )?;
            p.block(
                ENAMEL,
                v(x, -0.3, z.0),
                v(x + 1.4, -0.06, z.1),
                0.02,
                rgb(104, 98, 88),
            )
        };
        plate((-w, 0.24))?;
        if !hole || x > 4.1 || x + 1.4 < -4.1 {
            plate((0.25, 2.75))?;
        }
        plate((2.76, w))?;
    }
    if hole {
        for (x0, x1) in [(-5.6, -4.1), (4.1, 5.6)] {
            p.block(
                TREAD,
                v(x0, -0.05, 0.25),
                v(x1, 0.0, 2.75),
                0.005,
                Color::WHITE,
            )?;
            p.block(
                ENAMEL,
                v(x0, -0.3, 0.25),
                v(x1, -0.06, 2.75),
                0.02,
                rgb(104, 98, 88),
            )?;
        }
        p.block(
            METAL,
            v(-4.1, -0.31, 0.2),
            v(4.1, 0.03, 0.27),
            0.01,
            bronze(),
        )?;
        for y in [0.35, 0.7, 1.05] {
            p.rod(
                if y > 1.0 { METAL } else { ENAMEL },
                v(-3.9, y, 0.22),
                v(4.1, y, 0.22),
                if y > 1.0 { 0.03 } else { 0.014 },
                if y > 1.0 { bronze() } else { teal() },
            )?;
        }
        for i in 0..7 {
            let x = -3.9 + i as f32 * 1.333;
            p.block(
                ENAMEL,
                v(x - 0.022, 0.0, 0.2),
                v(x + 0.022, 1.05, 0.24),
                0.005,
                teal(),
            )?;
        }
    }
    for (lo, hi) in [(-w, -w + 0.1), (w - 0.1, w)] {
        p.block(ENAMEL, v(-half, 0.0, lo), v(half, 3.6, hi), 0.001, ivory())?;
        let (a, b) = if lo < 0.0 {
            (hi - 0.01, hi + 0.03)
        } else {
            (lo - 0.03, lo + 0.01)
        };
        for i in 0..14 {
            let x = -half + 0.1 + i as f32 * 1.586;
            p.block(ENAMEL, v(x, 0.2, a), v(x + 1.5, 0.84, b), 0.012, ivory())?;
            p.block(ENAMEL, v(x, 0.87, a), v(x + 1.5, 1.14, b), 0.012, ochre())?;
            p.block(ENAMEL, v(x, 1.17, a), v(x + 1.5, 2.5, b), 0.012, ivory())?;
        }
        let (a, b) = if lo < 0.0 {
            (hi, hi + 0.12)
        } else {
            (lo - 0.12, lo)
        };
        p.block(METAL, v(-half, 2.62, a), v(half, 2.8, b), 0.02, bronze())?;
        p.block(
            GLOW,
            v(-half + 0.5, 2.6, a + 0.03),
            v(half - 0.5, 2.625, b - 0.03),
            0.004,
            warm(),
        )?;
    }
    for s in [-1.0f32, 1.0] {
        let (a, b) = if s < 0.0 {
            (-half, -half + 0.1)
        } else {
            (half - 0.1, half)
        };
        p.block(ENAMEL, v(a, 0.0, -0.25), v(b, 3.6, w), 0.004, ivory())?;
        p.block(ENAMEL, v(a, 2.55, -w), v(b, 3.6, -0.2), 0.004, ivory())?;
        for z in [-2.75, -0.3] {
            p.block(
                METAL,
                v(a - 0.02, 0.0, z - 0.08),
                v(b + 0.02, 2.6, z + 0.08),
                0.02,
                bronze(),
            )?;
        }
        p.block(
            METAL,
            v(a - 0.02, 2.5, -2.8),
            v(b + 0.02, 2.66, -0.22),
            0.02,
            bronze(),
        )?;
    }
    // Ribs, and what hangs under the deck above.
    for i in 0..5 {
        let x = (i as f32 - 2.0) * 4.6;
        for z in [-w + 0.1, w - 0.1] {
            p.block(
                METAL,
                v(x - 0.1, 0.0, z - 0.14),
                v(x + 0.1, 3.3, z + 0.14),
                0.025,
                bronze(),
            )?;
        }
        p.block(
            METAL,
            v(x - 0.09, 3.12, -w),
            v(x + 0.09, 3.3, 0.2),
            0.025,
            bronze(),
        )?;
        for z in [-2.1, -1.5, -0.7] {
            p.block(
                METAL,
                v(x - 0.12, 3.0, z - 0.1),
                v(x - 0.06, 3.13, z + 0.1),
                0.006,
                iron(),
            )?;
        }
    }
    for (z, y, r, paint) in [
        (-2.45, 3.04, 0.085, ivory()),
        (-2.2, 3.08, 0.055, steel()),
        (-2.03, 3.06, 0.04, rgb(132, 96, 72)),
        (-1.55, 3.02, 0.11, rgb(132, 126, 114)),
        (-0.75, 3.07, 0.05, rgb(132, 96, 72)),
        (-0.6, 3.08, 0.03, rgb(38, 64, 110)),
        (-0.53, 3.08, 0.03, iron()),
    ] {
        p.rod(METAL, v(-half, y, z), v(half, y, z), r, paint)?;
    }
    for x in [-7.4, -2.3, 2.3, 7.4] {
        p.block(
            METAL,
            v(x - 0.7, 2.9, -1.3),
            v(x + 0.7, 2.98, -1.02),
            0.02,
            iron(),
        )?;
        p.block(
            GLOW,
            v(x - 0.64, 2.885, -1.25),
            v(x + 0.64, 2.91, -1.07),
            0.006,
            warm(),
        )?;
    }
    Ok(p)
}

/// A wall of a corridor with the wide way into a crossing in it.
fn passage_wall() -> EngineResult<Part> {
    let mut p = Part::new();
    for z in [(-H, -1.2), (1.2, H)] {
        p.sweep(ENAMEL, &wall_line(), z, ivory())?;
        let end = if z.0 < 0.0 { z.1 } else { z.0 };
        cheek(&mut p, end, z.0 < 0.0)?;
    }
    let mut frame = Part::new();
    let line = [
        (-1.14, 0.0),
        (-1.14, 2.25),
        (-0.8, 2.56),
        (0.8, 2.56),
        (1.14, 2.25),
        (1.14, 0.0),
    ];
    frame.beam(METAL, &line, 0.16, 0.4, bronze())?;
    frame.beam(METAL, &line, 0.05, 0.46, steel())?;
    p.join(
        &frame.turned(Place::new(0.12 - AISLE, 0.0, 0.0).with_yaw_deg(90.0))?,
        Vec3::ZERO,
    )?;
    p.block(
        ENAMEL,
        v(-AISLE, 2.6, -1.3),
        v(0.2 - AISLE, 3.2, 1.3),
        0.02,
        ivory(),
    )?;
    p.block(
        ENAMEL,
        v(0.18 - AISLE, 2.68, -0.5),
        v(0.23 - AISLE, 2.88, 0.5),
        0.01,
        teal(),
    )?;
    Ok(p)
}

// ---- The hall. ----

/// A great rib up one side, its foot at the origin, `high` metres.
fn pillar(high: f32) -> EngineResult<Part> {
    let mut p = Part::new();
    p.beam(
        METAL,
        &[
            (0.5, 0.0),
            (0.0, 2.2),
            (0.0, high - 6.0),
            (1.6, high - 1.5),
            (11.2, high),
        ],
        0.55,
        0.42,
        bronze(),
    )?;
    p.beam(
        METAL,
        &[
            (0.5, 0.0),
            (0.0, 2.2),
            (0.0, high - 6.0),
            (1.6, high - 1.5),
            (11.2, high),
        ],
        0.68,
        0.14,
        rgb(96, 60, 36),
    )?;
    p.block(METAL, v(-0.1, 0.0, -0.45), v(1.1, 0.5, 0.45), 0.05, iron())?;
    let mut y = 2.6;
    while y < high - 6.0 {
        for z in [-0.215, 0.215] {
            for x in [-0.16, 0.16] {
                p.rod(METAL, v(x, y, z), v(x, y, z * 1.1), 0.035, steel())?;
            }
        }
        y += 0.9;
    }
    Ok(p)
}

/// A light four metres long on two wires.
fn hanging() -> EngineResult<Part> {
    let mut p = Part::new();
    p.block(
        METAL,
        v(-0.14, 0.0, -2.2),
        v(0.14, 0.14, 2.2),
        0.03,
        bronze(),
    )?;
    p.block(GLOW, v(-0.1, -0.03, -2.1), v(0.1, 0.01, 2.1), 0.01, warm())?;
    for z in [-1.8, 1.8] {
        p.rod(METAL, v(0.0, 0.1, z), v(0.0, 9.0, z), 0.012, iron())?;
    }
    Ok(p)
}

/// The hall's floor, 6 m along z and 22.4 across.
fn plaza(half: f32) -> EngineResult<Part> {
    let mut p = Part::new();
    let many = 8;
    let w = half * 2.0 / many as f32;
    for i in 0..many {
        for k in 0..2 {
            let (x, z) = (-half + i as f32 * w, k as f32 * 3.0 - 3.0);
            let c = if (i + k) % 3 == 0 {
                rgb(120, 92, 68)
            } else {
                rgb(98, 84, 70)
            };
            p.block(
                METAL,
                v(x + 0.01, -0.06, z + 0.01),
                v(x + w - 0.01, 0.0, z + 2.99),
                0.01,
                c,
            )?;
        }
    }
    p.block(
        METAL,
        v(-half, -0.3, -3.0),
        v(half, -0.08, 3.0),
        0.001,
        iron(),
    )?;
    Ok(p)
}

fn lid(half: f32) -> EngineResult<Part> {
    let mut p = Part::new();
    for i in 0..4 {
        let (w, x) = (half * 0.5, -half + i as f32 * half * 0.5);
        p.block(
            ENAMEL,
            v(x + 0.05, 0.0, -2.9),
            v(x + w - 0.05, 0.1, 2.9),
            0.03,
            ivory(),
        )?;
        p.rod(
            METAL,
            v(x + 1.0, -0.3, -3.0),
            v(x + 1.0, -0.3, 3.0),
            0.16,
            rgb(136, 96, 70),
        )?;
        p.rod(
            METAL,
            v(x + 1.5, -0.2, -3.0),
            v(x + 1.5, -0.2, 3.0),
            0.1,
            steel(),
        )?;
    }
    p.block(
        METAL,
        v(-half, 0.12, -3.0),
        v(half, 0.3, 3.0),
        0.001,
        iron(),
    )?;
    Ok(p)
}

/// The wall at an end of the hall: `decks` decks of panels, facing +z.
fn end_wall(half: f32, decks: usize, rise: f32) -> EngineResult<Part> {
    let mut p = Part::new();
    let high = decks as f32 * rise;
    p.block(
        ENAMEL,
        v(-half, 0.0, -0.3),
        v(half, high, 0.0),
        0.001,
        ivory(),
    )?;
    for d in 0..decks {
        let y = d as f32 * rise;
        for i in 0..8 {
            let w = half / 4.0;
            let x = -half + i as f32 * w;
            p.block(
                ENAMEL,
                v(x + 0.08, y + 0.5, -0.02),
                v(x + w - 0.08, y + rise - 0.3, 0.05),
                0.03,
                ivory(),
            )?;
            if (i * 5 + d * 3) % 7 == 0 {
                p.block(
                    METAL,
                    v(x + 0.5, y + 1.2, 0.03),
                    v(x + w - 0.5, y + 2.4, 0.1),
                    0.03,
                    steel(),
                )?;
            }
        }
        p.block(
            METAL,
            v(-half, y + 0.02, -0.02),
            v(half, y + 0.3, 0.16),
            0.03,
            bronze(),
        )?;
        p.block(
            GLOW,
            v(-half + 1.0, y, 0.06),
            v(half - 1.0, y + 0.025, 0.12),
            0.006,
            warm(),
        )?;
    }
    Ok(p)
}

/// Copies of one part: a model for each look it uses.
#[derive(Clone)]
pub struct Model(Vec<LodId>);

impl Model {
    fn of(world: &mut World, looks: &Looks, part: Part, lit: f32) -> EngineResult<Self> {
        let mut ids = Vec::new();
        for (look, mut mesh) in part.meshes.into_iter().enumerate() {
            if mesh.point_count() > 0 {
                looks.dress(look, &mut mesh, lit)?;
                let id = world.spawn_lod(vec![LodLevel::new(mesh, 900.0)])?;
                ids.push(id);
            }
        }
        Ok(Self(ids))
    }
    pub fn lods(&self) -> &[LodId] {
        &self.0
    }
    pub fn put(&self, mut content: RoomContent, places: Vec<Place>) -> RoomContent {
        for id in &self.0 {
            content = content.place(*id, places.clone());
        }
        content
    }
}

/// Every part there is.
#[derive(Clone)]
pub struct Kit {
    pub walls: [Model; 3],
    pub door_wall: Model,
    pub leaf: Model,
    pub rib: Model,
    pub deck: Model,
    pub ceiling: Model,
    pub balcony: Model,
    pub bulkhead: Model,
    /// Six metres of corridor seen from afar: walled on both sides, open to
    /// the hall on the left, and the same without the door wall.
    pub far_closed: Model,
    pub far_open: Model,
    pub outer: Model,
    pub inner: Model,
    pub bunk: Model,
    pub desk: Model,
    pub crates: [Model; 3],
    pub shelves: Model,
    pub machine: Model,
    pub trough: Model,
    pub stairs: Model,
    pub passage: Model,
    crossings: [Model; 2],
    pub pillar: Model,
    pub hanging: Model,
    pub plaza: Model,
    pub lid: Model,
    pub end_wall: Model,
    pub plants: Vec<LodId>,
}

/// The sizes the plan gives the kit.
pub struct Sizes {
    pub rise: f32,
    pub outer: f32,
    pub inner: f32,
    pub hall: f32,
    pub hall_decks: usize,
}

fn far(open: bool) -> EngineResult<Part> {
    let mut p = Part::new();
    for k in [-H, H] {
        p.join(&wall_plain(false)?, Vec3::Z * k)?;
        if open {
            p.join(&balcony()?, Vec3::Z * k)?;
        } else {
            p.join(&wall_plain(true)?, Vec3::Z * k)?;
        }
    }
    p.block(
        TREAD,
        v(-AISLE, -0.2, -PANEL),
        v(-0.64, 0.0, PANEL),
        0.001,
        Color::WHITE,
    )?;
    p.block(
        TREAD,
        v(0.64, -0.2, -PANEL),
        v(AISLE, 0.0, PANEL),
        0.001,
        Color::WHITE,
    )?;
    p.block(
        METAL,
        v(-0.64, -0.2, -PANEL),
        v(0.64, 0.004, PANEL),
        0.001,
        rgb(124, 110, 96),
    )?;
    p.block(
        METAL,
        v(-AISLE, 3.1, -PANEL),
        v(AISLE, 3.3, PANEL),
        0.001,
        iron(),
    )?;
    p.block(
        ENAMEL,
        v(-0.55, 2.84, -PANEL),
        v(0.55, 2.9, PANEL),
        0.001,
        rgb(200, 186, 156),
    )?;
    for s in [-0.9, 0.9] {
        p.block(
            METAL,
            v(s - 0.25, 2.88, -PANEL),
            v(s + 0.25, 3.0, PANEL),
            0.001,
            rgb(130, 84, 54),
        )?;
    }
    for z in [-PANEL, 0.0] {
        p.join(&rib()?, Vec3::Z * z)?;
    }
    Ok(p)
}

/// The left wall, or the right one, in a few faces.
fn wall_plain(left: bool) -> EngineResult<Part> {
    let mut p = Part::new();
    p.sweep(ENAMEL, &wall_line(), (-H, H), ivory())?;
    strip(&mut p, (-H + 0.16, H - 0.16))?;
    p.block(
        ENAMEL,
        v(0.1 - AISLE, 0.84, -H),
        v(0.15 - AISLE, 1.14, H),
        0.001,
        ochre(),
    )?;
    p.rod(
        ENAMEL,
        v(0.27 - AISLE, 0.98, 0.2),
        v(0.27 - AISLE, 0.98, H - 0.2),
        0.032,
        teal(),
    )?;
    // A door, as much of it as one sees from there.
    let x = 0.13 - AISLE;
    for z in [-0.7, 0.66] {
        p.block(
            METAL,
            v(x, 0.0, z - 0.08),
            v(x + 0.06, 2.24, z + 0.08),
            0.001,
            steel(),
        )?;
    }
    p.block(
        METAL,
        v(x, 2.12, -0.78),
        v(x + 0.06, 2.28, 0.74),
        0.001,
        steel(),
    )?;
    p.block(
        METAL,
        v(x, 1.38, -0.2),
        v(x + 0.03, 1.86, 0.2),
        0.001,
        iron(),
    )?;
    if left {
        return Ok(p);
    }
    p.turned(Place::default().with_yaw_deg(180.0))
}

impl Kit {
    /// A crossing, with stairs coming up through its floor or without.
    pub fn crossing(&self, stairs_below: bool) -> &Model {
        &self.crossings[usize::from(stairs_below)]
    }

    pub fn new(world: &mut World, sizes: &Sizes) -> EngineResult<Self> {
        let looks = Looks::new()?;
        let high = sizes.hall_decks as f32 * sizes.rise;
        // What is seen only when its room is far carries its light itself.
        let glimmer = 0.16;
        let mut one = |part: EngineResult<Part>, lit: f32| Model::of(world, &looks, part?, lit);
        let kit = Self {
            walls: [one(wall(0), 0.0)?, one(wall(1), 0.0)?, one(wall(2), 0.0)?],
            door_wall: one(door_wall(), 0.0)?,
            leaf: one(leaf(), 0.0)?,
            rib: one(rib(), 0.0)?,
            deck: one(deck(), 0.0)?,
            ceiling: one(ceiling(), 0.0)?,
            balcony: one(balcony(), 0.0)?,
            bulkhead: one(bulkhead(), 0.05)?,
            far_closed: one(far(false)?.lit_by(lamplight()), glimmer)?,
            far_open: one(far(true)?.lit_by(lamplight()), glimmer)?,
            outer: one(shell(sizes.outer, true), 0.0)?,
            inner: one(shell(sizes.inner, false), 0.0)?,
            bunk: one(bunk(), 0.0)?,
            desk: one(desk(), 0.0)?,
            crates: [
                one(crate_(rgb(74, 82, 62)), 0.0)?,
                one(crate_(teal()), 0.0)?,
                one(crate_(rgb(196, 184, 156)), 0.0)?,
            ],
            shelves: one(shelves(), 0.0)?,
            machine: one(machine(), 0.0)?,
            trough: one(trough(), 0.0)?,
            stairs: one(stairs(sizes.rise), 0.0)?,
            passage: one(passage_wall(), 0.0)?,
            crossings: [
                one(crossing(sizes.hall, false), 0.0)?,
                one(crossing(sizes.hall, true), 0.0)?,
            ],
            pillar: one(pillar(high - 0.5), 0.03)?,
            hanging: one(hanging(), 0.0)?,
            plaza: one(plaza(sizes.hall), 0.0)?,
            lid: one(lid(sizes.hall), 0.03)?,
            end_wall: one(end_wall(sizes.hall, sizes.hall_decks, sizes.rise), 0.05)?,
            plants: Vec::new(),
        };
        let kinds = [
            WildPlant::Monstera,
            WildPlant::ElephantEar,
            WildPlant::Banana,
        ];
        let plants = build_all(&kinds, |k| wild_plant_model(*k, 1))?;
        let plants = plants.iter().map(|m| world.spawn_lod(m.lod_levels()));
        Ok(Self {
            plants: plants.collect::<EngineResult<_>>()?,
            ..kit
        })
    }
}
