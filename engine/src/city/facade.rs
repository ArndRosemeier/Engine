//! Turns a body of storeys ([`Mass`]) into walls, glass, slabs and roofs, as
//! fine as the cube it is made for can show.
use super::blocks::{Mass, Roof, Skin};
use super::shape::{self, clip_box, out};
use super::style::{Build, Style, CURTAIN, GARDEN, LOGGIA, OLD, PUNCHED, SHOP, STYLES};
use crate::color::{rgb, Color};
use crate::error::EngineResult;
use crate::mesh::Mesh;
use crate::pieces::PieceCube;
use crate::rng::{mix64, unit_of_u64, SplitMix64};
use glam::{Vec2, Vec3};

/// How much of a building a cube shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Detail {
    /// Walls with painted windows.
    Flat,
    /// The same, with the slabs and parapets that stand out.
    Bands,
    /// Openings with glass set back in them.
    Openings,
    /// Frames, rails, sills.
    Full,
}

impl Detail {
    pub fn of(level: u32) -> Self {
        match level {
            0 => Self::Full,
            1 => Self::Openings,
            2 | 3 => Self::Bands,
            _ => Self::Flat,
        }
    }
}

/// The meshes of one cube, by what they are made of.
#[derive(Default)]
pub struct Parts {
    pub ceramic: Mesh,
    pub stone: Mesh,
    /// The same two with the windows painted on by the shader.
    pub far_ceramic: Mesh,
    pub far_stone: Mesh,
    /// Glass with rooms behind it, and everything that is lit at night.
    pub glass: Mesh,
    pub metal: Mesh,
    pub green: Mesh,
    pub gravel: Mesh,
    pub tiles: Mesh,
    pub paving: Mesh,
    /// The same where street lamps stand.
    pub street: Mesh,
    /// The water of a basin.
    pub pool: Mesh,
    /// What the walls cast far away, where they have more to them than this.
    pub plain: Option<Vec<[Vec3; 3]>>,
}

impl Parts {
    /// The meshes that [`Self::plain`] stands in for.
    pub fn walls(&self) -> [&Mesh; 4] {
        [
            &self.ceramic,
            &self.stone,
            &self.far_ceramic,
            &self.far_stone,
        ]
    }

    /// Says what casts a shadow far away: one of the walls' meshes for all of
    /// them; not what lies on the ground, nor rails and panes.
    pub fn far_shadows(&mut self) {
        self.street.set_far_shadow(Vec::new());
        self.pool.set_far_shadow(Vec::new());
        let Some(mut plain) = self.plain.take() else {
            return;
        };
        self.metal.set_far_shadow(Vec::new());
        self.glass.set_far_shadow(Vec::new());
        for walls in [
            &mut self.ceramic,
            &mut self.stone,
            &mut self.far_ceramic,
            &mut self.far_stone,
        ] {
            if walls.point_count() > 0 {
                walls.set_far_shadow(std::mem::take(&mut plain));
            }
        }
    }

    /// Every mesh a body of storeys is built into.
    fn all(&mut self) -> [&mut Mesh; 10] {
        [
            &mut self.ceramic,
            &mut self.stone,
            &mut self.far_ceramic,
            &mut self.far_stone,
            &mut self.glass,
            &mut self.metal,
            &mut self.green,
            &mut self.gravel,
            &mut self.tiles,
            &mut self.paving,
        ]
    }
}

/// The row of the shader's styles that means "a lamp".
pub const LAMP_ROW: f32 = 256.0 * 15.0;

pub fn paint(c: [u8; 3], by: f32) -> Color {
    let v = |i: usize| (f32::from(c[i]) * by).clamp(0.0, 255.0) as u8;
    rgb(v(0), v(1), v(2))
}

/// Four corners, counter-clockwise from the front.
pub fn quad(mesh: &mut Mesh, at: [Vec3; 4], uv: [[f32; 2]; 4], color: Color) -> EngineResult<()> {
    let mut ids = [None; 4];
    for i in 0..4 {
        let id = mesh.add_point(at[i])?;
        mesh.set_point_color(id, color)?;
        mesh.set_point_uv(id, uv[i])?;
        ids[i] = Some(id);
    }
    if let [Some(a), Some(b), Some(c), Some(d)] = ids {
        // A corner may be drawn to a point.
        if at[0].distance_squared(at[1]) < 1e-8 {
            return mesh.add_triangle(b, c, d);
        }
        if at[2].distance_squared(at[3]) < 1e-8 {
            return mesh.add_triangle(a, b, c);
        }
        mesh.add_quad(a, b, c, d)?;
    }
    Ok(())
}

/// A convex polygon at one height, looking up.
pub fn plate(mesh: &mut Mesh, ring: &[Vec2], y: f32, less: Vec3, color: Color) -> EngineResult<()> {
    if ring.len() < 3 || shape::area(ring) < 0.02 {
        return Ok(());
    }
    let mut ids = Vec::with_capacity(ring.len());
    for p in ring {
        let id = mesh.add_point(Vec3::new(p.x, y, p.y) - less)?;
        mesh.set_point_color(id, color)?;
        mesh.set_point_uv(id, [p.x * 0.25, p.y * 0.25])?;
        ids.push(id);
    }
    for i in 1..ids.len() - 1 {
        mesh.add_triangle(ids[0], ids[i], ids[i + 1])?;
    }
    Ok(())
}

/// The same, looking down.
pub fn ceiling(
    mesh: &mut Mesh,
    ring: &[Vec2],
    y: f32,
    less: Vec3,
    color: Color,
) -> EngineResult<()> {
    if ring.len() < 3 || shape::area(ring) < 0.02 {
        return Ok(());
    }
    let mut ids = Vec::with_capacity(ring.len());
    for p in ring.iter().rev() {
        let id = mesh.add_point(Vec3::new(p.x, y, p.y) - less)?;
        mesh.set_point_color(id, color)?;
        ids.push(id);
    }
    for i in 1..ids.len() - 1 {
        mesh.add_triangle(ids[0], ids[i], ids[i + 1])?;
    }
    Ok(())
}

/// A wall's own frame: along it, up, and out of it, in the cube's metres.
#[derive(Clone, Copy)]
pub struct Frame {
    pub from: Vec3,
    pub along: Vec3,
    pub out: Vec3,
}

impl Frame {
    /// `a` to `b` in the plan, its foot at height `y`.
    pub fn new(a: Vec2, b: Vec2, y: f32, less: Vec3) -> Self {
        let t = (b - a).normalize_or(Vec2::X);
        let n = out(t);
        Self {
            from: Vec3::new(a.x, y, a.y) - less,
            along: Vec3::new(t.x, 0.0, t.y),
            out: Vec3::new(n.x, 0.0, n.y),
        }
    }
    pub fn at(&self, s: f32, y: f32, o: f32) -> Vec3 {
        self.from + self.along * s + Vec3::Y * y + self.out * o
    }
    /// A flat piece parallel to the wall.
    pub fn flat(
        &self,
        m: &mut Mesh,
        s: [f32; 2],
        y: [f32; 2],
        o: f32,
        c: Color,
    ) -> EngineResult<()> {
        if s[1] - s[0] < 1e-3 || y[1] - y[0] < 1e-3 {
            return Ok(());
        }
        let p = [[s[0], y[0]], [s[1], y[0]], [s[1], y[1]], [s[0], y[1]]];
        quad(m, p.map(|[s, y]| self.at(s, y, o)), p, c)
    }
    /// A bar on the wall: front, sides, top and bottom; its back is open.
    pub fn bar(
        &self,
        m: &mut Mesh,
        s: [f32; 2],
        y: [f32; 2],
        o: [f32; 2],
        c: Color,
    ) -> EngineResult<()> {
        self.flat(m, s, y, o[1], c)?;
        let (w, h, d) = (s[1] - s[0], y[1] - y[0], o[1] - o[0]);
        let uv = |a: f32, b: f32| [[0.0, 0.0], [a, 0.0], [a, b], [0.0, b]];
        let [s0, s1] = s;
        let [y0, y1] = y;
        let [o0, o1] = o;
        let p = |s: f32, y: f32, o: f32| self.at(s, y, o);
        quad(
            m,
            [p(s0, y1, o1), p(s1, y1, o1), p(s1, y1, o0), p(s0, y1, o0)],
            uv(w, d),
            c,
        )?;
        quad(
            m,
            [p(s0, y0, o0), p(s1, y0, o0), p(s1, y0, o1), p(s0, y0, o1)],
            uv(w, d),
            c,
        )?;
        quad(
            m,
            [p(s1, y0, o1), p(s1, y0, o0), p(s1, y1, o0), p(s1, y1, o1)],
            uv(d, h),
            c,
        )?;
        quad(
            m,
            [p(s0, y0, o0), p(s0, y0, o1), p(s0, y1, o1), p(s0, y1, o0)],
            uv(d, h),
            c,
        )
    }
}

/// Which way each corner of a ring moves when its edges move out by 1 m.
fn mitres(ring: &[Vec2], party: u64) -> Vec<Vec2> {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let t = |a: usize, b: usize| (ring[b % n] - ring[a % n]).normalize_or_zero();
            let (p, q) = (out(t(i + n - 1, i)), out(t(i, i + 1)));
            // Beside a neighbour it goes straight out of the front.
            match [(i + n - 1) % n, i].map(|e| party >> e & 1 == 1) {
                [true, false] => return q,
                [false, true] => return p,
                _ => {}
            }
            let m = p + q;
            m / (1.0 + p.dot(q)).max(0.35)
        })
        .collect()
}

/// A dice of its own for one bay.
fn dice(seed: u64, i: usize, k: u32, j: u32) -> SplitMix64 {
    SplitMix64::new(mix64(
        seed ^ ((i as u64) << 40 | u64::from(k) << 20 | u64::from(j)),
    ))
}

/// One body being built into one cube.
struct Maker<'a> {
    m: &'a Mass,
    cube: &'a PieceCube,
    parts: &'a mut Parts,
    detail: Detail,
    /// What the whole house shares: does it have fins, shutters, solid rails.
    taste: u64,
    metal: Color,
}

/// Builds what of a body lies in the cube.
pub fn build(m: &Mass, cube: &PieceCube, detail: Detail, parts: &mut Parts) -> EngineResult<()> {
    let (lo, hi) = (cube.min, cube.max());
    if m.base - m.sunk - m.columns - 1.0 > hi.y || m.top() + 9.0 < lo.y {
        return Ok(());
    }
    let r = Vec2::splat(m.reach + 3.0);
    let (a, b) = (m.middle - r, m.middle + r);
    if a.x > hi.x || a.y > hi.z || b.x < lo.x || b.y < lo.z {
        return Ok(());
    }
    let taste = mix64(m.seed >> 3);
    let metal = match taste % 4 {
        0 => rgb(58, 56, 54),
        1 => rgb(112, 92, 70),
        2 => rgb(150, 152, 154),
        _ => rgb(84, 84, 86),
    };
    let mut maker = Maker {
        m,
        cube,
        parts,
        detail,
        taste,
        metal,
    };
    let ways = mitres(&m.ring, m.party);
    let first = maker.parts.all().map(|p| p.point_count());
    for i in 0..m.ring.len() {
        maker.side(i, &ways)?;
    }
    maker.under(&ways)?;
    maker.roof(&ways)?;
    if m.warp.is_some() {
        for (mesh, first) in parts.all().into_iter().zip(first) {
            mesh.move_points(first, |p| m.bent(p + lo) - lo);
        }
    }
    Ok(())
}

impl Maker<'_> {
    fn wall_color(&self) -> Color {
        paint(self.m.tint, 1.0)
    }
    fn wall(&mut self) -> &mut Mesh {
        match self.m.skin {
            Skin::Ceramic => &mut self.parts.ceramic,
            Skin::Stone => &mut self.parts.stone,
        }
    }
    fn holds(&self, p: Vec2, y: f32) -> bool {
        let p = Vec3::new(p.x, y, p.y);
        p.cmpge(self.cube.min).all() && p.cmplt(self.cube.max()).all()
    }

    /// The part of a wall from `a` to `b` that lies over the cube: from, to
    /// (metres along it).
    fn over(&self, a: Vec2, b: Vec2) -> Option<[f32; 2]> {
        let (lo, hi) = (self.cube.min, self.cube.max());
        let long = a.distance(b);
        let t = (b - a) / long.max(1e-4);
        let (mut s0, mut s1) = (0.0f32, long);
        for (p, d, l, h) in [(a.x, t.x, lo.x, hi.x), (a.y, t.y, lo.z, hi.z)] {
            if d.abs() < 1e-6 {
                if p < l || p >= h {
                    return None;
                }
            } else {
                let (x, y) = ((l - p) / d, (h - p) / d);
                s0 = s0.max(x.min(y));
                s1 = s1.min(x.max(y));
            }
        }
        (s1 - s0 > 1e-3).then_some([s0, s1])
    }

    /// A plain piece of wall between two heights, cut to the cube.
    fn strip(&mut self, a: Vec2, b: Vec2, y: [f32; 2], o: f32) -> EngineResult<()> {
        let Some(s) = self.over(a, b) else {
            return Ok(());
        };
        let y = [y[0].max(self.cube.min.y), y[1].min(self.cube.max().y)];
        let f = Frame::new(a, b, 0.0, self.cube.min);
        let c = self.wall_color();
        f.flat(self.wall(), s, y, o, c)
    }

    fn side(&mut self, i: usize, ways: &[Vec2]) -> EngineResult<()> {
        let m = self.m;
        let n = m.ring.len();
        let (a, b) = (m.ring[i], m.ring[(i + 1) % n]);
        let long = a.distance(b);
        if long < 0.05 {
            return Ok(());
        }
        if m.sunk > 0.0 {
            self.strip(a, b, [m.base - m.sunk, m.base], 0.0)?;
        }
        if m.party >> i & 1 == 1 {
            return self.strip(a, b, [m.base, m.top()], 0.0);
        }
        let style = &STYLES[m.style];
        let bays = (long / style.bay).round().max(1.0);
        // Whole rooms of the shader's: see `room` in facade.wgsl.
        let first = 6.0 * ((mix64(m.seed ^ i as u64) % 200) as f32);
        let row = 256.0 * m.style as f32;
        if self.detail <= Detail::Bands {
            self.painted(a, b, bays, first, row)?;
            let deep = style.slab.0 + m.wave > 0.6;
            if deep && style.build == Build::Glazed && self.detail == Detail::Bands {
                self.slabs(i, ways)?;
            }
            return Ok(());
        }
        let bay = long / bays;
        let less = self.cube.min;
        for k in 0..m.storeys {
            let y = m.base + k as f32 * m.storey;
            let mid = y + m.storey * 0.5;
            if mid < less.y || mid >= self.cube.max().y {
                continue;
            }
            for j in 0..bays as u32 {
                let s = [j as f32 * bay, (j + 1) as f32 * bay];
                if !self.holds(a.lerp(b, (s[0] + s[1]) * 0.5 / long), mid) {
                    continue;
                }
                let cell = Cell {
                    f: Frame::new(a.lerp(b, s[0] / long), b, y, less),
                    wide: bay,
                    high: m.storey,
                    uv: [first + j as f32, row + k as f32],
                    k,
                    dice: dice(m.seed, i, k, j),
                };
                match style.build {
                    Build::Openings => self.opening(style, cell)?,
                    Build::Glazed => {
                        let share = [s[0] / long, s[1] / long];
                        let way = [
                            ways[i].lerp(ways[(i + 1) % n], share[0]),
                            ways[i].lerp(ways[(i + 1) % n], share[1]),
                        ];
                        self.glazed(style, cell, way, [a.lerp(b, share[0]), a.lerp(b, share[1])])?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The whole side with its windows painted on.
    fn painted(&mut self, a: Vec2, b: Vec2, bays: f32, first: f32, row: f32) -> EngineResult<()> {
        let Some(s) = self.over(a, b) else {
            return Ok(());
        };
        let m = self.m;
        let y = [m.base.max(self.cube.min.y), m.top().min(self.cube.max().y)];
        if y[1] - y[0] < 1e-3 {
            return Ok(());
        }
        let long = a.distance(b);
        let f = Frame::new(a, b, 0.0, self.cube.min);
        let c = self.wall_color();
        let mesh = match m.skin {
            Skin::Ceramic => &mut self.parts.far_ceramic,
            Skin::Stone => &mut self.parts.far_stone,
        };
        // What bends on its way up goes up in short pieces.
        let many = match m.warp {
            Some(_) => ((y[1] - y[0]) / 14.0).ceil().max(1.0) as u32,
            None => 1,
        };
        for q in 0..many {
            let at = |q: u32| y[0] + (y[1] - y[0]) * q as f32 / many as f32;
            let (lo, hi) = (at(q), at(q + 1));
            let p = [[s[0], lo], [s[1], lo], [s[1], hi], [s[0], hi]];
            let uv = p.map(|[s, y]| [first + s / long * bays, row + (y - m.base) / m.storey]);
            quad(mesh, p.map(|[s, y]| f.at(s, y, 0.0)), uv, c)?;
        }
        Ok(())
    }

    /// The edges of the slabs all along one side.
    fn slabs(&mut self, i: usize, ways: &[Vec2]) -> EngineResult<()> {
        let m = self.m;
        let n = m.ring.len();
        // From afar a round body has half as many sides.
        let pairs = !self.near() && m.party == 0 && n >= 18;
        if pairs && i % 2 == 1 {
            return Ok(());
        }
        let j = (i + if pairs && i + 1 < n { 2 } else { 1 }) % n;
        let (a, b) = (m.ring[i], m.ring[j]);
        for k in 0..=m.storeys {
            let y = m.base + k as f32 * m.storey;
            if y < self.cube.min.y || y >= self.cube.max().y {
                continue;
            }
            let apart = if self.near() { 6.0 } else { 14.0 };
            let many = (a.distance(b) / apart).ceil().max(1.0) as u32;
            for q in 0..many {
                let t = [q, q + 1].map(|q| q as f32 / many as f32);
                let at = t.map(|t| a.lerp(b, t));
                if self.holds(at[0].lerp(at[1], 0.5), y) {
                    let by = at.map(|p| m.ledge(k.min(m.storeys - 1), p));
                    self.slab(at, t.map(|t| ways[i].lerp(ways[j], t)), y, by)?;
                }
            }
        }
        Ok(())
    }

    fn near(&self) -> bool {
        self.detail >= Detail::Openings
    }

    /// One piece of a slab's edge, at each end `by` metres out of the glass.
    fn slab(&mut self, at: [Vec2; 2], way: [Vec2; 2], y: f32, by: [f32; 2]) -> EngineResult<()> {
        let style = &STYLES[self.m.style];
        let garden = self.m.style == GARDEN;
        let (under, over) = if garden {
            (0.38, 0.42)
        } else {
            (style.slab.1 - 0.1, 0.1)
        };
        let less = self.cube.min;
        let p = |q: Vec2, y: f32| Vec3::new(q.x, y, q.y) - less;
        let far = [at[0] + way[0] * by[0], at[1] + way[1] * by[1]];
        let ends = by;
        let by = (by[0] + by[1]) * 0.5;
        let long = at[0].distance(at[1]);
        let c = self.wall_color();
        let uv = |h: f32| [[0.0, 0.0], [long, 0.0], [long, h], [0.0, h]];
        let (lo, hi) = (y - under, y + over);
        let (near, fine) = (self.near(), self.detail == Detail::Full);
        let w = self.wall();
        quad(
            w,
            [p(far[0], lo), p(far[1], lo), p(far[1], hi), p(far[0], hi)],
            uv(hi - lo),
            c,
        )?;
        quad(
            w,
            [p(at[0], lo), p(at[1], lo), p(far[1], lo), p(far[0], lo)],
            uv(by),
            c,
        )?;
        if garden && !near {
            // From afar: one bed.
            let bed = [p(far[0], hi), p(far[1], hi), p(at[1], hi), p(at[0], hi)];
            return quad(&mut self.parts.green, bed, uv(by), rgb(150, 160, 120));
        }
        if !garden {
            return quad(
                w,
                [p(far[0], hi), p(far[1], hi), p(at[1], hi), p(at[0], hi)],
                uv(by),
                c,
            );
        }
        // A trough along the edge, and the terrace behind it.
        let lip = ends.map(|by| 0.16 / by.max(0.3));
        let back = [far[0].lerp(at[0], lip[0]), far[1].lerp(at[1], lip[1])];
        quad(
            w,
            [p(far[0], hi), p(far[1], hi), p(back[1], hi), p(back[0], hi)],
            uv(0.16),
            c,
        )?;
        // Where there is room for it, more than half of a deep terrace is planted.
        let earth = ends.map(|by| ((0.9 + 0.5 * (by - 1.9).max(0.0)) / by.max(0.9)).min(1.0));
        let end = [far[0].lerp(at[0], earth[0]), far[1].lerp(at[1], earth[1])];
        let bed = y + 0.3;
        quad(
            &mut self.parts.green,
            [
                p(back[0], bed),
                p(back[1], bed),
                p(end[1], bed),
                p(end[0], bed),
            ],
            uv(0.8),
            rgb(150, 160, 120),
        )?;
        let w = self.wall();
        quad(
            w,
            [
                p(end[0], y + 0.1),
                p(end[1], y + 0.1),
                p(at[1], y + 0.1),
                p(at[0], y + 0.1),
            ],
            uv(by),
            c,
        )?;
        quad(
            w,
            [
                p(end[1], y + 0.1),
                p(end[0], y + 0.1),
                p(end[0], bed),
                p(end[1], bed),
            ],
            uv(0.2),
            c,
        )?;
        if !fine {
            // What grows there, where no single plant is drawn any more.
            let key = mix64(
                ((at[0].x * 2.0) as i64 as u64)
                    ^ (((at[0].y * 2.0) as i64 as u64) << 20)
                    ^ ((y * 3.0) as u64) << 40,
            );
            let leaf = 0.25 + 0.75 * unit_of_u64(key);
            if leaf > 0.45 && self.detail == Detail::Bands {
                let c = paint([74, 104, 52], 0.75 + 0.4 * leaf);
                let g = &mut self.parts.green;
                let crest = hi + leaf * 0.9;
                let mid = [
                    far[0].lerp(at[0], earth[0] * 0.5),
                    far[1].lerp(at[1], earth[1] * 0.5),
                ];
                quad(
                    g,
                    [
                        p(far[0], hi),
                        p(far[1], hi),
                        p(mid[1], crest),
                        p(mid[0], crest),
                    ],
                    uv(1.0),
                    c,
                )?;
                quad(
                    g,
                    [
                        p(end[1], bed),
                        p(end[0], bed),
                        p(mid[0], crest),
                        p(mid[1], crest),
                    ],
                    uv(1.0),
                    c,
                )?;
            }
        }
        if fine {
            let f = Frame::new(far[0], far[1], 0.0, less);
            let wide = far[0].distance(far[1]);
            let (metal, steel) = (self.metal, &mut self.parts.metal);
            for h in [0.25, 0.45, 0.66] {
                f.bar(
                    steel,
                    [0.0, wide],
                    [hi + h, hi + h + 0.025],
                    [-0.1, -0.07],
                    metal,
                )?;
            }
            f.bar(steel, [0.0, 0.04], [hi, hi + 0.68], [-0.11, -0.06], metal)?;
        }
        Ok(())
    }

    fn glazed(
        &mut self,
        style: &Style,
        mut cell: Cell,
        way: [Vec2; 2],
        at: [Vec2; 2],
    ) -> EngineResult<()> {
        let (w, h) = (cell.wide, cell.high);
        cell.glass(self, [0.0, w], [0.0, h], 0.0)?;
        let y = self.m.base + cell.k as f32 * h;
        let by = at.map(|p| self.m.ledge(cell.k, p));
        self.slab(at, way, y, by)?;
        if cell.k + 1 == self.m.storeys {
            self.slab(at, way, y + h, by)?;
        }
        if self.detail < Detail::Full {
            return Ok(());
        }
        let (f, c) = (cell.f, self.metal);
        let fins = self.m.style == CURTAIN && self.taste.is_multiple_of(3);
        if fins {
            let c = self.wall_color();
            f.bar(self.wall(), [-0.05, 0.05], [0.0, h], [0.0, 0.42], c)?;
        } else {
            f.bar(
                &mut self.parts.metal,
                [-0.03, 0.03],
                [0.0, h],
                [0.0, 0.09],
                c,
            )?;
        }
        if style.bay > 2.0 {
            f.bar(
                &mut self.parts.metal,
                [w * 0.5 - 0.025, w * 0.5 + 0.025],
                [0.0, h],
                [0.0, 0.07],
                c,
            )?;
        }
        f.bar(
            &mut self.parts.metal,
            [0.0, w],
            [h * 0.76, h * 0.76 + 0.05],
            [0.0, 0.06],
            c,
        )
    }

    /// One bay of wall with an opening in it.
    fn opening(&mut self, style: &Style, mut cell: Cell) -> EngineResult<()> {
        let (w, h, f) = (cell.wide, cell.high, cell.f);
        let g = style.glass;
        let (x, y) = ([g[0] * w, g[1] * w], [g[2] * h, g[3] * h]);
        let c = self.wall_color();
        let full = self.detail == Detail::Full;
        let r = if full { style.round } else { 0.0 };
        let deep = style.recess;
        let wall = self.wall();
        f.flat(wall, [0.0, x[0]], [0.0, h], 0.0, c)?;
        f.flat(wall, [x[1], w], [0.0, h], 0.0, c)?;
        f.flat(wall, x, [0.0, y[0]], 0.0, c)?;
        f.flat(wall, x, [y[1], h], 0.0, c)?;
        // The opening's edge, from its lower left corner round.
        let mut path = vec![[x[0], y[0]], [x[1], y[0]]];
        if r > 0.0 {
            let steps = 4;
            for (cx, a0) in [(x[1] - r, 0.0f32), (x[0] + r, 1.0)] {
                let corner = [if a0 == 0.0 { x[1] } else { x[0] }, y[1]];
                let from = path.len();
                for q in 0..=steps {
                    let a = (a0 + q as f32 / steps as f32) * std::f32::consts::FRAC_PI_2;
                    path.push([cx + r * a.cos(), y[1] - r + r * a.sin()]);
                }
                for q in from..path.len() - 1 {
                    let (p, e) = (path[q], path[q + 1]);
                    let at = [p, corner, e, e].map(|[s, y]| f.at(s, y, 0.0));
                    quad(wall, at, [p, corner, e, e], c)?;
                }
            }
        } else {
            path.extend([[x[1], y[1]], [x[0], y[1]]]);
        }
        for q in 0..path.len() {
            let (p, e) = (path[q], path[(q + 1) % path.len()]);
            let at = [
                f.at(p[0], p[1], 0.0),
                f.at(e[0], e[1], 0.0),
                f.at(e[0], e[1], -deep),
                f.at(p[0], p[1], -deep),
            ];
            let l = Vec2::from(p).distance(Vec2::from(e));
            if l > 1e-3 {
                quad(wall, at, [[0.0, 0.0], [l, 0.0], [l, deep], [0.0, deep]], c)?;
            }
        }
        cell.glass(self, x, y, -deep)?;
        if full {
            self.fittings(style, &mut cell, x, y)
        } else {
            self.balcony(style, &mut cell, x, false)
        }
    }

    /// Frames, sills, shutters, awnings: what one sees from the street.
    fn fittings(
        &mut self,
        style: &Style,
        cell: &mut Cell,
        x: [f32; 2],
        y: [f32; 2],
    ) -> EngineResult<()> {
        let (f, c) = (cell.f, self.metal);
        let (w, h) = (cell.wide, cell.high);
        let o = [-style.recess, -style.recess + 0.07];
        let old = self.m.style == OLD;
        let c = if old { rgb(226, 222, 212) } else { c };
        let t = 0.06;
        let steel = &mut self.parts.metal;
        f.bar(steel, [x[0], x[0] + t], y, o, c)?;
        f.bar(steel, [x[1] - t, x[1]], y, o, c)?;
        f.bar(steel, x, [y[0], y[0] + t], o, c)?;
        f.bar(steel, x, [y[1] - t, y[1]], o, c)?;
        let panes = ((x[1] - x[0]) / if old { 0.6 } else { 1.35 })
            .round()
            .max(1.0) as i32;
        for i in 1..panes {
            let s = x[0] + (x[1] - x[0]) * i as f32 / panes as f32;
            f.bar(steel, [s - 0.03, s + 0.03], y, o, c)?;
        }
        if old || self.m.style == SHOP {
            let s = y[0] + (y[1] - y[0]) * 0.68;
            f.bar(steel, x, [s, s + 0.05], o, c)?;
        }
        let stone = self.wall_color();
        match self.m.style {
            OLD => {
                f.bar(
                    self.wall(),
                    [x[0] - 0.12, x[1] + 0.12],
                    [y[0] - 0.14, y[0]],
                    [0.0, 0.12],
                    stone,
                )?;
                f.bar(
                    self.wall(),
                    [x[0] - 0.08, x[1] + 0.08],
                    [y[1], y[1] + 0.2],
                    [0.0, 0.06],
                    stone,
                )?;
                f.bar(self.wall(), [0.0, w], [-0.1, 0.08], [0.0, 0.07], stone)?;
                if cell.k + 1 == self.m.storeys {
                    f.bar(
                        self.wall(),
                        [0.0, w],
                        [h - 0.32, h - 0.14],
                        [0.0, 0.22],
                        stone,
                    )?;
                    f.bar(self.wall(), [0.0, w], [h - 0.14, h], [0.0, 0.42], stone)?;
                }
                if self.taste % 5 < 2 && cell.k > 0 {
                    let tone = [[74, 92, 78], [92, 104, 116], [122, 84, 60]]
                        [(self.taste / 5 % 3) as usize];
                    let steel = &mut self.parts.metal;
                    let wide = (x[1] - x[0]) * 0.5;
                    for s in [[x[0] - wide, x[0] - 0.02], [x[1] + 0.02, x[1] + wide]] {
                        f.bar(steel, s, [y[0], y[1]], [0.0, 0.05], paint(tone, 1.0))?;
                    }
                }
            }
            SHOP => {
                f.bar(self.wall(), [0.0, w], [h - 0.22, h], [0.0, 0.3], stone)?;
                if cell.dice.chance(0.45) {
                    let tone = [[172, 74, 52], [64, 92, 84], [206, 188, 150], [88, 96, 112]];
                    let tone = tone[(self.taste / 7 % 4) as usize];
                    self.awning(&f, x, y[1] + 0.12, tone)?;
                }
            }
            PUNCHED => {
                f.bar(
                    self.wall(),
                    [x[0] - 0.05, x[1] + 0.05],
                    [y[0] - 0.08, y[0]],
                    [0.0, 0.07],
                    stone,
                )?;
            }
            _ => {}
        }
        self.balcony(style, cell, x, true)
    }

    /// Cloth over a shop's window.
    fn awning(&mut self, f: &Frame, x: [f32; 2], y: f32, tone: [u8; 3]) -> EngineResult<()> {
        let c = paint(tone, 1.0);
        let m = &mut self.parts.metal;
        let (far, low) = (1.5, y - 0.65);
        let p = [
            f.at(x[0], low, far),
            f.at(x[1], low, far),
            f.at(x[1], y, 0.0),
            f.at(x[0], y, 0.0),
        ];
        let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        quad(m, p, uv, c)?;
        let down = Vec3::NEG_Y * 0.02;
        quad(
            m,
            [p[3] + down, p[2] + down, p[1] + down, p[0] + down],
            uv,
            paint(tone, 0.8),
        )?;
        f.bar(m, x, [low - 0.2, low], [far - 0.02, far], c)
    }

    fn balcony(
        &mut self,
        style: &Style,
        cell: &mut Cell,
        x: [f32; 2],
        full: bool,
    ) -> EngineResult<()> {
        let f = cell.f;
        let first = cell.k == 0;
        let (share, deep) = style.balcony;
        let many = if self.m.style == LOGGIA { 1.0 } else { share };
        if (first && self.m.low()) || share <= 0.0 || !cell.dice.chance(many) {
            return Ok(());
        }
        let c = self.wall_color();
        let solid = (self.taste / 3).is_multiple_of(3);
        let metal = self.metal;
        let (x, o) = if deep > 0.0 {
            let x = [x[0] - 0.3, x[1] + 0.3];
            f.bar(self.wall(), x, [-0.2, 0.06], [0.0, deep], c)?;
            (x, deep)
        } else {
            (x, -0.08)
        };
        let foot = 0.1;
        if solid {
            f.bar(self.wall(), x, [foot, 1.05], [o - 0.12, o], c)?;
            return f.bar(self.wall(), x, [1.05, 1.06], [o - 0.12, o], c);
        }
        let steel = &mut self.parts.metal;
        f.bar(steel, x, [1.02, 1.07], [o - 0.05, o], metal)?;
        if !full {
            // Bars seen from afar: a thin veil.
            return f.bar(steel, x, [0.5, 0.56], [o - 0.05, o], metal);
        }
        f.bar(steel, x, [foot, foot + 0.04], [o - 0.05, o], metal)?;
        let many = ((x[1] - x[0]) / 0.13).round() as i32;
        for i in 0..=many {
            let s = x[0] + (x[1] - x[0] - 0.016) * i as f32 / many as f32;
            f.flat(steel, [s, s + 0.016], [foot, 1.04], o - 0.02, metal)?;
        }
        if deep > 0.0 {
            for s in [x[0], x[1] - 0.04] {
                f.bar(steel, [s, s + 0.04], [1.02, 1.07], [0.0, o], metal)?;
                f.bar(steel, [s, s + 0.04], [0.55, 0.58], [0.0, o], metal)?;
            }
        }
        // Somebody lives here.
        if cell.dice.chance(0.4) {
            let s = cell.dice.range(x[0] + 0.3, x[1] - 1.1);
            let (a, b) = (o - 0.5, o - 0.16);
            f.bar(
                self.wall(),
                [s, s + 0.8],
                [foot, 0.55],
                [a, b],
                paint([150, 96, 70], 1.0),
            )?;
            f.bar(
                &mut self.parts.green,
                [s, s + 0.8],
                [0.55, 0.95],
                [a, b + 0.05],
                rgb(120, 150, 90),
            )?;
        }
        Ok(())
    }

    /// The underside of a body that hangs over what is below it, and the
    /// columns that carry it.
    fn under(&mut self, ways: &[Vec2]) -> EngineResult<()> {
        let m = self.m;
        if m.sunk > 0.0 || self.detail == Detail::Flat {
            return Ok(());
        }
        let (lo, hi) = (self.cube.min, self.cube.max());
        let c = self.wall_color();
        if m.base >= lo.y && m.base < hi.y {
            let ring = clip_box(&m.ring, Vec2::new(lo.x, lo.z), Vec2::new(hi.x, hi.z));
            ceiling(self.wall(), &ring, m.base - 0.01, lo, c)?;
        }
        if m.columns <= 0.0 {
            return Ok(());
        }
        // Evenly all the way round, a little in from the edge.
        let n = m.ring.len();
        let long: f32 = (0..n)
            .map(|i| m.ring[i].distance(m.ring[(i + 1) % n]))
            .sum();
        let many = (long / 9.5).round().max(3.0);
        let (mut i, mut done) = (0, 0.0);
        for k in 0..many as u32 {
            let d = (k as f32 + 0.5) / many * long;
            while i + 1 < n && done + m.ring[i].distance(m.ring[(i + 1) % n]) < d {
                done += m.ring[i].distance(m.ring[(i + 1) % n]);
                i += 1;
            }
            let (a, b) = (m.ring[i], m.ring[(i + 1) % n]);
            let t = ((d - done) / a.distance(b).max(0.01)).clamp(0.0, 1.0);
            let p = a.lerp(b, t) - ways[i].lerp(ways[(i + 1) % n], t) * 1.5;
            if m.is_rear(i) || !self.holds(p, m.base - m.columns * 0.5) {
                continue;
            }
            let sides = if self.detail == Detail::Full { 24 } else { 8 };
            // Wider at the foot and under the ceiling, as if poured.
            let foot = m.base - m.columns - 1.0;
            let rows = [
                (foot, 0.78f32),
                (foot + 1.1, 0.74),
                (foot + 1.7, 0.56),
                (foot + 2.6, 0.5),
                (m.base - 1.1, 0.5),
                (m.base - 0.45, 0.6),
                (m.base, 0.95),
            ];
            let at = |r: f32, y: f32, q: u32| {
                let a = q as f32 / sides as f32 * std::f32::consts::TAU;
                Vec3::new(p.x + r * a.cos(), y, p.y + r * a.sin()) - lo
            };
            let w = self.wall();
            let first = w.point_count();
            let mut ids = Vec::with_capacity(rows.len() * sides as usize);
            for (y, r) in rows {
                for q in 0..sides {
                    let id = w.add_point(at(r, y, q))?;
                    w.set_point_color(id, c)?;
                    ids.push(id);
                }
            }
            debug_assert_eq!(first + ids.len(), w.point_count());
            for r in 0..rows.len() - 1 {
                for q in 0..sides as usize {
                    let z = (q + 1) % sides as usize;
                    let id = |r: usize, q: usize| ids[r * sides as usize + q];
                    w.add_quad(id(r, z), id(r, q), id(r + 1, q), id(r + 1, z))?;
                }
            }
        }
        Ok(())
    }

    fn roof(&mut self, ways: &[Vec2]) -> EngineResult<()> {
        let m = self.m;
        let top = m.top();
        if m.roof == Roof::None {
            return Ok(());
        }
        if m.roof == Roof::Pitched && m.ring.len() == 4 {
            return self.pitched();
        }
        if m.roof == Roof::Slant {
            return self.slant();
        }
        if m.roof == Roof::Shell {
            return self.shell(ways);
        }
        let (lo, hi) = (self.cube.min, self.cube.max());
        if top < lo.y || top >= hi.y {
            return Ok(());
        }
        let ring = clip_box(&m.ring, Vec2::new(lo.x, lo.z), Vec2::new(hi.x, hi.z));
        match m.roof {
            Roof::Garden => {
                // Heights between the steps by which bodies sink: see `CityPlan::build`.
                let lawn = rgb(232, 242, 196);
                plate(&mut self.parts.green, &ring, top + 0.18125, lo, lawn)?;
                // A walk round it where there is room for one.
                if m.reach > 11.0 && self.detail >= Detail::Openings {
                    let inner = |by: f32| {
                        let half = vec![by; m.ring.len()];
                        let at = m.ring.clone();
                        let r = shape::Ring { at, half }.inset(|h| h)?;
                        Some(clip_box(&r, Vec2::new(lo.x, lo.z), Vec2::new(hi.x, hi.z)))
                    };
                    if let (Some(walk), Some(bed)) = (inner(3.2), inner(5.2)) {
                        let stone = rgb(222, 214, 200);
                        plate(&mut self.parts.paving, &walk, top + 0.21875, lo, stone)?;
                        plate(&mut self.parts.green, &bed, top + 0.25625, lo, lawn)?;
                    }
                }
            }
            Roof::Pad => plate(
                &mut self.parts.paving,
                &ring,
                top + 0.1,
                lo,
                rgb(206, 204, 198),
            )?,
            _ => plate(
                &mut self.parts.gravel,
                &ring,
                top + 0.05,
                lo,
                rgb(188, 186, 180),
            )?,
        }
        if self.detail == Detail::Flat {
            return Ok(());
        }
        // A low wall round it.
        // Between neighbours too it stands on its own side.
        let ways = mitres(&m.ring, 0);
        let (c, n) = (self.wall_color(), m.ring.len());
        for i in 0..n {
            let j = (i + 1) % n;
            let (a, b) = (m.ring[i], m.ring[j]);
            let Some([s0, s1]) = self.over(a, b) else {
                continue;
            };
            let long = a.distance(b);
            let thick = 0.3;
            let inner = |s: f32| {
                let k = s / long;
                a.lerp(b, k) - ways[i].lerp(ways[j], k) * thick
            };
            let p = |q: Vec2, y: f32| Vec3::new(q.x, y, q.y) - lo;
            let (q0, q1) = (a.lerp(b, s0 / long), a.lerp(b, s1 / long));
            let (r0, r1) = (inner(s0), inner(s1));
            let up = top + 1.05;
            let uv = |h: f32| [[s0, 0.0], [s1, 0.0], [s1, h], [s0, h]];
            let w = self.wall();
            quad(
                w,
                [p(q0, top), p(q1, top), p(q1, up), p(q0, up)],
                uv(1.05),
                c,
            )?;
            quad(
                w,
                [p(q0, up), p(q1, up), p(r1, up), p(r0, up)],
                uv(thick),
                c,
            )?;
            quad(
                w,
                [p(r1, top), p(r0, top), p(r0, up), p(r1, up)],
                uv(1.05),
                c,
            )?;
        }
        self.on_roof(top)
    }

    /// Housings, stairs' heads, a pad.
    fn on_roof(&mut self, top: f32) -> EngineResult<()> {
        let m = self.m;
        let less = self.cube.min;
        if m.roof == Roof::Pad {
            if self.holds(m.middle, top) {
                let r = m.reach * 0.62;
                for (r, y, c) in [
                    (r, 0.28, rgb(92, 94, 98)),
                    (r * 0.8, 0.3, rgb(214, 212, 204)),
                    (r * 0.74, 0.32, rgb(92, 94, 98)),
                ] {
                    let ring = shape::rounded(m.middle, Vec2::splat(r), r, Vec2::X, 8);
                    plate(&mut self.parts.paving, &ring, top + y, less, c)?;
                }
            }
            return Ok(());
        }
        let mut dice = SplitMix64::new(m.seed ^ 0x200F);
        let way = (m.ring[1] - m.ring[0]).normalize_or(Vec2::X);
        let many = if m.roof == Roof::Plain {
            dice.int(2, 5)
        } else {
            1
        };
        for q in 0..many {
            let (i, t) = (
                dice.int(0, m.ring.len() as u32 - 1) as usize,
                dice.range(0.1, 0.5),
            );
            let at = m.middle.lerp(m.ring[i], if q == 0 { t * 0.5 } else { t });
            let half = Vec2::new(dice.range(0.8, 2.6), dice.range(0.8, 1.9))
                .min(Vec2::splat(m.reach * 0.22));
            let tall = if q == 0 { 2.9 } else { dice.range(0.8, 2.0) };
            if !self.holds(at, top) {
                continue;
            }
            let ring = shape::rounded(at, half, 0.0, way, 0);
            let c = if q == 0 {
                self.wall_color()
            } else {
                rgb(176, 178, 180)
            };
            let (y0, y1) = (top, top + tall);
            for e in 0..4 {
                let f = Frame::new(ring[e], ring[(e + 1) % 4], y0, less);
                let long = ring[e].distance(ring[(e + 1) % 4]);
                let to = if q == 0 {
                    self.wall()
                } else {
                    &mut self.parts.metal
                };
                f.flat(to, [0.0, long], [0.0, tall], 0.0, c)?;
                if q > 0 && self.detail == Detail::Full {
                    let rows = (tall / 0.22) as i32 - 1;
                    for r in 1..rows {
                        let y = r as f32 * 0.22;
                        f.bar(
                            &mut self.parts.metal,
                            [0.15, long - 0.15],
                            [y, y + 0.07],
                            [0.0, 0.05],
                            rgb(120, 122, 124),
                        )?;
                    }
                }
            }
            let to = if q == 0 {
                self.wall()
            } else {
                &mut self.parts.metal
            };
            plate(to, &ring, y1, less, c)?;
        }
        Ok(())
    }

    /// A shallow shell with its rim a little over the walls.
    fn shell(&mut self, ways: &[Vec2]) -> EngineResult<()> {
        let m = self.m;
        let top = m.top();
        if !self.holds(m.middle, top) {
            return Ok(());
        }
        let less = self.cube.min;
        let (c, n) = (self.wall_color(), m.ring.len());
        let rise = (m.reach * 0.3).clamp(1.2, 7.0);
        let rim: Vec<Vec2> = (0..n).map(|i| m.ring[i] + ways[i] * 0.9).collect();
        let rows = if self.detail >= Detail::Openings {
            7
        } else {
            3
        };
        // Its rim hangs over by a hand, rounds, and runs up to the middle.
        let mut line = vec![(1.0, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.35, 1.0)];
        line.extend((1..=rows).map(|r| {
            let a = r as f32 / rows as f32 * std::f32::consts::FRAC_PI_2;
            (0.0, 0.35 + rise * a.sin(), a.cos())
        }));
        let p = |i: usize, (wall, y, k): (f32, f32, f32)| {
            let q = m.middle.lerp(rim[i].lerp(m.ring[i], wall), k);
            Vec3::new(q.x, top + y, q.y) - less
        };
        let mut skin = Mesh::new();
        for w in line.windows(2) {
            for i in 0..n {
                let j = (i + 1) % n;
                let at = [p(i, w[0]), p(j, w[0]), p(j, w[1]), p(i, w[1])];
                let long = at[0].distance(at[1]);
                let high = at[0].distance(at[3]);
                let uv = [[0.0, 0.0], [long, 0.0], [long, high], [0.0, high]];
                quad(&mut skin, at, uv, c)?;
            }
        }
        skin.smooth_normals(50.0);
        self.wall().append_translated(&skin, Vec3::ZERO)?;
        Ok(())
    }

    /// The walls go on, higher on one side, up to a slope of dark glass.
    fn slant(&mut self) -> EngineResult<()> {
        let m = self.m;
        let top = m.top();
        if !self.holds(m.middle, top) {
            return Ok(());
        }
        let less = self.cube.min;
        let way = Vec2::from_angle(unit_of_u64(mix64(self.taste)) * std::f32::consts::TAU);
        let (lean, style) = (0.8, &STYLES[m.style]);
        let up = |p: Vec2| top + ((p - m.middle).dot(way) + m.reach) * lean;
        let p = |q: Vec2, y: f32| Vec3::new(q.x, y, q.y) - less;
        let (c, n) = (self.wall_color(), m.ring.len());
        let row = m.style as f32 * 256.0;
        let mut run = 0.0;
        for i in 0..n {
            let (a, b) = (m.ring[i], m.ring[(i + 1) % n]);
            let long = a.distance(b);
            let (x0, x1) = (run / style.bay, (run + long) / style.bay);
            let v = |y: f32| row + (y - top) / m.storey;
            let mesh = match m.skin {
                Skin::Ceramic => &mut self.parts.far_ceramic,
                Skin::Stone => &mut self.parts.far_stone,
            };
            quad(
                mesh,
                [p(a, top), p(b, top), p(b, up(b)), p(a, up(a))],
                [[x0, v(top)], [x1, v(top)], [x1, v(up(b))], [x0, v(up(a))]],
                c,
            )?;
            // A pale edge all round, and the glass a little under it.
            let inner = |q: Vec2| q.lerp(m.middle, 0.05);
            quad(
                &mut self.parts.ceramic,
                [
                    p(a, up(a)),
                    p(b, up(b)),
                    p(inner(b), up(inner(b))),
                    p(inner(a), up(inner(a))),
                ],
                [[0.0, 0.0], [long, 0.0], [long, 0.6], [0.0, 0.6]],
                c,
            )?;
            let low = |q: Vec2| p(q, up(q) - 0.25);
            quad(
                &mut self.parts.metal,
                [low(inner(a)), low(inner(b)), low(m.middle), low(m.middle)],
                [[0.0; 2]; 4],
                rgb(58, 78, 96),
            )?;
            run += long;
        }
        Ok(())
    }

    /// Two slopes of tiles over a house in a row.
    fn pitched(&mut self) -> EngineResult<()> {
        let m = self.m;
        let top = m.top();
        if !self.holds(m.middle, top) {
            return Ok(());
        }
        let less = self.cube.min;
        let [a, b, c, d] = [m.ring[0], m.ring[1], m.ring[2], m.ring[3]];
        let (r, l) = (b.lerp(c, 0.5), a.lerp(d, 0.5));
        let deep = a.distance(d).max(b.distance(c));
        let rise = deep * 0.5 * (0.62 + 0.25 * unit_of_u64(mix64(self.taste)));
        let p = |q: Vec2, y: f32| Vec3::new(q.x, top + y, q.y) - less;
        let eave = 0.45;
        let tone = [
            [255, 255, 255],
            [226, 206, 196],
            [206, 196, 190],
            [255, 236, 214],
        ][(self.taste / 11 % 4) as usize];
        let color = paint(tone, 1.0);
        for (e, f, g, h) in [(a, b, r, l), (c, d, l, r)] {
            // `e` to `f` is the eave, `g` and `h` the ridge over them.
            let n = out((f - e).normalize_or_zero()) * eave;
            let drop = -eave * rise / (deep * 0.5);
            let slope = (deep * 0.5).hypot(rise) + eave;
            let wide = e.distance(f);
            let t = 3.6;
            let uv = [
                [0.0, 0.0],
                [wide / t, 0.0],
                [wide / t, slope / t],
                [0.0, slope / t],
            ];
            let at = [p(e + n, drop), p(f + n, drop), p(g, rise), p(h, rise)];
            quad(&mut self.parts.tiles, at, uv, color)?;
            if self.detail >= Detail::Openings {
                // The thickness of the eave.
                let low = Vec3::NEG_Y * 0.14;
                let w = paint([120, 92, 72], 1.0);
                quad(
                    &mut self.parts.metal,
                    [at[0] + low, at[1] + low, at[1], at[0]],
                    uv,
                    w,
                )?;
                quad(
                    &mut self.parts.metal,
                    [p(e, -0.14), p(f, -0.14), at[1] + low, at[0] + low],
                    uv,
                    w,
                )?;
            }
        }
        let wall = self.wall_color();
        for (x, y, z) in [(b, c, r), (d, a, l)] {
            let at = [p(x, 0.0), p(y, 0.0), p(z, rise), p(z, rise)];
            quad(
                self.wall(),
                at,
                [
                    [0.0, 0.0],
                    [deep, 0.0],
                    [deep * 0.5, rise],
                    [deep * 0.5, rise],
                ],
                wall,
            )?;
        }
        // Chimneys, and a dormer towards the street.
        if self.detail >= Detail::Bands {
            let way = (b - a).normalize_or(Vec2::X);
            let at = l.lerp(r, 0.14);
            let ring = shape::rounded(at, Vec2::new(0.32, 0.55), 0.0, way, 0);
            for i in 0..4 {
                let f = Frame::new(ring[i], ring[(i + 1) % 4], top + rise - 1.0, less);
                let long = ring[i].distance(ring[(i + 1) % 4]);
                f.flat(self.wall(), [0.0, long], [0.0, 2.3], 0.0, wall)?;
            }
            plate(
                self.wall(),
                &ring,
                top + rise + 1.3,
                less,
                paint([90, 80, 74], 1.0),
            )?;
        }
        Ok(())
    }
}

/// One bay of one storey.
struct Cell {
    f: Frame,
    wide: f32,
    high: f32,
    /// The bay's place among the shader's rooms.
    uv: [f32; 2],
    k: u32,
    dice: SplitMix64,
}

impl Cell {
    fn glass(
        &mut self,
        maker: &mut Maker<'_>,
        x: [f32; 2],
        y: [f32; 2],
        o: f32,
    ) -> EngineResult<()> {
        let p = [[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]];
        let uv = p.map(|[s, y]| [self.uv[0] + s / self.wide, self.uv[1] + y / self.high]);
        quad(
            &mut maker.parts.glass,
            p.map(|[s, y]| self.f.at(s, y, o)),
            uv,
            rgb(255, 255, 255),
        )
    }
}
