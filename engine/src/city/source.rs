//! Hands a city to the engine cube by cube ([`PieceSource`]).
use super::blocks::Mass;
use super::facade::{self, paint, plate, quad, Detail, Frame, Parts, LAMP_ROW};
use super::look::CityLook;
use super::plan::{Bed, CityPlan, Plant, Shelf, Zone};
use super::props;
use super::shape;
use crate::color::rgb;
use crate::error::EngineResult;
use crate::mesh::{Mesh, SurfaceMaterial};
use crate::pieces::{Piece, PieceCube, PieceSource};
use crate::rng::{mix64, unit_of_u64};
use glam::{Vec2, Vec3};
use std::sync::Arc;

/// Sides of the finest cubes, metres.
const FINEST: f32 = 32.0;

fn plan_cells(shelf: &Shelf, lo: Vec2, hi: Vec2) -> Vec<usize> {
    shelf.between(lo, hi).collect()
}

pub struct CityPieces {
    plan: Arc<CityPlan>,
    look: CityLook,
    /// How far a block reaches from its middle, at most.
    block_reach: f32,
}

impl CityPieces {
    pub fn new(plan: Arc<CityPlan>, look: CityLook) -> Self {
        let far = |b: &super::plan::Block| {
            let each = b.ring.at.iter().map(|u| plan.bend(*u).distance(b.middle));
            each.fold(0.0, f32::max)
        };
        let block_reach = plan.blocks().iter().map(far).fold(0.0, f32::max);
        Self {
            plan,
            look,
            block_reach,
        }
    }

    /// What stands in a cube.
    pub(super) fn parts(&self, cube: &PieceCube) -> EngineResult<Parts> {
        let mut parts = Parts::default();
        let (lo, hi) = (cube.min, cube.max());
        let r = Vec2::splat(self.plan.reach + 3.0);
        let (a, b) = (Vec2::new(lo.x, lo.z) - r, Vec2::new(hi.x, hi.z) + r);
        let near = || (self.plan.mass_cells.between(a, b)).map(|i| &self.plan.masses[i]);
        houses(near, cube, &mut parts)?;
        let first = parts.walls().map(Mesh::face_count);
        if lo.y < 64.0 && cube.level <= 5 {
            self.streets(cube, &mut parts)?;
            self.squares(cube, &mut parts)?;
            self.water_front(cube, &mut parts)?;
        }
        for w in self.plan.works.iter().filter(|w| w.near(lo, hi)) {
            w.draw(cube, &mut parts)?;
        }
        if let Some(mut plain) = parts.plain.take() {
            for (mesh, first) in parts.walls().into_iter().zip(first) {
                plain.extend(mesh.triangles_from(first));
            }
            parts.plain = Some(plain);
        }
        Ok(parts)
    }

    /// Paving on what the streets leave over between them, in squares as small as its edges need.
    pub(super) fn squares(&self, cube: &PieceCube, parts: &mut Parts) -> EngineResult<()> {
        let least = match Detail::of(cube.level) {
            Detail::Flat => return Ok(()),
            Detail::Bands => 2.0,
            _ => 0.5,
        };
        if self.plan.is_village() {
            return Ok(());
        }
        let (lo, hi) = (cube.min, cube.max());
        let mut open = Vec::new();
        let many = (cube.size / 8.0).ceil() as u32;
        for (i, k) in (0..many).flat_map(|i| (0..many).map(move |k| (i, k))) {
            open.push((
                Vec2::new(lo.x, lo.z) + Vec2::new(i as f32, k as f32) * 8.0,
                8.0,
            ));
        }
        let corners = [Vec2::ZERO, Vec2::Y, Vec2::ONE, Vec2::X];
        while let Some((at, size)) = open.pop() {
            let ring = corners.map(|c| at + c * size);
            let ours = ring.map(|p| self.plan.is_left_over(p));
            let all = ours.iter().filter(|own| **own).count();
            let here = self.plan.is_left_over(at + Vec2::splat(size * 0.5));
            if size > least && !(here && all == 4) && (here || all > 0 || size > 4.0) {
                let half = size * 0.5;
                open.extend(corners.map(|c| (at + c * half, half)));
                continue;
            }
            let y = self.plan.height(at);
            if !here || y < lo.y || y >= hi.y {
                continue;
            }
            // A little under the streets beside it.
            let four = ring.map(|p| Vec3::new(p.x, self.plan.height(p) + 0.02, p.y) - lo);
            let uv = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
            quad(&mut parts.paving, four, uv, paint([222, 217, 207], 0.95))?;
        }
        Ok(())
    }

    /// Pavements, squares, lamps and seats.
    fn streets(&self, cube: &PieceCube, parts: &mut Parts) -> EngineResult<()> {
        let (lo, hi) = (cube.min, cube.max());
        let (a, b) = (Vec2::new(lo.x, lo.z), Vec2::new(hi.x, hi.z));
        let holds = |p: Vec3| p.cmpge(lo).all() && p.cmplt(hi).all();
        let detail = Detail::of(cube.level);
        for block in self.plan.blocks() {
            let d = block.middle.distance(block.middle.clamp(a, b));
            if d > self.block_reach {
                continue;
            }
            let n = block.kerb.len();
            let plan = &self.plan;
            let tone = match block.zone {
                Zone::Old => [196, 186, 170],
                Zone::Works => [176, 176, 174],
                _ => [222, 217, 207],
            };
            let yard = matches!(block.zone, Zone::Core | Zone::Square | Zone::Works);
            let up = 0.14;
            let place = |u: Vec2, y: f32| plan.stand(u) + Vec3::Y * y - lo;
            for i in 0..n {
                let j = (i + 1) % n;
                let (k0, k1, f0, f1) =
                    (block.kerb[i], block.kerb[j], block.front[i], block.front[j]);
                let long = k0.distance(k1);
                let many = (long / 8.0).ceil().max(1.0);
                for q in 0..many as u32 {
                    let (s, t) = (q as f32 / many, (q + 1) as f32 / many);
                    let (c0, c1) = (k0.lerp(k1, s), k0.lerp(k1, t));
                    let (d0, d1) = (f0.lerp(f1, s), f0.lerp(f1, t));
                    let mid = plan.stand((c0 + c1 + d0 + d1) * 0.25);
                    if !holds(mid) {
                        continue;
                    }
                    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                    // The street itself: a lane for what drives there, a
                    // drain along it, and paving up to the kerb.
                    let (r0, r1) = (block.ring.at[i], block.ring.at[j]);
                    let (r0, r1) = (r0.lerp(r1, s), r0.lerp(r1, t));
                    let (low, half) = (0.03, block.ring.half[i]);
                    let lane = if half > 5.0 { 0.62 } else { 0.0 };
                    let drain = lane + 0.22 / r0.distance(c0).max(1.0);
                    let at = |k: f32| (r0.lerp(c0, k), r1.lerp(c1, k));
                    let m = &mut parts.street;
                    let strip = |m: &mut Mesh, a: f32, b: f32, c| {
                        let ((a0, a1), (b0, b1)) = (at(a), at(b));
                        quad(
                            m,
                            [
                                place(a0, low),
                                place(a1, low),
                                place(b1, low),
                                place(b0, low),
                            ],
                            uv,
                            c,
                        )
                    };
                    if lane > 0.0 {
                        strip(m, 0.0, lane, paint(tone, 0.66))?;
                        strip(m, lane, drain, rgb(70, 70, 72))?;
                        strip(m, drain, 1.0, paint(tone, 0.95))?;
                    } else {
                        strip(m, 0.0, 1.0, paint(tone, 0.9))?;
                    }
                    // A kerb of paler stone, then the pavement.
                    let share = 0.3 / c0.distance(d0).max(0.5);
                    let (e0, e1) = (c0.lerp(d0, share), c1.lerp(d1, share));
                    let m = &mut parts.street;
                    let pale = rgb(236, 232, 224);
                    quad(
                        m,
                        [
                            place(c0, -0.4),
                            place(c1, -0.4),
                            place(c1, up),
                            place(c0, up),
                        ],
                        uv,
                        pale,
                    )?;
                    quad(
                        m,
                        [place(c0, up), place(c1, up), place(e1, up), place(e0, up)],
                        uv,
                        pale,
                    )?;
                    // Under the houses' feet, so that nothing shows between;
                    // a paved yard begins at the front itself.
                    let under = if yard { 0.0 } else { 0.6 };
                    let (g0, g1) = (
                        d0 + (d0 - c0).normalize_or_zero() * under,
                        d1 + (d1 - c1).normalize_or_zero() * under,
                    );
                    quad(
                        m,
                        [place(e0, up), place(e1, up), place(g1, up), place(g0, up)],
                        uv,
                        paint(tone, 1.0),
                    )?;
                }
            }
            if yard {
                let m = &mut parts.paving;
                let c = shape::middle(&block.front);
                let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                for i in 0..n {
                    let (p, q) = (block.front[i], block.front[(i + 1) % n]);
                    // Small enough to lie on land that rises.
                    let across = (p.distance(q) / 12.0).ceil().max(1.0);
                    let rows = (p.lerp(q, 0.5).distance(c) / 12.0).ceil().max(1.0);
                    let at = |k: f32, s: f32| p.lerp(q, s / across).lerp(c, k / rows);
                    for k in 0..rows as u32 {
                        for s in 0..across as u32 {
                            let (k, s) = (k as f32, s as f32);
                            if !holds(plan.stand(at(k + 0.5, s + 0.5))) {
                                continue;
                            }
                            let four = [
                                at(k, s),
                                at(k, s + 1.0),
                                at(k + 1.0, s + 1.0),
                                at(k + 1.0, s),
                            ];
                            quad(m, four.map(|u| place(u, up - 0.006)), uv, paint(tone, 0.97))?;
                        }
                    }
                }
            }
            if let Some(square) = plan.basin(block) {
                if detail >= Detail::Bands && holds(square.at) {
                    props::basin(&square, square.at - lo + Vec3::Y * up, parts)?;
                }
            }
        }
        for line in &self.plan.avenues {
            for (i, w) in line.windows(2).enumerate() {
                let c = (w[0] + w[1]) * 0.5;
                if c.distance(c.clamp(a, b)) > 1.0
                    || w[0].distance(w[1]) > 12.0
                    || !holds(Vec3::new(c.x, self.plan.height(c), c.y))
                {
                    continue;
                }
                // Joined to the pieces before and after it without a gap.
                let way = |i: usize| {
                    (line[(i + 1).min(line.len() - 1)] - line[i.saturating_sub(1)])
                        .normalize_or(Vec2::X)
                        .perp()
                };
                let (n0, n1) = (way(i), way(i + 1));
                let at = |p: Vec2, n: Vec2, o: f32, y: f32| {
                    let q = p + n * o;
                    Vec3::new(q.x, self.plan.height(q) + y, q.y) - lo
                };
                let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                let half = super::plan::AVENUE_M * 0.5;
                let (lane, kerb) = (half - 8.3, half - 8.0);
                let tone = [222, 217, 207];
                let m = &mut parts.street;
                // A little over the streets of the city it runs into.
                let (up, low) = (0.146, 0.036);
                let bands = [
                    (-half, -kerb, up, paint(tone, 1.0)),
                    (-kerb, -lane, up, rgb(236, 232, 224)),
                    (-lane, lane, low, paint(tone, 0.66)),
                    (lane, kerb, up, rgb(236, 232, 224)),
                    (kerb, half, up, paint(tone, 1.0)),
                ];
                for (from, to, y, c) in bands {
                    quad(
                        m,
                        [
                            at(w[0], n0, to, y),
                            at(w[1], n1, to, y),
                            at(w[1], n1, from, y),
                            at(w[0], n0, from, y),
                        ],
                        uv,
                        c,
                    )?;
                }
                let pale = rgb(236, 232, 224);
                for (o, s) in [(lane, 1.0f32), (-lane, -1.0)] {
                    let (p, q, n, e) = if s < 0.0 {
                        (w[0], w[1], n0, n1)
                    } else {
                        (w[1], w[0], n1, n0)
                    };
                    quad(
                        m,
                        [
                            at(p, n, o, -0.2),
                            at(q, e, o, -0.2),
                            at(q, e, o, up),
                            at(p, n, o, up),
                        ],
                        uv,
                        pale,
                    )?;
                }
            }
        }
        if detail >= Detail::Bands {
            let lamps: Vec<_> = self
                .plan
                .lamps_in(a, b)
                .filter(|l| holds(l.at))
                .copied()
                .collect();
            for l in lamps {
                self.lamp(l.at - lo, l.over, detail, parts)?;
            }
        }
        if detail >= Detail::Openings {
            let r = Vec2::splat(1.0);
            let beds: Vec<usize> = plan_cells(&self.plan.bed_cells, a - r, b + r);
            for i in beds {
                let bed = &self.plan.beds[i];
                let c = (bed.from + bed.to) * 0.5;
                let at = Vec3::new(c.x, self.plan.height(c), c.y);
                if holds(at) {
                    self.bed(bed, at - lo, parts)?;
                }
            }
            let seats: Vec<usize> = plan_cells(&self.plan.seat_cells, a, b);
            for i in seats {
                let seat = self.plan.seats[i];
                if holds(seat.at) {
                    props::seat(&seat, seat.at - lo + Vec3::Y * 0.14, parts)?;
                }
            }
        }
        if detail == Detail::Full {
            let trees: Vec<_> = self
                .plan
                .plants_in(a, b)
                .filter(|p| holds(p.at))
                .copied()
                .collect();
            for p in trees {
                if p.kind == super::plan::PlantKind::StreetTree {
                    self.pit(p.at - lo, p.yaw_deg, parts)?;
                }
            }
        }
        Ok(())
    }

    /// A low wall of stone round earth.
    fn bed(&self, bed: &Bed, at: Vec3, parts: &mut Parts) -> EngineResult<()> {
        let way = (bed.to - bed.from).normalize_or(Vec2::X);
        let half = Vec2::new(bed.from.distance(bed.to) * 0.5, bed.half);
        let c = Vec2::new(at.x, at.z);
        let ring = shape::rounded(c, half, 0.5, way, 3);
        let inner = shape::rounded(c, half - 0.15, 0.35, way, 3);
        let (h, tone) = (0.55, rgb(222, 216, 204));
        let n = ring.len();
        let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for i in 0..n {
            let j = (i + 1) % n;
            let f = Frame::new(ring[i], ring[j], at.y, Vec3::ZERO);
            f.flat(
                &mut parts.ceramic,
                [0.0, ring[i].distance(ring[j])],
                [-0.2, h],
                0.0,
                tone,
            )?;
            let p = |q: Vec2| Vec3::new(q.x, at.y + h, q.y);
            quad(
                &mut parts.ceramic,
                [p(ring[i]), p(ring[j]), p(inner[j]), p(inner[i])],
                uv,
                tone,
            )?;
        }
        plate(
            &mut parts.gravel,
            &inner,
            at.y + h - 0.06,
            Vec3::ZERO,
            rgb(92, 76, 60),
        )
    }

    fn lamp(&self, at: Vec3, over: Vec2, detail: Detail, parts: &mut Parts) -> EngineResult<()> {
        let steel = rgb(128, 112, 94);
        let side = over.perp();
        let (foot, tall) = (at + Vec3::Y * 0.1, 6.8);
        let sides = if detail == Detail::Full { 8 } else { 4 };
        let post = Mesh::cylinder(
            foot + Vec3::Y * tall * 0.5,
            Vec3::Y,
            0.065,
            tall,
            sides,
            steel,
        )?;
        parts.metal.append_translated(&post, Vec3::ZERO)?;
        // A flat blade of light over the street.
        let (a, b) = (Vec2::ZERO, over * 1.7);
        let w = side * 0.13;
        let p = |q: Vec2, y: f32| foot + Vec3::new(q.x, tall + y, q.y);
        let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let ring = [a + w, b + w, b - w, a - w];
        let ring = if shape::area(&ring) < 0.0 {
            [a - w, b - w, b + w, a + w]
        } else {
            ring
        };
        let top = ring.map(|q| p(q, 0.06));
        quad(&mut parts.metal, top, uv, steel)?;
        for i in 0..4 {
            let j = (i + 1) % 4;
            quad(
                &mut parts.metal,
                [p(ring[i], -0.03), p(ring[j], -0.03), top[j], top[i]],
                uv,
                steel,
            )?;
        }
        let glow = [
            [0.1, LAMP_ROW + 0.1],
            [0.2, LAMP_ROW + 0.1],
            [0.2, LAMP_ROW + 0.2],
            [0.1, LAMP_ROW + 0.2],
        ];
        let down = [
            p(ring[3], -0.03),
            p(ring[2], -0.03),
            p(ring[1], -0.03),
            p(ring[0], -0.03),
        ];
        quad(&mut parts.glass, down, glow, rgb(255, 255, 255))
    }

    /// What a street tree stands in: a raised bed with a seat round it, or a
    /// grate.
    fn pit(&self, at: Vec3, yaw: f32, parts: &mut Parts) -> EngineResult<()> {
        let key = mix64((yaw * 1000.0) as u64);
        let c = Vec2::new(at.x, at.z);
        let bed = unit_of_u64(key) < 0.35;
        let (r, h) = if bed { (1.05, 0.62) } else { (0.75, 0.17) };
        let way = Vec2::from_angle(yaw.to_radians() * 0.0);
        let ring = shape::rounded(c, Vec2::splat(r), if bed { r * 0.6 } else { 0.05 }, way, 4);
        let inner = shape::rounded(
            c,
            Vec2::splat(r - 0.16),
            if bed { (r - 0.16) * 0.6 } else { 0.05 },
            way,
            4,
        );
        let tone = if bed {
            rgb(206, 200, 188)
        } else {
            rgb(70, 66, 60)
        };
        let n = ring.len();
        let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for i in 0..n {
            let j = (i + 1) % n;
            let f = Frame::new(ring[i], ring[j], at.y, Vec3::ZERO);
            f.flat(
                &mut parts.stone,
                [0.0, ring[i].distance(ring[j])],
                [0.0, h],
                0.0,
                tone,
            )?;
            if inner.len() == n {
                let p = |q: Vec2| Vec3::new(q.x, at.y + h, q.y);
                quad(
                    &mut parts.stone,
                    [p(ring[i]), p(ring[j]), p(inner[j]), p(inner[i])],
                    uv,
                    tone,
                )?;
            }
        }
        let (mesh, tone) = if bed {
            (&mut parts.green, rgb(140, 150, 110))
        } else {
            (&mut parts.gravel, rgb(104, 92, 78))
        };
        plate(mesh, &inner, at.y + h - 0.02, Vec3::ZERO, tone)
    }

    /// Quay walls, and bridges over the river.
    fn water_front(&self, cube: &PieceCube, parts: &mut Parts) -> EngineResult<()> {
        let (lo, hi) = (cube.min, cube.max());
        let holds = |p: Vec3| p.cmpge(lo).all() && p.cmplt(hi).all();
        let plan = &self.plan;
        let uv4 = |w: f32, h: f32| [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
        let stone = rgb(206, 196, 178);
        let pale = rgb(226, 220, 208);
        for (a, b) in plan.quays() {
            let long = a.distance(b);
            let t = (b - a) / long.max(1.0);
            let n = shape::out(t);
            let many = (long / 12.0).ceil() as u32;
            for q in 0..many {
                let (u, v) = (
                    a + t * long * (q as f32 / many as f32),
                    a + t * long * ((q + 1) as f32 / many as f32),
                );
                // The land's edge is at 2.8 m; the walk stands a little on it.
                let at = |u: Vec2, o: f32, y: f32| {
                    let p = plan.bend(u + n * o);
                    Vec3::new(p.x, y, p.y) - lo
                };
                if !holds(at((u + v) * 0.5, 0.0, 2.9) + lo) {
                    continue;
                }
                let (y, w) = (3.0, u.distance(v));
                let (near, far) = (-2.2, 2.9);
                quad(
                    &mut parts.paving,
                    [at(u, far, y), at(v, far, y), at(v, near, y), at(u, near, y)],
                    uv4(w, 5.0),
                    pale,
                )?;
                let s = &mut parts.stone;
                quad(
                    s,
                    [
                        at(u, far, -6.0),
                        at(v, far, -6.0),
                        at(v, far, y + 0.55),
                        at(u, far, y + 0.55),
                    ],
                    uv4(w, 9.0),
                    stone,
                )?;
                quad(
                    s,
                    [
                        at(u, far, y + 0.55),
                        at(v, far, y + 0.55),
                        at(v, far - 0.5, y + 0.55),
                        at(u, far - 0.5, y + 0.55),
                    ],
                    uv4(w, 0.5),
                    stone,
                )?;
                quad(
                    s,
                    [
                        at(v, far - 0.5, y),
                        at(u, far - 0.5, y),
                        at(u, far - 0.5, y + 0.55),
                        at(v, far - 0.5, y + 0.55),
                    ],
                    uv4(w, 0.55),
                    stone,
                )?;
                quad(
                    s,
                    [
                        at(v, near, y - 1.5),
                        at(u, near, y - 1.5),
                        at(u, near, y),
                        at(v, near, y),
                    ],
                    uv4(w, 1.5),
                    stone,
                )?;
            }
        }
        for (a, b, wide) in plan.bridges().iter().copied() {
            let long = a.distance(b) + 16.0;
            let t = (b - a).normalize_or(Vec2::NEG_Y);
            let from = a - t * 8.0;
            let n = shape::out(t);
            let many = 20u32;
            let rise = |s: f32| (s * std::f32::consts::PI).sin();
            for q in 0..many {
                let (s0, s1) = (q as f32 / many as f32, (q + 1) as f32 / many as f32);
                let (u, v) = (from + t * long * s0, from + t * long * s1);
                let at = |u: Vec2, o: f32, y: f32| {
                    let p = plan.bend(u + n * o);
                    Vec3::new(p.x, y, p.y) - lo
                };
                let (y0, y1) = (3.05 + rise(s0) * 3.2, 3.05 + rise(s1) * 3.2);
                if !holds(at((u + v) * 0.5, 0.0, y0) + lo) {
                    continue;
                }
                let (w, h) = (u.distance(v), wide * 0.5);
                quad(
                    &mut parts.paving,
                    [at(u, h, y0), at(v, h, y1), at(v, -h, y1), at(u, -h, y0)],
                    uv4(w, wide),
                    pale,
                )?;
                // Thin in the middle, deep at the banks: a flat arch.
                let (d0, d1) = (
                    y0 - 0.9 - 4.2 * (1.0 - rise(s0)).powi(2),
                    y1 - 0.9 - 4.2 * (1.0 - rise(s1)).powi(2),
                );
                let m = &mut parts.ceramic;
                let inner = h * 0.72;
                quad(
                    m,
                    [
                        at(u, inner, d0),
                        at(v, inner, d1),
                        at(v, h, y1 - 0.5),
                        at(u, h, y0 - 0.5),
                    ],
                    uv4(w, 3.0),
                    pale,
                )?;
                quad(
                    m,
                    [
                        at(v, -inner, d1),
                        at(u, -inner, d0),
                        at(u, -h, y0 - 0.5),
                        at(v, -h, y1 - 0.5),
                    ],
                    uv4(w, 3.0),
                    pale,
                )?;
                quad(
                    m,
                    [
                        at(u, -inner, d0),
                        at(v, -inner, d1),
                        at(v, inner, d1),
                        at(u, inner, d0),
                    ],
                    uv4(w, wide),
                    pale,
                )?;
                for side in [1.0f32, -1.0] {
                    let (o, i) = (h * side, (h - 0.35) * side);
                    let (p, q, r, e) = if side > 0.0 {
                        (u, v, y0, y1)
                    } else {
                        (v, u, y1, y0)
                    };
                    quad(
                        m,
                        [
                            at(p, o, r - 0.5),
                            at(q, o, e - 0.5),
                            at(q, o, e + 1.0),
                            at(p, o, r + 1.0),
                        ],
                        uv4(w, 1.5),
                        pale,
                    )?;
                    quad(
                        m,
                        [
                            at(p, o, r + 1.0),
                            at(q, o, e + 1.0),
                            at(q, i, e + 1.0),
                            at(p, i, r + 1.0),
                        ],
                        uv4(w, 0.35),
                        pale,
                    )?;
                    quad(
                        m,
                        [
                            at(q, i, e),
                            at(p, i, r),
                            at(p, i, r + 1.0),
                            at(q, i, e + 1.0),
                        ],
                        uv4(w, 1.0),
                        pale,
                    )?;
                }
            }
        }
        Ok(())
    }
}

impl PieceSource for CityPieces {
    fn bounds(&self) -> (Vec3, Vec3) {
        let r = self.plan.spec().radius_m + 330.0;
        (
            Vec3::new(-r, -8.0, -r),
            Vec3::new(r, self.plan.top().max(40.0), r),
        )
    }

    fn finest_m(&self) -> f32 {
        FINEST
    }

    fn holds(&self, cube: &PieceCube) -> bool {
        // Streets lie low; over them only what is built that high.
        let (lo, hi) = (cube.min, cube.max());
        if lo.y < 32.0 || cube.size > 600.0 {
            return lo.y < self.plan.top();
        }
        if self.plan.works.iter().any(|w| w.near(lo, hi)) {
            return true;
        }
        let r = Vec2::splat(self.plan.reach);
        let (a, b) = (Vec2::new(lo.x, lo.z) - r, Vec2::new(hi.x, hi.z) + r);
        self.plan.mass_cells.between(a, b).any(|i| {
            let m = &self.plan.masses[i];
            m.top() + 8.0 > lo.y && m.base < hi.y
        })
    }

    fn error_m(&self, cube: &PieceCube) -> f32 {
        cube.size / 210.0
    }

    fn piece(&self, cube: &PieceCube) -> EngineResult<Option<Piece>> {
        finish(&self.look, self.parts(cube)?)
    }
}

/// Bodies as the cube's level shows them, and as plain as the farthest level
/// does for their shadow far away.
fn houses<'a, I: Iterator<Item = &'a Mass>>(
    all: impl Fn() -> I,
    cube: &PieceCube,
    parts: &mut Parts,
) -> EngineResult<()> {
    let detail = Detail::of(cube.level);
    for m in all() {
        facade::build(m, cube, detail, parts)?;
    }
    if detail > Detail::Flat {
        let mut plain = Parts::default();
        for m in all() {
            facade::build(m, cube, Detail::Flat, &mut plain)?;
        }
        let walls = plain.walls().into_iter();
        parts.plain = Some(walls.flat_map(|m| m.triangles_from(0)).collect());
    }
    Ok(())
}

/// The meshes of a cube with their surfaces on.
fn finish(l: &CityLook, mut parts: Parts) -> EngineResult<Option<Piece>> {
    parts.far_shadows();
    let mut piece = Piece::default().solid();
    let mut any = false;
    let surface = |roughness: f32, metallic: f32| SurfaceMaterial {
        roughness,
        metallic,
        ..SurfaceMaterial::DEFAULT
    };
    let skins = [
        (parts.ceramic, &l.ceramic, 2.4, surface(0.55, 0.0), None),
        (parts.stone, &l.stone, 3.0, surface(0.8, 0.0), None),
        (
            parts.far_ceramic,
            &l.ceramic,
            2.4,
            surface(0.55, 0.0),
            Some(l.wall),
        ),
        (
            parts.far_stone,
            &l.stone,
            3.0,
            surface(0.8, 0.0),
            Some(l.wall),
        ),
        (parts.green, &l.green, 2.0, surface(0.95, 0.0), None),
        (parts.gravel, &l.gravel, 2.0, surface(0.9, 0.0), None),
        (parts.paving, &l.paving, 2.6, surface(0.85, 0.0), None),
        (
            parts.street,
            &l.paving,
            2.6,
            surface(0.85, 0.0),
            Some(l.street),
        ),
    ];
    for (mut mesh, skin, tile, look, material) in skins {
        if mesh.point_count() == 0 {
            continue;
        }
        any = true;
        skin.apply_scaled(&mut mesh, tile)?;
        mesh.set_surface_material(look);
        piece = match material {
            Some(m) => piece.with_material(mesh, m),
            None => piece.with(mesh),
        };
    }
    let mut tiles = parts.tiles;
    if tiles.point_count() > 0 {
        any = true;
        l.tiles.apply_uv(&mut tiles)?;
        tiles.set_surface_material(surface(0.8, 0.0));
        piece = piece.with(tiles);
    }
    let mut metal = parts.metal;
    if metal.point_count() > 0 {
        any = true;
        metal.set_surface_material(surface(0.45, 0.35));
        piece = piece.with(metal);
    }
    let mut pool = parts.pool;
    if pool.point_count() > 0 {
        any = true;
        pool.set_surface_material(surface(0.05, 0.0));
        piece = piece.with(pool);
    }
    if parts.glass.point_count() > 0 {
        any = true;
        piece = piece.with_material(parts.glass, l.glass);
    }
    Ok(any.then_some(piece))
}
/// Buildings on footprints of a game's own: the same fronts, rooms, terraces
/// and far levels as in a [`super::City`]. Hand it to
/// [`crate::world::World::spawn_in_pieces`].
pub struct Buildings {
    look: CityLook,
    all: Vec<Mass>,
}

impl Buildings {
    /// `look`: [`CityLook::add`], once a world and shared. The footprints are
    /// in the metres of the entity these become.
    pub fn new(look: CityLook, all: Vec<Mass>) -> Self {
        Self { look, all }
    }
    /// What grows on their roofs and terraces, for the game to plant.
    pub fn plants(&self) -> Vec<Plant> {
        let mut to = Vec::new();
        for m in &self.all {
            m.plants(&mut to);
        }
        to
    }
}

impl PieceSource for Buildings {
    fn bounds(&self) -> (Vec3, Vec3) {
        let mut b = (Vec3::MAX, Vec3::MIN);
        for m in &self.all {
            let r = m.reach + 4.0;
            b.0 = b.0.min(Vec3::new(
                m.middle.x - r,
                m.base - m.sunk - m.columns - 2.0,
                m.middle.y - r,
            ));
            b.1 =
                b.1.max(Vec3::new(m.middle.x + r, m.top() + 9.0, m.middle.y + r));
        }
        if self.all.is_empty() {
            (Vec3::ZERO, Vec3::ONE)
        } else {
            b
        }
    }
    fn finest_m(&self) -> f32 {
        FINEST
    }
    fn holds(&self, cube: &PieceCube) -> bool {
        let (lo, hi) = (cube.min, cube.max());
        self.all.iter().any(|m| {
            let r = m.reach + 4.0;
            let (a, b) = (m.middle - r, m.middle + r);
            a.x < hi.x
                && b.x > lo.x
                && a.y < hi.z
                && b.y > lo.z
                && m.top() + 9.0 > lo.y
                && m.base - m.sunk - m.columns - 2.0 < hi.y
        })
    }
    fn error_m(&self, cube: &PieceCube) -> f32 {
        cube.size / 210.0
    }
    fn piece(&self, cube: &PieceCube) -> EngineResult<Option<Piece>> {
        let mut parts = Parts::default();
        houses(|| self.all.iter(), cube, &mut parts)?;
        finish(&self.look, parts)
    }
}
