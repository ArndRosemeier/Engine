//! A ship six kilometres long from a seed, made cube by cube.
//!
//! It is built of blocks: a spine, and on all its sides a town of blocks of
//! every height with trenches between them. Every face of a block is cut into
//! plates, the plates into smaller plates, down to half a metre; some carry
//! tanks, masts, vents or rows of lit windows. Any part of that follows from
//! the seed and its place alone, so any cube can be made by itself, and a
//! coarse cube simply stops cutting sooner.
use engine::glam::{Vec2, Vec3};
use engine::prelude::*;
use engine::rng;

/// Half the ship's length, metres.
pub const HALF_LONG: f32 = 3072.0;
/// Half the width and height of the spine.
const SPINE: Vec2 = Vec2::new(256.0, 96.0);
/// The town on it is laid out in lots of this size.
const LOT: Vec2 = Vec2::new(64.0, 128.0);
/// The tallest block on it.
const TALL: f32 = 256.0;
/// Plates larger than this are always cut.
const LARGEST: f32 = 64.0;

struct Block {
    min: Vec3,
    max: Vec3,
    /// The paint most of its plates wear.
    paint: [f32; 3],
    seed: u64,
}

impl Block {
    fn holds(&self, p: Vec3) -> bool {
        p.cmpgt(self.min).all() && p.cmplt(self.max).all()
    }
    fn touches(&self, lo: Vec3, hi: Vec3) -> bool {
        self.min.cmple(hi).all() && self.max.cmpge(lo).all()
    }
}

pub struct LongShip {
    /// The blocks of every lot's length of the ship, from the stern.
    slices: Vec<Vec<Block>>,
    skin: std::sync::Arc<TextureLayer>,
}

/// Numbers from 0 to 1 that follow from a key.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> f32 {
        rng::unit_of_u64(rng::splitmix64(&mut self.0))
    }
    fn between(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

const BONE: [f32; 3] = [178.0, 168.0, 148.0];
const SLATE: [f32; 3] = [98.0, 102.0, 108.0];
const RUST: [f32; 3] = [112.0, 70.0, 58.0];
const DARK: [f32; 3] = [66.0, 63.0, 60.0];

fn shade(c: [f32; 3], k: f32) -> Color {
    let v = |i: usize| (c[i] * k).clamp(0.0, 255.0) as u8;
    rgb(v(0), v(1), v(2))
}

/// The ship's width at `z`, as a share: full amidships, a long bow.
fn swell(z: f32) -> f32 {
    let s = z / HALF_LONG;
    let bow = 1.0 - ((s - 0.35) / 0.65).clamp(0.0, 1.0).powf(1.6) * 0.8;
    let stern = 1.0 - ((-s - 0.8) / 0.2).clamp(0.0, 1.0) * 0.25;
    bow * stern
}

impl LongShip {
    pub fn new(seed: u32) -> Self {
        let mut slices = Vec::new();
        let mut count = 0u64;
        let step = |v: f32| (v / 16.0).round() * 16.0;
        let lots = (HALF_LONG * 2.0 / LOT.y) as i32;
        for k in 0..lots {
            let z0 = -HALF_LONG + k as f32 * LOT.y;
            let wide = step(SPINE.x * swell(z0 + LOT.y * 0.5)).max(48.0);
            let high = step(SPINE.y * swell(z0 + LOT.y * 0.5)).max(32.0);
            let mut dice = Dice(u64::from(rng::hash2i(seed, k, 7)));
            let mut blocks = Vec::new();
            let mut add = |min: Vec3, max: Vec3, dice: &mut Dice| {
                // Neighbouring lots often share a coat.
                let share = rng::hash2i(seed ^ 33, k / 3, (min.x / 128.0).floor() as i32);
                let own = dice.next();
                let coat = if own < 0.3 {
                    own / 0.3
                } else {
                    rng::unit_of_u64(rng::mix64(share.into()))
                };
                let paint = match coat {
                    x if x < 0.62 => BONE,
                    x if x < 0.88 => SLATE,
                    x if x < 0.95 => RUST,
                    _ => DARK,
                };
                count += 1;
                blocks.push(Block {
                    min,
                    max,
                    paint,
                    seed: rng::mix64(count + (u64::from(seed) << 32)),
                });
            };
            let spine = Vec3::new(wide, high, 0.0);
            let (lo, hi) = (z0, z0 + LOT.y);
            add(
                Vec3::new(-spine.x, -spine.y, lo),
                Vec3::new(spine.x, spine.y, hi),
                &mut dice,
            );
            // The towns above and below: rows of lots, some long trenches
            // left open along the ship.
            for side in [1.0f32, -1.0] {
                let n = (wide * 2.0 / LOT.x) as i32;
                for i in 0..n {
                    let x0 = -wide + i as f32 * LOT.x;
                    let row = (x0 / LOT.x).floor() as i32 + if side > 0.0 { 0 } else { 100 };
                    let trench = rng::hash2i(seed, row, 3).is_multiple_of(5);
                    // Neighbours along the ship are often of one height.
                    let run = rng::hash2i(seed ^ 5, row, k / 3) % 7;
                    let own = rng::hash2i(seed ^ 9, row, k) % 9;
                    let mut tall = [16.0, 32.0, 32.0, 48.0, 48.0, 64.0, 80.0][run as usize];
                    if own == 0 {
                        tall += 48.0;
                    } else if own < 3 {
                        tall = 16.0;
                    }
                    if trench {
                        tall = 0.0;
                    }
                    // The middle rows carry the towers.
                    if x0.abs() < 96.0 && dice.next() < 0.16 && side > 0.0 {
                        tall = step(dice.between(120.0, TALL - 32.0));
                    }
                    tall = step(tall * swell(z0).max(0.4));
                    if tall < 16.0 {
                        continue;
                    }
                    let y = [spine.y * side, (spine.y + tall) * side];
                    let slim = if tall > 100.0 { 16.0 } else { 0.0 };
                    let a = Vec3::new(x0 + slim, y[0].min(y[1]), lo + slim);
                    let b = Vec3::new(x0 + LOT.x - slim, y[0].max(y[1]), hi - slim);
                    add(a, b, &mut dice);
                    if tall > 40.0 && dice.next() < 0.6 {
                        // A step on its roof.
                        let up = step(dice.between(12.0, 40.0));
                        let y = [y[1], y[1] + up * side];
                        let a = Vec3::new(a.x + 16.0, y[0].min(y[1]), a.z + 16.0);
                        let long = step(dice.between(20.0, LOT.y - 24.0)).max(16.0);
                        let b = Vec3::new(b.x - 16.0, y[0].max(y[1]), a.z + long);
                        if b.x - a.x >= 16.0 {
                            add(a, b, &mut dice);
                        }
                    }
                }
            }
            // Terraces along both flanks.
            for side in [1.0f32, -1.0] {
                let mut y = -high;
                while y < high {
                    let t = step(dice.between(16.0, 64.0)).max(16.0).min(high - y);
                    let run = rng::hash2i(seed ^ 21, (y / 16.0) as i32, k / 2) % 5;
                    let out = [0.0, 16.0, 32.0, 48.0, 80.0][run as usize];
                    if out > 0.0 {
                        let x = [wide * side, (wide + out) * side];
                        add(
                            Vec3::new(x[0].min(x[1]), y, lo),
                            Vec3::new(x[0].max(x[1]), y + t, hi),
                            &mut dice,
                        );
                    }
                    y += t;
                }
            }
            slices.push(blocks);
        }
        Self {
            slices,
            skin: texture_layer(FacadeLayer::Plaster),
        }
    }

    /// The blocks that touch the box between `lo` and `hi`.
    fn near(&self, lo: Vec3, hi: Vec3) -> impl Iterator<Item = &Block> {
        let slice = |z: f32| ((z + HALF_LONG) / LOT.y).clamp(0.0, 1.0e6) as usize;
        let last = (slice(hi.z) + 1).min(self.slices.len());
        // A block that ends where the box begins touches it too.
        let first = slice(lo.z - 1.0).min(last);
        self.slices[first..last]
            .iter()
            .flatten()
            .filter(move |b| b.touches(lo, hi))
    }

    /// Height of the topmost roof over a point, for a camera to stand on.
    pub fn roof(&self, x: f32, z: f32) -> f32 {
        let over = |b: &&Block| b.min.x < x && b.max.x > x && b.min.z < z && b.max.z > z;
        let tops = self.slices.iter().flatten().filter(over).map(|b| b.max.y);
        tops.fold(0.0, f32::max)
    }
}

/// One side of a block in its own frame.
#[derive(Clone, Copy)]
struct Side {
    /// Which axis it faces along, and which way.
    axis: usize,
    sign: f32,
    /// Where it stands on that axis.
    plane: f32,
    /// Its corners on the two other axes.
    lo: Vec2,
    hi: Vec2,
    paint: [f32; 3],
    seed: u64,
}

impl Side {
    /// `u`, `v` across the side and `up` out of it, in the ship's metres.
    fn at(&self, u: f32, v: f32, up: f32) -> Vec3 {
        let mut p = Vec3::ZERO;
        p[self.axis] = self.plane + up * self.sign;
        p[(self.axis + 1) % 3] = u;
        p[(self.axis + 2) % 3] = v;
        p
    }
    /// Decks and roofs lie flat; walls have windows.
    fn is_wall(&self) -> bool {
        self.axis != 1
    }
}

/// What one cube gathers.
struct Made<'a> {
    cube: &'a PieceCube,
    /// Nothing smaller than this is made.
    least: f32,
    metal: Mesh,
    glow: Mesh,
    /// The blocks near the cube, which may cover a plate.
    near: Vec<&'a Block>,
}

impl Made<'_> {
    fn face(mesh: &mut Mesh, side: &Side, ring: [Vec3; 4], color: Color) -> EngineResult<()> {
        let mut ids = [None; 4];
        for (i, p) in ring.into_iter().enumerate() {
            let id = mesh.add_point(p)?;
            mesh.set_point_color(id, color)?;
            ids[i] = Some(id);
        }
        let [Some(a), Some(b), Some(c), Some(d)] = ids else {
            return Ok(());
        };
        if side.sign > 0.0 {
            mesh.add_quad(a, b, c, d)
        } else {
            mesh.add_quad(a, d, c, b)
        }
    }

    /// A box on a side from `lo` to `hi`, from `from` to `to` out of it,
    /// its upper edges broken by `bevel`.
    fn slab(
        &mut self,
        side: &Side,
        (lo, hi): (Vec2, Vec2),
        (from, to): (f32, f32),
        bevel: f32,
        color: Color,
    ) -> EngineResult<()> {
        let min = self.cube.min;
        let b = bevel
            .min((hi - lo).min_element() * 0.4)
            .min((to - from) * 0.8);
        let ring = |inset: f32, up: f32| {
            [
                side.at(lo.x + inset, lo.y + inset, up) - min,
                side.at(hi.x - inset, lo.y + inset, up) - min,
                side.at(hi.x - inset, hi.y - inset, up) - min,
                side.at(lo.x + inset, hi.y - inset, up) - min,
            ]
        };
        let rings = [ring(0.0, from), ring(0.0, to - b), ring(b, to)];
        // Without a bevel the two upper rings are one.
        for w in rings.windows(2).take(if b > 0.0 { 2 } else { 1 }) {
            for i in 0..4 {
                let j = (i + 1) % 4;
                let ring = [w[0][i], w[0][j], w[1][j], w[1][i]];
                Self::face(&mut self.metal, side, ring, color)?;
            }
        }
        Self::face(&mut self.metal, side, rings[2], color)
    }

    /// Cuts the square of side `size` at `at` into plates, `up` out of the
    /// side already.
    fn plates(&mut self, side: &Side, at: Vec2, size: f32, up: f32) -> EngineResult<()> {
        let (lo, hi) = (at.max(side.lo), (at + size).min(side.hi));
        if (hi - lo).min_element() <= 0.0 {
            return Ok(());
        }
        // Only what may lie in this cube, a cube owning a plate by its middle.
        let (a, b) = (
            side.at(at.x, at.y, 0.0),
            side.at(at.x + size, at.y + size, 0.0),
        );
        let (a, b) = (a.min(b), a.max(b));
        let (min, max) = (self.cube.min, self.cube.max());
        if !(a.cmple(max).all() && b.cmpge(min).all()) {
            return Ok(());
        }
        let key = side.seed
            ^ rng::mix64((at.x * 4.0) as i32 as u32 as u64 | ((at.y * 4.0) as i32 as u64) << 32)
            ^ (size * 4.0) as u64;
        let mut dice = Dice(key);
        let chance = match size {
            s if s > LARGEST => 1.0,
            s if s > 20.0 => 0.96,
            s if s > 10.0 => 0.8,
            s if s > 5.0 => 0.62,
            s if s > 2.5 => 0.45,
            s if s > 1.2 => 0.3,
            _ => 0.0,
        };
        let cut = dice.next() < chance;
        let half = size * 0.5;
        if cut && (half >= self.least || size > LARGEST) {
            let own = up
                + if size > LARGEST {
                    0.0
                } else {
                    size * 0.012 * dice.next()
                };
            for i in 0..4 {
                let corner = at + Vec2::new((i & 1) as f32, (i >> 1) as f32) * half;
                self.plates(side, corner, half, own)?;
            }
            return Ok(());
        }
        let mid = side.at(at.x + half, at.y + half, 0.0);
        if !(mid.cmpge(min).all() && mid.cmplt(max).all()) {
            return Ok(());
        }
        // Not where another block stands on it.
        let out = side.at((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, 0.5);
        if self.near.iter().any(|b| b.holds(out)) {
            return Ok(());
        }
        self.plate(side, (lo, hi), size, up, &mut dice)
    }

    fn plate(
        &mut self,
        side: &Side,
        (lo, hi): (Vec2, Vec2),
        size: f32,
        up: f32,
        dice: &mut Dice,
    ) -> EngineResult<()> {
        // The dark of the seams under it.
        let min = self.cube.min;
        let floor = [
            side.at(lo.x, lo.y, 0.0) - min,
            side.at(hi.x, lo.y, 0.0) - min,
            side.at(hi.x, hi.y, 0.0) - min,
            side.at(lo.x, hi.y, 0.0) - min,
        ];
        let seams = self.least < 3.0;
        if seams {
            Self::face(&mut self.metal, side, floor, rgb(30, 28, 27))?;
        }
        let paint = match dice.next() {
            x if x < 0.91 => side.paint,
            x if x < 0.95 => SLATE,
            x if x < 0.99 => DARK,
            _ => RUST,
        };
        let color = shade(paint, dice.between(0.84, 1.08));
        let top = up + 0.05 + size * dice.between(0.004, 0.03);
        let gap = if seams {
            (size * 0.012).clamp(0.02, 0.12)
        } else {
            0.0
        };
        let (a, b) = (lo + gap, hi - gap);
        let bevel = if self.least < 2.0 {
            0.05 + size * 0.008
        } else {
            0.0
        };
        self.slab(side, (a, b), (0.0, top), bevel, color)?;
        self.dress(side, (a, b), size, top, dice)
    }

    /// What stands on a plate, if it is large enough to show here.
    fn dress(
        &mut self,
        side: &Side,
        (lo, hi): (Vec2, Vec2),
        size: f32,
        top: f32,
        dice: &mut Dice,
    ) -> EngineResult<()> {
        let (mid, wide) = ((lo + hi) * 0.5, hi - lo);
        let what = dice.next();
        if side.is_wall() {
            if size >= 4.0 && what > 0.86 {
                return self.windows(side, (lo, hi), top, dice);
            }
            if what > 0.8 {
                return Ok(());
            }
        }
        // Walls carry the same things as roofs, only flatter.
        let flat = if side.is_wall() { 0.45 } else { 1.0 };
        let tall = size * dice.between(0.12, 0.5) * flat;
        if what < 0.2 && tall > self.least {
            // A housing, stepped.
            let share = wide * dice.between(0.3, 0.42);
            let color = shade(side.paint, dice.between(0.7, 1.05));
            let bevel = tall * 0.12;
            self.slab(
                side,
                (mid - share, mid + share),
                (top, top + tall),
                bevel,
                color,
            )?;
            let s = share * Vec2::new(0.6, 0.75);
            let more = tall * dice.between(1.1, 1.5);
            self.slab(
                side,
                (mid - s, mid + s),
                (top + tall * 0.9, top + more),
                bevel,
                color,
            )?;
        } else if what < 0.32 && size < 20.0 && size * 0.2 > self.least {
            // Tanks side by side.
            let r = size * 0.11;
            let long = wide.x.max(wide.y) * 0.8;
            let along = if wide.x >= wide.y { Vec2::X } else { Vec2::Y };
            let color = shade(BONE, dice.between(0.75, 1.0));
            for i in -1..=1 {
                let c = mid + Vec2::new(along.y, along.x) * (i as f32 * r * 2.3);
                let way = side.at(along.x, along.y, 0.0) - side.at(0.0, 0.0, 0.0);
                let c = side.at(c.x, c.y, top + r * 1.1) - self.cube.min;
                let tank = Mesh::cylinder(c, way, r, long, 14, color)?;
                self.metal.append_translated(&tank, Vec3::ZERO)?;
            }
        } else if what < 0.37 && !side.is_wall() && size >= 4.0 && size * 0.4 > self.least {
            // A mast in three lengths.
            let mut from = top;
            let mut r = 0.05 + size * 0.02;
            for _ in 0..3 {
                let to = from + size * dice.between(0.3, 0.7);
                let half = Vec2::splat(r);
                self.slab(
                    side,
                    (mid - half, mid + half),
                    (from, to),
                    0.0,
                    shade(DARK, 1.2),
                )?;
                from = to - 0.01;
                r *= 0.55;
            }
        } else if (0.37..0.5).contains(&what) && size * 0.06 > self.least * 0.5 {
            self.pipes(side, (lo, hi), size, top, dice)?;
        } else if what < 0.72 && size <= 8.0 && self.least < 0.6 {
            // Slats of a vent.
            let n = (wide.y * 0.7 / 0.3) as i32;
            for i in 0..n {
                let v = mid.y + (i as f32 - (n - 1) as f32 * 0.5) * 0.3;
                let a = Vec2::new(mid.x - wide.x * 0.34, v - 0.08);
                let b = Vec2::new(mid.x + wide.x * 0.34, v + 0.08);
                self.slab(
                    side,
                    (a, b),
                    (top - 0.02, top + 0.09),
                    0.02,
                    shade(DARK, 0.8),
                )?;
            }
        }
        Ok(())
    }

    /// A bundle of pipes from edge to edge of a plate, clamped down.
    fn pipes(
        &mut self,
        side: &Side,
        (lo, hi): (Vec2, Vec2),
        size: f32,
        top: f32,
        dice: &mut Dice,
    ) -> EngineResult<()> {
        let (mid, wide) = ((lo + hi) * 0.5, hi - lo);
        let along = if dice.next() < 0.5 { Vec2::X } else { Vec2::Y };
        let across = Vec2::new(along.y, along.x);
        let way = side.at(along.x, along.y, 0.0) - side.at(0.0, 0.0, 0.0);
        let mut from = -0.3;
        while from < 0.3 {
            let r = size * dice.between(0.012, 0.04);
            let c = mid + across * wide * (from + r / size);
            let c = side.at(c.x, c.y, top + r * 1.2) - self.cube.min;
            let paint = if dice.next() < 0.25 { RUST } else { SLATE };
            let color = shade(paint, dice.between(0.6, 1.1));
            let pipe = Mesh::cylinder(c, way, r, wide.dot(along), 10, color)?;
            self.metal.append_translated(&pipe, Vec3::ZERO)?;
            from += 2.4 * r / size;
        }
        for s in [-0.33, 0.05, 0.38] {
            let c = mid + along * wide * s;
            let half = across * wide * 0.34 + along * size * 0.012;
            let color = shade(DARK, 1.0);
            self.slab(
                side,
                (c - half, c + half),
                (top, top + size * 0.1),
                0.0,
                color,
            )?;
        }
        Ok(())
    }

    /// Rows of windows, some of them lit; strips of light from farther off.
    fn windows(
        &mut self,
        side: &Side,
        (lo, hi): (Vec2, Vec2),
        top: f32,
        dice: &mut Dice,
    ) -> EngineResult<()> {
        if self.least > 6.0 {
            return Ok(());
        }
        // Rows run along the ship or across it, never up.
        let flat_u = (side.axis + 1) % 3 != 1;
        let wide = hi - lo;
        let (long, high) = if flat_u {
            (wide.x, wide.y)
        } else {
            (wide.y, wide.x)
        };
        let warm = [rgb(255, 188, 104), rgb(255, 208, 150), rgb(255, 160, 74)];
        let each = 0.55 * (self.least / 0.5).clamp(1.0, 4.0);
        let rows = ((high - 1.2) / 3.2).floor().max(0.0) as i32;
        let many = ((long - 1.2) / (each * 1.5)).floor().max(0.0) as i32;
        for row in 0..rows {
            let lit = dice.next();
            for i in 0..many {
                if dice.next() > lit {
                    continue;
                }
                let along = 0.6 + (i as f32 + 0.25) * each * 1.5;
                let above = 1.0 + row as f32 * 3.2;
                let (a, s) = (Vec2::new(along, above), Vec2::new(each, 0.7));
                let turn = |v: Vec2| if flat_u { v } else { Vec2::new(v.y, v.x) };
                let (p, q) = (lo + turn(a), lo + turn(a + s));
                let min = self.cube.min;
                let ring = [
                    side.at(p.x, p.y, top + 0.02) - min,
                    side.at(q.x, p.y, top + 0.02) - min,
                    side.at(q.x, q.y, top + 0.02) - min,
                    side.at(p.x, q.y, top + 0.02) - min,
                ];
                let c = warm[(dice.next() * 2.99) as usize];
                Self::face(&mut self.glow, side, ring, c)?;
            }
        }
        Ok(())
    }
}

impl PieceSource for LongShip {
    fn bounds(&self) -> (Vec3, Vec3) {
        let out = Vec3::new(SPINE.x + 120.0, SPINE.y + TALL + 60.0, HALF_LONG + 20.0);
        (-out, out)
    }

    fn finest_m(&self) -> f32 {
        16.0
    }

    /// A cube has something in it when it lies on the skin of a block.
    fn holds(&self, cube: &PieceCube) -> bool {
        let (lo, hi) = (cube.min, cube.max());
        let buried = |b: &Block| b.min.cmplt(lo).all() && b.max.cmpgt(hi).all();
        self.near(lo, hi).any(|b| !buried(b))
    }

    fn piece(&self, cube: &PieceCube) -> EngineResult<Option<Piece>> {
        let around = Vec3::splat(1.0);
        let near: Vec<&Block> = self.near(cube.min - around, cube.max() + around).collect();
        let mut made = Made {
            cube,
            least: cube.size / 32.0,
            metal: Mesh::new(),
            glow: Mesh::new(),
            near: near.clone(),
        };
        for b in near {
            for axis in 0..3 {
                for sign in [-1.0f32, 1.0] {
                    let plane = if sign > 0.0 { b.max[axis] } else { b.min[axis] };
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    let side = Side {
                        axis,
                        sign,
                        plane,
                        lo: Vec2::new(b.min[u], b.min[v]),
                        hi: Vec2::new(b.max[u], b.max[v]),
                        paint: b.paint,
                        seed: rng::mix64(b.seed ^ (axis as u64 * 2 + (sign > 0.0) as u64)),
                    };
                    // Squares of one grid for the whole ship.
                    let size = 128.0f32;
                    let first = (side.lo / size).floor();
                    let last = (side.hi / size).ceil();
                    for i in first.x as i32..last.x as i32 {
                        for j in first.y as i32..last.y as i32 {
                            let at = Vec2::new(i as f32, j as f32) * size;
                            made.plates(&side, at, size, 0.0)?;
                        }
                    }
                }
            }
        }
        let Made { metal, glow, .. } = made;
        let mut piece = Piece::default().solid();
        if metal.point_count() > 0 {
            let mut metal = metal;
            // Farther off the stains are as large as the plates one sees.
            let grain = 2.3 * (cube.size / 32.0).max(1.0);
            self.skin.apply_scaled(&mut metal, grain)?;
            metal.set_surface_material(SurfaceMaterial {
                roughness: 0.75,
                metallic: 0.2,
                ..SurfaceMaterial::DEFAULT
            });
            piece = piece.with(metal);
        }
        if glow.point_count() > 0 {
            let mut glow = glow;
            glow.set_surface_material(SurfaceMaterial {
                emission: 1.8,
                ..SurfaceMaterial::DEFAULT
            });
            piece = piece.with(glow);
        }
        Ok(Some(piece))
    }
}
