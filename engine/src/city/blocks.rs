//! What stands on a block: bodies of storeys ([`Mass`]), put together into
//! towers, courtyard blocks, old houses, villas and halls.
use super::plan::{Block, CityPlan, Plant, PlantKind, Zone};
use super::shape::{self, out, rounded};
use super::style::{CURTAIN, FRAMED, GARDEN, HALL, LOGGIA, OLD, PUNCHED, SHOP, STYLES};
use crate::rng::SplitMix64;
use glam::{Vec2, Vec3};

/// What a body's top is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Roof {
    /// Planted, behind a low wall.
    Garden,
    /// Gravel, housings and pipes.
    Plain,
    /// Paved, with a pad to land on.
    Pad,
    /// One slope of dark glass over walls that go on up to it.
    Slant,
    /// A shallow shell over all of it, like a pebble.
    Shell,
    /// Two slopes of tiles; the ridge from the second edge to the last.
    Pitched,
    /// Covered by the body on it.
    None,
}

/// What a wall is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skin {
    Ceramic,
    Stone,
}

/// How a whole building stands away from the upright: it swells, grows thinner or wider, turns
/// and leans on its way up. All its bodies share one.
#[derive(Clone, Copy, Debug)]
pub struct Warp {
    /// Its foot and its height.
    pub about: Vec2,
    pub from: f32,
    pub tall: f32,
    /// How wide it is at the top, its foot being 1, and how late that shows (1: evenly).
    pub top: f32,
    pub late: f32,
    /// How much wider it is half way up.
    pub belly: f32,
    /// Radians from foot to top.
    pub twist: f32,
    /// How far the top stands beside the foot.
    pub lean: Vec2,
}

impl Warp {
    fn up(about: Vec2, from: f32, tall: f32) -> Self {
        Self {
            about,
            from,
            tall,
            top: 1.0,
            late: 1.0,
            belly: 0.0,
            twist: 0.0,
            lean: Vec2::ZERO,
        }
    }
    fn share(&self, y: f32) -> f32 {
        ((y - self.from) / self.tall.max(1.0)).clamp(0.0, 1.0)
    }
    /// How wide it is at a height, its foot being 1.
    pub fn width(&self, y: f32) -> f32 {
        let t = self.share(y);
        1.0 + (self.top - 1.0) * t.powf(self.late) + self.belly * (t * std::f32::consts::PI).sin()
    }
    /// Where a point of a body drawn `unit` times as wide as the foot goes.
    pub fn at(&self, p: Vec3, unit: f32) -> Vec3 {
        let t = self.share(p.y);
        let q = (Vec2::new(p.x, p.z) - self.about) * (self.width(p.y) / unit);
        let q = self.about + q.rotate(Vec2::from_angle(self.twist * t)) + self.lean * (t * t);
        Vec3::new(q.x, p.y, q.y)
    }
}

/// Storeys on one footprint.
#[derive(Clone, Debug)]
pub struct Mass {
    /// The footprint in the world, convex; its top looks up.
    pub ring: Vec<Vec2>,
    /// Bit `i`: edge `i` stands against a neighbour and has no windows.
    pub party: u64,
    pub middle: Vec2,
    pub reach: f32,
    /// Height of its floor above the water.
    pub base: f32,
    /// How far its walls go down below that, into sloping ground.
    pub sunk: f32,
    pub storeys: u32,
    pub storey: f32,
    /// Its kind of front, one of [`super::front`].
    pub style: usize,
    pub skin: Skin,
    /// sRGB.
    pub tint: [u8; 3],
    pub roof: Roof,
    /// How much the edges of its slabs swell in and out, metres.
    pub wave: f32,
    /// How far its columns go down to the ground, where it hangs over a
    /// street; 0 for none.
    pub columns: f32,
    /// How its building leaves the upright, and how wide this body's ring is drawn for it.
    pub warp: Option<(Warp, f32)>,
    pub seed: u64,
}

/// A new body's ring, floor, storeys, kind of front and seed; the rest as
/// usual. Change its other fields as needed.
pub fn body(ring: Vec<Vec2>, base: f32, storeys: u32, style: usize, seed: u64) -> Mass {
    let middle = shape::middle(&ring);
    let reach = ring.iter().map(|p| p.distance(middle)).fold(0.0, f32::max);
    Mass {
        ring,
        party: 0,
        middle,
        reach,
        base,
        sunk: 0.0,
        storeys: storeys.max(1),
        storey: STYLES[style].storey,
        style,
        skin: Skin::Ceramic,
        tint: [232, 228, 220],
        roof: Roof::Plain,
        wave: 0.0,
        columns: 0.0,
        warp: None,
        seed,
    }
}

impl Mass {
    pub fn top(&self) -> f32 {
        self.base + self.storeys as f32 * self.storey
    }
    /// As high as its roof goes at most.
    pub fn ridge(&self) -> f32 {
        let rise = match self.roof {
            Roof::Pitched => self.reach * 0.9,
            Roof::Slant => self.reach * 1.6,
            _ => 1.0,
        };
        self.top() + rise
    }
    /// Where a point of it told upright really is.
    pub fn bent(&self, p: Vec3) -> Vec3 {
        self.warp.map_or(p, |(w, unit)| w.at(p, unit))
    }
    /// Whether an edge has neither windows nor a street: a neighbour's wall, or the back between two.
    pub fn is_rear(&self, i: usize) -> bool {
        self.party >> i & 1 == 1 || (self.party != 0 && i + 2 == self.ring.len())
    }
    /// Whether it stands on the ground.
    pub fn low(&self) -> bool {
        self.sunk > 0.0
    }
    /// Whether a place is in it or within `by` metres of its walls.
    pub fn near(&self, p: Vec2, by: f32) -> bool {
        (0..self.ring.len()).all(|i| {
            let (a, b) = (self.ring[i], self.ring[(i + 1) % self.ring.len()]);
            out((b - a).normalize_or_zero()).dot(p - a) <= by
        })
    }
    fn on(mut self, roof: Roof) -> Self {
        self.roof = roof;
        self
    }
    fn worn(mut self, skin: Skin, tint: [u8; 3]) -> Self {
        self.skin = skin;
        self.tint = tint;
        self
    }
    fn sunk(mut self, by: f32) -> Self {
        self.sunk = by;
        self
    }

    /// What grows on its roof and its terraces.
    pub fn plants(&self, to: &mut Vec<Plant>) {
        let mut rng = SplitMix64::new(self.seed ^ 0x6A2D);
        if self.roof == Roof::Garden {
            let many = (shape::area(&self.ring) / 15.0).min(130.0) as u32;
            for _ in 0..many {
                // Nearer the edge than the middle: one sees them from below.
                let (i, t) = (rng.int(0, self.ring.len() as u32 - 1) as usize, rng.unit());
                let edge = self.ring[i].lerp(self.ring[(i + 1) % self.ring.len()], t);
                let p = edge.lerp(self.middle, rng.range(0.06, 0.7));
                let tree = rng.chance(0.28);
                to.push(Plant {
                    kind: if tree {
                        PlantKind::ParkTree
                    } else {
                        PlantKind::Shrub
                    },
                    at: self.bent(Vec3::new(p.x, self.top() + 0.35, p.y)),
                    scale: if tree {
                        rng.range(0.3, 0.6)
                    } else {
                        rng.range(0.6, 1.25)
                    },
                    yaw_deg: rng.range(0.0, 360.0),
                });
            }
        }
        if self.style == GARDEN {
            for k in 1..self.storeys {
                for i in (0..self.ring.len()).filter(|i| !self.is_rear(*i)) {
                    let (a, b) = (self.ring[i], self.ring[(i + 1) % self.ring.len()]);
                    let long = a.distance(b);
                    let n = out((b - a) / long.max(0.01));
                    let mut s = rng.range(0.3, 1.5);
                    // In drifts, with bare stretches between.
                    let drift = (self.seed % 31) as f32 + k as f32 * 1.7;
                    while s < long {
                        let q = a.lerp(b, s / long);
                        let thick =
                            0.5 + 0.5 * (q.x * 0.21 + drift).sin() * (q.y * 0.17 - drift).cos();
                        if rng.unit() < 0.45 + 0.75 * thick {
                            let p = q + n * (self.ledge(k, q) - 0.55).max(0.1);
                            to.push(Plant {
                                kind: PlantKind::Shrub,
                                at: self.bent(Vec3::new(
                                    p.x,
                                    self.base + k as f32 * self.storey + 0.3,
                                    p.y,
                                )),
                                scale: rng.range(0.4, 0.95),
                                yaw_deg: rng.range(0.0, 360.0),
                            });
                        }
                        let apart = match () {
                            () if self.party != 0 => 2.4,
                            () if self.warp.is_some() || self.storeys > 14 => 2.1,
                            () => 1.0,
                        };
                        s += rng.range(1.0, 2.1) * apart;
                    }
                }
            }
        }
    }

    /// How far the slab under storey `k` reaches out of the glass at a place of the wall: in one
    /// long wave round the house that wanders on from storey to storey. It draws in to where a
    /// neighbour stands.
    pub fn ledge(&self, k: u32, at: Vec2) -> f32 {
        let (far, _) = STYLES[self.style].slab;
        let mut by = far;
        if self.wave > 0.0 {
            let (s, k) = ((self.seed % 97) as f32, k as f32);
            let a = (at.x * 0.105 + at.y * 0.035 + k * 0.42 + s).sin();
            let b = (at.y * 0.098 - at.x * 0.03 - k * 0.31 + s * 1.7).sin();
            by = far * 0.6 + self.wave * (0.5 + 0.25 * (a + b));
        }
        if self.party == 0 {
            return by;
        }
        let n = self.ring.len();
        let side = (0..n).filter(|i| self.party >> i & 1 == 1);
        let near = side
            .flat_map(|i| [self.ring[i], self.ring[(i + 1) % n]])
            .map(|p| p.distance(at))
            .fold(f32::MAX, f32::min);
        0.2 + (by - 0.2).max(0.0) * crate::rng::smoothstep(0.0, 5.0, near)
    }
}

const PALE: [[u8; 3]; 6] = [
    [238, 235, 228],
    [230, 226, 217],
    [222, 214, 200],
    [235, 229, 214],
    [214, 210, 204],
    [226, 219, 210],
];
/// Towers: mostly pale, with some of sandstone, bronze, slate and sage
/// between them.
const TALL: [[u8; 3]; 10] = [
    [238, 235, 228],
    [230, 226, 217],
    [235, 229, 214],
    [226, 219, 210],
    [216, 192, 156],
    [204, 172, 134],
    [146, 112, 84],
    [112, 126, 138],
    [156, 166, 146],
    [186, 150, 120],
];
const WARM: [[u8; 3]; 7] = [
    [236, 220, 196],
    [228, 208, 180],
    [238, 228, 210],
    [220, 198, 172],
    [234, 222, 204],
    [212, 204, 192],
    [232, 214, 200],
];
const AGED: [[u8; 3]; 8] = [
    [222, 190, 140],
    [212, 168, 124],
    [226, 206, 170],
    [200, 150, 118],
    [232, 216, 190],
    [188, 170, 148],
    [206, 180, 152],
    [216, 186, 160],
];

fn pick<T: Copy>(rng: &mut SplitMix64, of: &[T]) -> T {
    of[rng.int(0, of.len() as u32 - 1) as usize]
}

/// Builds on a block.
pub fn fill(plan: &CityPlan, b: &Block, to: &mut Vec<Mass>) {
    let mut rng = SplitMix64::new(b.seed);
    match b.zone {
        Zone::Core => {
            let first = to.len();
            core(plan, b, &mut rng, to);
            keep_within(plan, b, first, to);
        }
        Zone::Old => court(plan, b, &mut rng, to, true),
        Zone::Homes => court(plan, b, &mut rng, to, false),
        Zone::Gardens | Zone::Village => villas(plan, b, &mut rng, to),
        Zone::Works => works(plan, b, &mut rng, to),
        Zone::Park | Zone::Square => {}
    }
}

/// Cuts the bodies from `first` on off where the block ends: a block is no
/// rectangle, and nothing may stand in the street.
fn keep_within(plan: &CityPlan, b: &Block, first: usize, to: &mut Vec<Mass>) {
    let n = b.front.len();
    let front: Vec<Vec2> = b.front.iter().map(|u| plan.bend(*u)).collect();
    for m in &mut to[first..] {
        if m.party != 0 {
            continue;
        }
        for i in 0..n {
            let (p, q) = (front[i], front[(i + 1) % n]);
            // What hangs on a wall needs room as well.
            let by = if m.style == GARDEN {
                STYLES[GARDEN].slab.0 * 0.7
            } else {
                0.0
            };
            let away = out((q - p).normalize_or_zero());
            m.ring = shape::clip(&m.ring, away, away.dot(p) - by);
        }
        // Edges too short to carry a wall come from cutting near a corner.
        let ring = &m.ring;
        let k = ring.len();
        m.ring = (0..k)
            .filter(|i| ring[*i].distance(ring[(i + 1) % k]) > 0.2)
            .map(|i| ring[i])
            .collect();
        if m.ring.len() > 2 {
            m.middle = shape::middle(&m.ring);
            m.reach = m
                .ring
                .iter()
                .map(|p| p.distance(m.middle))
                .fold(0.0, f32::max);
        }
    }
    let mut i = 0;
    to.retain(|m| {
        i += 1;
        i <= first || (m.ring.len() > 2 && shape::area(&m.ring) > 30.0)
    });
}

/// The ground under a ring: its highest point, and how far down its walls
/// must go from there.
fn footing(plan: &CityPlan, ring: &[Vec2]) -> (f32, f32) {
    let h: Vec<f32> = ring.iter().map(|p| plan.height(*p)).collect();
    let hi = h.iter().copied().fold(f32::MIN, f32::max);
    let lo = h.iter().copied().fold(f32::MAX, f32::min);
    (hi + 0.15, hi - lo + 1.0)
}

/// Houses wall to wall round a court.
fn court(plan: &CityPlan, b: &Block, rng: &mut SplitMix64, to: &mut Vec<Mass>, old: bool) {
    let deep = if old { 10.5 } else { 14.0 };
    let Some(back) = b.ring.inset(|h| h + deep) else {
        return lone(plan, b, rng, to, old);
    };
    if shape::area(&back) < 90.0 {
        return lone(plan, b, rng, to, old);
    }
    let n = b.front.len();
    let bend = |u: Vec2| plan.bend(u);
    // Neighbourhoods were built together: one height, one family of colours.
    let usual = if old { rng.int(3, 5) } else { rng.int(5, 8) };
    let modern = rng.unit();
    // The house at a corner goes round it: both its halves are alike.
    let corner: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, e, a1, e1) = (b.front[i], b.front[j], back[i], back[j]);
        let long = a.distance(e);
        if long < 3.0 {
            continue;
        }
        let each = if old {
            rng.range(8.5, 13.0)
        } else {
            rng.range(19.0, 30.0)
        };
        let many = ((long / each).round() as usize).max(2);
        for k in 0..many {
            let (s, t) = (k as f32 / many as f32, (k + 1) as f32 / many as f32);
            // A gap lets one into the court.
            if k > 0 && k + 1 < many && rng.chance(if old { 0.05 } else { 0.1 }) {
                continue;
            }
            let seed = match k {
                0 => corner[i],
                _ if k + 1 == many => corner[j],
                _ => rng.next_u64(),
            };
            let quad = vec![
                bend(a.lerp(e, s)),
                bend(a.lerp(e, t)),
                bend(a1.lerp(e1, t)),
                bend(a1.lerp(e1, s)),
            ];
            let end = match k {
                0 => End::First,
                _ if k + 1 == many => End::Last,
                _ => End::None,
            };
            if old {
                old_house(plan, quad, usual, seed, to);
            } else {
                house(plan, quad, end, [usual as f32, modern], seed, to);
            }
        }
    }
}

/// Which end of a house in a row goes round the block's corner.
#[derive(Clone, Copy, PartialEq, Eq)]
enum End {
    None,
    First,
    Last,
}

/// The footprint of a house in a row, and its edges against the neighbours: the front with a bend
/// of radius `r` round the corner, or else with a bow as deep as `bow`; side, back, side.
fn in_a_row(q: &[Vec2], end: End, r: f32, bow: f32) -> (Vec<Vec2>, u64) {
    let mut ring = match end {
        End::First => {
            let mut front = shape::corner(q[0], q[1] - q[0], q[3] - q[0], r);
            front.push(q[1]);
            front
        }
        End::Last => {
            let mut front = vec![q[0]];
            let round = shape::corner(q[1], q[0] - q[1], q[2] - q[1], r);
            front.extend(round.into_iter().rev());
            front
        }
        End::None if bow < 0.1 => vec![q[0], q[1]],
        End::None => {
            let many = (q[0].distance(q[1]) / 3.4).round().clamp(4.0, 12.0);
            let ways = [q[3] - q[0], q[2] - q[1]].map(Vec2::normalize_or_zero);
            (0..=many as u32)
                .map(|i| {
                    let t = i as f32 / many;
                    let back = bow * (1.0 - 4.0 * t * (1.0 - t));
                    q[0].lerp(q[1], t) + ways[0].lerp(ways[1], t) * back
                })
                .collect()
        }
    };
    ring.extend([q[2], q[3]]);
    let n = ring.len();
    (ring, 1 << (n - 3) | 1 << (n - 1))
}

/// The same ring with its front `front` metres farther in and its back `back`.
fn drawn_in(ring: &[Vec2], party: u64, front: f32, back: f32) -> Option<Vec<Vec2>> {
    let n = ring.len();
    let half = (0..n)
        .map(|i| match () {
            () if party >> i & 1 == 1 => 0.0,
            () if party != 0 && i + 2 == n => back,
            () => front,
        })
        .collect();
    let at = ring.to_vec();
    shape::Ring { at, half }.inset(|h| h)
}

/// One house of an old street.
fn old_house(plan: &CityPlan, quad: Vec<Vec2>, usual: u32, seed: u64, to: &mut Vec<Mass>) {
    let mut rng = SplitMix64::new(seed);
    let (base, sunk) = footing(plan, &quad);
    let storeys = (usual as i32 + rng.int(0, 3) as i32 - 1).max(2) as u32;
    let tint = pick(&mut rng, &AGED);
    let skin = if rng.chance(0.35) {
        Skin::Stone
    } else {
        Skin::Ceramic
    };
    let mut m = body(quad, base, storeys, OLD, seed)
        .worn(skin, tint)
        .sunk(sunk);
    m.party = 0b1010;
    m.storey = rng.range(3.1, 3.5);
    m.roof = Roof::Pitched;
    to.push(m);
}

/// One house in a row of today: shops, often behind an arcade, homes with a bow front, loggias or
/// swept terraces, and storeys that step back under gardens.
fn house(
    plan: &CityPlan,
    quad: Vec<Vec2>,
    end: End,
    [usual, modern]: [f32; 2],
    seed: u64,
    to: &mut Vec<Mass>,
) {
    let bold = plan.spec().bold;
    let mut rng = SplitMix64::new(seed);
    let mut storeys = (usual as i32 + rng.int(0, 3) as i32 - 1).max(2) as u32;
    let kind = rng.unit() * 0.6 + modern * 0.4;
    let swept = 0.12 + 0.43 * bold;
    let style = match kind {
        x if x < swept => GARDEN,
        x if x < swept + 0.25 => LOGGIA,
        x if x < 0.8 => PUNCHED,
        _ => FRAMED,
    };
    let (skin, tint) = if rng.chance(0.55) {
        (Skin::Stone, pick(&mut rng, &WARM))
    } else {
        (Skin::Ceramic, pick(&mut rng, &PALE))
    };
    if rng.chance(0.1) {
        storeys += 3;
    }
    let round = rng.range(6.0, 9.0) + 6.0 * bold;
    let bow = if rng.chance(0.25 + 0.45 * bold) {
        rng.range(0.9, 1.6 + 1.2 * bold)
    } else {
        0.0
    };
    let wave = rng.range(0.8, 1.6 + 1.9 * bold);
    let (ring, party) = in_a_row(&quad, end, round, bow);
    let (base, sunk) = footing(plan, &quad);
    // The shops: under the house, or behind a walk with columns.
    let arcade = (rng
        .chance(0.2 + 0.4 * bold)
        .then(|| drawn_in(&ring, party, 3.4, 0.0)))
    .flatten();
    let columned = arcade.is_some();
    let mut shop = body(
        arcade.unwrap_or_else(|| ring.clone()),
        base,
        1,
        SHOP,
        seed ^ 1,
    )
    .worn(skin, tint)
    .sunk(sunk);
    shop.party = party;
    shop.roof = Roof::None;
    if columned {
        shop.storey = 5.6;
    }
    let mut up = shop.top();
    let columns = if columned { up - base } else { 0.0 };
    to.push(shop);
    // The upper storeys stand back from the street and leave terraces.
    let mut steps = vec![storeys - 1];
    if storeys > 4 && rng.chance(0.75) {
        let high = rng.int(1, 3);
        steps = vec![storeys - 1 - high, high];
        if steps[0] > 3 && rng.chance(0.2 + 0.4 * bold) {
            steps = vec![steps[0] - 2, 2, high];
        }
    }
    let upper = if rng.chance(0.5) { CURTAIN } else { style };
    let (mut ring, last) = (ring, steps.len() - 1);
    for (i, storeys) in steps.into_iter().enumerate() {
        if i > 0 {
            let back = rng.range(0.0, 1.8);
            match drawn_in(&ring, party, rng.range(2.4, 3.8), back) {
                Some(r) => ring = r,
                None => break,
            }
        }
        let style = if i > 0 && i == last { upper } else { style };
        let mut m = body(ring.clone(), up, storeys, style, seed ^ (2 * i as u64)).worn(skin, tint);
        m.party = party;
        m.wave = if style == GARDEN { wave } else { 0.0 };
        m.columns = if i == 0 { columns } else { 0.0 };
        m.roof = if i < last || rng.chance(0.45) {
            Roof::Garden
        } else {
            Roof::Plain
        };
        up = m.top();
        to.push(m);
    }
}

/// A block too small for a court: one building on all of it.
fn lone(plan: &CityPlan, b: &Block, rng: &mut SplitMix64, to: &mut Vec<Mass>, old: bool) {
    let ring: Vec<Vec2> = b.front.iter().map(|u| plan.bend(*u)).collect();
    let (base, sunk) = footing(plan, &ring);
    let seed = rng.next_u64();
    if old && ring.len() == 4 {
        let m = body(ring, base, rng.int(3, 5), OLD, seed);
        to.push(
            m.worn(Skin::Stone, pick(rng, &AGED))
                .sunk(sunk)
                .on(Roof::Pitched),
        );
        return;
    }
    let bold = plan.spec().bold;
    let ring = shape::round_off(&ring, 5.0 + 9.0 * bold);
    let tint = pick(rng, &WARM);
    let shop = body(ring.clone(), base, 1, SHOP, seed ^ 1);
    let up = shop.top();
    to.push(shop.worn(Skin::Stone, tint).sunk(sunk).on(Roof::None));
    let style = if rng.chance(0.2 + 0.5 * bold) {
        GARDEN
    } else {
        pick(rng, &[LOGGIA, FRAMED, PUNCHED])
    };
    let mut m = body(ring, up, rng.int(3, 7), style, seed);
    if style == GARDEN {
        m.wave = rng.range(0.8, 1.6 + 1.6 * bold);
    }
    to.push(m.worn(Skin::Stone, tint).on(Roof::Garden));
}

/// Towers on a planted base.
fn core(plan: &CityPlan, b: &Block, rng: &mut SplitMix64, to: &mut Vec<Mass>) {
    let s = plan.spec();
    let (way, long, wide) = b.ring.long_way();
    let c = b.middle;
    // The plan is bent: take the way from there.
    let u = plan.straighten(c);
    let way = (plan.bend(u + way * 10.0) - plan.bend(u - way * 10.0)).normalize_or(Vec2::X);
    let street = b.ring.half.iter().copied().fold(0.0, f32::max);
    let half = (Vec2::new(long, wide) * 0.5 - street - 1.5).max(Vec2::splat(9.0));
    if half.min_element() < 13.0 || rng.chance(0.18) {
        return court(plan, b, rng, to, false);
    }
    let near = (-(b.far / s.core_m).powi(2) * 1.5).exp();
    let tint = pick(rng, &PALE);
    let skin = if rng.chance(0.3) {
        Skin::Stone
    } else {
        Skin::Ceramic
    };
    let round = rng.range(5.0, 13.0) + s.bold * rng.range(4.0, 12.0);
    let round = round.min(half.min_element() * 0.9);
    let base = rounded(c, half, round, way, shape::steps(round));
    let (floor, sunk) = footing(plan, &base);
    let seed = rng.next_u64();
    // Often the whole base stands on columns over a walk before the shops.
    let lifted = half.min_element() > 17.0 && rng.chance(0.6 + 0.25 * s.bold);
    let feet = if lifted {
        rounded(
            c,
            half - 4.6,
            (round - 2.0).max(2.0),
            way,
            shape::steps(round),
        )
    } else {
        base.clone()
    };
    let mut shop = body(feet, floor, 1, SHOP, seed)
        .worn(skin, tint)
        .sunk(sunk)
        .on(Roof::None);
    if lifted {
        shop.storey = 6.4;
    }
    let mut up = shop.top();
    let columns = if lifted { up - floor } else { 0.0 };
    to.push(shop);
    let storeys = rng.int(1, 4);
    let style = if rng.chance(0.6 + 0.3 * s.bold) {
        GARDEN
    } else {
        FRAMED
    };
    let mut deck = body(base, up, storeys, style, seed ^ 5)
        .worn(skin, tint)
        .on(Roof::Garden);
    deck.wave = if style == GARDEN {
        rng.range(0.6, 1.8 + 2.2 * s.bold)
    } else {
        0.0
    };
    deck.columns = columns;
    up = deck.top();
    let wave = deck.wave;
    to.push(deck);
    if half.min_element() > 20.0 && rng.chance(0.15 + 0.5 * s.bold) {
        // A second deck, shoved to one side, leaves a garden before it.
        let size = half * Vec2::new(rng.range(0.62, 0.8), rng.range(0.72, 0.86));
        let shift = way * ((half.x - size.x) * rng.range(-0.8, 0.8));
        let ring = rounded(c + shift, size, round * 0.9, way, shape::steps(round));
        let mut m = body(ring, up, rng.int(1, 3), style, seed ^ 11)
            .worn(skin, tint)
            .on(Roof::Garden);
        m.wave = wave;
        up = m.top();
        to.push(m);
    }
    let places: Vec<Vec2> = if half.x > 46.0 && rng.chance(0.75) {
        let d = half.x * rng.range(0.44, 0.54);
        vec![c - way * d, c + way * d]
    } else {
        vec![c + way * rng.range(-0.15, 0.15) * half.x]
    };
    let pair = (places.len() == 2).then(|| places[0].distance(places[1]));
    let mut lowest = f32::MAX;
    for (i, at) in places.into_iter().enumerate() {
        let tall = s.skyline_m * near * rng.range(0.34, 1.0) * if i > 0 { 0.7 } else { 1.0 };
        let tall = tall.max(34.0);
        lowest = lowest.min(tall);
        let room = Vec2::new(
            half.x
                .min(at.distance(c) * 0.0 + half.x * if i > 0 { 0.4 } else { 0.5 }),
            half.y * 0.82,
        )
        .min(Vec2::splat(25.0))
        .max(Vec2::splat(9.0));
        let tint = pick(rng, &TALL);
        tower(
            Site {
                at,
                way,
                room,
                up,
                tall,
                tint,
                skin,
            },
            s.bold,
            rng,
            to,
        );
    }
    // A way from tower to tower, high over the street's trees.
    if let Some(apart) = pair.filter(|_| lowest > 50.0 && rng.chance(0.1 + 0.6 * s.bold)) {
        let wide = rng.range(3.6, 5.5);
        let ring = rounded(c, Vec2::new(apart * 0.5, wide), 1.5, way, 2);
        let y = up + lowest * rng.range(0.3, 0.55);
        let m = body(ring, y, rng.int(1, 2), CURTAIN, seed ^ 21).worn(skin, tint);
        to.push(m.on(Roof::Garden));
    }
}

/// Where a tower goes.
struct Site {
    at: Vec2,
    way: Vec2,
    /// Half its footprint.
    room: Vec2,
    up: f32,
    tall: f32,
    tint: [u8; 3],
    skin: Skin,
}

/// Storeys of two kinds in turn up to a height, all on outlines of one family and bent by one
/// [`Warp`].
struct Form<'a> {
    site: &'a Site,
    warp: Warp,
    /// The outline, drawn this many times as wide as at its foot.
    outline: &'a dyn Fn(f32) -> Vec<Vec2>,
    /// Style, storeys, wave; taken in turn.
    parts: &'a [(usize, [u32; 2], f32)],
    crown: Roof,
}

fn raise(f: Form<'_>, seed: u64, rng: &mut SplitMix64, to: &mut Vec<Mass>) {
    let (site, end) = (f.site, f.site.up + f.site.tall);
    let mut up = site.up;
    let mut k = 0;
    while up < end - 9.0 {
        let (style, storeys, wave) = f.parts[k % f.parts.len()];
        let high = STYLES[style].storey;
        let left = ((end - up) / high).round().max(1.0) as u32;
        let n = rng.int(storeys[0], storeys[1]).min(left);
        let n = if left - n < 3 { left } else { n };
        let unit = f.warp.width(up + n as f32 * high * 0.5);
        let mut m =
            body((f.outline)(unit), up, n, style, seed ^ k as u64).worn(site.skin, site.tint);
        m.warp = Some((f.warp, unit));
        m.wave = wave;
        up = m.top();
        m.roof = match () {
            () if up >= end - 9.0 => f.crown,
            () => Roof::None,
        };
        to.push(m);
        k += 1;
    }
}

/// A tower of the kind that leaves the box behind.
fn bold_tower(site: &Site, bold: f32, rng: &mut SplitMix64, to: &mut Vec<Mass>) {
    let (at, way, tall) = (site.at, site.way, site.tall);
    let least = site.room.min_element();
    let seed = rng.next_u64();
    let turned = way.rotate(Vec2::from_angle(rng.range(-0.6, 0.6)));
    let mut warp = Warp::up(at, site.up, tall);
    let side = |rng: &mut SplitMix64| if rng.chance(0.5) { 1.0 } else { -1.0 };
    let sides = |r: f32| ((r * std::f32::consts::TAU / 3.1) as usize).clamp(18, 48);
    // Chalices are the mark of the boldest cities.
    let kinds = if bold > 0.7 { 1.0 } else { 0.72 };
    match rng.unit() * kinds {
        x if x < 0.24 => {
            // Swept terraces round a body that turns and grows thinner.
            warp.top = rng.range(0.55, 0.85);
            warp.late = rng.range(1.2, 2.4);
            warp.belly = rng.range(0.0, 0.12);
            warp.twist = side(rng) * rng.range(0.2, 0.9);
            let wave = rng.range(1.4, 3.4);
            let size = (site.room * 0.9).min(Vec2::splat(least * 1.35)) - wave * 0.4;
            let round = rng.chance(0.5);
            let outline = |w: f32| match round {
                true => shape::pebble(at, size.min_element() * 1.05 * w, turned, sides(least)),
                false => shape::oval(at, size * w, 0.55, way, sides(least)),
            };
            let parts = [(GARDEN, [5, 9], wave), (CURTAIN, [1, 2], 0.0)];
            let parts = if rng.chance(0.5) { &parts[..1] } else { &parts };
            let crown = if rng.chance(0.4) {
                Roof::Pad
            } else {
                Roof::Garden
            };
            raise(
                Form {
                    site,
                    warp,
                    outline: &outline,
                    parts,
                    crown,
                },
                seed,
                rng,
                to,
            );
        }
        x if x < 0.48 => {
            // A sail: a slim lens that leans and ends at a slant.
            warp.top = rng.range(0.35, 0.6);
            warp.late = rng.range(1.6, 2.6);
            warp.lean = way * (side(rng) * rng.range(0.1, 0.3) * site.room.x);
            let size = Vec2::new(site.room.x.max(least * 1.2), least * rng.range(0.5, 0.68));
            let outline = |w: f32| shape::oval(at, size * w, 0.34, way, sides(size.x * 0.8));
            let parts = [(CURTAIN, [9, 14], 0.0)];
            let crown = if tall > 70.0 {
                Roof::Slant
            } else {
                Roof::Shell
            };
            raise(
                Form {
                    site,
                    warp,
                    outline: &outline,
                    parts: &parts,
                    crown,
                },
                seed,
                rng,
                to,
            );
        }
        x if x < 0.7 => {
            // One that turns on its way up.
            warp.twist = side(rng) * rng.range(0.9, 1.7);
            warp.top = rng.range(0.7, 0.95);
            let size = Vec2::splat(least * 0.84);
            let full = rng.range(0.6, 0.85);
            let outline = |w: f32| shape::oval(at, size * w, full, turned, sides(least));
            let style = if rng.chance(0.6) { CURTAIN } else { FRAMED };
            let parts = [(style, [10, 16], 0.0)];
            let crown = if rng.chance(0.5) {
                Roof::Shell
            } else {
                Roof::Plain
            };
            raise(
                Form {
                    site,
                    warp,
                    outline: &outline,
                    parts: &parts,
                    crown,
                },
                seed,
                rng,
                to,
            );
        }
        x if x < 0.88 => {
            // A chalice: a slender foot that opens into terraces.
            let open = rng.range(1.7, 2.3);
            warp.top = open;
            warp.late = rng.range(2.2, 3.6);
            warp.twist = side(rng) * rng.range(0.0, 0.35);
            let size = Vec2::splat(least * 1.12 / open);
            let outline = |w: f32| shape::oval(at, size * w, 0.5, way, sides(least * 0.8));
            let stem = ((tall * 0.5 / STYLES[CURTAIN].storey) as u32).max(3);
            let parts = [(CURTAIN, [stem, stem + 3], 0.0), (GARDEN, [60, 60], 1.2)];
            let crown = if rng.chance(0.5) {
                Roof::Pad
            } else {
                Roof::Garden
            };
            raise(
                Form {
                    site,
                    warp,
                    outline: &outline,
                    parts: &parts,
                    crown,
                },
                seed,
                rng,
                to,
            );
        }
        _ => {
            // Two half shells of different height, back to back.
            let size = Vec2::new(least * 0.95, least * 0.5);
            warp.top = rng.range(0.6, 0.8);
            warp.late = 2.0;
            for s in [-1.0f32, 1.0] {
                let mut part = Site {
                    at: at + way.perp() * (size.y * 0.72 * s),
                    ..*site
                };
                part.tall *= if s > 0.0 { 1.0 } else { rng.range(0.68, 0.86) };
                let warp = Warp {
                    about: part.at,
                    tall: part.tall,
                    ..warp
                };
                let outline =
                    |w: f32| shape::oval(part.at, size * w, 0.45, way, sides(least * 0.8));
                let style = if s > 0.0 { CURTAIN } else { GARDEN };
                let parts = [(style, [9, 14], 0.9)];
                let crown = Roof::Slant;
                let crown = if s > 0.0 { crown } else { Roof::Garden };
                let f = Form {
                    site: &part,
                    warp,
                    outline: &outline,
                    parts: &parts,
                    crown,
                };
                raise(f, seed ^ u64::from(s > 0.0), rng, to);
            }
        }
    }
}

fn tower(site: Site, bold: f32, rng: &mut SplitMix64, to: &mut Vec<Mass>) {
    if rng.chance(0.1 + 0.68 * bold) {
        return bold_tower(&site, bold, rng, to);
    }
    let Site {
        at,
        way,
        room,
        mut up,
        tall,
        tint,
        skin,
    } = site;
    let end = up + tall;
    let seed = rng.next_u64();
    // The fewer slabs, the bolder.
    let kind = rng.unit() * (1.0 - 0.2 * bold);
    if kind < 0.4 - 0.2 * bold {
        // Terraces: bodies pushed about on top of each other, gardens where
        // one leaves a step.
        let parts = rng.int(2, 6);
        let size = room * rng.range(0.85, 1.0);
        let wave = rng.range(0.3, 2.0);
        let round = rng.range(0.35, 1.0) * size.min_element();
        for k in 0..parts {
            let share = 1.0 - k as f32 * rng.range(0.06, 0.13);
            let off = Vec2::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)) * size * 0.2;
            let n = ((end - up) / (parts - k) as f32 / STYLES[GARDEN].storey)
                .round()
                .max(2.0);
            let ring = rounded(
                at + way * off.x + way.perp() * off.y,
                size * share,
                round * share,
                way,
                shape::steps(round),
            );
            let last = k + 1 == parts;
            let mut m = body(ring, up, n as u32, GARDEN, seed ^ u64::from(k)).worn(skin, tint);
            m.roof = if last && rng.chance(0.4) {
                Roof::Pad
            } else {
                Roof::Garden
            };
            m.wave = wave;
            up = m.top();
            to.push(m);
        }
    } else if kind < 0.52 && tall > 90.0 {
        // Round and smooth from foot to crown, and cut off at a slant.
        let size = room * rng.range(0.78, 0.92);
        let round = size.min_element() * rng.range(0.75, 1.0);
        let parts = (tall / 60.0).round().max(2.0) as u32;
        for k in 0..parts {
            let share = 1.0 - 0.05 * (k as f32 / parts as f32).powi(2);
            let n = (tall / parts as f32 / STYLES[CURTAIN].storey)
                .round()
                .max(2.0);
            let ring = rounded(at, size * share, round * share, way, 7);
            let m = body(ring, up, n as u32, CURTAIN, seed ^ u64::from(k)).worn(skin, tint);
            up = m.top();
            to.push(m.on(if k + 1 == parts {
                Roof::Slant
            } else {
                Roof::None
            }));
        }
    } else if kind < 0.78 {
        // A spire that grows thinner.
        let parts = ((tall / 26.0) as u32).clamp(2, 11);
        let size = room * rng.range(0.72, 0.92);
        let round = rng.range(0.25, 0.9) * size.min_element();
        let slim = rng.range(0.38, 0.75);
        let bulge = rng.range(0.0, 0.16);
        let style = if rng.chance(0.65) { CURTAIN } else { FRAMED };
        for k in 0..parts {
            let t = k as f32 / (parts - 1).max(1) as f32;
            let share = 1.0 + bulge * (t * 3.1).sin() - (1.0 - slim) * t * t;
            let n = (tall / parts as f32 / STYLES[style].storey)
                .round()
                .max(2.0);
            let ring = rounded(at, size * share, round * share, way, 5);
            let mut m = body(ring, up, n as u32, style, seed ^ u64::from(k)).worn(skin, tint);
            m.roof = Roof::Plain;
            up = m.top();
            to.push(m);
        }
        // Its crown.
        let ring = rounded(at, size * slim * 0.62, round * slim * 0.62, way, 4);
        let mut m = body(ring, up, 2, CURTAIN, seed ^ 77).worn(skin, tint);
        m.storey = 5.0;
        m.roof = if rng.chance(0.4) {
            Roof::Pad
        } else {
            Roof::Plain
        };
        to.push(m);
    } else if kind < 0.97 {
        // A slab with a garden storey cut through it now and then.
        let size = Vec2::new(room.x, room.y * 0.62).max(Vec2::splat(8.0));
        let round = size.min_element() * rng.range(0.35, 0.95);
        let style = pick(rng, &[FRAMED, LOGGIA, CURTAIN]);
        let inner = rounded(at, size * 0.72, 2.0, way, 2);
        while up < end - 12.0 {
            let n = rng.int(6, 13);
            let ring = rounded(at, size, round, way, shape::steps(round));
            let m = body(ring, up, n, style, seed ^ u64::from(up as u32))
                .worn(skin, tint)
                .on(Roof::Garden);
            up = m.top();
            to.push(m);
            if up < end - 20.0 {
                let mut gap = body(inner.clone(), up, 1, CURTAIN, seed ^ 9)
                    .worn(skin, tint)
                    .on(Roof::None);
                gap.storey = 6.0;
                up = gap.top();
                to.push(gap);
            }
        }
    } else {
        // A slender stem that carries round decks.
        let r = room.min_element();
        let stem = rounded(at, Vec2::splat(r * 0.5), r * 0.5, way, 6);
        let wide = rounded(at, Vec2::splat(r * 1.02), r * 1.02, way, 8);
        while up < end {
            let mut m = body(
                stem.clone(),
                up,
                rng.int(4, 9),
                CURTAIN,
                seed ^ u64::from(up as u32),
            )
            .worn(skin, tint)
            .on(Roof::None);
            m.tint = tint;
            up = m.top();
            to.push(m);
            let mut d = body(
                wide.clone(),
                up,
                rng.int(1, 4),
                GARDEN,
                seed ^ 3 ^ u64::from(up as u32),
            )
            .worn(skin, tint)
            .on(Roof::Garden);
            d.wave = 0.6;
            up = d.top();
            to.push(d);
        }
        if let Some(m) = to.last_mut() {
            m.roof = Roof::Pad;
        }
    }
}

/// Houses in their gardens.
fn villas(plan: &CityPlan, b: &Block, rng: &mut SplitMix64, to: &mut Vec<Mass>) {
    let n = b.front.len();
    for i in 0..n {
        let (a, e) = (b.front[i], b.front[(i + 1) % n]);
        let long = a.distance(e);
        let t = (e - a) / long.max(0.01);
        let inward = -out(t);
        let each = rng.range(21.0, 29.0);
        let many = ((long - 8.0) / each).floor() as i32;
        let free = long - many as f32 * each;
        for k in 0..many {
            if rng.chance(0.08) {
                continue;
            }
            let half = Vec2::new(rng.range(5.5, 8.5), rng.range(4.5, 6.5));
            let back = rng.range(4.0, 8.0) + half.y;
            let u = a + t * (free * 0.5 + (k as f32 + 0.5) * each) + inward * back;
            // Not where the next side's houses stand.
            let clear = (0..n).filter(|j| *j != i).all(|j| {
                let (p, q) = (b.front[j], b.front[(j + 1) % n]);
                out((q - p).normalize_or_zero()).dot(u - p) < -(half.x + 7.0)
            });
            if !clear {
                continue;
            }
            let (at, way) = (
                plan.bend(u),
                (plan.bend(u + t) - plan.bend(u - t)).normalize_or(Vec2::X),
            );
            if b.zone == Zone::Village && rng.chance(0.68) {
                cottage(plan, [at, way], half, rng, to);
                continue;
            }
            let round = rng.range(1.5, 4.0 + 2.0 * plan.spec().bold);
            let seed = rng.next_u64();
            let (skin, tint) = if rng.chance(0.4) {
                (Skin::Stone, pick(rng, &WARM))
            } else {
                (Skin::Ceramic, pick(rng, &PALE))
            };
            let ring = rounded(at, half, round, way, 3);
            let (base, sunk) = footing(plan, &ring);
            let style = pick(rng, &[PUNCHED, FRAMED, GARDEN, LOGGIA]);
            let most = if b.zone == Zone::Village { 2 } else { 3 };
            let m = body(ring, base, rng.int(1, most), style, seed)
                .worn(skin, tint)
                .sunk(sunk)
                .on(Roof::Garden);
            let up = m.top();
            to.push(m);
            if rng.chance(0.65) {
                let shift = way * rng.range(-0.35, 0.35) * half.x;
                let size = half * Vec2::new(rng.range(0.5, 0.75), rng.range(0.75, 1.1));
                let ring = rounded(at + shift, size, round.min(3.0), way, 3);
                let m = body(ring, up, 1, FRAMED, seed ^ 1).worn(skin, tint);
                to.push(if rng.chance(0.4) {
                    m.on(Roof::Shell)
                } else {
                    m
                });
            }
        }
    }
}

/// A house under a pitched roof, often with a lower wing at its side.
fn cottage(
    plan: &CityPlan,
    [at, way]: [Vec2; 2],
    half: Vec2,
    rng: &mut SplitMix64,
    to: &mut Vec<Mass>,
) {
    let side = way.perp();
    let quad = |at: Vec2, h: Vec2| {
        vec![
            at - way * h.x + side * h.y,
            at + way * h.x + side * h.y,
            at + way * h.x - side * h.y,
            at - way * h.x - side * h.y,
        ]
    };
    let tint = if rng.chance(0.45) {
        pick(rng, &AGED)
    } else {
        pick(rng, &WARM)
    };
    let skin = if rng.chance(0.4) {
        Skin::Stone
    } else {
        Skin::Ceramic
    };
    let mut house = |at: Vec2, h: Vec2, storeys: u32, seed: u64| {
        let ring = quad(at, h);
        let (base, sunk) = footing(plan, &ring);
        let mut m = body(ring, base, storeys, OLD, seed)
            .worn(skin, tint)
            .sunk(sunk)
            .on(Roof::Pitched);
        m.storey = 3.0;
        to.push(m);
    };
    let half = half * Vec2::new(0.9, 0.95);
    let storeys = rng.int(1, 2);
    house(at, half, storeys, rng.next_u64());
    if storeys > 1 && rng.chance(0.5) {
        let wing = Vec2::new(rng.range(2.2, 3.4), half.y * 0.75);
        let s = if rng.chance(0.5) { 1.0 } else { -1.0 };
        house(
            at + way * s * (half.x + wing.x - 0.1),
            wing,
            1,
            rng.next_u64(),
        );
    }
}

/// Halls side by side.
fn works(plan: &CityPlan, b: &Block, rng: &mut SplitMix64, to: &mut Vec<Mass>) {
    let (way, long, wide) = b.ring.long_way();
    let u = plan.straighten(b.middle);
    let bent = (plan.bend(u + way * 10.0) - plan.bend(u - way * 10.0)).normalize_or(Vec2::X);
    let street = b.ring.half.iter().copied().fold(0.0, f32::max) + 5.0;
    let half = Vec2::new(long, wide) * 0.5 - street;
    if half.min_element() < 9.0 {
        return;
    }
    let many = (half.x * 2.0 / 42.0).round().max(1.0);
    let each = half.x * 2.0 / many;
    for k in 0..many as i32 {
        let x = -half.x + (k as f32 + 0.5) * each;
        let size = Vec2::new(each * 0.5 - 2.5, half.y * rng.range(0.6, 1.0));
        let ring = rounded(b.middle + bent * x, size, 1.6, bent, 2);
        if !ring
            .iter()
            .all(|p| shape::holds(&b.front, plan.straighten(*p)))
        {
            continue;
        }
        let (base, sunk) = footing(plan, &ring);
        let mut m = body(ring, base, 1, HALL, rng.next_u64())
            .worn(Skin::Ceramic, pick(rng, &PALE))
            .sunk(sunk);
        m.storey = rng.range(6.5, 13.0);
        to.push(m);
    }
}
