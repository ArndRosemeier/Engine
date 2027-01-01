//! The land between the cities of a planet: where its towns and villages
//! stand, and how its roads run.
//!
//! Places come from cells on the faces of a cube round the planet, one at
//! most in each, so that any spot of ground is asked for with one look into
//! its own cell. Roads are found when first asked for.
use crate::fast_map::HashMap;
use crate::globe::GlobeGenerator;
use crate::rng::{hash2i, mix64, smoothstep, SplitMix64};
use glam::{DVec3, IVec3};
use std::hash::Hash;
use std::sync::{Arc, OnceLock, RwLock};

/// Sides of the cells, metres: for small towns, and for villages.
pub(super) const SIDE_M: [f64; 2] = [26_000.0, 5_200.0];
/// The longest road from one city to the next, metres.
pub(super) const ROAD_M: f64 = 260_000.0;
/// Half a road's width with its verges, metres.
pub(super) const VERGE_M: f64 = 7.0;
/// Half the width one drives on.
pub(super) const DRIVE_M: f64 = 4.2;
/// Sides of the cells roads are looked up by, in radii of the planet.
const ROAD_CELL: f64 = 0.01;
/// How far to the side a road may leave the straight way, of its length.
const ASIDE: f64 = 0.24;

/// A cell on the cube: which towns (0) or villages (1), face, column, row.
pub(super) type SpotCell = (u8, u8, i32, i32);

/// The cell a direction is in, and where in it: 0 to 1 each way.
pub(super) fn cell_of(kind: usize, radius: f64, d: DVec3) -> (SpotCell, [f64; 2]) {
    let a = d.abs();
    let (face, on, x, y) = match () {
        () if a.x >= a.y && a.x >= a.z => (0, d.x, d.y, d.z),
        () if a.y >= a.z => (1, d.y, d.z, d.x),
        () => (2, d.z, d.x, d.y),
    };
    let n = cells_across(kind, radius);
    // Equal angles, so that the cells are nearly alike everywhere.
    let share = |v: f64| ((v / on.abs()).atan() * 2.0 / std::f64::consts::PI + 0.5) * n;
    let (u, v) = (share(x), share(y));
    let face = face * 2 + u8::from(on < 0.0);
    (
        (kind as u8, face, u.floor() as i32, v.floor() as i32),
        [u - u.floor(), v - v.floor()],
    )
}

fn cells_across(kind: usize, radius: f64) -> f64 {
    (radius * std::f64::consts::FRAC_PI_2 / SIDE_M[kind])
        .ceil()
        .max(1.0)
}

/// The direction of a place in a cell.
fn place_in(radius: f64, (kind, face, i, j): SpotCell, at: [f64; 2]) -> DVec3 {
    let n = cells_across(usize::from(kind), radius);
    let back =
        |k: i32, f: f64| (((f64::from(k) + f) / n - 0.5) * std::f64::consts::FRAC_PI_2).tan();
    let on = if face % 2 == 1 { -1.0 } else { 1.0 };
    let (x, y) = (back(i, at[0]), back(j, at[1]));
    match face / 2 {
        0 => DVec3::new(on, x, y),
        1 => DVec3::new(y, on, x),
        _ => DVec3::new(x, y, on),
    }
    .normalize()
}

/// A town or village between the cities.
#[derive(Clone, Copy, Debug)]
pub(super) struct Spot {
    pub cell: SpotCell,
    pub direction: DVec3,
    pub radius_m: f32,
    /// The mean height of its ground.
    pub level_m: f64,
    pub seed: u32,
    /// A direction its main street runs towards.
    pub ahead: DVec3,
}

/// What was worked out once, for all threads.
pub(super) struct Kept<K, V>([RwLock<HashMap<K, V>>; 16]);

impl<K, V> Default for Kept<K, V> {
    fn default() -> Self {
        Self(std::array::from_fn(|_| RwLock::default()))
    }
}

impl<K: Eq + Hash + Copy, V: Clone> Kept<K, V> {
    /// `most`: more than this are forgotten, and worked out anew when asked
    /// for again.
    pub fn get(&self, key: K, shard: usize, most: usize, make: impl FnOnce() -> V) -> V {
        let map = &self.0[shard % 16];
        let read = |m: &HashMap<K, V>| m.get(&key).cloned();
        if let Some(v) = map.read().ok().and_then(|m| read(&m)) {
            return v;
        }
        let made = make();
        let Ok(mut m) = map.write() else {
            return made;
        };
        if m.len() * 16 > most {
            m.clear();
        }
        // Another thread may have been first: all keep the same one.
        m.entry(key).or_insert(made).clone()
    }
}

/// A road between two cities. Where it runs is found when first asked.
pub(super) struct Road {
    from: DVec3,
    /// Along it at `from`, and the normal of the plane of both ends.
    along: DVec3,
    side: DVec3,
    /// The angle between its ends.
    angle: f64,
    /// Metres to the side at equal steps; `None`: water bars the way.
    way: OnceLock<Option<Vec<f32>>>,
}

/// A place beside a road.
#[derive(Clone, Copy, Debug)]
pub(super) struct Beside {
    /// Metres from its middle.
    pub off_m: f64,
    /// The nearest place on its middle, and one a little farther on.
    pub on: DVec3,
    pub ahead: DVec3,
}

impl Road {
    pub fn new(from: DVec3, to: DVec3) -> Self {
        let side = from.cross(to).normalize_or(DVec3::Y);
        Self {
            from,
            along: side.cross(from),
            side,
            angle: from.angle_between(to),
            way: OnceLock::new(),
        }
    }

    /// The direction `x` of its angle along, `off` metres to the side.
    fn at(&self, x: f64, off: f64, radius: f64) -> DVec3 {
        let (sin, cos) = x.sin_cos();
        let (up, flat) = (off / radius).sin_cos();
        (self.from * cos + self.along * sin) * flat + self.side * up
    }

    /// Goes round mountains and water, column by column from end to end.
    fn find(&self, land: &impl Fn(DVec3, f32) -> f64, radius: f64) -> Option<Vec<f32>> {
        const SIDES: i32 = 22;
        let long = self.angle * radius;
        let columns = ((long / 1300.0) as usize).clamp(10, 200);
        let step = long / columns as f64;
        let wide = long * ASIDE / f64::from(SIDES);
        let rows = (SIDES * 2 + 1) as usize;
        let mut cost = vec![f64::INFINITY; rows];
        cost[SIDES as usize] = 0.0;
        let mut before = vec![land(self.from, 250.0); rows];
        let mut came: Vec<Vec<i8>> = Vec::with_capacity(columns);
        for c in 1..=columns {
            let x = self.angle * c as f64 / columns as f64;
            let mut next = vec![f64::INFINITY; rows];
            let mut from = vec![0i8; rows];
            let mut high = vec![0.0; rows];
            // It can only be as far aside as it can come back from.
            let room = (c.min(columns - c)) as i32;
            for r in -SIDES.min(room)..=SIDES.min(room) {
                let i = (r + SIDES) as usize;
                let h = land(self.at(x, f64::from(r) * wide, radius), 250.0);
                high[i] = h;
                let here = if h < 1.0 { 400_000.0 } else { h.max(0.0) * 4.0 };
                for m in -1..=1i32 {
                    let Some(&was) = usize::try_from(r + m + SIDES)
                        .ok()
                        .and_then(|k| cost.get(k))
                    else {
                        continue;
                    };
                    let climb = (h - before[(r + m + SIDES) as usize]).abs();
                    let run = step.hypot(f64::from(m) * wide);
                    let all = was + run + climb * 30.0 + here;
                    if all < next[i] {
                        (next[i], from[i]) = (all, m as i8);
                    }
                }
            }
            (cost, before) = (next, high);
            came.push(from);
        }
        // Short arms of water are bridged; an open sea is not.
        if cost[SIDES as usize] > 2.5 * 400_000.0 + long * 40.0 {
            return None;
        }
        let mut row = 0i32;
        let mut way = vec![0.0f32; columns + 1];
        for c in (1..=columns).rev() {
            way[c] = (f64::from(row) * wide) as f32;
            row += i32::from(came[c - 1][(row + SIDES) as usize]);
        }
        for _ in 0..3 {
            let w = way.clone();
            for c in 1..columns {
                way[c] = (w[c - 1] + 2.0 * w[c] + w[c + 1]) * 0.25;
            }
        }
        Some(way)
    }

    /// The nearest place of the road if it is within `reach` metres.
    pub fn beside(
        &self,
        d: DVec3,
        reach: f64,
        radius: f64,
        land: &impl Fn(DVec3, f32) -> f64,
    ) -> Option<Beside> {
        let aside = d.dot(self.side).asin() * radius;
        if aside.abs() > self.angle * radius * ASIDE + reach {
            return None;
        }
        let x = d.dot(self.along).atan2(d.dot(self.from));
        if !(0.0..=self.angle).contains(&x) {
            return None;
        }
        let way = self.way.get_or_init(|| self.find(land, radius)).as_ref()?;
        let last = way.len() - 1;
        let t = x / self.angle * last as f64;
        let k = (t as usize).min(last - 1);
        let f = t - k as f64;
        let p = |i: usize| f64::from(way[i.min(last)]);
        let (a, b, c, e) = (p(k.saturating_sub(1)), p(k), p(k + 1), p(k + 2));
        // A curve through all of them, and its slope.
        let (m, n) = ((c - a) * 0.5, (e - b) * 0.5);
        let (f2, f3) = (f * f, f * f * f);
        let off = b * (2.0 * f3 - 3.0 * f2 + 1.0)
            + m * (f3 - 2.0 * f2 + f)
            + c * (3.0 * f2 - 2.0 * f3)
            + n * (f3 - f2);
        let rise = b * (6.0 * f2 - 6.0 * f)
            + m * (3.0 * f2 - 4.0 * f + 1.0)
            + c * (6.0 * f - 6.0 * f2)
            + n * (3.0 * f2 - 2.0 * f);
        let slope = rise * last as f64 / (self.angle * radius);
        let miss = aside - off;
        let run = 1.0 / (1.0 + slope * slope);
        if miss.abs() * run.sqrt() > reach {
            return None;
        }
        // The foot of the perpendicular.
        let (dx, dy) = (miss * slope * run, miss * slope * slope * run);
        let on = self.at(x + dx / radius, off + dy, radius);
        let (gx, gy) = (200.0 * run.sqrt(), 200.0 * slope * run.sqrt());
        let ahead = self.at(x + (dx + gx) / radius, off + dy + gy, radius);
        Some(Beside {
            off_m: miss.abs() * run.sqrt(),
            on,
            ahead,
        })
    }
}

/// The roads of a planet, looked up by where one is.
#[derive(Default)]
pub(super) struct Roads {
    roads: Vec<Road>,
    cells: HashMap<IVec3, Vec<u32>>,
}

fn road_cell(d: DVec3) -> IVec3 {
    (d / ROAD_CELL).floor().as_ivec3()
}

impl Roads {
    /// Each pair of ends once.
    pub fn new(ends: &[(DVec3, DVec3)]) -> Self {
        let mut out = Self::default();
        for (i, (a, b)) in ends.iter().enumerate() {
            let road = Road::new(*a, *b);
            let aside = (road.angle * ASIDE / ROAD_CELL).ceil() as i32 + 1;
            let steps = (road.angle / ROAD_CELL * 2.0).ceil() as i32;
            for s in 0..=steps {
                let x = road.angle * f64::from(s) / f64::from(steps.max(1));
                for k in -aside * 2..=aside * 2 {
                    let off = f64::from(k) * ROAD_CELL * 0.5;
                    let c = road_cell(road.at(x, off, 1.0));
                    // One more all round: no corner is missed.
                    for n in 0..7 {
                        let by = [
                            IVec3::ZERO,
                            IVec3::X,
                            IVec3::NEG_X,
                            IVec3::Y,
                            IVec3::NEG_Y,
                            IVec3::Z,
                            IVec3::NEG_Z,
                        ][n];
                        let list = out.cells.entry(c + by).or_default();
                        if list.last() != Some(&(i as u32)) {
                            list.push(i as u32);
                        }
                    }
                }
            }
            out.roads.push(road);
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.roads.is_empty()
    }

    /// The roads that pass through a cell or close by it.
    pub fn through(
        &self,
        cell: SpotCell,
        radius: f64,
        land: &impl Fn(DVec3, f32) -> f64,
    ) -> Arc<[u32]> {
        let middle = place_in(radius, cell, [0.5; 2]);
        let all = self.cells.get(&road_cell(middle)).into_iter().flatten();
        all.copied()
            .filter(|i| {
                let road = &self.roads[*i as usize];
                let ends = [0.0, road.angle].map(|x| road.at(x, 0.0, radius).distance(middle));
                let reach = SIDE_M[usize::from(cell.0)] * 0.75 + 500.0;
                // Past its ends one asks it anyway.
                ends.iter().any(|e| e * radius < reach)
                    || road.beside(middle, reach, radius, land).is_some()
            })
            .collect()
    }

    /// The nearest of some roads within `reach` metres.
    pub fn nearest(
        &self,
        of: &[u32],
        d: DVec3,
        reach: f64,
        radius: f64,
        land: &impl Fn(DVec3, f32) -> f64,
    ) -> Option<Beside> {
        (of.iter())
            .filter_map(|i| self.roads[*i as usize].beside(d, reach, radius, land))
            .min_by(|a, b| a.off_m.total_cmp(&b.off_m))
    }

    /// The nearest road within `reach` metres (a few kilometres at most).
    pub fn beside(
        &self,
        d: DVec3,
        reach: f64,
        radius: f64,
        land: &impl Fn(DVec3, f32) -> f64,
    ) -> Option<Beside> {
        self.nearest(self.cells.get(&road_cell(d))?, d, reach, radius, land)
    }
}

/// What a thread last asked about: the next spot of ground is most often in
/// the same cell, and the shared store is left alone.
#[derive(Clone)]
pub(super) struct Last {
    /// Which planet it was.
    pub owner: u64,
    pub spots: [Option<(SpotCell, Option<Spot>)>; 2],
    pub roads: Option<(SpotCell, Arc<[u32]>)>,
}

thread_local! {
    pub(super) static LAST: std::cell::RefCell<Last> = const {
        std::cell::RefCell::new(Last { owner: 0, spots: [None; 2], roads: None })
    };
}

/// The fields round a village, in its own metres.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Field {
    /// Turned over, bare.
    Ploughed,
    Corn,
    Meadow,
    Clover,
    /// The strip between two of them, where a hedge grows.
    Edge,
}

/// Which field a place is in, `r` being the village's radius. They end
/// raggedly, field by field.
pub(super) fn field(seed: u32, r: f32, p: glam::Vec2) -> Option<Field> {
    let reach = r * 2.2 + 420.0;
    if p.length_squared() > reach * reach * 1.3 {
        return None;
    }
    // Strips across the road, each row moved on a little.
    let row = (p.y / 210.0).floor();
    let shift = (hash2i(seed, row as i32, 91) % 97) as f32;
    let wide = 84.0 + (hash2i(seed, row as i32, 17) % 50) as f32;
    let x = (p.x + shift) / wide;
    let h = hash2i(seed ^ 0xF1E1D, x.floor() as i32, row as i32) >> 4;
    let middle = glam::Vec2::new((x.floor() + 0.5) * wide - shift, (row + 0.5) * 210.0);
    if middle.length() > reach * (0.72 + (h % 31) as f32 / 110.0) {
        return None;
    }
    let (ex, ey) = (
        (x - x.round()).abs() * wide,
        (p.y / 210.0 - (p.y / 210.0).round()).abs() * 210.0,
    );
    if ex.min(ey) < 2.6 {
        return Some(Field::Edge);
    }
    Some(match h / 31 % 10 {
        0 | 1 => Field::Ploughed,
        2..=4 => Field::Corn,
        5 | 6 => Field::Clover,
        _ => Field::Meadow,
    })
}

/// How many settle where the land's own rule says how lively it is there.
pub(super) struct Settling<'a> {
    pub land: &'a Arc<dyn GlobeGenerator>,
    pub roads: &'a Roads,
    pub height: &'a dyn Fn(DVec3, f32) -> f64,
    /// 0 to 1: how many of the cells have a place.
    pub lively: &'a dyn Fn(DVec3, f64) -> f64,
    /// Whether a place so wide would be too near something larger.
    pub taken: &'a dyn Fn(DVec3, f32) -> bool,
}

impl Settling<'_> {
    /// The place of a cell, if anybody settled there.
    pub fn spot(&self, cell: SpotCell) -> Option<Spot> {
        let radius = self.land.radius_m();
        let key = [cell.0 as i32, cell.1.into(), cell.2, cell.3]
            .iter()
            .fold(0x7011, |h, &v| mix64(h ^ u64::from(v as u32)));
        let mut rng = SplitMix64::new(key);
        let rare = f64::from(rng.unit());
        let at = [0, 1].map(|_| f64::from(rng.range(0.27, 0.73)));
        let small = rng.unit();
        let seed = rng.next_u64() as u32;
        let radius_m = match cell.0 {
            0 => 620.0 + 330.0 * small * small,
            _ => 130.0 + 130.0 * small * small,
        };
        let mut direction = place_in(radius, cell, at);
        let height = |d: DVec3, f: f32| (self.height)(d, f);
        // Cheap questions first: most cells are sea or wilderness.
        let h = height(direction, 300.0);
        if !(4.0..2200.0).contains(&h) || rare > (self.lively)(direction, h) {
            return None;
        }
        let reach = SIDE_M[usize::from(cell.0)] * 0.3;
        let mut ahead = place_in(radius, cell, [at[0] + 0.05, at[1]]);
        let road = self.roads.beside(direction, reach, radius, &height);
        if let Some(r) = road {
            let (own, f) = cell_of(usize::from(cell.0), radius, r.on);
            if own == cell && f.iter().all(|v| (0.25..0.75).contains(v)) {
                (direction, ahead) = (r.on, r.ahead);
            }
        }
        if (self.taken)(direction, radius_m) {
            return None;
        }
        // Level enough to build on, and dry.
        let east = direction.any_orthonormal_vector();
        let north = direction.cross(east);
        let round = [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)].map(|(x, y)| {
            let by = (east * x + north * y) * f64::from(radius_m) * 0.9 / radius;
            (direction + by).normalize()
        });
        let high = round.map(|d| height(d, 60.0));
        let lo = high.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = high.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let rough = (f64::from(radius_m) * 0.13).min(60.0);
        if lo < 2.5 || hi - lo > rough || self.land.water(direction, 60.0).is_some() {
            return None;
        }
        Some(Spot {
            cell,
            direction,
            radius_m,
            level_m: high.iter().sum::<f64>() / 5.0,
            seed,
            ahead,
        })
    }
}

/// The light of a place's lamps from above: `off` metres from its middle,
/// seen in spots `finest` wide. A small town stays in sight from far away.
pub(super) fn lamp_spot(off: f64, radius_m: f32, finest: f32) -> f32 {
    let r = radius_m * 1.2;
    let wide = r.hypot(finest * 0.75);
    (-(off as f32 / wide).powi(2)).exp() * (r / wide).powf(1.1)
}

/// How far spots so wide run into each other: 0 apart, 1 all one.
pub(super) fn run_together(kind: usize, finest: f32) -> f32 {
    let wide = finest / SIDE_M[kind] as f32;
    smoothstep(0.08, 0.3, wide)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_lie_round_a_village_and_end() {
        let at = |x: f32| field(7, 200.0, glam::Vec2::new(x, 60.0));
        let many = (0..90).filter(|i| at(*i as f32 * 10.0 - 450.0).is_some());
        assert!(many.count() > 60);
        assert_eq!(at(1500.0), None);
    }

    #[test]
    fn a_cell_holds_the_places_it_says() {
        let r = 6.371e6;
        let mut rng = SplitMix64::new(4);
        for _ in 0..300 {
            let d = DVec3::new(
                rng.range(-1.0, 1.0).into(),
                rng.range(-1.0, 1.0).into(),
                rng.range(-1.0, 1.0).into(),
            );
            let d = d.normalize_or(DVec3::X);
            for kind in [0, 1] {
                let (cell, at) = cell_of(kind, r, d);
                assert!(place_in(r, cell, at).distance(d) * r < 0.01);
            }
        }
    }

    #[test]
    fn a_road_goes_round_a_mountain_and_not_over_the_sea() {
        let r = 6.371e6;
        let (a, b) = (DVec3::Z, DVec3::new(0.01, 0.0, 1.0).normalize());
        let top = DVec3::new(0.005, 0.0, 1.0).normalize();
        let hill =
            |d: DVec3, _: f32| 50.0 + 2500.0 * (-(d.distance(top) * r / 5000.0).powi(2)).exp();
        let road = Road::new(a, b);
        let at = |x: f64, reach| road.beside(road.at(x, 0.0, r), reach, r, &hill);
        assert!(at(0.005, 2000.0).is_none(), "over the top");
        let round = at(0.005, 15_000.0).expect("round it");
        assert!(hill(round.on, 0.0) < 1200.0, "{}", hill(round.on, 0.0));
        for end in [a, b] {
            let end = end.lerp(top, 0.001).normalize();
            assert!(road.beside(end, 400.0, r, &hill).is_some(), "arrives");
        }
        // The nearest place of the road lies on the road.
        let on = road.beside(round.on, 50.0, r, &hill).expect("on it");
        assert!(on.off_m < 30.0, "{}", on.off_m);
        let sea = |d: DVec3, _: f32| {
            if (0.002..0.008).contains(&d.x) {
                -50.0
            } else {
                20.0
            }
        };
        assert!(Road::new(a, b).beside(a, 10.0, r, &sea).is_none());
    }
}
