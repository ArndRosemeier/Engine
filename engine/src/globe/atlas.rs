//! A planet's map: coarse pictures of its whole ground, and its rivers as
//! lines. `tools/planet/make_atlas.py` draws one from a few strokes.

use super::InlandWater;
use crate::ease::smoothstep;
use crate::error::{EngineError, EngineResult};
use glam::DVec3;
use std::io::Read;

/// Metres from the middle of any river to where its valley ends at the most.
const WIDEST_VALLEY: f64 = 7_000.0;
/// Metres along a side of the cells rivers are looked up in.
const CELL_M: f64 = 20_000.0;

/// The map of a whole planet, a few kilometres a cell: how high the ground
/// lies, how rough it is between the cells, the rain on it, and its rivers
/// from spring to mouth.
///
/// It is what a [`super::GlobeGenerator`] of a *given* planet builds on, where
/// [`super::LivingGlobe`] makes one up: take the broad shape from here and the
/// fine one from [`super::relief`]. [`Atlas::near_river`] tells of the river
/// by a place, to cut its valley and its bed.
#[derive(Clone)]
pub struct Atlas {
    wide: usize,
    high: usize,
    radius: f64,
    /// Metres of one step of `heights`.
    step: f32,
    heights: Vec<i16>,
    /// Half as fine as the heights.
    rain: Vec<u8>,
    rough: Vec<u8>,
    marked: Vec<u8>,
    given: Option<Given>,
    rivers: Rivers,
}

/// What only the map of a place known well has: one made of measured heights.
/// Both as coarse as the rain.
#[derive(Clone)]
struct Given {
    /// Half degrees Celsius over the year above -60, as at the sea's level.
    warmth: Vec<u8>,
    /// Quarter metres of the lake by a place; `NO_LAKE` far from any.
    lakes: Vec<i16>,
}

const NO_LAKE: i16 = i16::MIN;

/// One point of a river.
#[derive(Clone, Copy, Debug)]
struct Node {
    /// On the ball of radius 1.
    at: DVec3,
    level: f32,
    wide: f32,
    /// The next one downstream; itself at the mouth.
    down: u32,
}

#[derive(Clone, Default)]
struct Rivers {
    nodes: Vec<Node>,
    /// Cells in rows of one latitude: where each row begins.
    rows: Vec<u32>,
    /// Per cell, where its list begins in `near` (and one more at the end).
    cells: Vec<u32>,
    /// Upper ends of the stretches that come near a cell.
    near: Vec<u32>,
}

/// The river by a place.
#[derive(Clone, Copy, Debug)]
pub struct RiverAt {
    /// How high its water stands, metres above the planet's radius.
    pub level: f32,
    /// How wide it is, metres.
    pub wide: f32,
    /// Metres from its middle.
    pub off: f32,
    /// 1 on the river to 0 where its valley ends.
    pub valley: f32,
}

/// How deep a river of this width runs in its middle, metres.
fn depth(wide: f32) -> f32 {
    (0.12 * wide.powf(0.72)).clamp(0.5, 16.0)
}

impl RiverAt {
    /// The ground of a place by this river that would be `h` metres high
    /// without it: a plain in the valley, the banks, and a bed rough with
    /// bars and holes. `noise` is the planet's own, about -1 to 1, of a salt,
    /// a wave in metres and a number of octaves.
    pub fn cut(&self, mut h: f32, noise: impl Fn(u32, f64, u32) -> f32) -> f32 {
        let edge = self.off - self.wide * 0.5;
        let out = edge.max(0.0);
        let plain = self.level + 0.9 + 0.006 * out + noise(35, 260.0, 6).max(-0.6) * 1.6;
        h += (plain - h) * smoothstep(0.0, 0.72, self.valley);
        h = h.min(self.level + 0.05 + 0.22 * out + out.powi(2) * 0.02);
        if edge < 0.0 {
            let t = (self.off / (self.wide * 0.5)).min(1.0);
            let holes = 1.0 + 0.45 * noise(36, f64::from(self.wide) * 1.7 + 9.0, 5);
            h = self.level - depth(self.wide) * (1.0 - t * t) * holes - 0.03;
        }
        h
    }

    /// Its water at the place, as [`super::GlobeGenerator::water`] tells it.
    /// None at its mouth: there it is the sea.
    pub fn water(&self, finest_m: f32) -> Option<InlandWater> {
        if self.level < 0.05 {
            return None;
        }
        let edge = self.off - self.wide * 0.5;
        let share = match finest_m > 0.0 {
            true => (0.5 - edge / finest_m).clamp(0.0, 1.0) * (self.wide / finest_m).min(1.0),
            false => f32::from(edge < 0.0),
        };
        (share > 0.0).then_some(InlandWater {
            level: self.level,
            width_m: self.wide,
            share,
        })
    }
}

impl std::fmt::Debug for Atlas {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Atlas")
            .field("wide", &self.wide)
            .field("high", &self.high)
            .field("river_points", &self.rivers.nodes.len())
            .finish_non_exhaustive()
    }
}

fn bad(why: &str) -> EngineError {
    EngineError::InvalidValue(format!("a planet's atlas: {why}"))
}

/// Takes `n` little-endian words of four bytes off the front of `from`.
fn words<'a>(from: &mut &'a [u8], n: usize) -> EngineResult<impl Iterator<Item = [u8; 4]> + 'a> {
    let (now, rest) = from
        .split_at_checked(n * 4)
        .ok_or_else(|| bad("it ends early"))?;
    *from = rest;
    Ok(now.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]))
}

impl Atlas {
    /// From the bytes of an `atlas.bin` of `tools/planet/make_atlas.py`.
    pub fn read(bytes: &[u8]) -> EngineResult<Self> {
        const HEAD: usize = 28;
        let given = match bytes.get(..4) {
            Some(b"ATL1") if bytes.len() >= HEAD => false,
            Some(b"ATL2") if bytes.len() >= HEAD => true,
            _ => return Err(bad("these bytes are none")),
        };
        let word = |i: usize| u32::from_le_bytes([0, 1, 2, 3].map(|k| bytes[4 + i * 4 + k]));
        let (wide, high, step, points) = (
            word(0) as usize,
            word(1) as usize,
            word(2),
            word(3) as usize,
        );
        let radius = f64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7].map(|k| bytes[20 + k]));
        let fits = (64..=16_384).contains(&wide) && high * 2 == wide && wide.is_multiple_of(4);
        if !fits || step == 0 || points > 4_000_000 || !(1.0e4..=1.0e8).contains(&radius) {
            return Err(bad("its head makes no sense"));
        }
        let (cells, half) = (wide * high, wide * high / 4);
        let layers = if given { 6 } else { 3 };
        let size = cells * 2 + half * layers + points * 20;
        let mut body = Vec::with_capacity(size);
        flate2::read::ZlibDecoder::new(&bytes[HEAD..])
            .take(size as u64 + 1)
            .read_to_end(&mut body)
            .map_err(|e| bad(&format!("it does not unpack: {e}")))?;
        if body.len() != size {
            return Err(bad("its size is not what its head says"));
        }
        let mut heights: Vec<i16> = body[..cells * 2]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        // Each row was kept as its steps.
        for row in heights.chunks_exact_mut(wide) {
            for x in 1..wide {
                row[x] = row[x].wrapping_add(row[x - 1]);
            }
        }
        let bytes_at = |i: usize| body[cells * 2 + half * i..][..half].to_vec();
        let given = given.then(|| Given {
            warmth: bytes_at(3),
            lakes: body[cells * 2 + half * 4..][..half * 2]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect(),
        });
        let mut rest = &body[cells * 2 + half * layers..];
        let mut floats =
            || words(&mut rest, points).map(|w| w.map(f32::from_le_bytes).collect::<Vec<f32>>());
        let (lat, lon, level, width) = (floats()?, floats()?, floats()?, floats()?);
        let down: Vec<i32> = words(&mut rest, points)?.map(i32::from_le_bytes).collect();
        let nodes = (0..points)
            .map(|i| Node {
                at: Self::direction(f64::from(lat[i]), f64::from(lon[i])),
                level: level[i],
                wide: width[i],
                down: u32::try_from(down[i])
                    .ok()
                    .filter(|&d| (d as usize) < points)
                    .unwrap_or(i as u32),
            })
            .collect();
        Ok(Self {
            wide,
            high,
            radius,
            step: 1.0 / step as f32,
            heights,
            rain: bytes_at(0),
            rough: bytes_at(1),
            marked: bytes_at(2),
            given,
            rivers: Rivers::new(nodes, radius),
        })
    }

    /// The planet's radius in metres.
    pub fn radius_m(&self) -> f64 {
        self.radius
    }

    /// The direction from the planet's middle of a latitude and a longitude
    /// (radians, north and east positive). Longitude 0 is +Z, 90 east +X.
    pub fn direction(latitude: f64, longitude: f64) -> DVec3 {
        let (s, c) = latitude.sin_cos();
        let (x, z) = longitude.sin_cos();
        DVec3::new(c * x, s, c * z)
    }

    /// Latitude and longitude of a direction, radians.
    pub fn latitude_longitude(direction: DVec3) -> (f64, f64) {
        let d = direction.normalize();
        (d.y.clamp(-1.0, 1.0).asin(), d.x.atan2(d.z))
    }

    /// Where a direction lies on a picture `wide` cells across: its cell and
    /// how far into it.
    fn at(direction: DVec3, wide: usize) -> ([i64; 2], [f32; 2]) {
        let (lat, lon) = Self::latitude_longitude(direction);
        let n = wide as f64;
        let x = (lon / std::f64::consts::TAU + 0.5) * n - 0.5;
        let y = (0.5 - lat / std::f64::consts::PI) * n * 0.5 - 0.5;
        let (fx, fy) = (x.floor(), y.floor());
        ([fx as i64, fy as i64], [(x - fx) as f32, (y - fy) as f32])
    }

    fn index(x: i64, y: i64, wide: usize) -> usize {
        let high = wide as i64 / 2;
        let y = y.clamp(0, high - 1);
        (y * wide as i64 + x.rem_euclid(wide as i64)) as usize
    }

    /// Metres above the planet's radius, smooth between the map's cells. The
    /// sea's floor lies below 0.
    pub fn height(&self, direction: DVec3) -> f32 {
        let ([x, y], [u, v]) = Self::at(direction, self.wide);
        // A cubic through four rows of four.
        let weigh = |t: f32| {
            let (a, b) = (t * t, t * t * t);
            [
                (1.0 - 3.0 * t + 3.0 * a - b) / 6.0,
                (4.0 - 6.0 * a + 3.0 * b) / 6.0,
                (1.0 + 3.0 * t + 3.0 * a - 3.0 * b) / 6.0,
                b / 6.0,
            ]
        };
        let (wu, wv) = (weigh(u), weigh(v));
        let mut sum = 0.0;
        for (j, wy) in wv.iter().enumerate() {
            for (i, wx) in wu.iter().enumerate() {
                let at = Self::index(x + i as i64 - 1, y + j as i64 - 1, self.wide);
                sum += f32::from(self.heights[at]) * wx * wy;
            }
        }
        sum * self.step
    }

    fn share(&self, of: &[u8], direction: DVec3) -> f32 {
        let wide = self.wide / 2;
        let ([x, y], [u, v]) = Self::at(direction, wide);
        let get = |i, j| f32::from(of[Self::index(x + i, y + j, wide)]);
        let low = get(0, 0) * (1.0 - u) + get(1, 0) * u;
        let high = get(0, 1) * (1.0 - u) + get(1, 1) * u;
        (low * (1.0 - v) + high * v) / 255.0
    }

    /// 0 desert to 1 rainforest.
    pub fn rain(&self, direction: DVec3) -> f32 {
        self.share(&self.rain, direction)
    }

    /// How high the ground rises and falls between the map's cells, metres.
    pub fn rough_m(&self, direction: DVec3) -> f32 {
        self.share(&self.rough, direction) * 2600.0
    }

    /// Regions the drawing marks for the planet's own rule (its `tables`),
    /// 0 to 1.
    pub fn marked(&self, direction: DVec3) -> f32 {
        self.share(&self.marked, direction)
    }

    /// Degrees Celsius over the year, as if the place lay at the sea's level;
    /// `None` on a map that was drawn, not measured.
    pub fn warmth(&self, direction: DVec3) -> Option<f32> {
        let given = self.given.as_ref()?;
        Some(self.share(&given.warmth, direction) * 127.5 - 60.0)
    }

    /// The level of the lake a place is in or by, metres above the planet's
    /// radius: what lies lower there is under its water.
    pub fn lake(&self, direction: DVec3) -> Option<f32> {
        let given = self.given.as_ref()?;
        let wide = self.wide / 2;
        let ([x, y], [u, v]) = Self::at(direction, wide);
        let level = given.lakes[Self::index(x + u.round() as i64, y + v.round() as i64, wide)];
        (level != NO_LAKE).then(|| f32::from(level) * 0.25)
    }

    /// Whether it has lakes at all.
    pub fn has_lakes(&self) -> bool {
        (self.given.as_ref()).is_some_and(|g| g.lakes.iter().any(|l| *l != NO_LAKE))
    }

    /// The river whose valley a place lies in. Narrower ones than `least_m`
    /// are passed over.
    pub fn near_river(&self, direction: DVec3, least_m: f32) -> Option<RiverAt> {
        self.rivers.near(direction, self.radius, least_m)
    }

    /// Places of rivers at least `least_m` wide, from the planet's middle:
    /// where to look for a ford, a harbour, a waterfall.
    pub fn river_points(&self, least_m: f32) -> impl Iterator<Item = (DVec3, RiverAt)> + '_ {
        let all = self.rivers.nodes.iter();
        all.filter(move |n| n.wide >= least_m).map(|n| {
            let here = RiverAt {
                level: n.level,
                wide: n.wide,
                off: 0.0,
                valley: 1.0,
            };
            (n.at, here)
        })
    }
}

impl Rivers {
    fn new(nodes: Vec<Node>, radius: f64) -> Self {
        let down = (std::f64::consts::PI * radius / CELL_M).ceil() as usize;
        let mut rows = vec![0];
        for r in 0..down {
            let lat = (0.5 - (r as f64 + 0.5) / down as f64) * std::f64::consts::PI;
            let round = (std::f64::consts::TAU * radius * lat.cos() / CELL_M).ceil();
            rows.push(rows[r] + round.max(1.0) as u32);
        }
        let mut made = Self {
            nodes,
            cells: vec![0; rows[down] as usize + 1],
            rows,
            near: Vec::new(),
        };
        // Every stretch goes into the cells its valley touches.
        let mut pairs = Vec::new();
        for (i, n) in made.nodes.iter().enumerate() {
            let to = made.nodes[n.down as usize];
            let way = to.at - n.at;
            let long = way.length() * radius;
            let steps = (long / (CELL_M * 0.4)).ceil().max(1.0) as usize;
            let reach = WIDEST_VALLEY * 1.3 / radius;
            let side = if long > 0.0 {
                n.at.cross(way).normalize()
            } else {
                n.at.any_orthonormal_vector()
            };
            let ahead = side.cross(n.at);
            for s in 0..=steps {
                let p = n.at + way * (s as f64 / steps as f64);
                for a in [-1.0, 0.0, 1.0] {
                    for b in [-1.0, 0.0, 1.0] {
                        pairs.push((made.cell(p + (side * a + ahead * b) * reach), i as u32));
                    }
                }
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        for &(cell, _) in &pairs {
            made.cells[cell + 1] += 1;
        }
        for c in 1..made.cells.len() {
            made.cells[c] += made.cells[c - 1];
        }
        made.near = pairs.into_iter().map(|p| p.1).collect();
        made
    }

    fn cell(&self, direction: DVec3) -> usize {
        let (lat, lon) = Atlas::latitude_longitude(direction);
        let down = self.rows.len() - 1;
        let row = ((0.5 - lat / std::f64::consts::PI) * down as f64) as usize;
        let row = row.min(down - 1);
        let round = self.rows[row + 1] - self.rows[row];
        let x = ((lon / std::f64::consts::TAU + 0.5) * f64::from(round)) as u32;
        (self.rows[row] + x.min(round - 1)) as usize
    }

    fn near(&self, direction: DVec3, radius: f64, least_m: f32) -> Option<RiverAt> {
        if self.nodes.is_empty() {
            return None;
        }
        let cell = self.cell(direction);
        let list = &self.near[self.cells[cell] as usize..self.cells[cell + 1] as usize];
        if list.is_empty() {
            return None;
        }
        // All rivers wander alike on a wide scale, and each winds by its own
        // width besides.
        let p = direction * radius;
        let wander = winding(p, 7_000.0, 0x51) * 1_500.0 + winding(p, 2_300.0, 0x52) * 420.0;
        let (mut levels, mut weights) = (0.0, 0.0);
        let mut best: Option<RiverAt> = None;
        for &i in list {
            let a = self.nodes[i as usize];
            let b = self.nodes[a.down as usize];
            if a.wide < least_m {
                continue;
            }
            let ends = (a.at * radius, b.at * radius);
            // A first look without the windings: most are far off.
            if apart(p, ends).0 > WIDEST_VALLEY + 2_500.0 {
                continue;
            }
            let t = apart(p + wander, ends).1 as f32;
            // Where it runs into a greater one it winds as that does.
            let own = f64::from((a.wide + (b.wide - a.wide) * t).min(600.0));
            let p = p + wander + winding(p, own * 13.0 + 60.0, 0x53) * own * 2.6;
            let (off, t) = apart(p, ends);
            let (off, t) = (off as f32, t as f32);
            let wide = match b.wide > a.wide * 1.5 {
                true => a.wide,
                false => a.wide + (b.wide - a.wide) * t,
            };
            let level = a.level + (b.level - a.level) * t;
            let end = (900.0 + wide * 4.5).min(WIDEST_VALLEY as f32);
            let valley = 1.0 - smoothstep(wide * 0.5, end, off);
            if valley <= 0.0 {
                continue;
            }
            // Side by side they share the ground between them.
            let w = valley * valley * valley / (1.0 + (off / wide).max(0.5).powi(3));
            levels += level * w;
            weights += w;
            if best.is_none_or(|b| off - wide * 0.5 < b.off - b.wide * 0.5) {
                best = Some(RiverAt {
                    level,
                    wide,
                    off,
                    valley,
                });
            }
        }
        let mut best = best?;
        best.level = levels / weights;
        Some(best)
    }
}

/// How far `p` is from a stretch, and where along it that is, 0 to 1.
fn apart(p: DVec3, (a, b): (DVec3, DVec3)) -> (f64, f64) {
    let way = b - a;
    let long = way.length_squared();
    // The chord dives under the round of the planet: measure on the ground.
    let t = if long > 0.0 {
        ((p - a).dot(way) / long).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let to = p - (a + way * t);
    let up = p.normalize();
    ((to - up * to.dot(up)).length(), t)
}

fn winding(p: DVec3, wave: f64, seed: u32) -> DVec3 {
    super::noise::noise_d(p / wave, seed).1.as_dvec3() * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A river of three points down a slope, on a small planet's map.
    fn small() -> Atlas {
        let (wide, high) = (64usize, 32usize);
        let mut body = Vec::new();
        for _ in 0..high {
            // 100 m everywhere, in quarters, kept as steps.
            body.extend(400i16.to_le_bytes());
            body.extend(vec![0u8; (wide - 1) * 2]);
        }
        body.extend(vec![128u8; wide * high / 4 * 3]);
        let floats = [
            [0.001f32, 0.0, -0.001],
            [0.0, 0.0, 0.0],
            [90.0, 50.0, 0.0],
            [40.0, 60.0, 80.0],
        ];
        for list in floats {
            body.extend(list.iter().flat_map(|f| f.to_le_bytes()));
        }
        body.extend([1i32, 2, -1].iter().flat_map(|i| i.to_le_bytes()));
        let mut bytes = b"ATL1".to_vec();
        for w in [wide as u32, high as u32, 4, 3] {
            bytes.extend(w.to_le_bytes());
        }
        bytes.extend(6.0e6f64.to_le_bytes());
        let mut pack = flate2::write::ZlibEncoder::new(bytes, flate2::Compression::fast());
        std::io::Write::write_all(&mut pack, &body).unwrap();
        Atlas::read(&pack.finish().unwrap()).unwrap()
    }

    #[test]
    fn a_map_is_read_and_its_river_runs_down() {
        let map = small();
        assert!((map.height(DVec3::new(0.3, 0.2, 0.9)) - 100.0).abs() < 0.3);
        assert!((map.rain(DVec3::X) - 0.5).abs() < 0.01);
        // The river is found somewhere on a line across it, and lower down
        // stream.
        let lowest = |lat: f64| {
            (-400..=400)
                .filter_map(|i| map.near_river(Atlas::direction(lat, f64::from(i) * 1.0e-6), 0.0))
                .min_by(|a, b| a.off.total_cmp(&b.off))
                .expect("a river")
        };
        let (up, down) = (lowest(0.0008), lowest(-0.0008));
        assert!(
            up.off < 20.0 && up.level > down.level + 40.0,
            "{up:?} {down:?}"
        );
        assert!(map.near_river(DVec3::X, 0.0).is_none());
        assert!(Atlas::read(b"ATL1 and nothing more than that").is_err());
    }

    #[test]
    fn a_living_planet_follows_its_map_and_its_river_holds_water() {
        use crate::globe::{GlobeGenerator, LivingGlobe};
        let map = small();
        let on_river = (-400..=400)
            .map(|i| Atlas::direction(0.0008, f64::from(i) * 1.0e-6))
            .find(|d| map.near_river(*d, 0.0).is_some_and(|r| r.off < 5.0))
            .expect("the river's middle");
        let land = LivingGlobe::new(4).on_map(std::sync::Arc::new(map));
        assert!((land.radius_m() - 6.0e6).abs() < 1.0);
        let water = land.water(on_river, 0.0).expect("water in the river");
        assert!(land.height(on_river, 0.0) < f64::from(water.level));
        let aside = DVec3::new(0.3, 0.2, 0.9).normalize();
        assert!(land.water(aside, 0.0).is_none() && land.height(aside, 0.0) > 20.0);
    }
}
