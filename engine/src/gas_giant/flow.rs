//! The winds of a gas giant and what they do to its clouds: where the gas
//! over each place came from, told for the card as cube maps.
//!
//! The wind stands still and the gas moves through it. Jets blow along the
//! parallels, by turns east and west; between them eddies roll, and storms
//! turn where they are. Every wind is the curl of one height field, so gas
//! neither piles up nor runs out anywhere. Going back along the wind from a
//! place finds where its gas was a while ago, and the colour it had there is
//! the colour it has now: bands fold into threads and storms wind up, as they
//! do in the real thing.

use crate::rng::{smoothstep, SplitMix64};
use glam::{Vec3, Vec4};
use rayon::prelude::*;

/// Texels along a side of a face.
pub(crate) const SIDE: usize = 512;
/// What makes one giant's weather different from another's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Climate {
    pub seed: u32,
    /// How stormy, 0 to 1.
    pub storms: f32,
}

/// A storm that turns in one place.
#[derive(Clone, Copy, Debug)]
struct Storm {
    at: Vec3,
    east: Vec3,
    /// Half its height; it is `long` times as wide.
    size: f32,
    long: f32,
    /// How fast it turns, clockwise above 0.
    spin: f32,
    /// What its gas looks like: belt, third colour, storm colour, height.
    gas: Vec4,
}

impl Storm {
    /// How far `p` is from its middle, in its own half widths, squared.
    fn off(&self, p: Vec3) -> f32 {
        let d = p - self.at;
        if self.at.dot(p) < 0.0 {
            return 100.0;
        }
        let e = d.dot(self.east) / (self.size * self.long);
        let n = d.dot(self.at.cross(self.east)) / self.size;
        e * e + n * n
    }
}

const ROWS: usize = 2048;

/// The wind and the colours of one giant.
pub(crate) struct Winds {
    seed: u32,
    /// By latitude, south to north: the jets' share of the height field,
    /// belt, third colour, how much eddies roll there.
    rows: Vec<Vec4>,
    storms: Vec<Storm>,
}

fn row_of(lat: f32) -> f32 {
    (lat / std::f32::consts::PI + 0.5) * (ROWS - 1) as f32
}

fn hash(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ seed.wrapping_mul(0x9e37_79b9);
    crate::rng::lowbias32(h) as f32 * (2.0 / 4_294_967_296.0) - 1.0
}

/// Smooth noise, -1 to 1.
fn noise(p: Vec3, seed: u32) -> f32 {
    let f = p.floor();
    let t = p - f;
    let w = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32);
    let at = |i, j, k| hash(x + i, y + j, z + k, seed);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |j, k| mix(at(0, j, k), at(1, j, k), w.x);
    mix(
        mix(row(0, 0), row(1, 0), w.y),
        mix(row(0, 1), row(1, 1), w.y),
        w.z,
    )
}

impl Winds {
    pub fn new(climate: Climate) -> Self {
        let mut rng = SplitMix64::new(u64::from(climate.seed) ^ 0x6a5_6a17);
        let storms = climate.storms.clamp(0.0, 1.0);
        // The bands: (northern edge, belt, third colour), south to north.
        let mut half = |from: f32| {
            let mut edges = vec![(from, rng.range(0.0, 0.12), 0.0)];
            let (mut lat, mut belt) = (from, true);
            while lat < 1.15 {
                lat += rng.range(0.07, 0.17) * (1.0 - 0.35 * lat);
                let tone = if belt {
                    rng.range(0.55, 1.0)
                } else {
                    rng.range(0.0, 0.3)
                };
                let third = if rng.chance(0.4) {
                    rng.range(0.3, 0.9)
                } else {
                    0.0
                };
                edges.push((lat, tone, third));
                belt = !belt;
            }
            edges
        };
        let (south, north) = (half(0.11), half(0.13));
        // East on a belt's side towards the equator, west on the other.
        let wind = |side: &[(f32, f32, f32)], lat: f32| {
            let speed = |i: usize| {
                let sign = if i.is_multiple_of(2) { 1.0 } else { -0.55 };
                sign * (1.0 - 0.75 * smoothstep(0.1, 0.9, side[i].0))
            };
            let Some(i) = side.iter().position(|b| lat < b.0) else {
                return 0.0;
            };
            if i == 0 {
                return 0.8 + 0.2 * (lat / side[0].0).powi(2);
            }
            let t = (lat - side[i - 1].0) / (side[i].0 - side[i - 1].0);
            speed(i - 1) + (speed(i) - speed(i - 1)) * smoothstep(0.0, 1.0, t)
        };
        let band = |side: &[(f32, f32, f32)], lat: f32| {
            // Soft edges between one band and the next.
            let mut now = Vec3::new(side[0].1, side[0].2, 0.38);
            for (i, pair) in side.windows(2).enumerate() {
                let t = smoothstep(-0.012, 0.012, lat - pair[0].0);
                let roll = if i % 2 == 0 { 1.0 } else { 0.6 };
                now = now.lerp(Vec3::new(pair[1].1, pair[1].2, roll), t);
            }
            let pole = smoothstep(0.95, 1.25, lat);
            now.lerp(Vec3::new(0.45, 0.6, 1.0), pole)
        };
        let mut rows = Vec::with_capacity(ROWS);
        let (mut psi, step) = (0.0, std::f32::consts::PI / (ROWS - 1) as f32);
        for i in 0..ROWS {
            let lat = (i as f32 / (ROWS - 1) as f32 - 0.5) * std::f32::consts::PI;
            let side = if lat < 0.0 { &south } else { &north };
            psi -= wind(side, lat.abs()) * step;
            let b = band(side, lat.abs());
            // Every band is made of finer ones.
            let fine = |f: f32, n: u32| noise(Vec3::new(lat * f, 0.5, 0.5), climate.seed ^ n);
            let strips = fine(38.0, 77) * 0.28 + fine(95.0, 78) * 0.20;
            let b = Vec3::new(
                b.x + strips * (0.45 + 0.55 * b.x),
                b.y + 0.15 + fine(52.0, 79) * 0.55,
                b.z,
            );
            rows.push(Vec4::new(psi, b.x, b.y, b.z));
        }
        let mut made = Self {
            seed: climate.seed.wrapping_mul(31),
            rows,
            storms: Vec::new(),
        };
        made.brew(&mut rng, storms, &south, &north);
        made
    }

    /// Set the storms: a great one, a chain of ovals, small ones all over
    /// and a ring of them at each pole.
    fn brew(
        &mut self,
        rng: &mut SplitMix64,
        share: f32,
        south: &[(f32, f32, f32)],
        north: &[(f32, f32, f32)],
    ) {
        let tau = std::f32::consts::TAU;
        // The gas of white ovals, and of brown holes in the clouds.
        let (white, brown) = (
            Vec4::new(0.0, 0.0, 0.0, 1.0),
            Vec4::new(1.0, 0.0, 0.25, 0.1),
        );
        if share <= 0.0 {
            return;
        }
        let down = rng.chance(0.6);
        let sides = if down { [south, north] } else { [north, south] };
        let sign = if down { -1.0 } else { 1.0 };
        let mid = |side: &[(f32, f32, f32)], i: usize| (side[i - 1].0 + side[i].0) * 0.5;
        let great = rng.range(0.0, tau);
        if share > 0.35 {
            // Between the belt and the zone past it.
            let lat = sides[0][1].0 + 0.02;
            let red = Vec4::new(0.6, 0.0, 1.0, 1.0);
            self.add(sign * lat, great, 0.055 + 0.045 * share, 1.75, 0.75, red);
            let lat = mid(sides[0], 4);
            for i in 0..(3.0 + 6.0 * share) as usize {
                let lon = great + 0.5 + i as f32 * rng.range(0.11, 0.17);
                self.add(
                    sign * (lat + rng.range(-0.01, 0.01)),
                    lon,
                    0.022,
                    1.25,
                    0.5,
                    white,
                );
            }
        }
        for _ in 0..(5.0 * share) as usize {
            let lat = mid(sides[1], 1) * -sign;
            self.add(
                lat,
                rng.range(0.0, tau),
                rng.range(0.012, 0.022),
                2.6,
                -0.4,
                brown,
            );
        }
        for _ in 0..(70.0 * share) as usize {
            let lat = rng.range(0.42, 1.2) * if rng.chance(0.5) { 1.0 } else { -1.0 };
            let size = 0.008 + 0.022 * rng.unit().powi(3);
            let (spin, gas) = if rng.chance(0.7) {
                (0.4, white)
            } else {
                (-0.4, brown)
            };
            self.add(
                lat,
                rng.range(0.0, tau),
                size,
                rng.range(1.0, 1.5),
                spin,
                gas,
            );
        }
        for pole in [-1.0, 1.0] {
            let gas = Vec4::new(0.7, 0.3, 0.0, 0.4);
            self.add(pole * 1.57, 0.0, 0.07, 1.0, -0.5, gas);
            let (n, lon) = (5 + usize::from(rng.chance(0.5)), rng.range(0.0, tau));
            for i in 0..n {
                let lon = lon + tau * i as f32 / n as f32;
                self.add(pole * 1.40, lon, 0.065, 1.0, -0.5, gas);
            }
        }
    }

    /// `spin` above 0 turns against the globe's own turning, as storms that
    /// last do on both halves.
    fn add(&mut self, lat: f32, lon: f32, size: f32, long: f32, spin: f32, gas: Vec4) {
        let (s, c) = lon.sin_cos();
        let at = Vec3::new(c * lat.cos(), lat.sin(), s * lat.cos());
        if self
            .storms
            .iter()
            .any(|o| o.off(at).sqrt() < 1.5 + size * long / o.size)
        {
            return;
        }
        // East: the way the globe turns, +Z towards +X about +Y.
        let east = Vec3::Y.cross(at).normalize_or(Vec3::X);
        self.storms.push(Storm {
            at,
            east,
            size,
            long,
            spin: spin * lat.signum(),
            gas,
        });
    }

    fn row(&self, p: Vec3) -> Vec4 {
        let y = row_of(p.y.clamp(-1.0, 1.0).asin());
        let i = (y as usize).min(ROWS - 2);
        self.rows[i].lerp(self.rows[i + 1], y - i as f32)
    }

    /// The height field the wind runs along the contours of.
    fn psi(&self, p: Vec3, near: &[Storm]) -> f32 {
        let row = self.row(p);
        // Eddies, longer than high.
        let q = Vec3::new(p.x, p.y * 1.7, p.z);
        let roll = noise(q * 7.0, self.seed) * 0.030
            + noise(q * 16.0, self.seed + 1) * 0.0115
            + noise(q * 34.0, self.seed + 2) * 0.0027
            + noise(q * 75.0, self.seed + 3) * 0.0008;
        let mut psi = row.x + roll * row.w;
        for s in near {
            let off = s.off(p);
            if off > 9.0 {
                continue;
            }
            // The jets part round it, and its middle is calm.
            let hold = (-0.5 * (off / 1.7).powi(2)).exp();
            psi += (self.row(s.at).x - psi) * hold;
            psi += s.spin * s.size * 0.75 * (-0.5 * off * (0.35 + 0.65 * off)).exp();
        }
        psi
    }

    fn near(&self, p: Vec3, out: &mut Vec<Storm>) {
        out.clear();
        out.extend(self.storms.iter().filter(|s| s.off(p) < 12.0));
    }

    /// The wind at `p`, radians in one turn.
    fn wind(&self, p: Vec3, near: &[Storm]) -> Vec3 {
        let a = p.any_orthonormal_vector();
        let b = p.cross(a);
        let e = 1.5e-3;
        let here = self.psi(p, near);
        let da = (self.psi((p + a * e).normalize(), near) - here) / e;
        let db = (self.psi((p + b * e).normalize(), near) - here) / e;
        b * da - a * db
    }

    /// What gas looks like at `p` before the wind takes it: belt, third
    /// colour, storm colour, height of its clouds.
    fn gas(&self, p: Vec3) -> Vec4 {
        let row = self.row(p);
        let mut gas = Vec4::new(row.y, row.z, 0.0, 0.75 - 0.5 * row.y);
        for s in &self.storms {
            let off = s.off(p);
            if off > 4.0 {
                continue;
            }
            if s.gas.z > 0.5 {
                // A great storm wears a pale collar.
                let collar = smoothstep(2.6, 1.7, off);
                gas = gas.lerp(Vec4::new(0.0, 0.0, 0.0, 0.8), collar * 0.8);
            }
            gas = gas.lerp(s.gas, smoothstep(1.25, 0.75, off));
        }
        gas
    }
}

/// The direction of a place on a cube map's face, `s` and `t` -1 to 1.
fn way(face: usize, s: f32, t: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, -t, -s),
        1 => Vec3::new(-1.0, -t, s),
        2 => Vec3::new(s, 1.0, t),
        3 => Vec3::new(s, -1.0, -t),
        4 => Vec3::new(s, -t, 1.0),
        _ => Vec3::new(-s, -t, -1.0),
    }
    .normalize()
}

/// A giant's wind and the colours its gas starts out with, for the card:
/// six faces of [`SIDE`] x [`SIDE`] texels each.
pub(crate) struct WindMap {
    /// Radians in one turn.
    pub wind: Vec<[f32; 4]>,
    /// Belt, third colour, storm colour, height.
    pub gas: Vec<[u8; 4]>,
}

impl WindMap {
    pub fn new(climate: Climate) -> Self {
        let winds = Winds::new(climate);
        let rows: Vec<Vec<([f32; 4], [u8; 4])>> = (0..6 * SIDE)
            .into_par_iter()
            .map(|row| {
                let mut near = Vec::new();
                let at = |i: usize| (i as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0;
                (0..SIDE)
                    .map(|x| {
                        let p = way(row / SIDE, at(x), at(row % SIDE));
                        winds.near(p, &mut near);
                        let gas = winds.gas(p).to_array();
                        let gas = gas.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                        (winds.wind(p, &near).extend(0.0).to_array(), gas)
                    })
                    .collect()
            })
            .collect();
        let (wind, gas) = rows.into_iter().flatten().unzip();
        Self { wind, gas }
    }
}
