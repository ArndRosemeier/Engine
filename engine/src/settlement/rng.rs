//! Seeded randomness and noise for settlement planning, bit for bit the same
//! as AssetGenerator's `@futuremagic/core` (`Rng` is sfc32, `hash32` is
//! lowbias32, `Noise` is its simplex), so a town seed plans the same town in
//! Rust as in TypeScript wherever the geometry library agrees.

/// 32-bit integer hash (lowbias32 by Chris Wellons).
pub fn hash32(x: u32) -> u32 {
    let mut x = x;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Combines two hashes.
pub fn hash_combine(a: u32, b: u32) -> u32 {
    hash32(a ^ b.wrapping_add(0x9e37_79b9).wrapping_mul(0x85eb_ca6b))
}

/// Hash of an integer cell under a seed.
pub fn hash2i(seed: u32, x: i32, y: i32) -> u32 {
    hash32(
        seed ^ hash32(
            (x as u32).wrapping_mul(0x27d4_eb2d) ^ hash32((y as u32).wrapping_mul(0x1656_67b1)),
        ),
    )
}

/// A hash as a float in [0, 1).
pub fn hash_to_float(h: u32) -> f64 {
    (h >> 8) as f64 / 16_777_216.0
}

/// [`hash2i`] as a float in [0, 1).
pub fn hash2f(seed: u32, x: i32, y: i32) -> f64 {
    hash_to_float(hash2i(seed, x, y))
}

/// Stable string hash (FNV-1a over UTF-16 code units, then avalanche).
pub fn hash_string(s: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for c in s.encode_utf16() {
        h ^= c as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    hash32(h)
}

/// One part of a derived seed: a name or a number.
#[derive(Clone, Copy, Debug)]
pub enum Part<'a> {
    /// A name.
    S(&'a str),
    /// A number (truncated to 32 bits, as JavaScript's `| 0`).
    N(i64),
}

impl<'a> From<&'a str> for Part<'a> {
    fn from(s: &'a str) -> Self {
        Part::S(s)
    }
}
impl From<i32> for Part<'_> {
    fn from(n: i32) -> Self {
        Part::N(n as i64)
    }
}
impl From<usize> for Part<'_> {
    fn from(n: usize) -> Self {
        Part::N(n as i64)
    }
}
impl From<u32> for Part<'_> {
    fn from(n: u32) -> Self {
        Part::N(n as i64)
    }
}

/// A sub-seed for a named subsystem: `derive_seed(world, &["flora".into(), 3.into()])`.
pub fn derive_seed(seed: u32, parts: &[Part]) -> u32 {
    let mut h = hash32(seed);
    for p in parts {
        let v = match *p {
            Part::N(n) => hash32(n as i32 as u32),
            Part::S(s) => hash_string(s),
        };
        h = hash_combine(h, v);
    }
    h
}

/// sfc32: small, fast, good. `fork` gives independent streams.
#[derive(Clone, Debug)]
pub struct Rng {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    /// The seed it started from.
    pub seed: u32,
}

impl Rng {
    /// A generator from a seed.
    pub fn new(seed: u32) -> Self {
        let mut r = Rng {
            a: 0x9e37_79b9,
            b: 0x243f_6a88,
            c: 0xb7e1_5162,
            d: seed,
            seed,
        };
        for _ in 0..12 {
            r.next_u32();
        }
        r
    }
    /// The next 32 bits.
    pub fn next_u32(&mut self) -> u32 {
        let t = self.a.wrapping_add(self.b).wrapping_add(self.d);
        self.d = self.d.wrapping_add(1);
        self.a = self.b ^ (self.b >> 9);
        self.b = self.c.wrapping_add(self.c << 3);
        self.c = self.c.rotate_left(21);
        self.c = self.c.wrapping_add(t);
        t
    }
    /// [0, 1).
    pub fn float(&mut self) -> f64 {
        self.next_u32() as f64 / 4_294_967_296.0
    }
    /// [min, max).
    pub fn range(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.float()
    }
    /// An integer in [min, max].
    pub fn int(&mut self, min: i64, max: i64) -> i64 {
        min + (self.float() * (max - min + 1) as f64).floor() as i64
    }
    /// True with probability `p`.
    pub fn chance(&mut self, p: f64) -> bool {
        self.float() < p
    }
    /// -1 or 1.
    pub fn sign(&mut self) -> f64 {
        if self.float() < 0.5 {
            -1.0
        } else {
            1.0
        }
    }
    /// An index into a list of `n` (n > 0).
    pub fn index(&mut self, n: usize) -> usize {
        ((self.float() * n as f64).floor() as usize).min(n.saturating_sub(1))
    }
    /// One element.
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.index(items.len())]
    }
    /// An index chosen by weight.
    pub fn weighted_index(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().map(|w| w.max(0.0)).sum();
        let mut r = self.float() * total;
        for (i, w) in weights.iter().enumerate() {
            r -= w.max(0.0);
            if r <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }
    /// Shuffles in place (Fisher-Yates from the end).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.float() * (i + 1) as f64).floor() as usize;
            items.swap(i, j);
        }
    }
    /// An independent stream for a named part.
    pub fn fork(&self, parts: &[Part]) -> Rng {
        Rng::new(derive_seed(self.seed, parts))
    }
}

const F2: f64 = 0.366_025_403_784_438_6; // 0.5 * (sqrt(3) - 1)
const G2: f64 = 0.211_324_865_405_187_13; // (3 - sqrt(3)) / 6

/// Seeded simplex noise (2D), as `@futuremagic/core`'s `Noise`.
#[derive(Clone, Debug)]
pub struct Noise {
    perm: [u8; 512],
    perm12: [u8; 512],
    grad: [f64; 24],
}

impl Noise {
    /// Noise for a seed.
    pub fn new(seed: u32) -> Self {
        let mut rng = Rng::new(seed);
        let mut p = [0u8; 256];
        for (i, v) in p.iter_mut().enumerate() {
            *v = i as u8;
        }
        for i in (1..256).rev() {
            let j = (rng.float() * (i + 1) as f64).floor() as usize;
            p.swap(i, j);
        }
        let mut perm = [0u8; 512];
        let mut perm12 = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
            perm12[i] = perm[i] % 12;
        }
        let mut grad = [0.0; 24];
        for i in 0..12 {
            let a = (i as f64 / 12.0) * std::f64::consts::PI * 2.0 + 0.13;
            // Float32Array in the original.
            grad[i * 2] = a.cos() as f32 as f64;
            grad[i * 2 + 1] = a.sin() as f32 as f64;
        }
        Noise { perm, perm12, grad }
    }
    /// Simplex 2D, about [-1, 1].
    pub fn n2(&self, xin: f64, yin: f64) -> f64 {
        let (perm, p12, g2) = (&self.perm, &self.perm12, &self.grad);
        let s = (xin + yin) * F2;
        let i = (xin + s).floor();
        let j = (yin + s).floor();
        let t = (i + j) * G2;
        let x0 = xin - (i - t);
        let y0 = yin - (j - t);
        let (i1, j1) = if x0 > y0 { (1usize, 0usize) } else { (0, 1) };
        let x1 = x0 - i1 as f64 + G2;
        let y1 = y0 - j1 as f64 + G2;
        let x2 = x0 - 1.0 + 2.0 * G2;
        let y2 = y0 - 1.0 + 2.0 * G2;
        let ii = (i as i64 & 255) as usize;
        let jj = (j as i64 & 255) as usize;
        let mut n = 0.0;
        let mut corner = |x: f64, y: f64, gi: u8| {
            let tt = 0.5 - x * x - y * y;
            if tt > 0.0 {
                let g = gi as usize * 2;
                let t2 = tt * tt;
                n += t2 * t2 * (g2[g] * x + g2[g + 1] * y);
            }
        };
        corner(x0, y0, p12[ii + perm[jj] as usize]);
        corner(x1, y1, p12[ii + i1 + perm[jj + j1] as usize]);
        corner(x2, y2, p12[ii + 1 + perm[jj + 1] as usize]);
        99.2 * n
    }
    /// Fractal sum of [`Noise::n2`] (lacunarity 2, gain 0.5).
    pub fn fbm2(&self, x: f64, y: f64, octaves: u32) -> f64 {
        let (mut sum, mut amp, mut norm, mut f) = (0.0, 1.0, 0.0, 1.0);
        for o in 0..octaves {
            sum += amp * self.n2(x * f + o as f64 * 17.31, y * f - o as f64 * 9.17);
            norm += amp;
            amp *= 0.5;
            f *= 2.0;
        }
        sum / norm
    }
}

/// The shortest signed turn from angle `a` to `b` (radians).
pub fn angle_diff(a: f64, b: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let mut d = (b - a) % tau;
    if d > std::f64::consts::PI {
        d -= tau;
    }
    if d < -std::f64::consts::PI {
        d += tau;
    }
    d
}

/// The height to set a footprint's base at: the lowest ground over a box
/// `hx` × `hz` turned by `yaw`, less `sink`.
pub fn seat_height(
    ground: &dyn Fn(f64, f64) -> f64,
    x: f64,
    z: f64,
    hx: f64,
    hz: f64,
    yaw: f64,
    sink: f64,
) -> f64 {
    let (c, s) = (yaw.cos(), yaw.sin());
    let nx = hx.ceil().max(1.0) as i32;
    let nz = hz.ceil().max(1.0) as i32;
    let mut low = f64::INFINITY;
    for i in -nx..=nx {
        for j in -nz..=nz {
            let a = (i as f64 / nx as f64) * hx;
            let b = (j as f64 / nz as f64) * hz;
            low = low.min(ground(x + a * c + b * s, z - a * s + b * c));
        }
    }
    low - sink
}

#[cfg(test)]
mod tests {
    use super::*;

    const TS_HASH32_12345: u32 = 2_435_775_735;
    const TS_DERIVE_7_TOWN: u32 = 1_034_165_794;
    const TS_RNG_FIRST3: [u32; 3] = [3_275_930_774, 1_018_123_872, 861_000_238];
    const TS_NOISE_99: f64 = 0.830_369_934_101_670_9;

    // Values printed by @futuremagic/core (AssetGenerator) for the same calls.
    #[test]
    fn matches_typescript_core() {
        assert_eq!(hash32(12345), TS_HASH32_12345);
        assert_eq!(derive_seed(7, &["town".into()]), TS_DERIVE_7_TOWN);
        let mut r = Rng::new(TS_DERIVE_7_TOWN);
        let got: Vec<u32> = (0..3).map(|_| r.next_u32()).collect();
        assert_eq!(got, TS_RNG_FIRST3.to_vec());
        let n = Noise::new(99);
        assert!((n.n2(1.3, -2.7) - TS_NOISE_99).abs() < 1e-12);
    }
}
