//! Seeded randomness and small hashes, one copy for the whole engine and
//! the games on it. Every function here is the same on every machine, so a
//! seed always gives the same tree, town, swarm or sound.
//!
//! - [`SplitMix64`]: a tiny generator for streams of numbers (0..1, ranges,
//!   chances, points in a disc). [`splitmix64`] is its step on a bare `u64`.
//! - [`mix64`]: splitmix64's scrambler alone, to hash a key into a number.
//! - [`xorshift64`]: a cheaper step for state kept as a bare `u64`.
//! - [`lowbias32`], [`hash2i`], [`unit_of_u32`]: stateless hashes of
//!   integers and grid cells.
//! - [`name_hash`], [`name_hash32`], [`hash_bytes`]: a name (or any bytes) as
//!   a seed.
//!
//! Use these instead of writing a generator into a module: a copy that drifts
//! by one constant changes every seed's look without anyone noticing. Its constants anywhere
//! else stop the build (`engine_seams::SCRAMBLE`, `engine_seams::NAME_HASH`).

/// One splitmix64 step: advances `state` and returns the next number.
#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    mix64(*state)
}

/// splitmix64's finaliser: scrambles a key (say a seed xor'd with a few
/// salted ids) into well-spread bits, with no state. Same key, same bits.
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One xorshift64 step (13, 7, 17): advances `state` and returns it. The
/// state must not be 0.
#[inline]
pub fn xorshift64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// One xorshift32 step (13, 17, 5): advances `state` and returns it. The
/// state must not be 0.
#[inline]
pub fn xorshift32(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// The top 24 bits of `bits` as a number in `0..1`.
#[inline]
pub fn unit_of_u64(bits: u64) -> f32 {
    (bits >> 40) as f32 / (1u64 << 24) as f32
}

/// The top 24 bits of `bits` as a number in `0..1`.
#[inline]
pub fn unit_of_u32(bits: u32) -> f32 {
    (bits >> 8) as f32 / (1u32 << 24) as f32
}

/// A seeded stream of numbers (splitmix64). The state is public so a caller
/// can seed it however it always has: `SplitMix64(seed ^ salt)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    /// A stream that starts at `state`.
    pub fn new(state: u64) -> Self {
        Self(state)
    }

    /// The next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.0)
    }

    /// A number in `0..1`.
    #[inline]
    pub fn unit(&mut self) -> f32 {
        unit_of_u64(self.next_u64())
    }

    /// A number in `lo..hi`.
    #[inline]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// True with probability `p`.
    #[inline]
    pub fn chance(&mut self, p: f32) -> bool {
        self.unit() < p
    }

    /// A whole number in `lo..=hi`.
    #[inline]
    pub fn int(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.unit() * (hi - lo + 1) as f32) as u32
    }

    /// A point evenly spread over the unit disc, as `(x, z)`.
    pub fn disc(&mut self) -> (f32, f32) {
        let a = self.unit() * std::f32::consts::TAU;
        let r = self.unit().sqrt();
        (a.cos() * r, a.sin() * r)
    }
}

/// 32-bit integer hash (lowbias32 by Chris Wellons).
#[inline]
pub fn lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Hash of the integer cell `(x, y)` under `seed` (lowbias32 based; bit for
/// bit the same as AssetGenerator's `@futuremagic/core` `hash2i`).
#[inline]
pub fn hash2i(seed: u32, x: i32, y: i32) -> u32 {
    lowbias32(
        seed ^ lowbias32(
            (x as u32).wrapping_mul(0x27d4_eb2d) ^ lowbias32((y as u32).wrapping_mul(0x1656_67b1)),
        ),
    )
}

/// The hash of a name (FNV-1a over its bytes), to seed what belongs to the
/// thing it names. `seed` mixes in a world's or a caller's own; 0 is none.
#[inline]
pub fn name_hash(seed: u64, name: &str) -> u64 {
    hash_bytes(seed, name.bytes())
}

/// [`name_hash`] of any bytes, a file's say.
#[inline]
pub fn hash_bytes(seed: u64, bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes
        .into_iter()
        .fold(seed ^ 0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// [`name_hash`] in 32 bits (its own numbers, not a half of the 64).
#[inline]
pub fn name_hash32(seed: u32, name: &str) -> u32 {
    name.bytes().fold(seed ^ 0x811c_9dc5, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    })
}

pub use crate::ease::smoothstep;

#[cfg(test)]
mod tests {
    use super::*;

    /// The shared generator keeps the exact numbers of the copies it replaced
    /// (seeds would otherwise change every look made from them).
    #[test]
    fn splitmix64_keeps_its_reference_numbers() {
        let mut s = SplitMix64(0);
        assert_eq!(s.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(s.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        let mut x = 1u64;
        assert_eq!(xorshift64(&mut x), 0x0000_0000_4082_2041);
        assert_eq!(lowbias32(1), 0x6889_90C0);
        // FNV-1a's published numbers.
        assert_eq!(name_hash(0, ""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(name_hash(0, "foobar"), 0x8594_4171_f739_67e8);
        assert_eq!(name_hash32(0, "foobar"), 0xbf9c_f968);
        let u = SplitMix64(7).unit();
        assert!((0.0..1.0).contains(&u));
    }
}
