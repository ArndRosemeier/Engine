//! Noise over a whole planet: lattice noise whose cells are counted in whole
//! numbers, so it is as fine a metre from the pole of a full-size planet as
//! at the middle of a map.

use crate::rng::lowbias32;
use glam::{DVec3, Vec3};

/// The cell `p` lies in and how far into it. (`floor` is a call into the C
/// library on processors without SSE 4.1, and took half of all the time.)
fn cell(p: DVec3) -> ([u32; 3], Vec3) {
    let low = p.to_array().map(|c| {
        let i = c as i64;
        i - i64::from((i as f64) > c)
    });
    let f = p - DVec3::new(low[0] as f64, low[1] as f64, low[2] as f64);
    (low.map(|i| i as u32), f.as_vec3())
}

/// The value (about -1..1) and its slope per unit of `p`.
pub(crate) fn noise_d(p: DVec3, seed: u32) -> (f32, Vec3) {
    let ([x, y, z], f) = cell(p);
    let hz = [lowbias32(z ^ seed), lowbias32(z.wrapping_add(1) ^ seed)];
    let hy = [y, y.wrapping_add(1)].map(|y| y.wrapping_mul(0x9E37_79B1));
    let hx = [x, x.wrapping_add(1)].map(|x| x.wrapping_mul(0x85EB_CA77));
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let dw = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    // Each corner: its slope, and that slope's height here.
    let corner = |i: usize, j: usize, k: usize| {
        let h = lowbias32(hz[k] ^ hy[j] ^ hx[i].rotate_left(13));
        let part = |s: u32| ((h >> s) & 1023) as f32 * (2.0 / 1023.0) - 1.0;
        let g = Vec3::new(part(0), part(10), part(20));
        (g, g.dot(f - Vec3::new(i as f32, j as f32, k as f32)))
    };
    let mix = |a: (Vec3, f32), b: (Vec3, f32), t: f32| (a.0.lerp(b.0, t), a.1 + (b.1 - a.1) * t);
    let c = |j, k| (corner(0, j, k), corner(1, j, k));
    let (c00, c10, c01, c11) = (c(0, 0), c(1, 0), c(0, 1), c(1, 1));
    let along_x = |c: ((Vec3, f32), (Vec3, f32))| (mix(c.0, c.1, w.x), c.1 .1 - c.0 .1);
    let (a, ax) = along_x(c00);
    let (b, bx) = along_x(c10);
    let (d, dx) = along_x(c01);
    let (e, ex) = along_x(c11);
    let low = mix(a, b, w.y);
    let high = mix(d, e, w.y);
    let all = mix(low, high, w.z);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let slope = all.0
        + dw * Vec3::new(
            lerp(lerp(ax, bx, w.y), lerp(dx, ex, w.y), w.z),
            lerp(b.1 - a.1, e.1 - d.1, w.z),
            high.1 - low.1,
        );
    // The slopes reach 1 along each axis: this brings the sum to about 1.
    (all.1 * 1.35, slope * 1.35)
}

/// [`noise_d`] without the slope: what most octaves need, in less than half
/// the time.
pub(crate) fn noise(p: DVec3, seed: u32) -> f32 {
    let ([x, y, z], f) = cell(p);
    let hz = [lowbias32(z ^ seed), lowbias32(z.wrapping_add(1) ^ seed)];
    let hy = [y, y.wrapping_add(1)].map(|y| y.wrapping_mul(0x9E37_79B1));
    let hx = [x, x.wrapping_add(1)].map(|x| x.wrapping_mul(0x85EB_CA77).rotate_left(13));
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let mut h: [u32; 8] = std::array::from_fn(|i| hz[i >> 2] ^ hy[i >> 1 & 1] ^ hx[i & 1]);
    for h in &mut h {
        *h = lowbias32(*h);
    }
    let mut v = [0.0f32; 8];
    for i in 0..8 {
        let part = |s: u32| ((h[i] >> s) & 1023) as i32 as f32 * (2.0 / 1023.0) - 1.0;
        v[i] = part(0) * (f.x - (i & 1) as f32)
            + part(10) * (f.y - (i >> 1 & 1) as f32)
            + part(20) * (f.z - (i >> 2) as f32);
    }
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x = [0, 2, 4, 6].map(|i| mix(v[i], v[i + 1], w.x));
    mix(mix(x[0], x[1], w.y), mix(x[2], x[3], w.y), w.z) * 1.35
}

/// Stripes across `along`, one per unit, whose lines wander and fork from one
/// cell to the next: the cosine and sine of where `p` lies in them.
pub(crate) fn stripes(p: DVec3, along: Vec3, seed: u32) -> (f32, f32) {
    let ([x, y, z], f) = cell(p);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let (mut cos, mut sin) = (0.0, 0.0);
    for i in 0..8u32 {
        let [dx, dy, dz] = [i & 1, i >> 1 & 1, i >> 2];
        let h = lowbias32(
            lowbias32(z.wrapping_add(dz) ^ seed)
                ^ y.wrapping_add(dy).wrapping_mul(0x9E37_79B1)
                ^ x.wrapping_add(dx).wrapping_mul(0x85EB_CA77).rotate_left(13),
        );
        let part = |s: u32| ((h >> s) & 1023) as f32 / 1023.0;
        let at = Vec3::new(dx as f32, dy as f32, dz as f32);
        let share = (Vec3::ONE - at + (at * 2.0 - 1.0) * w).to_array();
        let share = share[0] * share[1] * share[2];
        let from = f - at - (Vec3::new(part(0), part(10), part(20)) - 0.5) * 0.9;
        let (s, c) = (from.dot(along) * std::f32::consts::TAU).sin_cos();
        cos += c * share;
        sin += s * share;
    }
    // Where lines of two cells meet they cancel: pull them back to full.
    let size = (cos * cos + sin * sin).sqrt().max(0.3);
    (cos / size, sin / size)
}

/// How much of an octave `wave` metres long a grid of `finest` metres shows:
/// it fades out, so a height never jumps between two fineness levels.
pub(crate) fn seen(wave: f64, finest: f32) -> f32 {
    if finest <= 0.0 {
        return 1.0;
    }
    crate::ease::smoothstep(1.6, 3.2, (wave / f64::from(finest)) as f32)
}

/// Octaves of noise from `wave` metres long down to what `finest` shows, at
/// most `octaves`, each `gain` times as strong as the one before: about -1..1.
pub fn fbm(p: DVec3, seed: u32, wave: f64, octaves: u32, gain: f32, finest: f32) -> f32 {
    let (mut sum, mut amp, mut wave, mut total) = (0.0, 1.0, wave, 0.0);
    for i in 0..octaves {
        let share = seen(wave, finest);
        if share > 0.0 {
            sum += amp * share * noise(p / wave, seed.wrapping_add(i * 7919));
        }
        total += amp;
        amp *= gain;
        wave /= 2.03;
    }
    sum * 1.6 / total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slope_is_the_noises_own_far_from_the_middle_too() {
        for at in [DVec3::new(0.3, 0.7, -0.2), DVec3::new(6.3e6, -2.1e6, 4.4e5)] {
            for k in 0..20 {
                let p = at + DVec3::new(0.37, 0.61, 0.83) * f64::from(k);
                let (v, g) = noise_d(p, 5);
                assert!(v.abs() <= 1.5, "{v}");
                assert!((noise(p, 5) - v).abs() < 1e-5);
                let step = 1.0 / 256.0;
                for (axis, slope) in DVec3::AXES.into_iter().zip(g.to_array()) {
                    let d = noise_d(p + axis * step, 5).0 - noise_d(p - axis * step, 5).0;
                    assert!(
                        (d / (2.0 * step as f32) - slope).abs() < 0.02,
                        "{d} {slope}"
                    );
                }
            }
        }
    }
}
