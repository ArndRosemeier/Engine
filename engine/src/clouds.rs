//! Volumetric clouds: real cumulus with depth, lit by the sun and the sky.
//!
//! [`VolumetricClouds`], set with
//! [`crate::world::World::set_volumetric_clouds`], replaces the physical
//! sky's flat cloud layer with clouds marched through a shell of the
//! atmosphere (the way Unreal's and Horizon Zero Dawn's clouds work):
//! a tiling 3D noise (Perlin-Worley for the billows, Worley for the eroded
//! edges) shaped into cumulus by height, covered as much as the weather's
//! `cover` says, lit by the sun through the cloud above each point
//! (Beer's law, the "powder" darkening of thin edges, a forward and a back
//! scattering lobe and a few octaves of multiple scattering) and by the
//! sky's light from above. With [`crate::atmosphere::Atmosphere`] on, the
//! sun and sky light come from the air, and far clouds fade into it.
//!
//! Coverage, density, storm darkness and drift come from the physical
//! sky's [`crate::sky::SkyWeather`] as for the flat clouds.
//!
//! The clouds also shade the land: a map of how much sunlight gets through
//! the shell, made each frame from the same shapes the sky draws, dims the
//! sun wherever a cloud stands between it and the ground. Cloud shadows
//! drift over the hills, the sun's light and its shadows go soft and faint
//! under thin cloud, and the hazy air lies dark in a cloud's shadow, so
//! rays fan out from the gaps. [`VolumetricClouds::shadows`] sets how
//! strongly (1 by default, 0 for none).

use crate::error::{EngineError, EngineResult};

/// The cloud shell and its look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricClouds {
    /// Height of the cloud bases above y = 0, metres.
    pub bottom_m: f32,
    /// How deep the shell is, metres: cumulus tops reach up to it.
    pub thickness_m: f32,
    /// Size of one cloud, about: the noise's period is eight of them.
    pub size_m: f32,
    /// How much the small noise eats the edges into wisps, 0..1.
    pub detail: f32,
    /// Steps along a view ray (more is smoother and slower; 16 to 64).
    pub steps: u32,
    /// Wind, metres per second along +X and +Z.
    pub wind: [f32; 2],
    /// How strongly the clouds shade the land, 0..1: 1 takes the sun as
    /// the cloud between it and the ground does, 0 casts no cloud shadows.
    pub shadows: f32,
}

impl Default for VolumetricClouds {
    fn default() -> Self {
        Self::cumulus()
    }
}

impl VolumetricClouds {
    /// Fair-weather cumulus: flat bases at 1.5 km, towers up to 1.6 km
    /// deep, each a kilometre or so across.
    pub fn cumulus() -> Self {
        Self {
            bottom_m: 1500.0,
            thickness_m: 1600.0,
            size_m: 1200.0,
            detail: 0.45,
            steps: 40,
            wind: [6.0, 2.0],
            shadows: 1.0,
        }
    }

    pub fn bottom(mut self, metres: f32) -> Self {
        self.bottom_m = metres;
        self
    }

    pub fn thickness(mut self, metres: f32) -> Self {
        self.thickness_m = metres;
        self
    }

    pub fn size(mut self, metres: f32) -> Self {
        self.size_m = metres;
        self
    }

    pub fn detail(mut self, detail: f32) -> Self {
        self.detail = detail;
        self
    }

    pub fn steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    pub fn wind(mut self, x: f32, z: f32) -> Self {
        self.wind = [x, z];
        self
    }

    /// How strongly the clouds shade the land, 0..1 (see the field).
    pub fn shadows(mut self, strength: f32) -> Self {
        self.shadows = strength;
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        let all = [
            self.bottom_m,
            self.thickness_m,
            self.size_m,
            self.detail,
            self.wind[0],
            self.wind[1],
            self.shadows,
        ];
        if all.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidValue(
                "volumetric clouds: every value must be a finite number".into(),
            ));
        }
        if self.bottom_m < 0.0 || self.thickness_m < 50.0 || self.size_m < 50.0 {
            return Err(EngineError::InvalidValue(format!(
                "volumetric clouds: bottom {} m must be 0 or more, thickness {} m and size {} m at least 50",
                self.bottom_m, self.thickness_m, self.size_m
            )));
        }
        if !(0.0..=1.0).contains(&self.detail) {
            return Err(EngineError::InvalidValue(format!(
                "volumetric clouds: detail {} must be within 0..1",
                self.detail
            )));
        }
        if !(0.0..=1.0).contains(&self.shadows) {
            return Err(EngineError::InvalidValue(format!(
                "volumetric clouds: shadows {} must be within 0..1",
                self.shadows
            )));
        }
        if !(4..=256).contains(&self.steps) {
            return Err(EngineError::InvalidValue(format!(
                "volumetric clouds: steps {} must be within 4..256",
                self.steps
            )));
        }
        Ok(())
    }
}

/// Side of the tiling cloud noise volume, in texels.
pub const NOISE_SIZE: usize = 64;

fn hash3(x: i32, y: i32, z: i32, salt: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ salt.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    h
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Tiling gradient noise with `period` cells per side, -1..1 roughly.
fn perlin(p: [f32; 3], period: i32, salt: u32) -> f32 {
    let i = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f = [p[0] - i[0], p[1] - i[1], p[2] - i[2]];
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let u = [fade(f[0]), fade(f[1]), fade(f[2])];
    let mut corners = [0.0_f32; 8];
    for (k, c) in corners.iter_mut().enumerate() {
        let o = [(k & 1) as i32, ((k >> 1) & 1) as i32, ((k >> 2) & 1) as i32];
        let cx = (i[0] as i32 + o[0]).rem_euclid(period);
        let cy = (i[1] as i32 + o[1]).rem_euclid(period);
        let cz = (i[2] as i32 + o[2]).rem_euclid(period);
        let h = hash3(cx, cy, cz, salt);
        let g = [
            unit(h) * 2.0 - 1.0,
            unit(h.rotate_left(11)) * 2.0 - 1.0,
            unit(h.rotate_left(22)) * 2.0 - 1.0,
        ];
        let d = [f[0] - o[0] as f32, f[1] - o[1] as f32, f[2] - o[2] as f32];
        *c = g[0] * d[0] + g[1] * d[1] + g[2] * d[2];
    }
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(corners[0], corners[1], u[0]);
    let x10 = lerp(corners[2], corners[3], u[0]);
    let x01 = lerp(corners[4], corners[5], u[0]);
    let x11 = lerp(corners[6], corners[7], u[0]);
    lerp(lerp(x00, x10, u[1]), lerp(x01, x11, u[1]), u[2]) * 1.6
}

/// Tiling Worley noise: 1 at a feature point, 0 a cell away.
fn worley(p: [f32; 3], period: i32, salt: u32) -> f32 {
    let i = [
        p[0].floor() as i32,
        p[1].floor() as i32,
        p[2].floor() as i32,
    ];
    let mut best = 9.0_f32;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let c = [i[0] + dx, i[1] + dy, i[2] + dz];
                let h = hash3(
                    c[0].rem_euclid(period),
                    c[1].rem_euclid(period),
                    c[2].rem_euclid(period),
                    salt,
                );
                let fp = [
                    c[0] as f32 + unit(h),
                    c[1] as f32 + unit(h.rotate_left(11)),
                    c[2] as f32 + unit(h.rotate_left(22)),
                ];
                let d = (fp[0] - p[0]).powi(2) + (fp[1] - p[1]).powi(2) + (fp[2] - p[2]).powi(2);
                best = best.min(d);
            }
        }
    }
    1.0 - best.sqrt().min(1.0)
}

fn remap(v: f32, lo: f32, hi: f32, a: f32, b: f32) -> f32 {
    a + (v - lo) / (hi - lo) * (b - a)
}

/// The cloud noise volume, [`NOISE_SIZE`] cubed, RGBA8: r the billowing
/// base shape (Perlin-Worley), g, b, a Worley at rising frequencies for the
/// eroded edges. Tiles in every direction.
pub fn cloud_noise() -> Vec<u8> {
    let n = NOISE_SIZE;
    let mut raw = vec![0.0_f32; n * n * n * 4];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let q = [
                    (x as f32 + 0.5) / n as f32,
                    (y as f32 + 0.5) / n as f32,
                    (z as f32 + 0.5) / n as f32,
                ];
                let at = |freq: i32| [q[0] * freq as f32, q[1] * freq as f32, q[2] * freq as f32];
                // Perlin fbm, 3 octaves, period 4 cells at the base.
                let mut pf = 0.0;
                let mut amp = 1.0;
                let mut norm = 0.0;
                for o in 0..3 {
                    let f = 4 << o;
                    pf += perlin(at(f), f, 11 + o as u32) * amp;
                    norm += amp;
                    amp *= 0.5;
                }
                let pf = (pf / norm * 0.5 + 0.5).clamp(0.0, 1.0);
                let w = |f: i32, salt: u32| {
                    worley(at(f), f, salt) * 0.625
                        + worley(at(f * 2), f * 2, salt + 1) * 0.25
                        + worley(at(f * 4), f * 4, salt + 2) * 0.125
                };
                let w_low = w(4, 31);
                // Perlin-Worley: the Perlin billows, dented by the cells.
                let base = remap(pf, w_low - 1.0, 1.0, 0.0, 1.0).clamp(0.0, 1.0);
                let i = ((z * n + y) * n + x) * 4;
                raw[i] = base;
                raw[i + 1] = w(8, 41);
                raw[i + 2] = w(16, 51);
                raw[i + 3] = w(32, 61);
            }
        }
    }
    // Stretch each channel so its 1st..99th percentiles span 0..1: the
    // shader's coverage thresholds then mean the same for every channel.
    let mut out = vec![0u8; raw.len()];
    for c in 0..4 {
        let mut v: Vec<f32> = raw.iter().skip(c).step_by(4).copied().collect();
        v.sort_by(f32::total_cmp);
        let lo = v[v.len() / 100];
        let hi = v[v.len() * 99 / 100].max(lo + 1e-4);
        for (o, r) in out
            .iter_mut()
            .skip(c)
            .step_by(4)
            .zip(raw.iter().skip(c).step_by(4))
        {
            *o = (((r - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_clouds_are_refused() {
        assert!(VolumetricClouds::cumulus().validate().is_ok());
        assert!(VolumetricClouds::cumulus()
            .thickness(10.0)
            .validate()
            .is_err());
        assert!(VolumetricClouds::cumulus().detail(2.0).validate().is_err());
        assert!(VolumetricClouds::cumulus().steps(1).validate().is_err());
        assert!(VolumetricClouds::cumulus().shadows(1.5).validate().is_err());
        assert!(VolumetricClouds::cumulus().shadows(0.0).validate().is_ok());
    }

    #[test]
    #[ignore = "full"]
    fn the_noise_tiles_and_varies() {
        let v = cloud_noise();
        let n = NOISE_SIZE;
        let at = |x: usize, y: usize, z: usize, c: usize| v[((z * n + y) * n + x) * 4 + c] as f32;
        // Across the seam the noise steps no more than inside.
        let mut seam = 0.0;
        let mut inner = 0.0;
        for y in 0..n {
            for z in 0..n {
                seam += (at(n - 1, y, z, 0) - at(0, y, z, 0)).abs();
                inner += (at(n / 2, y, z, 0) - at(n / 2 + 1, y, z, 0)).abs();
            }
        }
        assert!(seam < inner * 1.5, "seam {seam} inner {inner}");
        let mean: f32 = (0..n * n * n).map(|i| v[i * 4] as f32).sum::<f32>() / (n * n * n) as f32;
        let var: f32 = (0..n * n * n)
            .map(|i| (v[i * 4] as f32 - mean).powi(2))
            .sum::<f32>()
            / (n * n * n) as f32;
        assert!(var.sqrt() > 20.0, "base shape varies: sd {}", var.sqrt());
    }
}
