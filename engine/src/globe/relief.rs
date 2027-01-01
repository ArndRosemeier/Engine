//! Shapes of ground for a planet's own rule ([`super::GlobeGenerator`]):
//! noise, ranges cut by valleys, slopes cut by gullies. All of them take a
//! place in metres from the planet's middle and hold from the whole planet
//! down to a metre.

pub use super::noise::fbm;
use super::noise::{noise_d, seen, stripes};
use crate::ease::smoothstep;
use glam::{DVec3, Vec3};

/// The widest gullies, metres from one to the next.
const GULLY_M: f64 = 5_200.0;

/// Massifs cut by valleys, about 0 to 1, and how that rises
/// per metre. Times a height in metres it is a mountain range. `p` is the
/// place in metres from the planet's middle; what is smaller than `finest`
/// metres is left out. Each finer octave is weaker where the ground is already
/// steep: rough crests over smooth, wide valley floors.
pub fn massif(p: DVec3, seed: u32, finest: f32) -> (f32, Vec3) {
    let (mut sum, mut amp, mut wave) = (0.0, 0.50, 30_000.0);
    let (mut slope, mut rise) = (Vec3::ZERO, Vec3::ZERO);
    // Crests run crooked.
    let bend = |salt| f64::from(fbm(p, seed.wrapping_add(salt), 9_000.0, 3, 0.5, finest)) * 9_000.0;
    let p = p + DVec3::new(bend(81), bend(82), bend(83)) * 0.30;
    for i in 0..16 {
        let share = seen(wave, finest);
        // The long ones are wanted from everywhere: the gullies follow
        // their slopes.
        let long = wave > GULLY_M;
        if share <= 0.0 && !long {
            break;
        }
        let (n, g) = noise_d(p / wave, seed.wrapping_add(500 + i * 131));
        // Crests are sharp, valley floors round.
        let edge = (n * n + 0.02).sqrt();
        let (v, g) = (0.50 - 1.3 * edge + n * 0.55, g * (0.55 - 1.3 * n / edge));
        slope += g * 0.45;
        let worn = 1.0 / (1.0 + slope.length_squared() * 0.5);
        sum += amp * share * v * worn;
        if long {
            rise += g * (amp * worn / wave as f32);
        }
        amp *= 0.52;
        wave /= 1.97;
    }
    (sum * 1.55 + 0.28, rise * 1.55)
}

/// What water has cut into a slope: gullies that run straight down it,
/// finer ones into their sides. `rise` is the slope in metres per metre;
/// the answer is metres to add.
pub fn gullies(p: DVec3, up: Vec3, rise: Vec3, seed: u32, finest: f32) -> f32 {
    let mut rise = rise - up * rise.dot(up);
    let (mut sum, mut wave) = (0.0, GULLY_M);
    for i in 0..6 {
        let share = seen(wave, finest);
        let steep = rise.length();
        if share <= 0.0 || steep < 1e-4 {
            break;
        }
        let along = up.cross(rise) / steep;
        let (c, s) = stripes(p / wave, along, seed.wrapping_add(900 + i * 77));
        // Flat ground is not cut.
        let deep = wave as f32 * 0.075 * smoothstep(0.05, 0.55, steep) * 0.80f32.powi(i as i32);
        sum += deep * share * (c - 0.3);
        rise -= along * (s * deep * std::f32::consts::TAU / wave as f32);
        wave /= 2.1;
    }
    sum
}
