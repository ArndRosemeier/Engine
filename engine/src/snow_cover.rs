//! Snow lying on everything under the open sky: trees, rocks, roofs, walls'
//! tops and props, without a snowy copy of any model.
//!
//! [`SnowCover`] says how much snow lies where, as a small square map over
//! the land ([`SnowCover::around`] fills one from a rule). The scene shaders
//! lay it on whatever looks up, in drifts, and leave what stands under a
//! roof bare (the same view from above that keeps rain out). Set it with
//! [`crate::world::World::set_snow_cover`].

use crate::error::{EngineError, EngineResult};
use glam::Vec3;

/// Points along one side of the map.
pub const SNOW_POINTS: usize = 8;

/// How much snow lies over a square of the land, 0 bare to 1 deep, at
/// [`SNOW_POINTS`] by [`SNOW_POINTS`] points a cell apart (rows along +X,
/// the rows following each other along +Z). Between the points it blends;
/// outside the square the nearest edge goes on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnowCover {
    corner: [f32; 2],
    cell_m: f32,
    amount: [[u8; SNOW_POINTS]; SNOW_POINTS],
}

impl SnowCover {
    /// The same snow everywhere.
    pub fn even(amount: f32) -> EngineResult<Self> {
        Self::around(Vec3::ZERO, 1000.0, |_, _| amount)
    }

    /// The map round `eye`, its points `cell_m` apart, with `amount(x, z)`
    /// (0..=1) asked at each. The points lie on a fixed grid over the land,
    /// so a map made anew further on says the same where the two overlap:
    /// make one when [`SnowCover::reaches`] says the eye has left the middle.
    pub fn around(eye: Vec3, cell_m: f32, amount: impl Fn(f32, f32) -> f32) -> EngineResult<Self> {
        if !(cell_m.is_finite() && cell_m > 0.0 && eye.is_finite()) {
            return Err(EngineError::InvalidValue(format!(
                "a snow map needs a finite place and a cell above 0 m, got {eye} and {cell_m}"
            )));
        }
        let half = (SNOW_POINTS / 2 - 1) as f32;
        let corner = [eye.x, eye.z].map(|v| ((v / cell_m).floor() - half) * cell_m);
        let mut map = Self {
            corner,
            cell_m,
            amount: [[0; SNOW_POINTS]; SNOW_POINTS],
        };
        for (j, row) in map.amount.iter_mut().enumerate() {
            for (i, a) in row.iter_mut().enumerate() {
                let (x, z) = (corner[0] + i as f32 * cell_m, corner[1] + j as f32 * cell_m);
                let v = amount(x, z);
                if !(0.0..=1.0).contains(&v) {
                    return Err(EngineError::InvalidValue(format!(
                        "snow {v} at ({x}, {z}) must be within 0..=1"
                    )));
                }
                *a = (v * 255.0).round() as u8;
            }
        }
        Ok(map)
    }

    /// Whether `eye` is still in the middle cell the map was made round.
    pub fn reaches(&self, eye: Vec3) -> bool {
        let half = (SNOW_POINTS / 2 - 1) as f32;
        [eye.x, eye.z]
            .iter()
            .zip(self.corner)
            .all(|(v, c)| (v / self.cell_m).floor() == (c / self.cell_m).round() + half)
    }

    /// How much snow lies at a point, 0..=1 (as the shaders read it).
    pub fn at(&self, x: f32, z: f32) -> f32 {
        let last = (SNOW_POINTS - 1) as f32;
        let g = [x, z]
            .iter()
            .zip(self.corner)
            .map(|(v, c)| ((v - c) / self.cell_m).clamp(0.0, last))
            .collect::<Vec<_>>();
        let (i, j) = (
            (g[0] as usize).min(SNOW_POINTS - 2),
            (g[1] as usize).min(SNOW_POINTS - 2),
        );
        let (fx, fz) = (g[0] - i as f32, g[1] - j as f32);
        let a = |i: usize, j: usize| f32::from(self.amount[j][i]) / 255.0;
        let row = |j: usize| a(i, j) + (a(i + 1, j) - a(i, j)) * fx;
        row(j) + (row(j + 1) - row(j)) * fz
    }

    /// Whether no snow lies anywhere on it.
    pub fn is_bare(&self) -> bool {
        self.amount.iter().flatten().all(|&a| a == 0)
    }

    /// The map as the scene uniforms hold it: corner, points per metre and
    /// 1 while it is on; then four points to a word.
    pub(crate) fn uniform(self) -> ([f32; 4], [[u32; 4]; 4]) {
        let mut words = [[0; 4]; 4];
        for (k, four) in self.amount.as_flattened().chunks_exact(4).enumerate() {
            words[k / 4][k % 4] = u32::from_le_bytes([four[0], four[1], four[2], four[3]]);
        }
        (
            [self.corner[0], self.corner[1], 1.0 / self.cell_m, 1.0],
            words,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snow_maps_agree_where_they_overlap_and_refuse_nonsense() {
        let rule = |x: f32, z: f32| ((x + z) / 4000.0).clamp(0.0, 1.0);
        let here = Vec3::new(700.0, 0.0, 900.0);
        let there = here + Vec3::X * 256.0;
        let a = SnowCover::around(here, 256.0, rule).unwrap();
        let b = SnowCover::around(there, 256.0, rule).unwrap();
        assert!(a.reaches(here) && !a.reaches(there) && b.reaches(there));
        for k in 0..40 {
            let (x, z) = (300.0 + k as f32 * 23.0, 1300.0 - k as f32 * 17.0);
            assert!((a.at(x, z) - b.at(x, z)).abs() < 1e-4, "seam at ({x}, {z})");
            assert!((a.at(x, z) - rule(x, z)).abs() < 0.01);
        }
        let (place, words) = a.uniform();
        assert_eq!(place[2], 1.0 / 256.0);
        // The second word's third byte: point 6 of the first row.
        assert_eq!((words[0][1] >> 16) as u8, a.amount[0][6]);
        assert!(SnowCover::even(0.0).unwrap().is_bare() && !a.is_bare());
        assert!(SnowCover::even(1.2).is_err() && SnowCover::even(f32::NAN).is_err());
        assert!(SnowCover::around(here, 0.0, rule).is_err());
    }
}
