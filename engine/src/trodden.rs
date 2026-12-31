//! Grass that somebody has trodden down ([`crate::world::World::set_trodden`]).

use crate::error::{EngineError, EngineResult};
use bytemuck::{Pod, Zeroable};
use glam::Vec2;

/// The most points all trodden ways have together.
pub const MAX_TRODDEN: usize = 128;

/// One way through the grass.
#[derive(Clone, Debug, PartialEq)]
pub struct Trodden {
    /// Its points (x, z), two at least, in the direction of whoever went.
    pub line: Vec<Vec2>,
    /// From its middle to where the grass stands again, m (0.05 to 5).
    pub half_width: f32,
    /// How flat the grass lies, 0 (not at all) to 1.
    pub flat: f32,
}

/// As the grass shader reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TroddenRaw {
    /// Round all of them (least x, z, most x, z); no width: there are none.
    bounds: [f32; 4],
    /// x, z, half width, and how flat up to the next point: 0 at a way's last.
    /// After the last way the half width is 0.
    points: [[f32; 4]; MAX_TRODDEN],
}

impl Default for TroddenRaw {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl TroddenRaw {
    pub(crate) fn new(ways: &[Trodden]) -> EngineResult<Self> {
        let mut raw = Self::default();
        let count: usize = ways.iter().map(|w| w.line.len()).sum();
        if count > MAX_TRODDEN {
            return Err(EngineError::InvalidValue(format!(
                "trodden grass: {count} points, room for {MAX_TRODDEN}"
            )));
        }
        let (mut lo, mut hi) = (Vec2::INFINITY, Vec2::NEG_INFINITY);
        let mut points = raw.points.iter_mut();
        for w in ways {
            let ok = w.line.len() >= 2
                && w.line.iter().all(|p| p.is_finite())
                && (0.05..=5.0).contains(&w.half_width)
                && (0.0..=1.0).contains(&w.flat);
            if !ok {
                return Err(EngineError::InvalidValue(
                    "trodden grass: a line of two points or more, half_width 0.05..=5, flat 0..=1"
                        .into(),
                ));
            }
            for (i, (p, to)) in w.line.iter().zip(&mut points).enumerate() {
                let flat = if i + 1 < w.line.len() { w.flat } else { 0.0 };
                *to = [p.x, p.y, w.half_width, flat];
                lo = lo.min(*p - w.half_width);
                hi = hi.max(*p + w.half_width);
            }
        }
        if count > 0 {
            raw.bounds = [lo.x, lo.y, hi.x, hi.y];
        }
        Ok(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ways_are_kept_apart_and_too_many_are_refused() {
        let way = |x: f32, n: usize| Trodden {
            line: (0..n).map(|i| Vec2::new(x, i as f32)).collect(),
            half_width: 0.5,
            flat: 0.8,
        };
        let raw = TroddenRaw::new(&[way(0.0, 3), way(9.0, 2)]).unwrap();
        assert_eq!(raw.bounds, [-0.5, -0.5, 9.5, 2.5]);
        let flat: Vec<f32> = raw.points[..6].iter().map(|p| p[3]).collect();
        assert_eq!(
            flat,
            [0.8, 0.8, 0.0, 0.8, 0.0, 0.0],
            "none from one way to the next"
        );
        assert_eq!(raw.points[5][2], 0.0, "nothing after the last");
        assert!(TroddenRaw::new(&[way(0.0, 100), way(1.0, 29)]).is_err());
        assert!(TroddenRaw::new(&[way(0.0, 1)]).is_err());
        assert_eq!(TroddenRaw::new(&[]).unwrap(), TroddenRaw::default());
    }
}
