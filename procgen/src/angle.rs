//! Turning the short way round.
//!
//! The difference of two headings goes wrong at the seam (359 to 1 is 2, not
//! -358). A `rem_euclid(360.0) - 180.0` of one's own anywhere else stops the
//! build (`engine_seams::TURN`).

use crate::Real;

/// `deg` as the same heading in -180..180.
#[inline]
pub fn wrap_deg(deg: f32) -> f32 {
    (deg + 180.0).rem_euclid(360.0) - 180.0
}

/// How far to turn from the heading `from` to the heading `to` the short
/// way, in degrees, -180..180.
#[inline]
pub fn turn_deg(from: f32, to: f32) -> f32 {
    wrap_deg(to - from)
}

/// `rad` as the same angle in -π..π.
#[inline]
pub fn wrap_rad<T: Real>(rad: T) -> T {
    (rad + T::PI).wrapped(T::TWO * T::PI) - T::PI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_takes_the_short_way_over_the_seam() {
        assert_eq!(turn_deg(359.0, 1.0), 2.0);
        assert_eq!(turn_deg(1.0, 359.0), -2.0);
        assert_eq!(turn_deg(-90.0, 630.0), 0.0);
        assert_eq!(wrap_deg(180.0), -180.0);
        use std::f64::consts::PI;
        assert!((wrap_rad(1.5 * PI) + 0.5 * PI).abs() < 1e-12);
    }
}
