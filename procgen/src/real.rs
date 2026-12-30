//! The two float types, for maths that serves both.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// `f32` or `f64`.
pub trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + PartialOrd
{
    #[doc(hidden)]
    const ZERO: Self;
    #[doc(hidden)]
    const TWO: Self;
    #[doc(hidden)]
    const THREE: Self;
    #[doc(hidden)]
    const PI: Self;
    /// Held to 0..1.
    #[doc(hidden)]
    fn unit(self) -> Self;
    #[doc(hidden)]
    fn wrapped(self, round: Self) -> Self;
    #[doc(hidden)]
    fn length_with(self, other: Self) -> Self;
    /// The angle of a step `self` across and `ahead` forward, in degrees.
    #[doc(hidden)]
    fn degrees_from(self, ahead: Self) -> Self;
    #[doc(hidden)]
    fn radians(self) -> Self;
    #[doc(hidden)]
    fn sin_and_cos(self) -> (Self, Self);
}

macro_rules! real {
    ($t:ident) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const TWO: Self = 2.0;
            const THREE: Self = 3.0;
            const PI: Self = std::$t::consts::PI;
            #[inline]
            fn unit(self) -> Self {
                self.clamp(0.0, 1.0)
            }
            #[inline]
            fn wrapped(self, round: Self) -> Self {
                self.rem_euclid(round)
            }
            #[inline]
            fn length_with(self, other: Self) -> Self {
                self.hypot(other)
            }
            #[inline]
            fn degrees_from(self, ahead: Self) -> Self {
                self.atan2(ahead).to_degrees()
            }
            #[inline]
            fn radians(self) -> Self {
                self.to_radians()
            }
            #[inline]
            fn sin_and_cos(self) -> (Self, Self) {
                self.sin_cos()
            }
        }
    };
}
real!(f32);
real!(f64);
