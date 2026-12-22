//! The two float types, for maths that serves both.

use std::ops::{Add, Div, Mul, Sub};

/// `f32` or `f64`.
pub trait Real:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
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
}

macro_rules! real {
    ($t:ident) => {
        impl Real for $t {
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
        }
    };
}
real!(f32);
real!(f64);
