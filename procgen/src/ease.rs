//! The smooth S of every fade, blend and swing: slow, fast, slow.
//!
//! A hand-written `t * t * (3.0 - 2.0 * t)` anywhere else stops the build
//! (`engine_seams::EASE`).

/// `f32` or `f64`.
pub trait Real:
    Copy + std::ops::Sub<Output = Self> + std::ops::Mul<Output = Self> + std::ops::Div<Output = Self>
{
    #[doc(hidden)]
    const TWO: Self;
    #[doc(hidden)]
    const THREE: Self;
    #[doc(hidden)]
    fn unit(self) -> Self;
}

macro_rules! real {
    ($t:ty) => {
        impl Real for $t {
            const TWO: Self = 2.0;
            const THREE: Self = 3.0;
            #[inline]
            fn unit(self) -> Self {
                self.clamp(0.0, 1.0)
            }
        }
    };
}
real!(f32);
real!(f64);

/// The S from 0 to 1 of a `t` that is within 0..1 already.
#[inline]
pub fn s_curve<T: Real>(t: T) -> T {
    t * t * (T::THREE - T::TWO * t)
}

/// [`s_curve`] of any `t`: 0 below 0, 1 above 1.
#[inline]
pub fn ease<T: Real>(t: T) -> T {
    s_curve(t.unit())
}

/// `x` eased from `e0` to `e1`: 0 up to `e0`, 1 from `e1` on, the S between.
/// With `e0` above `e1` it falls instead.
#[inline]
pub fn smoothstep<T: Real>(e0: T, e1: T, x: T) -> T {
    ease((x - e0) / (e1 - e0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_s_is_flat_at_both_ends_and_may_fall() {
        assert_eq!(
            [0.0, 0.25, 0.5, 1.0].map(s_curve::<f32>),
            [0.0, 0.15625, 0.5, 1.0]
        );
        assert_eq!(
            [1.0, 2.0, 3.0, 9.0].map(|x| smoothstep(1.0f64, 3.0, x)),
            [0.0, 0.5, 1.0, 1.0]
        );
        assert_eq!(
            [1.0, 2.0, 3.0].map(|x| smoothstep(3.0f32, 1.0, x)),
            [1.0, 0.5, 0.0]
        );
    }
}
