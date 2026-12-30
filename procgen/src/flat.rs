//! The world seen from straight above: how far apart two places are, which
//! way one lies from the other, and where a turned thing's own points lie
//! ([`Turn`], [`Frame`]). Heights are left out.
//!
//! A place is anything [`Flat`]: `[x, y, z]`, `Vec3`, or on a map `[x, z]`,
//! `(x, z)`, `Vec2`. Which number is z then never has to be counted out by hand, and a
//! map point can be measured against a body's feet. Three numbers are always
//! x, y, z: for `[x, z, yaw]` say `[p[0], p[1]]`. Headings are the engine's:
//! 0 faces +Z, 90 faces +X.
//!
//! The same written out anywhere else stops the build
//! (`engine_seams::FLAT_DISTANCE`, `ON_LINE`, `HEADING`, `TOWARD` and `TURNED`).

use crate::Real;
use glam::{DVec2, DVec3, Vec2, Vec3};

/// Something with a place on the map.
pub trait Flat: Copy {
    /// `f32` or `f64`.
    type Number: Real;
    /// Its x and z.
    fn xz(self) -> [Self::Number; 2];
}

impl<N: Real> Flat for [N; 2] {
    type Number = N;
    #[inline]
    fn xz(self) -> [N; 2] {
        self
    }
}

impl<N: Real> Flat for [N; 3] {
    type Number = N;
    #[inline]
    fn xz(self) -> [N; 2] {
        [self[0], self[2]]
    }
}

impl<N: Real> Flat for (N, N) {
    type Number = N;
    #[inline]
    fn xz(self) -> [N; 2] {
        [self.0, self.1]
    }
}

macro_rules! flat {
    ($($t:ident: $n:ident, $z:ident;)*) => {$(
        impl Flat for $t {
            type Number = $n;
            #[inline]
            fn xz(self) -> [$n; 2] {
                [self.x, self.$z]
            }
        }
    )*};
}
flat! {
    Vec2: f32, y;
    Vec3: f32, z;
    DVec2: f64, y;
    DVec3: f64, z;
}

impl<T: Flat> Flat for &T {
    type Number = T::Number;
    #[inline]
    fn xz(self) -> [T::Number; 2] {
        (*self).xz()
    }
}

/// From `from` to `to`, on the map.
#[inline]
fn step<N: Real>(from: impl Flat<Number = N>, to: impl Flat<Number = N>) -> [N; 2] {
    let ([ax, az], [bx, bz]) = (from.xz(), to.xz());
    [bx - ax, bz - az]
}

/// How far apart two places are, heights left out.
#[inline]
pub fn dist<N: Real>(a: impl Flat<Number = N>, b: impl Flat<Number = N>) -> N {
    let [x, z] = step(b, a);
    x.length_with(z)
}

/// How far along the line from `a` to `b` the place nearest to `p` lies: 0 at
/// `a`, 1 at `b`. A line without a length is its start.
#[inline]
pub fn along_line<N: Real>(
    p: impl Flat<Number = N>,
    a: impl Flat<Number = N>,
    b: impl Flat<Number = N>,
) -> N {
    let ([dx, dz], [px, pz]) = (step(a, b), step(a, p));
    let long2 = dx * dx + dz * dz;
    if long2 > N::ZERO {
        ((px * dx + pz * dz) / long2).unit()
    } else {
        N::ZERO
    }
}

/// How far `p` is from the line between `a` and `b` (its ends count), and how
/// far along it the nearest place lies, 0 at `a` to 1 at `b`.
#[inline]
pub fn to_line<N: Real>(
    p: impl Flat<Number = N>,
    a: impl Flat<Number = N>,
    b: impl Flat<Number = N>,
) -> (N, N) {
    let ([ax, az], [dx, dz], t) = (a.xz(), step(a, b), along_line(p, a, b));
    (dist(p, [ax + dx * t, az + dz * t]), t)
}

/// The heading that faces along `dir`, in degrees, -180..180.
#[inline]
pub fn yaw_of<N: Real>(dir: impl Flat<Number = N>) -> N {
    let [x, z] = dir.xz();
    x.degrees_from(z)
}

/// The heading that faces `to` from `from`, in degrees, -180..180.
#[inline]
pub fn yaw_to<N: Real>(from: impl Flat<Number = N>, to: impl Flat<Number = N>) -> N {
    yaw_of(step(from, to))
}

/// The heading at which a thing built along its own +X lies along `dir`.
#[inline]
pub fn yaw_along_x<N: Real>(dir: impl Flat<Number = N>) -> N {
    let [x, z] = dir.xz();
    (-z).degrees_from(x)
}

/// One step along the heading `yaw_deg`: the other way round of [`yaw_of`].
#[inline]
pub fn toward<N: Real>(yaw_deg: N) -> [N; 2] {
    let (sin, cos) = yaw_deg.radians().sin_and_cos();
    [sin, cos]
}

/// The place `far` metres from `from` along the heading `yaw_deg`, at the same
/// height; behind it when `far` is negative.
#[inline]
pub fn ahead<N: Real>(from: [N; 3], yaw_deg: N, far: N) -> [N; 3] {
    let [x, z] = toward(yaw_deg);
    [from[0] + x * far, from[1], from[2] + z * far]
}

/// A heading, ready to turn many points: from a thing's own x and z to the
/// world's and back. The sine and cosine are taken once.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Turn<N> {
    sin: N,
    cos: N,
}

impl<N: Real> Turn<N> {
    /// The turn of a thing that faces `yaw_deg`.
    #[inline]
    pub fn deg(yaw_deg: N) -> Self {
        Self::rad(yaw_deg.radians())
    }

    /// The same, the heading in radians.
    #[inline]
    pub fn rad(yaw: N) -> Self {
        let (sin, cos) = yaw.sin_and_cos();
        Self { sin, cos }
    }

    /// Of the turned thing's own (x, z), the direction in the world.
    #[inline]
    pub fn to_world(self, own: impl Flat<Number = N>) -> [N; 2] {
        let ([x, z], Self { sin, cos }) = (own.xz(), self);
        [x * cos + z * sin, -x * sin + z * cos]
    }

    /// Of a direction in the world, the turned thing's own (x, z).
    #[inline]
    pub fn to_own(self, world: impl Flat<Number = N>) -> [N; 2] {
        let ([x, z], Self { sin, cos }) = (world.xz(), self);
        [x * cos - z * sin, x * sin + z * cos]
    }

    /// The same turn about a place.
    #[inline]
    pub fn about(self, at: impl Flat<Number = N>) -> Frame<N> {
        Frame {
            at: at.xz(),
            turn: self,
        }
    }
}

/// Where a thing stands on the map and how it is turned.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Frame<N> {
    pub at: [N; 2],
    pub turn: Turn<N>,
}

impl<N: Real> Frame<N> {
    /// Stands at `at`, faces `yaw_deg`.
    #[inline]
    pub fn new(at: impl Flat<Number = N>, yaw_deg: N) -> Self {
        Turn::deg(yaw_deg).about(at)
    }

    /// The place in the world of the thing's own (x, z).
    #[inline]
    pub fn to_world(self, own: impl Flat<Number = N>) -> [N; 2] {
        let ([x, z], Turn { sin, cos }) = (own.xz(), self.turn);
        // Summed from the place outwards, as every hand-written copy did.
        [
            self.at[0] + x * cos + z * sin,
            self.at[1] - x * sin + z * cos,
        ]
    }

    /// The thing's own (x, z) of a place in the world.
    #[inline]
    pub fn to_own(self, world: impl Flat<Number = N>) -> [N; 2] {
        self.turn.to_own(step(self.at, world))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_measured_to_its_ends_and_heights_are_left_out() {
        let (a, b) = ([0.0, 7.0, 0.0], [10.0, 0.0, 0.0]);
        assert_eq!(to_line([5.0, 3.0], a, b), (3.0, 0.5));
        assert_eq!(to_line([-3.0, 4.0], a, b), (5.0, 0.0));
        assert_eq!(to_line([13.0, -4.0], a, b), (5.0, 1.0));
        assert_eq!(to_line([3.0, 4.0], a, a), (5.0, 0.0), "no length");
    }

    #[test]
    fn ahead_lies_where_the_heading_faces() {
        let door = [10.0_f64, 7.0, 20.0];
        for yaw in [0.0, 90.0, -35.0, 170.0] {
            let out = ahead(door, yaw, 2.5);
            assert!((yaw_to(door, out) - yaw).abs() < 1e-9);
            assert!((dist(door, out) - 2.5).abs() < 1e-12);
            assert!(out[1] == door[1]);
            assert!(dist(ahead(out, yaw, -2.5), door) < 1e-12);
        }
        assert!(dist(ahead(door, 90.0, 1.0), [11.0, 20.0]) < 1e-12);
    }

    #[test]
    fn a_turned_things_points_go_out_and_come_back() {
        // Faces +X, so its own +Z (ahead) is +X and its own +X is -Z.
        let cart = Frame::new([10.0_f64, 7.0, 20.0], 90.0);
        let near = |a: [f64; 2], b: [f64; 2]| dist(a, b) < 1e-12;
        assert!(near(cart.to_world([0.0, 2.0]), [12.0, 20.0]));
        assert!(near(cart.to_world([1.0, 0.0]), [10.0, 19.0]));
        assert!(near(cart.to_own([12.0, 19.0]), [1.0, 2.0]));
        // One built along +X lies along the direction asked for.
        for dir in [[3.0_f64, 4.0], [-1.0, 0.5], [0.0, -2.0]] {
            let along = Turn::deg(yaw_along_x(dir)).to_world([1.0, 0.0]);
            assert!((yaw_of(dir) - yaw_of(along)).abs() < 1e-9);
        }
    }

    #[test]
    fn heights_are_left_out_and_headings_are_the_engines() {
        assert_eq!(dist([1.0_f32, 50.0, 2.0], [4.0, 6.0]), 5.0);
        assert_eq!(dist(Vec3::new(3.0, 9.0, 0.0), Vec2::new(0.0, 4.0)), 5.0);
        assert_eq!(yaw_of(Vec3::Z), 0.0);
        assert_eq!(yaw_of([1.0_f64, 0.0]), 90.0);
        assert_eq!(yaw_to([5.0_f32, 0.0, 5.0], [5.0, 9.0, 1.0]), 180.0);
        assert_eq!(yaw_to([5.0_f32, 5.0], [1.0, 5.0]), -90.0);
    }
}
