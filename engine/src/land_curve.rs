//! Land that curves: the floor of a ring that rises ahead and meets itself
//! overhead, or a small planet that falls away
//! ([`crate::world::World::set_land_curve`]).
//!
//! The game keeps its land flat: x runs along the ring, z across it, y is
//! up. Streaming, painting, grass, physics and shadows all work on that flat
//! land. Only the picture is bent, where each vertex is put on the screen:
//! the floor under the camera stays where it is, its up stays +Y, and a
//! place x metres ahead is drawn x metres further along the arc.
//!
//! What is built round already (the ring's far side as one mesh, its hull,
//! a sun in its middle) stands outside the curve
//! ([`crate::world::World::set_outside_curve`]) and is given where it truly
//! is, seen from the floor under the camera; [`LandCurve::bend`] works that
//! out for a point.

use crate::error::{EngineError, EngineResult};
use glam::{Vec2, Vec3};

/// How the land of a world curves. See the [module](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandCurve {
    /// Metres from the floor to the middle: above 0 the floor rises ahead
    /// (one stands inside), below 0 it falls away (one stands on top).
    pub radius_m: f32,
    /// The height of the floor whose radius this is.
    pub floor_y: f32,
    /// Curves along z as well as along x, as a planet does.
    pub ball: bool,
}

impl LandCurve {
    /// The inside of a ring that runs along x.
    pub fn ring(radius_m: f32) -> Self {
        Self {
            radius_m,
            floor_y: 0.0,
            ball: false,
        }
    }

    /// The outside of a ball: a planet, a moon.
    pub fn planet(radius_m: f32) -> Self {
        Self {
            radius_m: -radius_m,
            floor_y: 0.0,
            ball: true,
        }
    }

    /// The height of the floor (0 unless set).
    pub fn floor(mut self, y: f32) -> Self {
        self.floor_y = y;
        self
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        let size = self.radius_m.abs();
        if !size.is_finite() || !(50.0..=1.0e8).contains(&size) || !self.floor_y.is_finite() {
            return Err(EngineError::InvalidValue(
                "a land curve needs a radius of 50 m to 100,000 km and a finite floor".into(),
            ));
        }
        Ok(())
    }

    /// Where a point of the flat land is drawn while the eye is at `eye`:
    /// its true place, in the frame of the floor under the eye.
    pub fn bend(&self, eye: Vec3, p: Vec3) -> Vec3 {
        let mut to = Vec2::new(p.x - eye.x, p.z - eye.z);
        if !self.ball {
            to.y = 0.0;
        }
        let far = to.length();
        if far < 1e-4 {
            return p;
        }
        let h = p.y - self.floor_y;
        let a = (far / self.radius_m).clamp(-std::f32::consts::PI, std::f32::consts::PI);
        let (s, c) = a.sin_cos();
        let half = (a * 0.5).sin();
        let along = to / far * ((self.radius_m - h) * s) - to;
        // 1 - cos a, without losing the small ones.
        let y = self.floor_y + h * c + 2.0 * self.radius_m * half * half;
        Vec3::new(p.x + along.x, y, p.z + along.y)
    }

    /// A ball that holds a ball of the flat land once it is bent. The bend
    /// stretches nothing by more than its height over the radius.
    pub(crate) fn bend_ball(&self, eye: Vec3, centre: Vec3, radius: f32) -> (Vec3, f32) {
        let stretch = ((centre.y - self.floor_y).abs() + radius) / self.radius_m.abs();
        (self.bend(eye, centre), radius * (1.0 + stretch))
    }

    /// For the shaders: one over the radius (0: flat), the floor, 1 for a
    /// ball.
    pub(crate) fn raw(curve: Option<Self>) -> [f32; 4] {
        curve.map_or([0.0; 4], |c| {
            [1.0 / c.radius_m, c.floor_y, f32::from(c.ball), 0.0]
        })
    }
}

/// [`LandCurve::bend`] and its way back. `c` is [`LandCurve::raw`]; a flat
/// world gets its point back untouched, bit for bit. A macro, so `concat!` can take it.
macro_rules! land_curve_wgsl {
    () => {
        r#"
fn land_bend(p: vec3<f32>, eye: vec3<f32>, c: vec4<f32>) -> vec3<f32> {
    if c.x == 0.0 {
        return p;
    }
    let to = vec2<f32>(p.x - eye.x, (p.z - eye.z) * c.z);
    let far = length(to);
    if far < 1e-4 {
        return p;
    }
    let h = p.y - c.y;
    let a = clamp(far * c.x, -3.14159265, 3.14159265);
    let half = sin(a * 0.5);
    let along = to / far * ((1.0 / c.x - h) * sin(a)) - to;
    return vec3<f32>(p.x + along.x, c.y + h * cos(a) + 2.0 / c.x * half * half, p.z + along.y);
}

// A direction of the world, in the frame of one who stands at `p`.
fn land_turn(dir: vec3<f32>, p: vec3<f32>, eye: vec3<f32>, c: vec4<f32>) -> vec3<f32> {
    let to = vec2<f32>(p.x - eye.x, (p.z - eye.z) * c.z);
    let far = length(to);
    if far < 1e-4 {
        return dir;
    }
    let a = clamp(far * c.x, -3.14159265, 3.14159265);
    let along = to / far;
    let ahead = dot(dir.xz, along);
    let turned = ahead * cos(a) + dir.y * sin(a);
    let side = dir.xz + along * (turned - ahead);
    return vec3<f32>(side.x, dir.y * cos(a) - ahead * sin(a), side.y);
}

// The flat land's point that is drawn at `q`.
fn land_unbend(q: vec3<f32>, eye: vec3<f32>, c: vec4<f32>) -> vec3<f32> {
    if c.x == 0.0 {
        return q;
    }
    let to = vec2<f32>(q.x - eye.x, (q.z - eye.z) * c.z);
    let far = length(to);
    if far < 1e-4 {
        return q;
    }
    let radius = 1.0 / c.x;
    let k = q.y - c.y;
    let up = radius - k;
    let r = sign(radius) * length(vec2<f32>(far, up));
    let h = (2.0 * radius * k - k * k - far * far) / (radius + r);
    let a = atan2(far, up * sign(radius));
    let along = to / far * (a * abs(radius)) - to;
    return vec3<f32>(q.x + along.x, c.y + h, q.z + along.y);
}

// A ball that holds the bent ball: its middle and its radius.
fn land_bend_ball(p: vec3<f32>, r: f32, eye: vec3<f32>, c: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(land_bend(p, eye, c), r * (1.0 + (abs(p.y - c.y) + r) * abs(c.x)));
}
"#
    };
}
pub(crate) use land_curve_wgsl;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ring_rises_ahead_and_a_planet_falls_away() {
        let eye = Vec3::new(500.0, 1.7, -40.0);
        let ring = LandCurve::ring(7000.0);
        // Under the eye nothing moves, whatever the height.
        let here = Vec3::new(500.0, 30.0, 900.0);
        assert_eq!(ring.bend(eye, here), here);
        // 1 km along the floor: 71 m up, and as far along the arc.
        let p = ring.bend(eye, Vec3::new(1500.0, 0.0, 0.0));
        assert!((p.y - 71.3).abs() < 0.2, "{p}");
        // A quarter of the way round one looks level at the floor's wall.
        let quarter = 7000.0 * std::f32::consts::FRAC_PI_2;
        let p = ring.bend(eye, Vec3::new(500.0 + quarter, 0.0, 0.0));
        assert!(p.distance(Vec3::new(7500.0, 7000.0, 0.0)) < 1.0, "{p}");
        // The far side is overhead.
        let p = ring.bend(eye, Vec3::new(500.0 - 2.0 * quarter, 10.0, 0.0));
        assert!(p.distance(Vec3::new(500.0, 13_990.0, 0.0)) < 1.0, "{p}");
        // A tower ahead leans towards the eye, its top less far along.
        let foot = ring.bend(eye, Vec3::new(3500.0, 0.0, 0.0));
        let top = ring.bend(eye, Vec3::new(3500.0, 100.0, 0.0));
        assert!((foot.distance(top) - 100.0).abs() < 0.05 && top.x < foot.x);

        let moon = LandCurve::planet(20_000.0).floor(5.0);
        let p = moon.bend(eye, Vec3::new(500.0, 5.0, 1960.0));
        assert!((p.y - (5.0 - 99.9)).abs() < 0.3, "{p}");
        assert!(LandCurve::ring(3.0).validate().is_err());
    }

    /// Culling leans on this: a ball that leaves its holder pops out of
    /// sight at the edge of the screen.
    #[test]
    fn a_bent_ball_holds_what_was_in_it() {
        let mut rng = crate::rng::SplitMix64::new(5);
        for i in 0..400 {
            let radius = if i % 2 == 0 { 900.0 } else { -4000.0 };
            let curve = LandCurve {
                radius_m: radius,
                floor_y: 3.0,
                ball: i % 3 == 0,
            };
            let mut place =
                |r: f32| Vec3::new(rng.range(-r, r), rng.range(-r, r), rng.range(-r, r));
            let eye = place(50.0);
            let centre = place(1500.0) * Vec3::new(1.0, 0.1, 1.0);
            let off = place(1.0).normalize_or_zero() * 120.0;
            let (c, r) = curve.bend_ball(eye, centre, 120.0);
            let q = curve.bend(eye, centre + off);
            assert!(
                q.distance(c) <= r + 0.01,
                "{centre} {off}: {} > {r}",
                q.distance(c)
            );
        }
    }
}
