//! Land that curves: the floor of a ring that rises ahead and meets itself
//! overhead, or a small planet that falls away
//! ([`crate::world::World::set_land_curve`]).
//!
//! The game keeps its land flat: x runs along the ring, z across it, y is
//! up. Streaming, painting, grass and colliders all work on that flat land.
//! The picture is bent, where each vertex is put on the screen:
//! the floor under the camera stays where it is, its up stays +Y, and a
//! place x metres ahead is drawn x metres further along the arc.
//!
//! What must agree with the picture follows it. A ray goes where one sees
//! ([`crate::world::World::cast_ray`]), what flies goes as over round land
//! ([`LandCurve::gravity`]), each cascade of the sun's shadows is drawn of the
//! land as it is round the cascade's own middle.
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
        let (h, c) = (p.y - self.floor_y, 1.0 / self.radius_m);
        let a = (far * c).clamp(-std::f32::consts::PI, std::f32::consts::PI);
        // What the point moves by, never a place from the middle: see the shader's.
        let s = sine_short(a);
        let half = 1.0 + sine_short(a * 0.5);
        // 1 but where the land has gone half round.
        let all = if (far * c).abs() > std::f32::consts::PI {
            a / (far * c)
        } else {
            1.0
        };
        let along = to * (all * (s - h * c * (1.0 + s)) + (all - 1.0));
        let up = 0.5 * a * a * half * half * (self.radius_m - h);
        Vec3::new(p.x + along.x, p.y + up, p.z + along.y)
    }

    /// The way back from [`Self::bend`]: the point of the flat land that is
    /// drawn at `q`.
    pub fn unbend(&self, eye: Vec3, q: Vec3) -> Vec3 {
        let mut to = Vec2::new(q.x - eye.x, q.z - eye.z);
        if !self.ball {
            to.y = 0.0;
        }
        let far = to.length();
        if far < 1e-4 && (self.radius_m - (q.y - self.floor_y)) * self.radius_m > 0.0 {
            return q;
        }
        let (radius, k) = (self.radius_m, q.y - self.floor_y);
        let up = radius - k;
        let r = radius.signum() * far.hypot(up);
        // `radius - r`, without losing small heights over a large radius.
        let h = (2.0 * radius * k - k * k - far * far) / (radius + r);
        let a = far.atan2(up * radius.signum());
        let along = to.normalize_or(Vec2::X) * (a * radius.abs()) - to;
        Vec3::new(q.x + along.x, self.floor_y + h, q.z + along.y)
    }

    /// A direction seen by one at `eye`, in the frame of one who stands at
    /// `at`: up turns along with the land.
    pub fn turn(&self, eye: Vec3, at: Vec3, dir: Vec3) -> Vec3 {
        let mut to = Vec2::new(at.x - eye.x, at.z - eye.z);
        if !self.ball {
            to.y = 0.0;
        }
        let far = to.length();
        if far < 1e-4 {
            return dir;
        }
        let a = (far / self.radius_m).clamp(-std::f32::consts::PI, std::f32::consts::PI);
        let (s, c) = a.sin_cos();
        let along = to / far;
        let ahead = along.dot(Vec2::new(dir.x, dir.z));
        let turned = along * (ahead * c + dir.y * s - ahead);
        Vec3::new(dir.x + turned.x, dir.y * c - ahead * s, dir.z + turned.y)
    }

    /// How far a point is from the middle: the axis of a ring.
    fn off_middle(&self, p: Vec3) -> f32 {
        (self.radius_m - (p.y - self.floor_y)).abs()
    }

    /// How long a metre along the land is where `p` is, once it is bent.
    pub(crate) fn narrows(&self, p: Vec3) -> f32 {
        (self.off_middle(p) / self.radius_m.abs()).max(0.02)
    }

    /// Weight on bent land, for
    /// [`crate::world::World::set_gravity_field`]: `mps2` on the floor, and
    /// what flies goes as it does over land that is round.
    ///
    /// A ring has its weight from turning (towards +x). There is less of it
    /// up high and none in the middle, a ball thrown up falls a little behind,
    /// and something let go of in the middle hangs there while the ring turns
    /// round it. A planet pulls less the farther one is, and whatever is fast
    /// enough goes round it.
    ///
    /// Characters whose up is +Y fall straight down with that weight. One that
    /// asks the field ([`crate::physics::CharacterUp::Field`]) is carried
    /// aside as a ball is.
    pub fn gravity(self, mps2: f32) -> crate::physics::SharedField {
        std::sync::Arc::new(move |p: &crate::physics::FieldProbe| self.pull(mps2, p))
    }

    /// Straight flight, written in the land's own metres: x is an angle
    /// about the middle there, so a straight way bends towards the floor.
    fn pull(&self, mps2: f32, p: &crate::physics::FieldProbe) -> Vec3 {
        let (radius, v) = (self.radius_m, p.velocity);
        let size = radius.abs();
        // In the very middle x means nothing; close by it goes no wilder.
        let r = self.off_middle(p.position).max(size * 0.02);
        let flat = if self.ball {
            Vec2::new(v.x, v.z)
        } else {
            Vec2::new(
                v.x + if radius > 0.0 {
                    (mps2 * size).sqrt()
                } else {
                    0.0
                },
                0.0,
            )
        };
        let turn = flat / size;
        let out = turn.length_squared() * r;
        // Outward is down inside a ring and up on a planet.
        let (y, away) = if radius > 0.0 {
            (-out, -v.y)
        } else {
            (out - mps2 * (size / r).powi(2), v.y)
        };
        let side = turn * (-2.0 * away * size / r);
        Vec3::new(side.x, y, side.y)
    }

    /// Follow a ray of light: straight for the eye it starts at, bent in the
    /// flat land's metres. `cast` looks along one straight piece of it (from,
    /// direction, length); what it finds comes back with the true distance.
    pub(crate) fn along_sight(
        &self,
        from: Vec3,
        dir: Vec3,
        max: f32,
        cast: impl Fn(Vec3, Vec3, f32) -> Option<crate::physics::RayHit>,
    ) -> Option<crate::physics::RayHit> {
        let size = self.radius_m.abs();
        let (mut at, mut gone) = (from, 0.0f32);
        while gone < max {
            // Pieces that leave the ray by a centimetre here, by more where
            // it has gone far and what it meets is seen small.
            let r = self.off_middle(at);
            let off = 0.01 + gone * 2.0e-4;
            let step = (r * (8.0 * off / size).sqrt()).max(size * 0.005);
            let next = (gone + step).min(max);
            let to = self.unbend(from, from + dir * next);
            let way = to - at;
            let len = way.length();
            // Through the middle x leaps to the other side: nothing is there.
            if len > 1e-6 && len < (next - gone) * 4.0 + size * 0.1 {
                if let Some(mut hit) = cast(at, way / len, len) {
                    hit.distance = gone + hit.distance / len * (next - gone);
                    return Some(hit);
                }
            }
            (at, gone) = (to, next);
        }
        None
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

/// `sin(a) / a - 1`, exact for small angles.
fn sine_short(a: f32) -> f32 {
    if a.abs() > 1.0 {
        return a.sin() / a - 1.0;
    }
    let q = a * a;
    q * (-1.0 / 6.0 + q * (1.0 / 120.0 + q * (-1.0 / 5040.0 + q / 362_880.0)))
}

/// [`LandCurve::bend`] and its way back.
///
/// Never multiply a graphics card's `sin`, `cos` or `atan2` by the radius: they are only promised
/// to a few millionths, and with a planet's radius that is metres. Every vertex then jumps about
/// while the eye moves (software renderers compute them exactly and show nothing). So both work out
/// what a point *moves by*, from series for small angles.
///
/// `c` is [`LandCurve::raw`]; a flat
/// world gets its point back untouched, bit for bit. A macro, so `concat!` can take it.
macro_rules! land_curve_wgsl {
    () => {
        r#"
// sin(a) / a - 1.
fn sine_short(a: f32) -> f32 {
    if abs(a) > 1.0 {
        return sin(a) / a - 1.0;
    }
    let q = a * a;
    return q * (-1.0 / 6.0 + q * (1.0 / 120.0 + q * (-1.0 / 5040.0 + q / 362880.0)));
}

// atan(t) / t - 1, for 0 <= t <= 0.3.
fn atan_short(t: f32) -> f32 {
    let q = t * t;
    return q * (-1.0 / 3.0 + q * (1.0 / 5.0 + q * (-1.0 / 7.0 + q * (1.0 / 9.0 - q / 11.0))));
}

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
    // 1 but where the land has gone half round.
    let all = select(1.0, a / (far * c.x), abs(far * c.x) > 3.14159265);
    let s = sine_short(a);
    let half = 1.0 + sine_short(a * 0.5);
    let along = to * (all * (s - h * c.x * (1.0 + s)) + (all - 1.0));
    let up = 0.5 * a * a * half * half * (1.0 / c.x - h);
    return vec3<f32>(p.x + along.x, p.y + up, p.z + along.y);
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
    let over = up * sign(radius);
    var grow = atan2(far, over) * abs(radius) / far - 1.0;
    if far < 0.3 * over {
        grow = (k * sign(radius) + abs(radius) * atan_short(far / over)) / over;
    }
    return vec3<f32>(q.x + to.x * grow, c.y + h, q.z + to.y * grow);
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

    /// On a planet of full size a point moves by micrometres to metres, out of
    /// a radius of millions: none of them may be lost.
    #[test]
    fn a_planets_bend_keeps_its_millimetres() {
        let size = 6.371e6f64;
        let curve = LandCurve::planet(size as f32).floor(2.0);
        let mut rng = crate::rng::SplitMix64::new(3);
        for i in 0..400 {
            let far = [20.0f32, 300.0, 3000.0][i % 3];
            let eye = Vec3::new(rng.range(-20.0, 20.0), 4.0, rng.range(-20.0, 20.0));
            let to = Vec3::new(rng.range(-far, far), 0.0, rng.range(-far, far));
            let p = eye + to + Vec3::Y * rng.range(0.0, 40.0);
            let (dx, dz) = (f64::from(p.x - eye.x), f64::from(p.z - eye.z));
            let (way, h) = (dx.hypot(dz), f64::from(p.y) - 2.0);
            let a = way / size;
            let out = (size + h) * a.sin() / way;
            let true_y = 2.0 + h * a.cos() - 2.0 * size * (a * 0.5).sin().powi(2);
            let want = Vec3::new(
                eye.x + (dx * out) as f32,
                true_y as f32,
                eye.z + (dz * out) as f32,
            );
            let got = curve.bend(eye, p);
            assert!(got.distance(want) < 1e-3, "{eye} {p}: {got}, not {want}");
        }
    }

    /// A card's own sine is too rough to be multiplied by a planet's radius:
    /// in 0.677 every hull and floor near the eye jumped about by half a metre.
    /// No software renderer shows it, so the code itself is looked at.
    #[test]
    fn the_shaders_bend_asks_no_card_for_a_sine() {
        let code = land_curve_wgsl!();
        let bend = code.split("fn land_bend(").nth(1).unwrap();
        let bend = bend.split("\n}").next().unwrap();
        for rough in [" sin(", "(sin(", "cos(", "atan2("] {
            assert!(!bend.contains(rough), "land_bend asks for {rough}..)");
        }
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

    #[test]
    fn the_way_back_from_the_bend_is_exact() {
        let mut rng = crate::rng::SplitMix64::new(9);
        for i in 0..300 {
            let radius = [900.0, 7000.0, -4000.0, -6.0e6][i % 4];
            let mut curve = LandCurve::ring(radius).floor(2.0);
            curve.ball = i % 3 == 0;
            let mut one = |r: f32| rng.range(-r, r);
            let eye = Vec3::new(one(500.0), one(50.0), one(500.0));
            let p = Vec3::new(one(1200.0), one(300.0), one(1200.0));
            let back = curve.unbend(eye, curve.bend(eye, p));
            assert!(back.distance(p) < 0.02, "{curve:?} {p} {back}");
        }
    }

    /// A ball thrown on bent land goes where it would inside a true ring that
    /// turns, or round a true planet.
    #[test]
    fn what_flies_over_bent_land_goes_as_over_round_land() {
        use crate::physics::{FieldBody, FieldProbe};
        let fly = |curve: LandCurve, mut p: Vec3, mut v: Vec3, seconds: f32| {
            let h = 1.0 / 480.0;
            for _ in 0..(seconds / h) as usize {
                let ask = |position, velocity| {
                    curve.gravity(9.81).acceleration(&FieldProbe {
                        id: 0,
                        kind: FieldBody::Body,
                        position,
                        velocity,
                        mass: 1.0,
                    })
                };
                let half = v + ask(p, v) * h * 0.5;
                let mid = p + v * h * 0.5;
                v += ask(mid, half) * h;
                p += half * h;
            }
            p
        };
        let radius = 800.0f32;
        let ring = LandCurve::ring(radius);
        // Straight on through a ring that turns under it.
        for (up, v) in [
            (2.0, Vec3::new(12.0, 30.0, 4.0)),
            (2.0, Vec3::new(-25.0, 70.0, 0.0)),
            (500.0, Vec3::ZERO),
        ] {
            let (spin, t) = ((9.81 / radius).sqrt(), 5.0f32);
            let r = radius - up;
            // Its angle from below, towards +x; up is inward.
            let went = Vec2::new((v.x / radius + spin) * r, r - v.y * t);
            let went = Vec2::new(went.x * t, went.y);
            let want = Vec3::new(
                (went.x.atan2(went.y) - spin * t) * radius,
                radius - went.length(),
                v.z * t,
            );
            let got = fly(ring, Vec3::new(0.0, up, 0.0), v, t);
            assert!(got.distance(want) < 0.3, "{v}: {got}, not {want}");
        }
        // Round a small planet at the speed that never comes down.
        let planet = LandCurve::planet(2000.0);
        let round = (9.81f32 * 2000.0).sqrt();
        let got = fly(planet, Vec3::ZERO, Vec3::new(0.0, 0.0, round), 60.0);
        assert!(got.y.abs() < 0.5, "{got}");
        // On the floor it is the weight one asked for.
        let still = FieldProbe {
            id: 0,
            kind: FieldBody::Character,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            mass: 80.0,
        };
        for curve in [ring, planet] {
            let a = curve.gravity(9.81).acceleration(&still);
            assert!((a + Vec3::Y * 9.81).length() < 1e-3, "{a}");
        }
    }

    /// The sun's rays through two places meet the land there at the slant
    /// each place's own up gives them.
    #[test]
    fn light_turns_with_the_up_of_each_place() {
        let eye = Vec3::new(40.0, 6.0, -900.0);
        let sun = Vec3::new(0.5, 0.4, -0.3).normalize();
        for c in [LandCurve::ring(2600.0), LandCurve::planet(60_000.0)] {
            for at in [
                Vec3::new(1500.0, 3.0, 200.0),
                Vec3::new(-700.0, 0.0, -950.0),
            ] {
                // A step along the ray, taken in the picture seen from the
                // eye and in the one seen from the place.
                let step = c.unbend(eye, c.bend(eye, at) + sun * 50.0);
                let there = (c.bend(at, step) - at) / 50.0;
                assert!(there.distance(c.turn(eye, at, sun)) < 2e-3, "{c:?} {at}");
            }
        }
    }

    /// A ship high over a ring is drawn as wide as it is, with what hangs on
    /// it; one near the floor, or with no curve, is left alone.
    #[test]
    fn what_is_high_up_keeps_its_shape() {
        use crate::{Place, Shape, World};
        let mut world = World::new();
        let cube = || {
            Shape::box_at(
                (0.0, 0.0, 0.0),
                (10.0, 10.0, 10.0),
                crate::rgb(200, 200, 200),
            )
        };
        let mut put = |y: f32| {
            let id = world.spawn(cube().unwrap());
            world.set_place(id, Place::new(30.0, y, 0.0)).unwrap();
            world.set_keeps_shape(id, true).unwrap();
            id
        };
        let (high, low) = (put(1300.0), put(2.0));
        let ring = LandCurve::ring(2600.0);
        let wide = |world: &World, id| {
            let m = world.entity(id).unwrap().drawn();
            let eye = Vec3::ZERO;
            let side = |x: f32| ring.bend(eye, m.transform_point3(Vec3::new(x, 0.0, 0.0)));
            side(5.0).distance(side(-5.0))
        };
        world.set_land_curve(Some(ring)).unwrap();
        world.keep_shapes();
        assert!(
            (wide(&world, high) - 10.0).abs() < 0.01,
            "{}",
            wide(&world, high)
        );
        assert!(world.entity(low).unwrap().widened.is_none());
        world.set_land_curve(None).unwrap();
        world.keep_shapes();
        assert!(world.entity(high).unwrap().widened.is_none());
    }

    /// One hits what one sees, a kilometre up the ring and overhead.
    #[test]
    fn a_ray_meets_what_shows_in_its_direction() {
        use crate::{Body, PhysicsGround, PhysicsSettings, Place, Shape, World};
        let mut world = World::new();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::Plane(0.0),
                ..Default::default()
            })
            .unwrap();
        let ring = LandCurve::ring(900.0);
        world.set_land_curve(Some(ring)).unwrap();
        let eye = Vec3::new(30.0, 2.0, 5.0);
        let far = std::f32::consts::PI * 900.0;
        for x in [40.0, 700.0, -1500.0, far - 60.0] {
            let at = Vec3::new(30.0 + x, 9.0, 60.0);
            let post = Shape::box_at((0.0, 0.0, 0.0), (4.0, 18.0, 4.0), crate::Color::WHITE);
            let post = world.spawn(post.unwrap());
            world.set_place(post, Place::new(at.x, at.y, at.z)).unwrap();
            world.add_body(post, Body::fixed()).unwrap();
            world.tick_physics(1.0 / 60.0);
            let to = ring.bend(eye, at) - eye;
            let hit = world.cast_ray(eye, to, 5000.0).expect("the post");
            assert_eq!(hit.entity, Some(post), "{x}: {hit:?}");
            assert!((hit.distance - to.length()).abs() < 12.0, "{x}: {hit:?}");
            assert!(hit.point.distance(at) < 10.0, "{x}: {hit:?}");
            // The ground beside it, seen from above.
            let foot = Vec3::new(at.x, 0.0, 40.0);
            let to = ring.bend(eye, foot) - eye;
            let hit = world.cast_ray(eye, to, 5000.0).expect("the ground");
            assert!(
                hit.point.distance(foot) < 1.0 + x.abs() * 0.01,
                "{x}: {hit:?} {foot}"
            );
        }
    }
}
