//! Ground that is truly round: a small moon one can walk all the way round,
//! the inside of a hollow one, the inside or outside of a drum.
//!
//! A [`Round`] says where such a place is and answers what everything on it
//! asks: which way is up here, and how high over the bare shape a point is.
//! Give it to the world ([`crate::world::World::set_round`]) and light,
//! weather on surfaces, climbing and swimming ask it. Ground that streams
//! (digging, painted layers, grass) comes from a [`RoundGenerator`] through
//! [`crate::stream::WorldStream::round`], which sets it by itself.
//!
//! Use this up to a few kilometres across. What is larger is flat land whose
//! picture is bent ([`crate::land_curve`]).
//!
//! ## The map
//!
//! Paint and grass are kept on flat maps, so a round place has one: a ball is
//! six faces of a cube laid out side by side, a drum is unrolled. Every place
//! on the ground has one point there ([`Round::map_point`]) in metres, and
//! the way back is [`Round::from_map`]. Faces lie apart by a margin in which
//! each goes on past its edge, so a lookup there needs no neighbour.

use crate::error::{EngineError, EngineResult};
use crate::physics::{FieldProbe, SharedField};
use crate::place::Place;
use glam::{Mat3, Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Metres between two faces of a ball's map, and round a drum's.
const MARGIN_M: f32 = 12.0;

/// The most parts of the map [`Round::map_parts`] gives.
pub(crate) const MAX_PARTS: usize = 4;

/// Where a round place is and how it is round. See the [module](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Round {
    /// The middle of the ball, or of the drum's axis.
    pub centre: Vec3,
    /// From the middle (or the axis) to the bare ground, metres.
    pub radius_m: f32,
    /// One stands on the inside, head towards the middle.
    pub inside: bool,
    /// A drum: the direction of its axis (length 1) and half its length.
    pub drum: Option<(Vec3, f32)>,
}

impl Round {
    /// The outside of a ball: a moon.
    pub fn moon(centre: impl Into<Vec3>, radius_m: f32) -> Self {
        Self {
            centre: centre.into(),
            radius_m,
            inside: false,
            drum: None,
        }
    }

    /// The inside of a ball: a hollow moon or asteroid.
    pub fn hollow(centre: impl Into<Vec3>, radius_m: f32) -> Self {
        Self {
            inside: true,
            ..Self::moon(centre, radius_m)
        }
    }

    /// The inside of a drum that is `length_m` long, about `axis`.
    pub fn drum(centre: impl Into<Vec3>, axis: Vec3, radius_m: f32, length_m: f32) -> Self {
        Self {
            inside: true,
            drum: Some((axis.normalize_or(Vec3::Z), length_m * 0.5)),
            ..Self::moon(centre, radius_m)
        }
    }

    /// Stand on the outside of the drum instead.
    pub fn outside(mut self) -> Self {
        self.inside = false;
        self
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        let sizes = [self.radius_m, self.drum.map_or(1.0, |d| d.1)];
        let good = self.centre.is_finite()
            && sizes.iter().all(|s| (1.0..=20_000.0).contains(s))
            && self.drum.is_none_or(|d| d.0.is_normalized());
        good.then_some(()).ok_or_else(|| {
            EngineError::InvalidValue(
                "a round place needs a finite centre, a radius and half length of 1 m to 20 km, \
                 and an axis of length 1; larger land is World::set_land_curve"
                    .into(),
            )
        })
    }

    /// From the middle, or the nearest point of the axis, to `p`.
    fn spoke(&self, p: Vec3) -> Vec3 {
        let d = p - self.centre;
        self.drum.map_or(d, |(axis, _)| d - axis * d.dot(axis))
    }

    fn sign(&self) -> f32 {
        if self.inside {
            -1.0
        } else {
            1.0
        }
    }

    /// Which way is up at `p`. In the very middle, where nothing is: +Y.
    pub fn up(&self, p: Vec3) -> Vec3 {
        (self.spoke(p) * self.sign()).normalize_or(Vec3::Y)
    }

    /// How far `p` is above the bare shape; below 0 it is in the ground.
    pub fn altitude(&self, p: Vec3) -> f32 {
        (self.spoke(p).length() - self.radius_m) * self.sign()
    }

    /// The point of the bare shape under `p`.
    pub fn ground_under(&self, p: Vec3) -> Vec3 {
        p - self.up(p) * self.altitude(p)
    }

    /// Something that stands `height_m` above the bare shape at the ground
    /// under `p`, upright, turned by `yaw_deg` about its own up.
    pub fn stand(&self, p: Vec3, height_m: f32, yaw_deg: f32) -> Place {
        let up = self.up(p);
        let at = self.ground_under(p) + up * height_m;
        let turn =
            Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(yaw_deg.to_radians());
        Place::new(at.x, at.y, at.z).with_rotation(turn)
    }

    /// A gravity field that pulls `mps2` towards the ground everywhere, for
    /// [`crate::world::World::set_gravity_field`]. With it characters need
    /// [`crate::physics::CharacterUp::field`]. A spinning drum pulls less
    /// near its axis ([`Self::spin_gravity`]).
    pub fn gravity(self, mps2: f32) -> SharedField {
        std::sync::Arc::new(move |p: &FieldProbe| -self.up(p.position) * mps2)
    }

    /// Like [`Self::gravity`], but as spinning makes it: full at the ground,
    /// nothing at the middle.
    pub fn spin_gravity(self, mps2: f32) -> SharedField {
        std::sync::Arc::new(move |p: &FieldProbe| {
            let far = self.spoke(p.position).length() / self.radius_m;
            -self.up(p.position) * (mps2 * far)
        })
    }

    /// Two directions across the axis of a drum, so that x, up and z of the
    /// map are right-handed.
    fn drum_axes(&self, axis: Vec3) -> (Vec3, Vec3) {
        let a = axis.any_orthonormal_vector();
        (a, axis.cross(a) * -self.sign())
    }

    /// A ball's face `f`: the way out of its middle, and x and z of the map.
    fn face_axes(&self, f: usize) -> (Vec3, Vec3, Vec3) {
        let s = if f.is_multiple_of(2) { 1.0 } else { -1.0 };
        let mut n = Vec3::ZERO;
        n[f / 2] = s;
        let mut a = Vec3::ZERO;
        a[(f / 2 + 1) % 3] = 1.0;
        (n, a, a.cross(n * self.sign()))
    }

    /// Metres along the side of a ball's face.
    fn face_m(&self) -> f32 {
        self.radius_m * FRAC_PI_2
    }

    fn face_corner(&self, f: usize) -> Vec2 {
        let pitch = self.face_m() + 2.0 * MARGIN_M;
        Vec2::new((f % 3) as f32, (f / 3) as f32) * pitch + MARGIN_M
    }

    /// The face of a ball's map a direction falls on (0 for a drum).
    pub(crate) fn face(&self, p: Vec3) -> usize {
        if self.drum.is_some() {
            return 0;
        }
        let d = p - self.centre;
        let a = d.abs();
        let axis = if a.x >= a.y && a.x >= a.z {
            0
        } else if a.y >= a.z {
            1
        } else {
            2
        };
        axis * 2 + usize::from(d[axis] < 0.0)
    }

    /// Where the ground under `p` is on the map (x, z), and `p`'s altitude
    /// as y.
    pub fn map_point(&self, p: Vec3) -> Vec3 {
        let h = self.altitude(p);
        if let Some((axis, half)) = self.drum {
            let (a, b) = self.drum_axes(axis);
            let d = p - self.centre;
            let turn = d.dot(b).atan2(d.dot(a));
            return Vec3::new(
                (turn + PI) * self.radius_m + MARGIN_M,
                h,
                d.dot(axis) + half + MARGIN_M,
            );
        }
        let f = self.face(p);
        let (n, a, b) = self.face_axes(f);
        let d = p - self.centre;
        let out = d.dot(n).max(1e-6);
        let u = Vec2::new((d.dot(a) / out).atan(), (d.dot(b) / out).atan()) / FRAC_PI_2 + 0.5;
        let at = self.face_corner(f) + u * self.face_m();
        Vec3::new(at.x, h, at.y)
    }

    /// The point of the world at a point of the map (y: altitude).
    pub fn from_map(&self, m: Vec3) -> Vec3 {
        let r = self.radius_m + m.y * self.sign();
        if let Some((axis, half)) = self.drum {
            let (a, b) = self.drum_axes(axis);
            let turn = (m.x - MARGIN_M) / self.radius_m - PI;
            return self.centre
                + (a * turn.cos() + b * turn.sin()) * r
                + axis * (m.z - MARGIN_M - half);
        }
        let pitch = self.face_m() + 2.0 * MARGIN_M;
        let col = ((m.x / pitch).floor() as i32).clamp(0, 2) as usize;
        let row = ((m.z / pitch).floor() as i32).clamp(0, 1) as usize;
        let f = row * 3 + col;
        let (n, a, b) = self.face_axes(f);
        let u = ((Vec2::new(m.x, m.z) - self.face_corner(f)) / self.face_m() - 0.5) * FRAC_PI_2;
        self.centre + (n + a * u.x.tan() + b * u.y.tan()).normalize() * r
    }

    /// The side of the square map that holds it all, metres.
    pub(crate) fn map_side(&self) -> f32 {
        match self.drum {
            Some((_, half)) => (TAU * self.radius_m).max(half * 2.0) + 2.0 * MARGIN_M,
            None => 3.0 * (self.face_m() + 2.0 * MARGIN_M),
        }
    }

    /// The parts of the map within `reach` metres of `eye`, for what grows
    /// in a grid on it: where the eye is over each (x, z), and the part's
    /// own corners. One in the middle of a face, up to three in a corner; a
    /// drum's two sides where it is unrolled.
    pub(crate) fn map_parts(&self, eye: Vec3, reach: f32) -> Vec<(Vec2, [Vec2; 2])> {
        let near = |at: Vec2, lo: Vec2, hi: Vec2| {
            let off = (lo - at).max(at - hi).max(Vec2::ZERO);
            off.length() < reach
        };
        let mut out = Vec::new();
        if let Some((_, half)) = self.drum {
            let m = self.map_point(eye);
            let round = TAU * self.radius_m;
            let lo = Vec2::splat(MARGIN_M);
            let hi = lo + Vec2::new(round, half * 2.0);
            for turn in [0.0, -round, round] {
                let at = Vec2::new(m.x + turn, m.z);
                if near(at, lo, hi) {
                    out.push((at, [lo, hi]));
                }
            }
            return out;
        }
        let d = eye - self.centre;
        for f in 0..6 {
            let (n, a, b) = self.face_axes(f);
            let ahead = d.dot(n);
            if ahead <= d.length() * 0.2 {
                continue;
            }
            let u = Vec2::new((d.dot(a) / ahead).atan(), (d.dot(b) / ahead).atan());
            let lo = self.face_corner(f);
            let at = lo + (u / FRAC_PI_2 + 0.5) * self.face_m();
            let hi = lo + self.face_m();
            if near(at, lo, hi) {
                out.push((at, [lo, hi]));
            }
        }
        out.truncate(MAX_PARTS);
        out
    }

    /// The frame of the map at `p`: its x, up and z in the world.
    pub fn frame(&self, p: Vec3) -> Mat3 {
        let up = self.up(p);
        let x = match self.drum {
            Some((axis, _)) => up.cross(axis),
            None => {
                let (_, a, _) = self.face_axes(self.face(p));
                (a - up * a.dot(up)).normalize_or(up.any_orthonormal_vector())
            }
        };
        Mat3::from_cols(x, up, x.cross(up))
    }

    /// The same place where `pose` puts it.
    pub(crate) fn moved(&self, pose: crate::lands::Pose) -> Self {
        Self {
            centre: pose.to_world(self.centre),
            drum: self.drum.map(|(axis, half)| (pose.turn * axis, half)),
            ..*self
        }
    }

    /// For the shaders: the centre and the radius (below 0: inside; 0: no
    /// round place), the axis and half the length (0: a ball).
    pub(crate) fn raw(round: Option<Self>) -> [[f32; 4]; 2] {
        round.map_or([[0.0; 4]; 2], |r| {
            let (axis, half) = r.drum.unwrap_or((Vec3::ZERO, 0.0));
            [
                r.centre.extend(r.radius_m * r.sign()).to_array(),
                axis.extend(half).to_array(),
            ]
        })
    }

    /// The farthest the ground reaches from [`Self::centre`], a crust or
    /// hills of `extra_m` included.
    pub(crate) fn reach(&self, extra_m: f32) -> Vec3 {
        let r = self.radius_m + extra_m;
        match self.drum {
            // Across an axis a disc reaches as far as its slant lets it.
            Some((axis, half)) => {
                axis.abs() * (half + extra_m)
                    + (Vec3::ONE - axis * axis).max(Vec3::ZERO).map(f32::sqrt) * r
            }
            None => Vec3::splat(r),
        }
    }
}

/// The ground of a round place, for [`crate::stream::WorldStream::round`].
/// `at` is always a point of the bare shape ([`Round::ground_under`]), so
/// noise in all three directions has no seam anywhere. Called on worker
/// threads; the same point must give the same answer.
pub trait RoundGenerator: Send + Sync + 'static {
    /// Where the place is.
    fn round(&self) -> Round;

    /// Metres of ground above the bare shape at `at`.
    fn height(&self, at: Vec3) -> f32;

    /// The most [`Self::height`] ever is, up or down.
    fn relief_m(&self) -> f32;

    /// Solid (above 0) or open at `p`, metres; `ground` is how far `p` is
    /// below the ground there. Override for caves and arches.
    fn density(&self, p: Vec3, ground: f32) -> f32 {
        let _ = p;
        ground
    }

    /// How thick the shell behind the ground of a hollow place is, and its
    /// end walls.
    fn crust_m(&self) -> f32 {
        24.0
    }

    /// How green the ground is, as [`crate::stream::WorldGenerator::ground_cover`].
    fn green(&self, at: Vec3) -> f32 {
        let _ = at;
        1.0
    }

    /// Long grass and flowers, as [`crate::stream::WorldGenerator::wild`].
    fn wild(&self, at: Vec3) -> f32 {
        let _ = at;
        0.0
    }

    /// Shares of the ground's texture sets, as
    /// [`crate::stream::WorldGenerator::paint`].
    fn paint(&self, at: Vec3) -> [f32; crate::ground_paint::MAX_GROUND_LAYERS] {
        let _ = at;
        [0.0; crate::ground_paint::MAX_GROUND_LAYERS]
    }
}

/// How deep under the ground `p` of a round place is, its shell and end
/// walls included.
pub(crate) fn solid_at(gen: &dyn RoundGenerator, p: Vec3) -> f32 {
    let round = gen.round();
    let altitude = round.altitude(p);
    let mut ground = gen.height(round.ground_under(p)) - altitude;
    let mut bound = f32::INFINITY;
    if let Some((axis, half)) = round.drum {
        let past = (p - round.centre).dot(axis).abs() - half;
        if round.inside {
            ground = ground.max(past);
        }
        bound = if round.inside { gen.crust_m() } else { 0.0 } - past;
    }
    if round.inside {
        bound = bound.min(gen.relief_m() + gen.crust_m() + altitude);
    }
    gen.density(p, ground).min(bound)
}

/// [`Round`] for the shaders, `at` and `axis` as in [`Round::raw`]. Without a
/// round place up is +Y and the map is the world's own x and z; on flat ground
/// set down somewhere ([`crate::lands`]) `at` is a point of it and `axis` its up.
macro_rules! round_wgsl {
    () => {
        r#"
fn round_up(p: vec3<f32>, at: vec4<f32>, axis: vec4<f32>) -> vec3<f32> {
    if at.w == 0.0 {
        return select(axis.xyz, vec3<f32>(0.0, 1.0, 0.0), all(axis.xyz == vec3<f32>(0.0)));
    }
    var d = p - at.xyz;
    d -= axis.xyz * dot(d, axis.xyz);
    let l = length(d);
    return select(vec3<f32>(0.0, 1.0, 0.0), d * (sign(at.w) / max(l, 1e-6)), l > 1e-6);
}

fn round_altitude(p: vec3<f32>, at: vec4<f32>, axis: vec4<f32>) -> f32 {
    if at.w == 0.0 {
        return select(dot(p - at.xyz, axis.xyz), p.y, all(axis.xyz == vec3<f32>(0.0)));
    }
    var d = p - at.xyz;
    d -= axis.xyz * dot(d, axis.xyz);
    return length(d) * sign(at.w) - at.w;
}

// The face of a ball's map `d` (from the middle) falls on.
fn round_face(d: vec3<f32>) -> i32 {
    let a = abs(d);
    if a.x >= a.y && a.x >= a.z {
        return select(0, 1, d.x < 0.0);
    }
    if a.y >= a.z {
        return select(2, 3, d.y < 0.0);
    }
    return select(4, 5, d.z < 0.0);
}

fn round_face_axes(f: i32, side: f32) -> mat3x3<f32> {
    let k = f / 2;
    var n = vec3<f32>(0.0);
    n[k] = select(1.0, -1.0, (f & 1) == 1);
    var a = vec3<f32>(0.0);
    a[(k + 1) % 3] = 1.0;
    return mat3x3<f32>(a, n, cross(a, n * side));
}

const ROUND_MARGIN: f32 = 12.0;

fn round_face_corner(f: i32, face_m: f32) -> vec2<f32> {
    return vec2<f32>(f32(f % 3), f32(f / 3)) * (face_m + 2.0 * ROUND_MARGIN) + ROUND_MARGIN;
}

// The two directions across a drum's axis (Vec3::any_orthonormal_vector).
fn round_drum_axes(axis: vec3<f32>, side: f32) -> mat2x3<f32> {
    let s = select(1.0, -1.0, axis.z < 0.0);
    let k = -1.0 / (s + axis.z);
    let a = vec3<f32>(axis.x * axis.y * k, s + axis.y * axis.y * k, -axis.y);
    return mat2x3<f32>(a, cross(axis, a) * -side);
}

// The map's point (x, altitude, z) of `p`, on face `f` of a ball even where
// that is past the face's edge.
fn round_map_on(p: vec3<f32>, f: i32, at: vec4<f32>, axis: vec4<f32>) -> vec3<f32> {
    let d = p - at.xyz;
    let r = abs(at.w);
    let h = round_altitude(p, at, axis);
    if axis.w > 0.0 {
        let ab = round_drum_axes(axis.xyz, sign(at.w));
        let turn = atan2(dot(d, ab[1]), dot(d, ab[0]));
        return vec3<f32>((turn + 3.14159265) * r + ROUND_MARGIN, h, dot(d, axis.xyz) + axis.w + ROUND_MARGIN);
    }
    let m = round_face_axes(f, sign(at.w));
    let q = vec2<f32>(dot(d, m[0]), dot(d, m[2])) / max(dot(d, m[1]), 1e-6);
    let face_m = r * 1.57079633;
    let xz = round_face_corner(f, face_m) + (atan(q) / 1.57079633 + 0.5) * face_m;
    return vec3<f32>(xz.x, h, xz.y);
}

fn round_map(p: vec3<f32>, at: vec4<f32>, axis: vec4<f32>) -> vec3<f32> {
    return round_map_on(p, round_face(p - at.xyz), at, axis);
}

// The face whose part of the map a point of it lies in.
fn round_map_face(xz: vec2<f32>, at: vec4<f32>) -> i32 {
    let pitch = abs(at.w) * 1.57079633 + 2.0 * ROUND_MARGIN;
    let c = clamp(floor(xz / pitch), vec2<f32>(0.0), vec2<f32>(2.0, 1.0));
    return i32(c.y) * 3 + i32(c.x);
}

fn round_from_map(m: vec3<f32>, at: vec4<f32>, axis: vec4<f32>) -> vec3<f32> {
    let side = sign(at.w);
    let r = abs(at.w) + m.y * side;
    if axis.w > 0.0 {
        let ab = round_drum_axes(axis.xyz, side);
        let turn = (m.x - ROUND_MARGIN) / abs(at.w) - 3.14159265;
        return at.xyz + (ab[0] * cos(turn) + ab[1] * sin(turn)) * r + axis.xyz * (m.z - ROUND_MARGIN - axis.w);
    }
    let f = round_map_face(m.xz, at);
    let a = round_face_axes(f, side);
    let face_m = abs(at.w) * 1.57079633;
    let u = tan(((m.xz - round_face_corner(f, face_m)) / face_m - 0.5) * 1.57079633);
    return at.xyz + normalize(a[1] + a[0] * u.x + a[2] * u.y) * r;
}

// x, up and z of the map at `p` in the world, for face `f`.
fn round_frame(p: vec3<f32>, f: i32, at: vec4<f32>, axis: vec4<f32>) -> mat3x3<f32> {
    let up = round_up(p, at, axis);
    var x = cross(up, axis.xyz);
    if axis.w <= 0.0 {
        let a = round_face_axes(f, sign(at.w))[0];
        x = normalize(a - up * dot(a, up));
    }
    return mat3x3<f32>(x, up, cross(x, up));
}
"#
    };
}
pub(crate) use round_wgsl;

#[cfg(test)]
mod tests {
    use super::*;

    fn places() -> [Round; 4] {
        let c = Vec3::new(30.0, -20.0, 7.0);
        let axis = Vec3::new(0.3, 0.2, -0.8).normalize();
        [
            Round::moon(c, 60.0),
            Round::hollow(c, 200.0),
            Round::drum(c, axis, 90.0, 400.0),
            Round::drum(c, axis, 90.0, 400.0).outside(),
        ]
    }

    /// Paint, grass and digging all meet on this map.
    #[test]
    fn every_place_has_one_point_on_the_map_and_comes_back() {
        let mut rng = crate::rng::SplitMix64::new(3);
        for round in places() {
            for _ in 0..300 {
                let mut r = || rng.range(-1.0, 1.0);
                let p = round.centre + Vec3::new(r(), r(), r()).normalize_or(Vec3::X) * 80.0;
                let m = round.map_point(p);
                let back = round.from_map(m);
                assert!(back.distance(p) < 0.01, "{round:?}: {p} {m} {back}");
                assert!(m.x > 0.0 && m.z > 0.0 && m.x.max(m.z) < round.map_side());
                // The frame is right-handed and goes along with the map.
                let f = round.frame(p);
                assert!((f.determinant() - 1.0).abs() < 1e-4);
                let ground = round.ground_under(p);
                let q = round.map_point(ground + f.x_axis * 0.05);
                let o = round.map_point(ground);
                assert!(q.x > o.x, "{round:?}: x goes the wrong way");
                let q = round.map_point(ground + f.z_axis * 0.05);
                assert!(q.z > o.z, "{round:?}: z goes the wrong way");
                assert!((round.altitude(round.stand(p, 3.0, 40.0).position) - 3.0).abs() < 0.01);
            }
        }
    }

    #[test]
    fn up_points_out_of_a_moon_and_into_a_drum() {
        let [moon, hollow, drum, hull] = places();
        let p = moon.centre + Vec3::X * 70.0;
        assert!(moon.up(p).distance(Vec3::X) < 1e-6 && (moon.altitude(p) - 10.0).abs() < 1e-4);
        assert!(hollow.up(p).distance(Vec3::NEG_X) < 1e-6);
        let (axis, _) = drum.drum.expect("a drum");
        assert!(drum.up(p).dot(axis).abs() < 1e-6);
        assert!(drum.up(p).distance(-hull.up(p)) < 1e-6);
        assert!(Round::moon(Vec3::ZERO, f32::NAN).validate().is_err());
    }

    struct Bumps(Round);
    impl RoundGenerator for Bumps {
        fn round(&self) -> Round {
            self.0
        }
        fn height(&self, at: Vec3) -> f32 {
            (at.x * 0.1).sin() * 2.0
        }
        fn relief_m(&self) -> f32 {
            2.0
        }
    }

    #[test]
    fn a_hollow_place_is_open_inside_and_ends() {
        for round in places() {
            let gen = Bumps(round);
            let p = round.ground_under(round.centre + Vec3::X * 50.0);
            let up = round.up(p);
            assert!(solid_at(&gen, p + up * 3.0) < 0.0, "{round:?}");
            assert!(solid_at(&gen, p - up * 3.0) > 0.0, "{round:?}");
            let far = round.centre + round.reach(40.0);
            assert!(solid_at(&gen, far) < 0.0, "{round:?} never ends");
        }
    }
}
