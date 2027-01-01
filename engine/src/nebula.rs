//! Nebulae in the sky of open space: clouds of glowing gas and dust as large
//! as one likes, each made from a seed and a few numbers.
//!
//! A nebula is a real cloud in depth, marched once into a picture as sharp
//! as the screen, a little in every frame. While one travels
//! ([`crate::space_sky::SpaceSky::moved`]) it is made anew from where one is
//! then, so its pillars shift before each other.

use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::space_sky::SkyStar;
use glam::{Mat3, Quat, Vec3};

/// Most nebulae in one sky.
pub const MAX_NEBULAE: usize = 4;
/// The nearest the eye comes to a nebula's middle, in its radii: the picture
/// holds it from outside only.
const NEAREST: f32 = 1.15;

/// What kind of cloud a [`Nebula`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NebulaKind {
    /// Where stars are born: a bubble of glowing gas that the young stars in
    /// its middle blew into a cloud, with pillars of dust that point at them.
    Nursery,
    /// What is left of a star that burst: torn sheets and threads on a shell.
    Remnant,
    /// The coat of a dying star: a bright ring with knots, and a wide halo.
    Ring,
    /// Cold dust that gives no light and hides what lies behind it.
    Dark,
}

/// A nebula of a [`crate::space_sky::SpaceSky`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nebula {
    pub kind: NebulaKind,
    pub seed: u32,
    /// Where its middle stands from the middle of the star list.
    pub toward: Vec3,
    /// How far off, in the unit of the stars' (`SkyStar::away`). 0: so far
    /// that travelling never shifts it.
    pub away: f32,
    /// Half its width, in degrees, seen from the middle of the list.
    pub radius_deg: f32,
    /// How it is turned in itself. The open side of a nursery and the axis
    /// of a ring look at the middle of the star list when this is the
    /// identity.
    pub turn: Quat,
    /// The glow far from its stars (hydrogen, red), near them (oxygen, teal)
    /// and of the skin of its dust (orange).
    pub colors: [Color; 3],
    /// How bright it is: 1 as in a long exposure, 0.1 as an eye sees it.
    pub brightness: f32,
    /// How much its dust hides, 1 the usual.
    pub dust: f32,
}

impl Nebula {
    pub fn new(kind: NebulaKind, seed: u32, toward: impl Into<Vec3>, radius_deg: f32) -> Self {
        Self {
            kind,
            seed,
            toward: toward.into().normalize_or(Vec3::Z),
            away: 0.0,
            radius_deg,
            turn: Quat::IDENTITY,
            colors: [
                Color::rgb(237, 89, 84),
                Color::rgb(89, 188, 196),
                Color::rgb(255, 188, 124),
            ],
            brightness: 0.5,
            dust: 1.0,
        }
    }

    pub fn away(mut self, away: f32) -> Self {
        self.away = away;
        self
    }

    pub fn turn(mut self, turn: Quat) -> Self {
        self.turn = turn;
        self
    }

    pub fn colors(mut self, far: Color, near: Color, dust: Color) -> Self {
        self.colors = [far, near, dust];
        self
    }

    pub fn brightness(mut self, brightness: f32) -> Self {
        self.brightness = brightness;
        self
    }

    /// The young blue stars in the middle of a nursery, to add to the sky's
    /// star list: `count` of them, a few bright and the rest faint.
    pub fn stars(&self, count: usize) -> Vec<SkyStar> {
        let mut rng = crate::rng::SplitMix64::new(u64::from(self.seed) ^ 0x6e65_6275);
        let wide = self.radius_deg.to_radians().sin() * 0.16;
        (0..count)
            .map(|i| {
                let mut at = || rng.range(-1.0, 1.0);
                let spread = Vec3::new(at() * at(), at() * at(), at() * at());
                let place = self.toward + spread * wide;
                let share = (i as f32 + 0.5) / count as f32;
                let heat = 34_000.0 - 20_000.0 * share;
                let mut star = SkyStar::new(place, -1.0 + 5.5 * share.sqrt(), heat);
                star.away = self.away * 0.97; // before the gas, not behind it
                star
            })
            .collect()
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        let within = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        let dir = self.toward.is_finite() && self.toward.length_squared() > 1e-12;
        if dir
            && within(self.away, 0.0, 1.0e9)
            && within(self.radius_deg, 0.05, 50.0)
            && self.turn.is_finite()
            && self.turn.is_normalized()
            && within(self.brightness, 0.0, 100.0)
            && within(self.dust, 0.0, 10.0)
        {
            return Ok(());
        }
        Err(EngineError::InvalidValue(
            "nebula: a direction, away from 0 up, radius 0.05..50 degrees, a turn of length 1, brightness 0..100, dust 0..10"
                .into(),
        ))
    }

    /// Where the eye is when it has gone `moved` from the middle of the list.
    pub(crate) fn seen_from(&self, moved: Vec3) -> Sight {
        let toward = self.toward.normalize_or(Vec3::Z);
        let (away, moved) = match self.away {
            a if a > 0.0 => (a, moved),
            _ => (1.0, Vec3::ZERO),
        };
        let radius = away * self.radius_deg.to_radians().sin();
        let side = toward.any_orthonormal_vector();
        // Upright by the list's own Y where that says anything.
        let side = Vec3::Y.cross(toward).try_normalize().unwrap_or(side);
        let axes = Mat3::from_cols(side, toward.cross(side), toward) * Mat3::from_quat(self.turn);
        let eye = axes.transpose() * (moved - toward * away) / radius;
        let far = eye.length().max(NEAREST);
        let eye = eye.normalize_or(Vec3::NEG_Z) * far;
        let ahead = -eye / far;
        let up = axes.transpose() * toward.cross(side);
        let right = up
            .cross(ahead)
            .try_normalize()
            .unwrap_or(ahead.any_orthonormal_vector());
        Sight {
            eye,
            own: Mat3::from_cols(right, ahead.cross(right), ahead),
            sky: axes * Mat3::from_cols(right, ahead.cross(right), ahead),
            half: (1.0 / far).asin().tan(),
        }
    }
}

/// A nebula as one sees it from somewhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sight {
    /// The eye in the nebula's own axes, in its radii from its middle.
    pub eye: Vec3,
    /// The picture's right, up and ahead: in the nebula's own axes, and in
    /// those of the star list.
    pub own: Mat3,
    pub sky: Mat3,
    /// Half the picture's width at a distance of 1.
    pub half: f32,
}

impl Sight {
    /// Whether a picture made from `self` no longer does for `now`: its
    /// parts stand otherwise before each other.
    pub fn is_stale(&self, now: &Self) -> bool {
        let (a, b) = (self.eye.length(), now.eye.length());
        let turned = (self.eye / a).dot(now.eye / b) < 0.02_f32.cos();
        turned || (a / b).max(b / a) > 1.08
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nebula_is_seen_at_its_place_and_from_where_one_went() {
        let n = Nebula::new(NebulaKind::Nursery, 1, (0.0, 0.0, 1.0), 30.0).away(100.0);
        let home = n.seen_from(Vec3::ZERO);
        // Twice its radius away, its open side (-z) towards the eye.
        assert!((home.eye - Vec3::new(0.0, 0.0, -2.0)).length() < 1e-4);
        assert!((home.sky.z_axis - Vec3::Z).length() < 1e-5);
        assert!((home.half - 30.0_f32.to_radians().tan()).abs() < 1e-4);
        assert!(!home.is_stale(&n.seen_from(Vec3::X * 0.5)));
        let aside = n.seen_from(Vec3::X * 20.0);
        assert!(home.is_stale(&aside) && aside.sky.z_axis.x < -0.1);
        // Right in it the picture is still one from outside.
        assert!(n.seen_from(Vec3::Z * 99.0).half.is_finite());
        let fixed = Nebula { away: 0.0, ..n };
        assert_eq!(fixed.seen_from(Vec3::X * 1e6), fixed.seen_from(Vec3::ZERO));
    }
}
