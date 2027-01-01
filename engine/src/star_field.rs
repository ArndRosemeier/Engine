//! A galaxy's stars with their true places, made up from a seed: the sky from
//! any of them, and which ones are near.
//!
//! A [`StarField`] holds no list. Every star is worked out from the cell of
//! space it lies in, so a whole galaxy takes no memory, and the star seen
//! from one place as a faint dot is the very one that a ship finds when it
//! gets there. As many bright and faint ones are made as there are round the
//! real sun, and they thin out above a disk ([`StarField::disk`]).
//!
//! A game adds the stars it has names for ([`StarField::add`]), and keeps the
//! made-up ones away from where it knows them all ([`StarField::leave_out`]).
//!
//! Places are in light years. Their axes are those of a
//! [`crate::star_system::SpaceFrame::System`], so the sky needs no turning.
//!
//! ```
//! use engine::prelude::*;
//! # fn demo() -> EngineResult<()> {
//! let mut field = StarField::new(7).disk(DVec3::new(0.0, 0.0, 26_000.0), DVec3::Y, 8_000.0, 1_000.0);
//! let home = field.add(DVec3::ZERO, 4.8, 5800.0)?;
//! // What can be reached from here, and the sky over there.
//! let near = field.near(DVec3::ZERO, 20.0);
//! let goal = near.iter().find(|s| s.id != home).unwrap();
//! let sky = SpaceSky::new(field.sky_from(goal.at, 7.0));
//! # Ok(()) }
//! # demo().unwrap();
//! ```

use crate::error::{EngineError, EngineResult};
use crate::rng::{mix64, SplitMix64};
use crate::space_sky::{SkyStar, MAX_SKY_STARS};
use glam::{DVec3, IVec3};

/// Light years in a parsec.
const PARSEC: f64 = 3.261_56;
/// Dust between the stars, in magnitudes a light year.
const DUST: f64 = 0.7 / 3261.56;
/// Closer than this to a place a star is that place's own sun, light years.
const OWN_LY: f64 = 0.02;
/// How many stars a cell holds on the average where there are as many as
/// round the sun.
const A_CELL: f64 = 1.5;
/// The brightest kind of star made, in absolute magnitudes.
const FIRST: i32 = -6;
/// How many there are of each magnitude from [`FIRST`] on, as the power of
/// ten of their number in a cubic parsec round the sun.
const MANY: [f64; 23] = [
    -7.6, -7.0, -6.4, -5.9, -5.3, -4.6, -4.0, -3.5, -3.1, -2.75, -2.6, -2.5, -2.5, -2.5, -2.4,
    -2.3, -2.1, -2.0, -1.9, -1.95, -2.0, -2.1, -2.2,
];

/// Names one star of a [`StarField`], the same in every run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StarId {
    /// One the game added, in that order.
    Listed(u32),
    /// One made up: its kind, its cell, its number in there.
    Made { kind: u8, cell: [i32; 3], n: u8 },
}

impl StarId {
    /// A seed for all that is made up about this star: its planets, its name.
    pub fn seed(self) -> u64 {
        match self {
            Self::Listed(n) => mix64(u64::from(n) ^ 0x51a2),
            Self::Made { kind, cell, n } => {
                let first = u64::from(kind) << 8 | u64::from(n);
                let on = |s: u64, c: i32| mix64(s ^ u64::from(c as u32));
                cell.into_iter().fold(mix64(first ^ 0x9e37), on)
            }
        }
    }
}

/// A star with its place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldStar {
    pub id: StarId,
    /// Light years.
    pub at: DVec3,
    /// Absolute magnitude: how bright it looks from 32.6 light years. The
    /// sun has 4.8, a red dwarf 12, a giant -5.
    pub magnitude: f32,
    pub kelvin: f32,
}

impl FieldStar {
    /// As it shows in the sky of `place`.
    pub fn seen_from(&self, place: DVec3) -> SkyStar {
        let to = self.at - place;
        let far = to.length().max(1e-6);
        let magnitude = f64::from(self.magnitude) + dimmer(far);
        SkyStar::new((to / far).as_vec3(), magnitude as f32, self.kelvin)
    }

    /// Its light beside the sun's.
    pub fn suns_of_light(&self) -> f32 {
        10f32.powf(0.4 * (4.83 - self.magnitude))
    }
}

/// By how many magnitudes a star looks fainter from `ly` off than it is.
fn dimmer(ly: f64) -> f64 {
    5.0 * (ly / (10.0 * PARSEC)).log10() + ly * DUST
}

/// From how far off a star of `magnitude` is still seen down to `faintest`.
fn seen_within(magnitude: f64, faintest: f64) -> f64 {
    let (mut near, mut far) = (0.0, 1.0e5);
    for _ in 0..40 {
        let mid = (near + far) * 0.5;
        if magnitude + dimmer(mid) < faintest {
            near = mid;
        } else {
            far = mid;
        }
    }
    near
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Disk {
    centre: DVec3,
    pole: DVec3,
    scale: f64,
    half: f64,
}

/// The stars of a galaxy. See the [module](self).
#[derive(Clone, Debug, PartialEq)]
pub struct StarField {
    seed: u64,
    disk: Option<Disk>,
    listed: Vec<FieldStar>,
    left_out: Vec<(DVec3, f64)>,
}

impl StarField {
    /// The same number of stars everywhere, as many as round the sun.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            disk: None,
            listed: Vec::new(),
            left_out: Vec::new(),
        }
    }

    /// Lay them in a disk round `centre`. Going outwards there are 2.7 times
    /// fewer every `scale_ly`, and going off its plane every `half_ly` (young
    /// bright ones keep closer to it). At the zero of all places there are as
    /// many as round the sun.
    pub fn disk(mut self, centre: DVec3, pole: DVec3, scale_ly: f64, half_ly: f64) -> Self {
        self.disk = Some(Disk {
            centre,
            pole: pole.normalize_or(DVec3::Y),
            scale: scale_ly.max(1.0),
            half: half_ly.max(1.0),
        });
        self
    }

    /// Make up none within `radius_ly` of `centre`: the game adds those.
    pub fn leave_out(mut self, centre: DVec3, radius_ly: f64) -> Self {
        self.left_out.push((centre, radius_ly));
        self
    }

    /// Put in a star of the game's own: its place, its absolute magnitude and
    /// how hot it is.
    ///
    /// # Errors
    /// When one of them is not a number.
    pub fn add(&mut self, at: DVec3, magnitude: f32, kelvin: f32) -> EngineResult<StarId> {
        if !at.is_finite() || !magnitude.is_finite() || !kelvin.is_finite() {
            return Err(EngineError::InvalidValue(
                "a star needs a place, a magnitude and a temperature".into(),
            ));
        }
        let id = StarId::Listed(self.listed.len() as u32);
        self.listed.push(FieldStar {
            id,
            at,
            magnitude,
            kelvin,
        });
        Ok(id)
    }

    /// The star of that name.
    pub fn star(&self, id: StarId) -> Option<FieldStar> {
        match id {
            StarId::Listed(n) => self.listed.get(n as usize).copied(),
            StarId::Made { kind, cell, .. } => {
                let mut found = None;
                if usize::from(kind) < MANY.len() {
                    self.cell(usize::from(kind), IVec3::from(cell), &mut |s| {
                        if s.id == id {
                            found = Some(s);
                        }
                    });
                }
                found
            }
        }
    }

    /// All stars within `radius_ly` of `place`, the nearest first. Round the
    /// sun there are some 15 within 12 light years, and 500 within 40.
    pub fn near(&self, place: DVec3, radius_ly: f64) -> Vec<FieldStar> {
        let mut out = Vec::new();
        let mut take = |s: FieldStar| {
            if s.at.distance_squared(place) <= radius_ly * radius_ly {
                out.push(s);
            }
        };
        self.listed.iter().for_each(|s| take(*s));
        for kind in 0..MANY.len() {
            self.ball(kind, place, radius_ly, &mut take);
        }
        out.sort_by(|a, b| {
            let far = |s: &FieldStar| s.at.distance_squared(place);
            far(a).total_cmp(&far(b))
        });
        out
    }

    /// The sky of `place`: all stars that look brighter than `faintest` (an
    /// eye sees down to 6.5; 7.5 makes a full sky of some 20 000). The star
    /// one is at is left out, as it is a sun there. Takes some milliseconds:
    /// ask for it on a background thread and give it to
    /// [`crate::space_sky::SpaceSky::new`].
    pub fn sky_from(&self, place: DVec3, faintest: f32) -> Vec<SkyStar> {
        let mut out: Vec<SkyStar> = Vec::new();
        let mut take = |s: FieldStar| {
            let seen = s.seen_from(place);
            let own = s.at.distance_squared(place) < OWN_LY * OWN_LY;
            if seen.magnitude <= faintest && !own {
                out.push(seen);
            }
        };
        self.listed.iter().for_each(|s| take(*s));
        for kind in 0..MANY.len() {
            let brightest = f64::from(FIRST + kind as i32) - 0.5;
            let reach = seen_within(brightest, f64::from(faintest));
            self.ball(kind, place, reach, &mut take);
        }
        if out.len() > MAX_SKY_STARS {
            out.sort_by(|a, b| a.magnitude.total_cmp(&b.magnitude));
            out.truncate(MAX_SKY_STARS);
        }
        out
    }

    /// How many there are at a place, beside the zero of all places.
    fn crowd(&self, kind: usize, at: DVec3) -> f64 {
        let Some(d) = self.disk else {
            return 1.0;
        };
        // Bright stars die young, before they have strayed off the plane.
        let half = d.half * if kind < 5 { 0.35 } else { 1.0 };
        let off = |p: DVec3| {
            let to = p - d.centre;
            let high = to.dot(d.pole);
            (to - d.pole * high).length() / d.scale + high.abs() / half
        };
        (off(DVec3::ZERO) - off(at)).exp().min(40.0)
    }

    /// The side of a kind's cells, light years.
    fn side(kind: usize) -> f64 {
        (A_CELL / 10f64.powf(MANY[kind])).cbrt() * PARSEC
    }

    /// Every star of a kind in the cells that touch a ball.
    fn ball(&self, kind: usize, place: DVec3, radius: f64, take: &mut impl FnMut(FieldStar)) {
        let side = Self::side(kind);
        let lo = ((place - radius) / side).floor().as_ivec3();
        let hi = ((place + radius) / side).floor().as_ivec3();
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    let cell = IVec3::new(x, y, z);
                    let min = cell.as_dvec3() * side;
                    let close = place.clamp(min, min + side);
                    if close.distance_squared(place) <= radius * radius {
                        self.cell(kind, cell, take);
                    }
                }
            }
        }
    }

    /// The stars of one cell.
    fn cell(&self, kind: usize, cell: IVec3, take: &mut impl FnMut(FieldStar)) {
        let side = Self::side(kind);
        let many = A_CELL * self.crowd(kind, (cell.as_dvec3() + 0.5) * side);
        if many < 1e-4 {
            return;
        }
        let first = StarId::Made {
            kind: kind as u8,
            cell: cell.to_array(),
            n: 0,
        };
        let mut rng = SplitMix64::new(first.seed() ^ mix64(self.seed));
        let count = many.floor() as u8 + u8::from(rng.chance(many.fract() as f32));
        for n in 0..count {
            let [x, y, z] = [(); 3].map(|()| f64::from(rng.unit()));
            let at = (cell.as_dvec3() + DVec3::new(x, y, z)) * side;
            let magnitude = (FIRST + kind as i32) as f32 + rng.range(-0.5, 0.5);
            let (giant, warm) = (rng.unit(), rng.range(0.94, 1.06));
            let out = |&(c, r): &(DVec3, f64)| at.distance_squared(c) < r * r;
            if self.left_out.iter().any(out) {
                continue;
            }
            take(FieldStar {
                id: StarId::Made {
                    kind: kind as u8,
                    cell: cell.to_array(),
                    n,
                },
                at,
                magnitude,
                kelvin: heat(magnitude, giant) * warm,
            });
        }
    }
}

/// How hot a star of a magnitude is. Of the bright ones a share are old and
/// swollen, and so cooler than their light says (`giant`, 0 to 1, picks).
fn heat(magnitude: f32, giant: f32) -> f32 {
    let share = match magnitude {
        m if m < -2.5 => 0.3,
        m if m < 2.0 => 0.55,
        _ => 0.0,
    };
    if giant < share {
        return 3500.0 + 1600.0 * giant / share;
    }
    // Magnitudes and heat along the main sequence.
    const ROW: [(f32, f32); 9] = [
        (-6.0, 36_000.0),
        (-3.0, 23_000.0),
        (0.0, 11_500.0),
        (2.0, 8600.0),
        (4.0, 6300.0),
        (5.0, 5700.0),
        (8.0, 4100.0),
        (11.0, 3400.0),
        (16.0, 2700.0),
    ];
    let next = ROW.iter().position(|r| r.0 > magnitude).unwrap_or(8).max(1);
    let (a, b) = (ROW[next - 1], ROW[next]);
    let t = ((magnitude - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    a.1 * (b.1 / a.1).powf(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field() -> StarField {
        StarField::new(3).disk(DVec3::new(0.0, 0.0, 26_000.0), DVec3::Y, 8_000.0, 1_000.0)
    }

    #[test]
    fn a_star_is_found_again_where_it_was_seen() {
        let f = field();
        let here = DVec3::new(40.0, -12.0, 900.0);
        let near = f.near(here, 15.0);
        assert!((5..120).contains(&near.len()), "{}", near.len());
        for s in &near {
            assert_eq!(f.star(s.id), Some(*s));
            // From its own place it is gone from the sky, from here it is the same.
            assert!(f.near(s.at, 1.0).contains(s));
            // No two of them are farther apart than the ball is wide.
            let back = f.near(s.at, 30.0);
            assert!(back.contains(&near[0]));
        }
    }

    #[test]
    fn the_games_own_stars_stand_alone_where_it_says_so() {
        let mut f = field().leave_out(DVec3::ZERO, 20.0);
        let sun = f.add(DVec3::ZERO, 4.83, 5800.0).unwrap();
        let other = f.add(DVec3::X * 8.6, 1.4, 9900.0).unwrap();
        let near: Vec<StarId> = f.near(DVec3::ZERO, 19.0).iter().map(|s| s.id).collect();
        assert_eq!(near, [sun, other]);
        assert!(f.add(DVec3::NAN, 0.0, 5000.0).is_err());
    }

    #[test]
    #[ignore = "full"]
    fn a_sky_has_as_many_stars_as_ours_and_leaves_its_sun_out() {
        let f = field();
        let star = f.near(DVec3::ZERO, 10.0)[0];
        let sky = f.sky_from(star.at, 6.5);
        // 9000 over our heads, give or take.
        assert!((4000..18_000).contains(&sky.len()), "{}", sky.len());
        assert!(sky.iter().all(|s| s.magnitude > -12.0));
        let bright = sky.iter().filter(|s| s.magnitude < 1.5).count();
        assert!((6..70).contains(&bright), "{bright}");
    }
}
