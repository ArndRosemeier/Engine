//! Birds in the air that one reads from afar: a circle over a carcass or a
//! battlefield ([`Critters::set_circles`]), and birds that burst out of a
//! wood or a field because somebody walks there ([`Critters::flush`]).
//!
//! Where each bird is follows from the seed and the time alone, so a circle
//! costs a few places a frame, however far off it is.

use super::{
    dice, frame_for, BirdLook, CritterGround, Critters, Habitat, Rng, Surface, BIRDS, BUTTERFLIES,
    FOLDED, FRAMES,
};
use crate::ease::s_curve;
use crate::error::{EngineError, EngineResult};
use crate::flat;
use crate::mesh::Mesh;
use crate::place::Place;
use crate::rng::smoothstep;
use glam::Vec3;
use std::f32::consts::{PI, TAU};

/// Kinds of bird that wheel in the air.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wheeler {
    /// Black: crows of field and wood, ravens in the snow.
    Crow,
    /// Brown, broad in the wing, and higher up than the others: dry country.
    Vulture,
    /// White and grey: the coast.
    Gull,
    /// Low, quick and never gliding: caves, and the open by night.
    Bat,
}

/// Birds circling over a spot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BirdCircle {
    /// What they circle over, on the ground.
    pub at: Vec3,
    pub kind: Wheeler,
    /// How many, up to 24.
    pub count: u32,
    /// How long they have been there when they are first shown (s): from 0
    /// they come in one after the other, past a minute all are there.
    pub since_s: f32,
}

/// How a kind looks and flies.
struct Way {
    look: BirdLook,
    /// Half its span and the depth of its wings, in body lengths.
    wings: Wings,
    /// Rings from the narrowest to the widest, and heights over the ground (m).
    ring_m: [f32; 2],
    high_m: [f32; 2],
    mps: f32,
    beat_hz: f32,
    /// The share of its time it beats its wings.
    beats: f32,
    /// How many times its size it is drawn at 300 m off, or nobody would see
    /// what the birds say.
    far: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Wings {
    pub half: f32,
    pub deep: f32,
}

/// The wings of the birds that peck in the grass.
pub(super) const SMALL_WINGS: Wings = Wings {
    half: 0.75,
    deep: 1.0,
};

const WAYS: [Way; 4] = [
    Way {
        look: BirdLook {
            back: [24, 24, 28],
            belly: [32, 31, 35],
            wing: [20, 20, 24],
            head: [22, 22, 27],
            length: 0.5,
            town: true,
        },
        wings: Wings {
            half: 1.0,
            deep: 1.25,
        },
        ring_m: [7.0, 17.0],
        high_m: [20.0, 40.0],
        mps: 8.0,
        beat_hz: 4.0,
        beats: 0.45,
        far: 4.2,
    },
    Way {
        look: BirdLook {
            back: [74, 56, 42],
            belly: [96, 74, 56],
            wing: [48, 37, 30],
            head: [196, 168, 150],
            length: 0.95,
            town: true,
        },
        wings: Wings {
            half: 1.35,
            deep: 1.7,
        },
        ring_m: [12.0, 26.0],
        high_m: [32.0, 58.0],
        mps: 9.0,
        beat_hz: 2.4,
        beats: 0.12,
        far: 2.4,
    },
    Way {
        look: BirdLook {
            back: [168, 176, 186],
            belly: [240, 240, 238],
            wing: [176, 184, 194],
            head: [244, 244, 242],
            length: 0.6,
            town: true,
        },
        wings: Wings {
            half: 1.2,
            deep: 0.85,
        },
        ring_m: [7.0, 20.0],
        high_m: [18.0, 34.0],
        mps: 9.0,
        beat_hz: 3.2,
        beats: 0.35,
        far: 3.6,
    },
    Way {
        look: BirdLook {
            back: [44, 34, 30],
            belly: [58, 46, 40],
            wing: [34, 26, 24],
            head: [40, 30, 27],
            length: 0.13,
            town: true,
        },
        wings: Wings {
            half: 1.7,
            deep: 1.8,
        },
        ring_m: [3.0, 8.0],
        high_m: [3.0, 7.0],
        mps: 7.0,
        beat_hz: 9.0,
        beats: 1.0,
        far: 2.5,
    },
];

/// One comes in after the other (s), and each takes this long to its ring.
const COMES_EVERY_S: f32 = 3.0;
const COMES_S: f32 = 10.0;
/// So long they take to break up (s), and how far out and up they go (m).
const LEAVES_S: f32 = 14.0;
const LEAVES_M: [f32; 2] = [110.0, 35.0];
/// A burst of birds is down again after this long (s), so far off (m).
const FLUSH_S: f32 = 13.0;
const FLUSH_M: f32 = 45.0;
/// How high the crowns of a wood stand, where birds rise from and settle (m).
const CROWNS_M: f32 = 9.0;
/// A circle is the same one while it moves less than this (m).
const SAME_M: f32 = 3.0;
const MOST: u32 = 24;

#[derive(Default)]
pub(super) struct Wheels {
    circles: Vec<Ring>,
    bursts: Vec<Burst>,
}

struct Ring {
    circle: BirdCircle,
    seed: u64,
    age: f32,
    /// How long ago they began to leave (s).
    leaves: Option<f32>,
}

struct Burst {
    from: Vec3,
    to: Vec3,
    kind: Wheeler,
    count: u32,
    seed: u64,
    age: f32,
}

/// Where a bird is, and how much of its full size it is drawn at: it grows
/// out of the haze and is lost in it.
type Seen = (Vec3, f32);

/// The meshes come after those of the birds in the grass.
pub(super) fn meshes(frame_angle: impl Fn(usize) -> f32) -> EngineResult<Vec<Vec<Mesh>>> {
    let of = |w: &Way| {
        (0..FRAMES)
            .map(|f| super::bird_mesh(&w.look, w.wings, frame_angle(f), f == FOLDED))
            .collect()
    };
    WAYS.iter().map(of).collect()
}

pub(super) const KINDS: usize = WAYS.len();

impl Ring {
    fn bird(&self, i: u32, t: f32) -> Option<Seen> {
        let way = &WAYS[self.circle.kind as usize];
        let mut rng = bird_dice(self.seed, i);
        let here = t - i as f32 * COMES_EVERY_S;
        if here <= 0.0 {
            return None;
        }
        let out = 1.0 - s_curve((here / COMES_S).min(1.0));
        let gone = self.leaves.map_or(0.0, |s| {
            s_curve(((s + t - self.age) / LEAVES_S).clamp(0.0, 1.0))
        });
        let ring = rng.range(way.ring_m[0], way.ring_m[1]);
        let high = rng.range(way.high_m[0], way.high_m[1]);
        // Now and then one goes round against the others.
        let turn = if rng.unit() < 0.15 { -1.0 } else { 1.0 } * way.mps / ring;
        let angle = rng.unit() * TAU + turn * t;
        let r = ring * (1.0 + 0.15 * (t * 0.21 + angle * 0.1).sin()) + (out + gone) * LEAVES_M[0];
        let y = high + 1.5 * (t * 0.37 + ring).sin() + out * 10.0 + gone * LEAVES_M[1];
        let sway = Vec3::new((t * 0.05).sin(), 0.0, (t * 0.037).cos()) * ring * 0.3;
        let size = (here / 2.0).min(1.0) * (1.0 - smoothstep(0.75, 1.0, gone));
        Some((
            self.circle.at + sway + Vec3::new(angle.sin() * r, y, angle.cos() * r),
            size,
        ))
    }
}

impl Burst {
    fn bird(&self, i: u32, t: f32) -> Option<Seen> {
        let way = &WAYS[self.kind as usize];
        let mut rng = bird_dice(self.seed, i);
        let lasts = FLUSH_S * rng.range(0.75, 1.1);
        let u = (t - rng.unit() * 1.1) / lasts;
        if !(0.0..1.0).contains(&u) {
            return None;
        }
        // Up and out at once, round over the trees, and down again farther on.
        let up = (PI * u).sin().powf(0.7);
        let (sx, sz) = rng.disc();
        let (ex, ez) = rng.disc();
        let start = self.from + Vec3::new(sx, 0.0, sz) * 4.0;
        let end = self.to + Vec3::new(ex, 0.0, ez) * 12.0;
        let ring = rng.range(5.0, 12.0) * up;
        let angle = rng.unit() * TAU + way.mps / 11.0 * t;
        let high = rng.range(8.0, 17.0) * up;
        let size = (u * 12.0).min(1.0).min((1.0 - u) * 12.0);
        Some((
            start.lerp(end, s_curve(u)) + Vec3::new(angle.sin() * ring, high, angle.cos() * ring),
            size,
        ))
    }
}

fn bird_dice(seed: u64, i: u32) -> Rng {
    dice(seed ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9))
}

fn check(at: Vec3, count: u32) -> EngineResult<()> {
    if at.is_finite() && (1..=MOST).contains(&count) {
        return Ok(());
    }
    Err(EngineError::InvalidValue(format!(
        "birds in the air need a finite place and 1..={MOST} of them (got {count})"
    )))
}

impl Critters {
    /// The circles of birds there are now: a carcass, a camp's fresh dead.
    /// Call it whenever they change, or every frame. New ones gather as their
    /// [`BirdCircle::since_s`] says; those no longer named break up and drift
    /// away. They are drawn at any distance: name only those one can see.
    pub fn set_circles(&mut self, circles: &[BirdCircle]) -> EngineResult<()> {
        for c in circles {
            check(c.at, c.count)?;
        }
        let same = |a: &BirdCircle, b: &BirdCircle| {
            a.kind == b.kind && a.at.distance_squared(b.at) < SAME_M * SAME_M
        };
        for ring in self
            .wheels
            .circles
            .iter_mut()
            .filter(|r| r.leaves.is_none())
        {
            if !circles.iter().any(|c| same(c, &ring.circle)) {
                ring.leaves = Some(0.0);
            }
        }
        for c in circles {
            match self
                .wheels
                .circles
                .iter_mut()
                .find(|r| r.leaves.is_none() && same(c, &r.circle))
            {
                Some(ring) => ring.circle.count = c.count,
                None => {
                    let seed = self.rng.next_u64();
                    self.wheels.circles.push(Ring {
                        circle: *c,
                        seed,
                        age: c.since_s.max(0.0),
                        leaves: None,
                    });
                }
            }
        }
        Ok(())
    }

    /// Birds burst out of the trees or the grass at `at`, away from `threat`,
    /// wheel over the spot and settle again farther on: somebody walks there.
    pub fn flush(
        &mut self,
        ground: &dyn CritterGround,
        at: Vec3,
        threat: Vec3,
        kind: Wheeler,
        count: u32,
    ) -> EngineResult<()> {
        check(at, count)?;
        let ground = &Surface(ground);
        let perch = |x: f32, z: f32| {
            let crowns = if ground.habitat(x, z) == Habitat::Wood {
                CROWNS_M
            } else {
                0.0
            };
            Vec3::new(x, ground.perch(x, z) + crowns, z)
        };
        let away = (at - threat).with_y(0.0).normalize_or(Vec3::X);
        let to = at + away * FLUSH_M;
        let seed = self.rng.next_u64();
        self.wheels.bursts.push(Burst {
            from: perch(at.x, at.z),
            to: perch(to.x, to.z),
            kind,
            count,
            seed,
            age: 0.0,
        });
        Ok(())
    }

    /// Where the birds in the air are ([`Self::set_circles`], [`Self::flush`]).
    pub fn wheeling_positions(&self) -> impl Iterator<Item = Vec3> + '_ {
        let rings = self
            .wheels
            .circles
            .iter()
            .flat_map(|r| (0..r.circle.count).filter_map(|i| r.bird(i, r.age)));
        let bursts = self
            .wheels
            .bursts
            .iter()
            .flat_map(|b| (0..b.count).filter_map(|i| b.bird(i, b.age)));
        rings.chain(bursts).map(|(at, _)| at)
    }

    pub(super) fn step_wheels(&mut self, dt: f32) {
        for r in &mut self.wheels.circles {
            r.age += dt;
            r.leaves = r.leaves.map(|s| s + dt);
        }
        self.wheels
            .circles
            .retain(|r| r.leaves.is_none_or(|s| s < LEAVES_S));
        for b in &mut self.wheels.bursts {
            b.age += dt;
        }
        self.wheels.bursts.retain(|b| b.age < FLUSH_S * 1.1 + 1.1);
    }

    /// Adds their places to the lists that are drawn.
    pub(super) fn fill_wheels(&mut self, focus: Vec3) {
        let first = (BUTTERFLIES.len() + 1 + BIRDS.len()) * FRAMES;
        let Self { wheels, places, .. } = self;
        let mut put = |kind: Wheeler,
                       i: u32,
                       t: f32,
                       always: bool,
                       at: &dyn Fn(f32) -> Option<Seen>| {
            const STEP_S: f32 = 0.05;
            let (Some((p, size)), Some((q, _))) = (at(t), at(t + STEP_S).or_else(|| at(t))) else {
                return;
            };
            let way = &WAYS[kind as usize];
            let v = (q - p) / STEP_S;
            let level = v.with_y(0.0).length();
            // It leans into the way it turns.
            let turns = at(t - STEP_S).map_or(0.0, |(o, _)| {
                crate::angle::turn_deg(flat::yaw_of(p - o), flat::yaw_of(q - p)) / STEP_S
            });
            let lean = (turns.to_radians() * level / 9.81)
                .atan()
                .to_degrees()
                .clamp(-40.0, 40.0);
            let mine = i as f32 * 0.37;
            let beating = always || (t * 0.17 + mine).fract() < way.beats;
            let frame = if beating {
                frame_for(0.1 + 0.8 * ((t * way.beat_hz + mine) * TAU).sin())
            } else {
                frame_for(0.05)
            };
            let far = 1.4 + (way.far - 1.4) * smoothstep(20.0, 300.0, p.distance(focus));
            places[first + kind as usize * FRAMES + frame].push(
                Place::new(p.x, p.y, p.z)
                    .with_yaw_deg(flat::yaw_of(v))
                    .with_pitch_deg((-v.y).atan2(level.max(0.5)).to_degrees().clamp(-40.0, 40.0))
                    .with_roll_deg(-lean)
                    .with_scale(far * size.max(0.01)),
            );
        };
        for r in &wheels.circles {
            for i in 0..r.circle.count {
                put(r.circle.kind, i, r.age, false, &|t| r.bird(i, t));
            }
        }
        for b in &wheels.bursts {
            for i in 0..b.count {
                put(b.kind, i, b.age, true, &|t| b.bird(i, t));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CritterSettings, Critters};
    use super::*;

    struct Land;
    impl CritterGround for Land {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            2.0
        }
        fn habitat(&self, x: f32, _z: f32) -> Habitat {
            if x < 0.0 {
                Habitat::Wood
            } else {
                Habitat::Meadow
            }
        }
    }

    /// Steps for `s` seconds; the fastest any bird went (m/s).
    fn fly(c: &mut Critters, s: f32) -> f32 {
        let (dt, mut fastest) = (1.0 / 60.0, 0.0f32);
        for _ in 0..(s / dt) as usize {
            let was: Vec<Vec3> = c.wheeling_positions().collect();
            c.step_wheels(dt);
            let now: Vec<Vec3> = c.wheeling_positions().collect();
            if was.len() == now.len() {
                fastest = was
                    .iter()
                    .zip(&now)
                    .fold(fastest, |f, (a, b)| f.max(a.distance(*b) / dt));
            }
        }
        fastest
    }

    #[test]
    fn a_circle_gathers_stays_over_its_carcass_and_breaks_up() {
        let mut c = Critters::new(CritterSettings::default(), 3).unwrap();
        let circle = BirdCircle {
            at: Vec3::new(50.0, 2.0, -20.0),
            kind: Wheeler::Crow,
            count: 5,
            since_s: 0.0,
        };
        c.set_circles(&[circle]).unwrap();
        fly(&mut c, 1.0);
        assert_eq!(c.wheeling_positions().count(), 1, "the first comes in");
        fly(&mut c, 30.0);
        c.set_circles(&[circle]).unwrap();
        assert!(fly(&mut c, 20.0) < 16.0);
        let far = c
            .wheeling_positions()
            .map(|p| (p - circle.at).with_y(0.0).length())
            .fold(0.0, f32::max);
        assert!(c.wheeling_positions().count() == 5 && far < 30.0, "{far}");
        assert!(c.wheeling_positions().all(|p| p.y > 12.0));
        c.set_circles(&[]).unwrap();
        fly(&mut c, LEAVES_S - 1.0);
        assert_eq!(
            c.wheeling_positions().count(),
            5,
            "they leave in their own time"
        );
        fly(&mut c, 2.0);
        assert_eq!(c.wheeling_positions().count(), 0);
        c.set_circles(&[BirdCircle {
            since_s: 60.0,
            ..circle
        }])
        .unwrap();
        assert_eq!(
            c.wheeling_positions().count(),
            5,
            "one that has long been there is whole at once"
        );
    }

    #[test]
    fn birds_burst_out_of_the_crowns_and_settle_away_from_whoever_came() {
        let mut c = Critters::new(CritterSettings::default(), 5).unwrap();
        let at = Vec3::new(-60.0, 2.0, 0.0);
        c.flush(&Land, at, at + Vec3::X * 10.0, Wheeler::Crow, 9)
            .unwrap();
        fly(&mut c, 1.5);
        assert!(
            c.wheeling_positions().count() >= 8 && c.wheeling_positions().all(|p| p.y > CROWNS_M)
        );
        assert!(fly(&mut c, 7.5) < 22.0);
        let mean = c.wheeling_positions().sum::<Vec3>() / c.wheeling_positions().count() as f32;
        assert!(mean.x < at.x - 15.0, "{mean}");
        fly(&mut c, 8.0);
        assert_eq!(c.wheeling_positions().count(), 0);
        assert!(c.flush(&Land, at, at, Wheeler::Bat, 0).is_err());
    }
}
