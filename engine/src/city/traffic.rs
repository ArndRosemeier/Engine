//! Hover cars in the streets and craft in the lanes above them. Every one is
//! a place on a closed way ([`super::ways`]) that depends on the time alone, so nothing has to be
//! remembered and any number of them costs a few sums.
use super::plan::CityPlan;
use super::stand::Stand;
use super::vehicle::VehicleKind;
use super::ways::{self, Loop, Rules};
use crate::color::rgb;
use crate::error::EngineResult;
use crate::lod::LodId;
use crate::parallel::shared_out;
use crate::place::Place;
use crate::rng::SplitMix64;
use crate::world::World;
use glam::Vec3;
use rayon::prelude::*;

/// How far off a vehicle on the ground is still drawn.
const SEEN_M: f32 = 1300.0;
const TINTS: [[u8; 3]; 5] = [
    [226, 224, 218],
    [176, 180, 184],
    [92, 104, 112],
    [170, 92, 66],
    [60, 64, 70],
];

struct Runner {
    kind: usize,
    way: usize,
    /// Seconds ahead of the way's first.
    ahead: f32,
    /// How fast its time runs: 1 in the streets; in the air, where a way is told in metres, its
    /// speed.
    speed: f32,
    up: f32,
    /// From its middle to where it is led along, in front and behind.
    half: f32,
}

/// The models of everything that drives and flies: one set for all cities of a
/// world.
pub(super) struct Fleet {
    sets: Vec<LodId>,
}

/// Where the vehicles of one moment are, by model and tint.
pub(super) type Abroad = Vec<Vec<Place>>;

impl Fleet {
    /// Models times tints.
    pub(super) const KINDS: usize = VehicleKind::ALL.len() * TINTS.len();

    pub(super) fn new(world: &mut World) -> EngineResult<Self> {
        let mut sets = Vec::new();
        for kind in VehicleKind::ALL {
            for t in TINTS {
                // Large craft keep to pale hulls.
                let t = if matches!(kind, VehicleKind::Car | VehicleKind::Flyer) {
                    t
                } else {
                    TINTS[0]
                };
                if sets.len() % TINTS.len() == 0 || t != TINTS[0] {
                    sets.push(world.spawn_lod(kind.lod_levels(rgb(t[0], t[1], t[2]))?)?);
                } else {
                    sets.push(sets[sets.len() - 1]);
                }
            }
        }
        Ok(Self { sets })
    }

    pub(super) fn nobody() -> Abroad {
        vec![Vec::new(); Self::KINDS]
    }

    /// Puts all vehicles of this moment where they are.
    pub(super) fn show(&self, world: &mut World, mut places: Abroad) -> EngineResult<()> {
        let mut done = None;
        for (i, &id) in self.sets.iter().enumerate() {
            if done == Some(id) {
                continue;
            }
            // Tints that share a model share its places.
            let mut all = std::mem::take(&mut places[i]);
            for (j, more) in places.iter_mut().enumerate().skip(i + 1) {
                if self.sets[j] == id {
                    all.append(more);
                }
            }
            world.set_lod_places(id, &all)?;
            done = Some(id);
        }
        Ok(())
    }
}

/// The ways through one city and who is on them: sums, no models.
pub(super) struct Routes {
    ways: Vec<Loop>,
    runners: Vec<Runner>,
}

impl Routes {
    pub(super) fn new(plan: &CityPlan, busy: f32) -> Self {
        let mut rng = SplitMix64::new(u64::from(plan.spec().seed) ^ 0x7AF1_C0DE);
        let mut runners = Vec::new();
        let tinted = |kind: VehicleKind, rng: &mut SplitMix64| {
            let all = VehicleKind::ALL.iter();
            let kind = all.take_while(|k| **k != kind).count();
            kind * TINTS.len() + rng.int(0, TINTS.len() as u32 - 1) as usize
        };
        let street = Rules {
            least_m: 10.5,
            aside: 0.155,
            street: true,
        };
        let mut ways = ways::loops(plan.streets(), |p| plan.height(p), &street, &mut rng);
        for (way, l) in ways.iter().enumerate() {
            // One place a beat, and most of them taken.
            for i in 0..(l.round_s / ways::BEAT_S).round() as u32 {
                if !rng.chance(0.75 * busy) {
                    continue;
                }
                let coach = l.width > ways::COACH_M && rng.chance(0.1);
                let (kind, half) = if coach {
                    (VehicleKind::Coach, 3.5)
                } else {
                    (VehicleKind::Car, 2.0)
                };
                runners.push(Runner {
                    kind: tinted(kind, &mut rng),
                    way,
                    ahead: i as f32 * ways::BEAT_S,
                    speed: 1.0,
                    up: 0.0,
                    half,
                });
            }
        }
        let air = Rules {
            least_m: 18.0,
            aside: 0.3,
            street: false,
        };
        let first = ways.len();
        ways.extend(ways::loops(
            plan.streets(),
            |p| plan.height(p),
            &air,
            &mut rng,
        ));
        for (way, l) in ways.iter().enumerate().skip(first) {
            let high = rng.range(85.0, 160.0);
            for (kind, every, speed, up, half) in [
                (VehicleKind::Flyer, 800.0, [28.0, 38.0], high, 4.0),
                (VehicleKind::Disc, 5000.0, [18.0, 24.0], high + 60.0, 6.0),
                (
                    VehicleKind::Freighter,
                    14000.0,
                    [16.0, 20.0],
                    high + 260.0,
                    20.0,
                ),
            ] {
                let share = l.long / every * busy;
                let many = share.floor() as usize + usize::from(rng.chance(share.fract()));
                // One speed for a way, so that none flies through another.
                let speed = rng.range(speed[0], speed[1]);
                for i in 0..many {
                    let from = (i as f32 + rng.range(0.1, 0.8)) * l.long / many as f32;
                    runners.push(Runner {
                        kind: tinted(kind, &mut rng),
                        way,
                        ahead: from,
                        speed,
                        up,
                        half,
                    });
                }
            }
        }
        Self { ways, runners }
    }

    /// Everybody in the streets at `time`: where, looking which way, and half their length and
    /// width.
    #[cfg(test)]
    pub(super) fn everybody(&self, time: f32) -> Vec<ways::Stands> {
        let low = self.runners.par_iter().filter(|r| r.up == 0.0);
        low.map(|r| {
            let (p, way) = self.ways[r.way].at(r.ahead + time, r.half);
            ways::Stands {
                at: glam::Vec2::new(p.x, p.z),
                way,
                half: VehicleKind::ALL[r.kind / TINTS.len()].size() * 0.5,
            }
        })
        .collect()
    }

    /// Adds who is near enough to `eye` (in the world) to be seen at `time`.
    pub(super) fn gather(
        &self,
        stands: &Stand,
        eye: Vec3,
        (time, ceiling): (f32, f32),
        places: &mut Abroad,
    ) {
        let eye = stands.back(eye);
        let here = |r: &Runner| {
            let (p, way) = self.ways[r.way].at(r.ahead + r.speed * time, r.half);
            let seen = if r.up > 0.0 { SEEN_M * 5.0 } else { SEEN_M };
            let flat = Vec3::new(p.x, eye.y.min(r.up), p.z);
            (flat.distance_squared(eye) < seen * seen).then(|| {
                let bob = (time * 1.3 + r.ahead).sin() * 0.02;
                let at = p + Vec3::Y * (r.up + bob);
                let yaw = way.x.atan2(way.y).to_degrees();
                (r.kind, stands.place(at, yaw))
            })
        };
        let all: Vec<_> = shared_out(|| {
            let some = self.runners.par_iter().with_min_len(256);
            some.filter(|r| r.up < ceiling).filter_map(here).collect()
        });
        for (kind, place) in all {
            places[kind].push(place);
        }
    }
}

/// Everything that drives and flies in one city.
pub struct CityTraffic {
    routes: Routes,
    fleet: Fleet,
    ceiling: f32,
    stands: Stand,
}

impl CityTraffic {
    /// `busy`: 1 is a calm city, 0 nobody. Makes the vehicles' models.
    pub fn new(world: &mut World, plan: &CityPlan, busy: f32) -> EngineResult<Self> {
        Ok(Self {
            routes: Routes::new(plan, busy),
            fleet: Fleet::new(world)?,
            ceiling: f32::INFINITY,
            stands: Stand::default(),
        })
    }

    /// Nothing flies higher than this over the ground, metres: beside a port,
    /// say.
    pub fn ceiling(mut self, metres: f32) -> Self {
        self.ceiling = metres;
        self
    }

    /// Where the city stands now ([`super::City::set_place`]).
    pub fn set_place(&mut self, place: Place) {
        self.stands = place.into();
    }

    /// Puts everything where it is at `time` (seconds). Call it every frame.
    pub fn update(&self, world: &mut World, time: f32) -> EngineResult<()> {
        let (eye, mut places) = (world.camera().eye(), Fleet::nobody());
        let when = (time, self.ceiling);
        self.routes.gather(&self.stands, eye, when, &mut places);
        self.fleet.show(world, places)
    }
}
