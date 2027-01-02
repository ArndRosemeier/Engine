//! Hover cars in the streets and craft in the lanes above them. Every one is
//! a place along a line that depends on the time alone, so nothing has to be
//! remembered and any number of them costs a few sums.
use super::plan::CityPlan;
use super::stand::Stand;
use super::vehicle::VehicleKind;
use crate::color::rgb;
use crate::error::EngineResult;
use crate::lod::LodId;
use crate::place::Place;
use crate::rng::SplitMix64;
use crate::world::World;
use glam::{Vec2, Vec3};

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
    line: usize,
    /// Metres from the line's start at time 0, and metres a second.
    from: f32,
    speed: f32,
    /// Beside the line's middle, and above the ground.
    aside: f32,
    up: f32,
}

struct Line {
    points: Vec<(Vec2, f32)>,
}

impl Line {
    fn long(&self) -> f32 {
        self.points.last().map_or(0.0, |p| p.1)
    }
    /// Where it is `d` metres along, and which way it goes there.
    fn at(&self, d: f32) -> (Vec2, Vec2) {
        let i = self
            .points
            .partition_point(|p| p.1 < d)
            .clamp(1, self.points.len() - 1);
        let (a, b) = (self.points[i - 1], self.points[i]);
        let t = (d - a.1) / (b.1 - a.1).max(1e-3);
        // Turned evenly from one piece to the next, not with a jerk at each.
        let way = |i: usize| {
            let lo = self.points[i.saturating_sub(1)].0;
            let hi = self.points[(i + 1).min(self.points.len() - 1)].0;
            (hi - lo).normalize_or(Vec2::X)
        };
        (
            a.0.lerp(b.0, t),
            way(i - 1).lerp(way(i), t).normalize_or(Vec2::X),
        )
    }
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
    lines: Vec<Line>,
    runners: Vec<Runner>,
}

impl Routes {
    pub(super) fn new(plan: &CityPlan, busy: f32) -> Self {
        let mut rng = SplitMix64::new(u64::from(plan.spec().seed) ^ 0x7AF1_C0DE);
        let mut out = Self {
            lines: Vec::new(),
            runners: Vec::new(),
        };
        for street in plan.streets().iter().filter(|s| s.width > 10.5) {
            let mut points = Vec::with_capacity(street.path.len());
            let mut far = 0.0;
            for (i, &p) in street.path.iter().enumerate() {
                if i > 0 {
                    far += p.distance(street.path[i - 1]);
                }
                points.push((p, far));
            }
            if points.len() < 2 || far < 80.0 {
                continue;
            }
            let line = out.lines.len();
            out.lines.push(Line { points });
            let lane = street.width * 0.5 * 0.31;
            let mut run = |kind: VehicleKind,
                           rng: &mut SplitMix64,
                           every: f32,
                           speed: [f32; 2],
                           aside: f32,
                           up: f32| {
                let many = (far / every * busy).floor() as usize
                    + usize::from(rng.chance((far / every * busy).fract()));
                // One speed for a lane, so that none drives through another.
                let speed = rng.range(speed[0], speed[1]);
                for i in 0..many {
                    let kind = VehicleKind::ALL
                        .iter()
                        .position(|k| *k == kind)
                        .unwrap_or(0);
                    out.runners.push(Runner {
                        kind: kind * TINTS.len() + rng.int(0, TINTS.len() as u32 - 1) as usize,
                        line,
                        from: (i as f32 + rng.range(0.1, 0.8)) * far / many as f32,
                        speed,
                        aside,
                        up,
                    });
                }
            };
            for way in [-1.0f32, 1.0] {
                let side = lane * way;
                run(
                    VehicleKind::Car,
                    &mut rng,
                    150.0,
                    [7.0 * way, 9.0 * way],
                    side,
                    0.0,
                );
                if street.width > 18.0 {
                    run(
                        VehicleKind::Coach,
                        &mut rng,
                        900.0,
                        [7.0 * way, 7.5 * way],
                        side,
                        0.0,
                    );
                    let high = rng.range(95.0, 150.0) + 12.0 * way;
                    run(
                        VehicleKind::Flyer,
                        &mut rng,
                        800.0,
                        [28.0 * way, 38.0 * way],
                        side * 2.0,
                        high,
                    );
                    run(
                        VehicleKind::Disc,
                        &mut rng,
                        5000.0,
                        [18.0 * way, 24.0 * way],
                        side * 2.0,
                        high + 60.0,
                    );
                    run(
                        VehicleKind::Freighter,
                        &mut rng,
                        14000.0,
                        [16.0 * way, 20.0 * way],
                        side,
                        high + 260.0,
                    );
                }
            }
        }
        out
    }

    /// Adds who is near enough to `eye` (in the world) to be seen at `time`.
    pub(super) fn gather(
        &self,
        plan: &CityPlan,
        stands: &Stand,
        eye: Vec3,
        (time, ceiling): (f32, f32),
        places: &mut Abroad,
    ) {
        let eye = stands.back(eye);
        for r in self.runners.iter().filter(|r| r.up < ceiling) {
            let line = &self.lines[r.line];
            let long = line.long();
            let d = (r.from + r.speed * time).rem_euclid(long);
            let (p, way) = line.at(d);
            let p = p + Vec2::new(-way.y, way.x) * r.aside;
            let seen = if r.up > 0.0 { SEEN_M * 5.0 } else { SEEN_M };
            let bob = (time * 1.3 + r.from).sin() * 0.02;
            let flat = Vec3::new(p.x, eye.y.min(r.up), p.y);
            if flat.distance_squared(eye) > seen * seen {
                continue;
            }
            let way = way * r.speed.signum();
            // It comes up at one end of its line and goes down at the other.
            let end = (d.min(long - d) / 30.0).clamp(0.0, 1.0);
            let at = Vec3::new(p.x, plan.height(p) + r.up + bob, p.y);
            places[r.kind].push(
                stands
                    .place(at, way.x.atan2(way.y).to_degrees())
                    .with_scale(end.max(0.01)),
            );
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
    /// `height` is the ground's (`CityPlan::height` on flat land).
    pub fn update(&self, world: &mut World, plan: &CityPlan, time: f32) -> EngineResult<()> {
        let (eye, mut places) = (world.camera().eye(), Fleet::nobody());
        let when = (time, self.ceiling);
        self.routes
            .gather(plan, &self.stands, eye, when, &mut places);
        self.fleet.show(world, places)
    }
}
