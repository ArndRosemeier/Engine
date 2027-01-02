//! People on a city's pavements. Each walks round its block for ever, at a
//! place that depends on the time alone; those near the eye are agents of
//! the game's own crowds ([`World::add_crowd`]), so what they look like is
//! the game's.
use super::plan::{Block, CityPlan, Zone};
use crate::crowd::{CrowdAgentId, CrowdId};
use crate::error::EngineResult;
use crate::fast_map::HashMap;
use crate::place::Place;
use crate::rng::SplitMix64;
use crate::world::World;
use glam::{Vec2, Vec3};

/// Somebody in the street at one moment.
#[derive(Clone, Copy, Debug)]
pub struct Walker {
    /// The same person always has the same number.
    pub id: u64,
    pub at: Vec3,
    pub ahead: Vec2,
    /// Metres a second; 0 for somebody who stands.
    pub speed: f32,
}

/// A way round a block, `off` metres in from its kerb at its narrowest.
fn way_round(b: &Block, off: f32) -> Vec<Vec2> {
    let share = |i: usize| {
        let wide = b.kerb[i].distance(b.front[i]).max(0.1);
        b.kerb[i].lerp(b.front[i], (off * 1.3 / wide).min(0.62))
    };
    let corners: Vec<Vec2> = (0..b.kerb.len()).map(share).collect();
    // Nobody turns on a sixpence.
    let n = corners.len();
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let (a, c, z) = (corners[(i + n - 1) % n], corners[i], corners[(i + 1) % n]);
        let cut = 2.2f32.min(a.distance(c) * 0.3).min(c.distance(z) * 0.3);
        let (p, q) = (
            c + (a - c).normalize_or_zero() * cut,
            c + (z - c).normalize_or_zero() * cut,
        );
        for t in [0.0f32, 0.33, 0.67, 1.0] {
            out.push(p.lerp(c, t).lerp(c.lerp(q, t), t));
        }
    }
    out
}

impl CityPlan {
    /// Everybody in the streets within `reach` of a place at `time` seconds.
    /// `busy`: 1 is a pleasant afternoon.
    pub fn walkers_near(&self, eye: Vec2, reach: f32, time: f32, busy: f32) -> Vec<Walker> {
        let mut out = Vec::new();
        for (i, b) in self.blocks().iter().enumerate() {
            let size = b
                .front
                .iter()
                .map(|u| self.bend(*u).distance(b.middle))
                .fold(0.0, f32::max);
            if b.middle.distance(eye) > reach + size + 10.0 {
                continue;
            }
            let crowd = match b.zone {
                Zone::Core => 1.5,
                Zone::Square => 2.0,
                Zone::Old => 1.3,
                Zone::Homes | Zone::Park => 0.7,
                Zone::Gardens | Zone::Works | Zone::Village => 0.2,
            };
            let mut rng = SplitMix64::new(b.seed ^ 0xF007);
            let ways = [2.9, 4.3, 5.6].map(|off| way_round(b, off));
            let long: f32 = (0..ways[0].len())
                .map(|k| ways[0][k].distance(ways[0][(k + 1) % ways[0].len()]))
                .sum();
            let many = (long / 17.0 * crowd * busy) as u64;
            let mut k = 0;
            while k < many {
                // Alone or as a pair.
                let pair = rng.chance(0.4);
                let way = &ways[rng.int(0, 2) as usize];
                let speed = rng.range(1.05, 1.5) * if rng.chance(0.5) { -1.0 } else { 1.0 };
                let from = rng.range(0.0, long);
                for side in 0..=u64::from(pair) {
                    let (u, t) = along(way, from + speed * time);
                    let aside = side as f32 * 0.75;
                    let u = u + t.perp() * aside;
                    let at = self.stand(u);
                    let ahead =
                        (self.bend(u + t) - self.bend(u)).normalize_or(Vec2::X) * speed.signum();
                    let p = Vec2::new(at.x, at.z);
                    if p.distance(eye) < reach && !self.built_at(p, 0.15) {
                        let id = ((i as u64) << 20) | (k + side);
                        out.push(Walker {
                            id,
                            at: at + Vec3::Y * 0.14,
                            ahead,
                            speed: speed.abs(),
                        });
                    }
                }
                k += 1 + u64::from(pair);
            }
            if let Some(basin) = self.basin(b) {
                // Some stand and talk, in twos and threes.
                for g in 0..(9.0 * busy) as u64 {
                    let a = rng.range(0.0, std::f32::consts::TAU);
                    let c = Vec2::new(basin.at.x, basin.at.z)
                        + Vec2::from_angle(a) * (basin.radius + rng.range(1.5, 2.6));
                    let many = rng.int(2, 3);
                    for q in 0..many {
                        let d =
                            Vec2::from_angle(a + q as f32 / many as f32 * std::f32::consts::TAU);
                        let p = c + d * 0.55;
                        if p.distance(eye) < reach {
                            let id = ((i as u64) << 20) | (1 << 19) | (g * 4 + u64::from(q));
                            let at = Vec3::new(p.x, self.height(p) + 0.14, p.y);
                            out.push(Walker {
                                id,
                                at,
                                ahead: -d,
                                speed: 0.0,
                            });
                        }
                    }
                }
            }
        }
        out
    }
}

/// Where a closed way is `d` metres on, and which way it goes there.
fn along(way: &[Vec2], d: f32) -> (Vec2, Vec2) {
    let n = way.len();
    let long: f32 = (0..n).map(|i| way[i].distance(way[(i + 1) % n])).sum();
    let mut d = d.rem_euclid(long.max(0.1));
    for i in 0..n {
        let (a, b) = (way[i], way[(i + 1) % n]);
        let l = a.distance(b);
        if d <= l {
            return (a.lerp(b, d / l.max(1e-3)), (b - a).normalize_or(Vec2::X));
        }
        d -= l;
    }
    (way[0], Vec2::X)
}

/// Keeps a game's crowds on the pavements about the camera.
pub struct CityPeople {
    crowds: Vec<CrowdId>,
    there: HashMap<u64, (CrowdId, CrowdAgentId, f32)>,
    reach: f32,
    most: usize,
    stands: super::stand::Stand,
}

impl CityPeople {
    /// `crowds`: the kinds of people there are, one crowd each. At most
    /// `most` of them are there at once, within `reach` metres.
    pub fn new(crowds: Vec<CrowdId>, reach: f32, most: usize) -> Self {
        Self {
            crowds,
            there: HashMap::default(),
            reach,
            most,
            stands: super::stand::Stand::default(),
        }
    }

    /// Where the city stands now ([`super::City::set_place`]).
    pub fn set_place(&mut self, place: Place) {
        self.stands = place.into();
    }

    /// Call it every frame with the time in seconds.
    pub fn update(
        &mut self,
        world: &mut World,
        plan: &CityPlan,
        time: f32,
        busy: f32,
    ) -> EngineResult<()> {
        if self.crowds.is_empty() {
            return Ok(());
        }
        let eye = self.stands.back(world.camera().eye());
        let (eye, high) = (Vec2::new(eye.x, eye.z), eye.y);
        // From high over the city nobody can be made out.
        let mut all = if high - plan.height(eye) < self.reach {
            plan.walkers_near(eye, self.reach, time, busy)
        } else {
            Vec::new()
        };
        let far = |w: &Walker| Vec2::new(w.at.x, w.at.z).distance_squared(eye);
        all.sort_by(|a, b| far(a).total_cmp(&far(b)).then(a.id.cmp(&b.id)));
        let mut left = std::mem::take(&mut self.there);
        // Who is there stays until out of reach, and somebody new comes where one does not see it.
        let ahead = self.stands.back(world.camera().target());
        let ahead = Vec2::new(ahead.x, ahead.z) - eye;
        let unseen = |w: &Walker| {
            let to = Vec2::new(w.at.x, w.at.z) - eye;
            to.length() > self.reach * 0.75 || to.dot(ahead) < 0.0
        };
        let (known, new): (Vec<_>, Vec<_>) =
            all.into_iter().partition(|w| left.contains_key(&w.id));
        let first = known.is_empty();
        let new = new.into_iter().filter(|w| first || unseen(w));
        let all: Vec<Walker> = known.into_iter().chain(new).take(self.most).collect();
        for w in &all {
            let yaw = w.ahead.x.atan2(w.ahead.y).to_degrees();
            let (crowd, agent, yaw) = match left.remove(&w.id) {
                Some((c, a, was)) => (c, a, was + crate::angle::turn_deg(was, yaw) * 0.12),
                None => {
                    let c =
                        self.crowds[(crate::rng::mix64(w.id) % self.crowds.len() as u64) as usize];
                    (
                        c,
                        world.add_crowd_agent(c, self.stands.place(w.at, yaw))?,
                        yaw,
                    )
                }
            };
            world.set_crowd_agent(crowd, agent, self.stands.place(w.at, yaw), w.speed)?;
            self.there.insert(w.id, (crowd, agent, yaw));
        }
        Self::dismiss(world, left);
        Ok(())
    }

    /// Takes everybody away: the eye has gone to another city.
    pub fn leave(&mut self, world: &mut World) {
        Self::dismiss(world, std::mem::take(&mut self.there));
    }

    fn dismiss(world: &mut World, who: HashMap<u64, (CrowdId, CrowdAgentId, f32)>) {
        // In one order, so that a run repeats.
        let mut gone: Vec<_> = who.into_iter().collect();
        gone.sort_by_key(|g| g.0);
        for (_, (crowd, agent, _)) in gone {
            world.remove_crowd_agent(crowd, agent);
        }
    }
}
