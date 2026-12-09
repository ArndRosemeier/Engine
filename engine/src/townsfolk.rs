//! Townsfolk: the people of planned towns going about their day.
//!
//! [`crate::settlement::life`] says who lives in a town and where each of
//! them is at any hour; this draws them. Each look (a dressed model with its
//! idle, walk and work clips) is one [`crate::crowd`] crowd for all towns,
//! so a market full of people is one instanced draw far away and full
//! animated characters close by.
//!
//! Where a person is follows from the clock alone: their day's stints, the
//! walk between two stints along the streets at the look's walking speed,
//! then the stint's pose at its spot. Indoors (asleep, at home, in the inn)
//! they leave the crowd until they step out again. So the town is right
//! after a jump in time (sleeping till morning, a save loaded at dusk) and
//! the same on every machine that shares the clock.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # use engine::settlement::{life::TownLife, town::TownPlan};
//! # use std::sync::Arc;
//! # fn demo(world: &mut World, plan: &TownPlan, model: Arc<AnimatedModel>, hours: f64) -> EngineResult<()> {
//! // Game hours last 180 real seconds here (a 72 minute day).
//! let mut folk = Townsfolk::new(180.0);
//! let look = folk.add_look(world, PersonLook::new(model, "idle", "walk").pose("sit", "sitting"))?;
//! let life = TownLife::new(plan, 11, 1.0);
//! let looks = vec![look; life.residents.len()];
//! let town = folk.add_town(world, life, looks)?;
//! // Every frame, with the world's clock in game hours since day 0:
//! folk.tick(world, hours, &|_x, _z| 0.0)?;
//! for p in folk.people(town) { let _ = (p.at, p.doing); }
//! # Ok(()) }
//! ```

use crate::anim::AnimatedModel;
use crate::crowd::{CrowdAgentId, CrowdId, CrowdProfile, FarModel};
use crate::error::{EngineError, EngineResult};
use crate::place::Place;
use crate::settlement::life::{along, path_len, stint_at, Doing, Resident, Stint, TownLife, Way};
use crate::settlement::rng::{hash32, hash_to_float};
use crate::world::{EntityId, World};
use glam::Vec3;
use std::collections::HashMap;
use std::sync::Arc;

/// A way people look and move: a dressed model with its clips.
#[derive(Clone)]
pub struct PersonLook {
    pub model: Arc<AnimatedModel>,
    pub idle: String,
    pub walk: String,
    /// Walking speed the walk clip is made for (m/s).
    pub walk_mps: f32,
    /// Pose names of [`crate::settlement::life::pose`] to the model's clips.
    /// A pose not given plays the idle clip.
    pub poses: Vec<(String, String)>,
    /// Full characters within metres, at most this many of this look.
    pub near: (f32, usize),
    /// Drawn out to this far (m).
    pub far_m: f32,
    /// Its far model, simplified ahead of time ([`PersonLook::prepare_far`]);
    /// without it [`Townsfolk::add_look`] simplifies the model in that frame
    /// (tens of milliseconds a look).
    pub far_model: Option<FarModel>,
}

impl PersonLook {
    pub fn new(
        model: Arc<AnimatedModel>,
        idle: impl Into<String>,
        walk: impl Into<String>,
    ) -> Self {
        PersonLook {
            model,
            idle: idle.into(),
            walk: walk.into(),
            walk_mps: 1.3,
            poses: vec![],
            near: (24.0, 6),
            far_m: 350.0,
            far_model: None,
        }
    }

    /// Play `clip` for the pose `name` (`"forge"`, `"sit"`, ...).
    pub fn pose(mut self, name: impl Into<String>, clip: impl Into<String>) -> Self {
        self.poses.push((name.into(), clip.into()));
        self
    }

    pub fn walk_speed(mut self, mps: f32) -> Self {
        self.walk_mps = mps;
        self
    }

    /// Full characters within `metres`, at most `max` of this look at once.
    pub fn near(mut self, metres: f32, max: usize) -> Self {
        self.near = (metres, max);
        self
    }

    pub fn far(mut self, metres: f32) -> Self {
        self.far_m = metres;
        self
    }

    /// Simplifies the model for far away now, on this thread: call it where
    /// the look is made (a loading thread), so adding it takes no time.
    pub fn prepare_far(mut self) -> Self {
        let detail = CrowdProfile::new("", "").far_detail;
        self.far_model = Some(FarModel::simplify(&self.model, detail));
        self
    }
}

/// A look added to [`Townsfolk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LookId(pub u32);

/// A town added to [`Townsfolk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LifeTownId(pub u32);

struct Kind {
    crowd: CrowdId,
    walk_mps: f32,
    /// Pose name to the clip the crowd knows it by.
    poses: HashMap<String, String>,
}

struct Person {
    look: LookId,
    agent: Option<CrowdAgentId>,
    day: Option<(u32, Vec<Stint>)>,
    /// The walk to stint `.1` of day `.0`.
    path: Option<(u32, usize, Way, f64)>,
    pose: Option<String>,
    /// Sideways offset while walking (m), so not everyone walks the middle.
    lane: f64,
    /// Where they are now.
    at: Vec3,
    yaw_deg: f32,
    /// Cached `(x, z, y)` ground height for stationary townsfolk.
    ground_cache: Option<(f32, f32, f32)>,
    doing: Doing,
    walking: bool,
    inside: bool,
    building: Option<usize>,
}

struct Town {
    life: TownLife,
    people: Vec<Person>,
}

/// What one person is doing now.
#[derive(Clone, Copy, Debug)]
pub struct PersonView<'a> {
    pub index: usize,
    pub resident: &'a Resident,
    pub look: LookId,
    pub at: Vec3,
    pub yaw_deg: f32,
    pub doing: Doing,
    pub walking: bool,
    /// Indoors out of sight (not drawn).
    pub inside: bool,
    /// The building they are in, seen (a room that stands open) or not.
    pub building: Option<usize>,
    /// Its crowd agent while drawn.
    pub agent: Option<(CrowdId, CrowdAgentId)>,
}

/// The people of every town drawn.
pub struct Townsfolk {
    kinds: Vec<Kind>,
    towns: Vec<Option<Town>>,
    hour_s: f64,
}

/// Plan yaw (radians, atan2(z, x)) to Engine yaw in degrees (0 faces +Z, 90 faces +X).
pub fn plan_yaw_deg(a: f64) -> f32 {
    a.cos().atan2(a.sin()).to_degrees() as f32
}

/// Walks are planned with the straight distance times this (streets wind).
const DETOUR: f64 = 1.4;
/// The most new work one tick takes on (a day planned, a way found along
/// the streets, a person put out into the crowd, each counts one).
pub const WORK_PER_TICK: usize = 8;
/// Seconds an arriving person takes to turn to the spot's way.
const TURN_S: f64 = 0.8;

impl Townsfolk {
    /// `hour_s`: real seconds in one hour of the world's clock.
    pub fn new(hour_s: f64) -> Townsfolk {
        Townsfolk {
            kinds: vec![],
            towns: vec![],
            hour_s: hour_s.max(1e-3),
        }
    }

    /// Adds a look (one crowd); every pose clip must be in the model.
    pub fn add_look(&mut self, world: &mut World, look: PersonLook) -> EngineResult<LookId> {
        let mut clips: Vec<String> = vec![];
        for (_, c) in &look.poses {
            if c != &look.idle && !clips.contains(c) {
                clips.push(c.clone());
            }
        }
        let mut profile = CrowdProfile::new(look.idle.clone(), look.walk.clone())
            .walk_speed(look.walk_mps)
            .poses(clips)
            .near(look.near.0, look.near.1)
            .far(look.far_m);
        if let Some(far) = look.far_model.clone() {
            profile = profile.far_simplified(far);
        }
        let crowd = world.add_crowd(look.model.clone(), profile)?;
        let poses = (look.poses.iter())
            .filter(|(_, c)| c != &look.idle)
            .map(|(p, c)| (p.clone(), c.clone()))
            .collect();
        self.kinds.push(Kind {
            crowd,
            walk_mps: look.walk_mps,
            poses,
        });
        Ok(LookId(self.kinds.len() as u32 - 1))
    }

    /// Puts a town's people in the world, each in its look (one per resident).
    pub fn add_town(
        &mut self,
        _world: &mut World,
        life: TownLife,
        looks: Vec<LookId>,
    ) -> EngineResult<LifeTownId> {
        if looks.len() != life.residents.len() {
            return Err(EngineError::InvalidValue(format!(
                "{} looks for {} townsfolk",
                looks.len(),
                life.residents.len()
            )));
        }
        if let Some(l) = looks.iter().find(|l| l.0 as usize >= self.kinds.len()) {
            return Err(EngineError::InvalidValue(format!("no look {}", l.0)));
        }
        let people = (life.residents.iter().zip(looks))
            .map(|(r, look)| Person {
                look,
                agent: None,
                day: None,
                path: None,
                pose: None,
                lane: (hash_to_float(hash32(r.seed ^ 0x1a2e)) - 0.5) * 1.8,
                at: Vec3::ZERO,
                yaw_deg: 0.0,
                ground_cache: None,
                doing: Doing::Sleep,
                walking: false,
                inside: true,
                building: None,
            })
            .collect();
        let town = Town { life, people };
        if let Some(i) = self.towns.iter().position(|t| t.is_none()) {
            self.towns[i] = Some(town);
            return Ok(LifeTownId(i as u32));
        }
        self.towns.push(Some(town));
        Ok(LifeTownId(self.towns.len() as u32 - 1))
    }

    /// Takes a town's people out of the world.
    pub fn remove_town(&mut self, world: &mut World, id: LifeTownId) -> bool {
        let Some(town) = self.towns.get_mut(id.0 as usize).and_then(|t| t.take()) else {
            return false;
        };
        for p in town.people {
            if let Some(a) = p.agent {
                world.remove_crowd_agent(self.kinds[p.look.0 as usize].crowd, a);
            }
        }
        true
    }

    /// The towns' life plans.
    pub fn life(&self, id: LifeTownId) -> Option<&TownLife> {
        self.towns.get(id.0 as usize)?.as_ref().map(|t| &t.life)
    }

    /// Every person of a town as they are now.
    pub fn people(&self, id: LifeTownId) -> impl Iterator<Item = PersonView<'_>> + '_ {
        let town = self.towns.get(id.0 as usize).and_then(|t| t.as_ref());
        town.into_iter().flat_map(move |t| {
            t.people
                .iter()
                .zip(&t.life.residents)
                .enumerate()
                .map(move |(i, (p, r))| PersonView {
                    index: i,
                    resident: r,
                    look: p.look,
                    at: p.at,
                    yaw_deg: p.yaw_deg,
                    doing: p.doing,
                    walking: p.walking,
                    inside: p.inside,
                    building: p.building,
                    agent: p.agent.map(|a| (self.kinds[p.look.0 as usize].crowd, a)),
                })
        })
    }

    /// The full character standing in for a person close by, if any.
    pub fn stand_in(&self, world: &World, id: LifeTownId, person: usize) -> Option<EntityId> {
        let t = self.towns.get(id.0 as usize)?.as_ref()?;
        let p = t.people.get(person)?;
        world.crowd_agent_character(self.kinds[p.look.0 as usize].crowd, p.agent?)
    }

    /// Counts: (people, drawn (outdoors or in a room that stands open), walking).
    pub fn counts(&self) -> (usize, usize, usize) {
        let all = self.towns.iter().flatten().flat_map(|t| t.people.iter());
        let (mut n, mut out, mut walk) = (0, 0, 0);
        for p in all {
            n += 1;
            out += usize::from(!p.inside);
            walk += usize::from(p.walking);
        }
        (n, out, walk)
    }

    /// Moves everyone to where `hours` (the world's clock in hours since
    /// day 0) has them; `ground` gives the height under a point.
    pub fn tick(
        &mut self,
        world: &mut World,
        hours: f64,
        ground: &dyn Fn(f32, f32) -> f32,
    ) -> EngineResult<()> {
        let hours = hours.max(0.0);
        let day = (hours / 24.0).floor() as u32;
        let hour = hours - day as f64 * 24.0;
        let hour_s = self.hour_s;
        // New work a tick takes on: a day planned, a way found, a person put
        // out. Whoever is left over waits a frame as they are, so a town
        // whose people all come at once (it was just drawn; midnight)
        // never stalls one.
        let mut work = WORK_PER_TICK;
        let mut take = move || {
            let ok = work > 0;
            work = work.saturating_sub(1);
            ok
        };
        for town in self.towns.iter_mut().flatten() {
            let Town { life, people } = town;
            for (r, p) in life.residents.iter().zip(people.iter_mut()) {
                let kind = &self.kinds[p.look.0 as usize];
                let speed = kind.walk_mps as f64;
                if p.day.as_ref().is_none_or(|d| d.0 != day) {
                    if !take() {
                        continue;
                    }
                    let walk_h = |a: [f64; 2], b: [f64; 2]| {
                        (a[0] - b[0]).hypot(a[1] - b[1]) * DETOUR / speed / hour_s
                    };
                    p.day = Some((day, life.day(r, day, &walk_h)));
                    p.path = None;
                }
                let stints = &p.day.as_ref().expect("planned above").1;
                let (i, prev) = stint_at(stints, hour);
                let cur = stints[i];
                let from = stints[prev].spot;
                // The walk from the last stint's spot (none into the day's first stint).
                if i > 0 && p.path.as_ref().is_none_or(|w| w.0 != day || w.1 != i) {
                    if !take() {
                        continue;
                    }
                    let w = life.walk_spots(&from, &cur.spot);
                    let len = path_len(&w.points);
                    p.path = Some((day, i, w, len));
                }
                let elapsed_s = (hour - cur.from_h) * hour_s;
                let walk = p.path.as_ref().filter(|w| w.0 == day && w.1 == i && i > 0);
                let (x, z, yaw_deg, walking, inside, pose, floor) = match walk {
                    Some((_, _, w, len)) if elapsed_s * speed < *len => {
                        let d = elapsed_s * speed;
                        let (pt, _) = along(&w.points, d);
                        let (ahead, _) = along(&w.points, (d + 1.5).min(*len));
                        let head = (ahead[1] - pt[1]).atan2(ahead[0] - pt[0]);
                        // Keep to one side of the street, easing in and out
                        // at the ends; a room and its doorway are walked exactly.
                        let ease = ((d - w.head_m).min(len - w.tail_m - d) / 3.0).clamp(0.0, 1.0);
                        let (ox, oz) = (-head.sin() * p.lane * ease, head.cos() * p.lane * ease);
                        (
                            pt[0] + ox,
                            pt[1] + oz,
                            plan_yaw_deg(head),
                            true,
                            false,
                            None,
                            None,
                        )
                    }
                    _ => {
                        let s = cur.spot;
                        let mut yaw = plan_yaw_deg(s.yaw);
                        // Turn from the way they came to the spot's way.
                        if let Some((_, _, w, len)) = walk {
                            let since = elapsed_s - len / speed;
                            let w = &w.points;
                            if since < TURN_S && w.len() >= 2 {
                                let n = w.len();
                                let came =
                                    (w[n - 1][1] - w[n - 2][1]).atan2(w[n - 1][0] - w[n - 2][0]);
                                let a = plan_yaw_deg(came);
                                let t = (since / TURN_S).clamp(0.0, 1.0) as f32;
                                let diff = (yaw - a + 540.0).rem_euclid(360.0) - 180.0;
                                yaw = a + diff * t;
                            }
                        }
                        let pose = kind.poses.get(s.pose).map(String::as_str);
                        (s.x, s.z, yaw, false, s.hidden(), pose, s.floor)
                    }
                };
                p.building = if walking { None } else { cur.spot.inside };
                p.yaw_deg = yaw_deg;
                p.doing = cur.doing;
                p.walking = walking;
                p.inside = inside;
                if inside {
                    p.at = Vec3::new(
                        x as f32,
                        floor.map(|y| y as f32).unwrap_or(p.at.y),
                        z as f32,
                    );
                    if let Some(a) = p.agent.take() {
                        world.remove_crowd_agent(kind.crowd, a);
                        p.pose = None;
                    }
                    continue;
                }
                // On the town's own floors (a room that stands open, its
                // landing and steps) where they lie, else on the land.
                let (xf, zf) = (x as f32, z as f32);
                let y = match floor {
                    Some(y) => y as f32,
                    None if p
                        .ground_cache
                        .is_some_and(|(cx, cz, _)| cx == xf && cz == zf) =>
                    {
                        p.ground_cache.expect("checked above").2
                    }
                    None => {
                        let y = match life.floor_at(x, z) {
                            Some(y) => y as f32,
                            None => ground(xf, zf),
                        };
                        p.ground_cache = Some((xf, zf, y));
                        y
                    }
                };
                p.at = Vec3::new(xf, y, zf);
                let place = Place::new(p.at.x, p.at.y, p.at.z).with_yaw_deg(yaw_deg);
                let agent = match p.agent {
                    Some(a) => a,
                    None => {
                        if !take() {
                            continue;
                        }
                        let a = world.add_crowd_agent(kind.crowd, place)?;
                        p.agent = Some(a);
                        p.pose = None;
                        a
                    }
                };
                world.set_crowd_agent(
                    kind.crowd,
                    agent,
                    place,
                    if walking { kind.walk_mps } else { 0.0 },
                )?;
                if p.pose.as_deref() != pose {
                    world.set_crowd_agent_pose(kind.crowd, agent, pose)?;
                    p.pose = pose.map(str::to_owned);
                }
            }
        }
        Ok(())
    }
}
