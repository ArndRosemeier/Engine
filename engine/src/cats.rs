//! Cats: house cats that live round a town and behave like cats.
//!
//! Each cat keeps to its town and picks what to do next on its own: it
//! wanders a few metres, sits with its tail round its paws and grooms, loafs,
//! curls up for a nap (more often by day), stalks something in the grass and
//! pounces, and jumps up onto a barrel, a well's rim, a bench or a fence post
//! to sit, loaf or sleep there before it hops down again. People change its
//! plans: someone who stands still near a friendly cat gets a visit (it trots
//! over with its tail up, rubs against their legs and sits down beside them);
//! someone who rushes at a cat makes it start and dart off, up onto a perch
//! when one is near, and watch from there.
//!
//! What a cat does is a short queue of clips, each with a way to move: walk to
//! a point, arc through the air onto a perch, carry the body through a
//! pounce. Every kind is one [`crate::crowd`] crowd, so a town of cats far
//! away is one instanced draw and the near ones are full characters.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # use std::sync::Arc;
//! # fn demo(world: &mut World, model: Arc<AnimatedModel>) -> EngineResult<()> {
//! let mut cats = Cats::new();
//! // Clip names default to AssetGenerator's `creature_house_cat`.
//! let tabby = cats.add_kind(Cat::new("tabby", model).speeds(0.35, 0.68, 2.0))?;
//! let ground = |_x: f32, _z: f32| 0.0;
//! let free = |_x: f32, _z: f32| true; // not inside a house, a well, the water
//! let barrel = CatSpot::new(Vec3::new(3.0, 0.9, 1.0));
//! let town = CatHome::new(Vec2::ZERO, 30.0).spots(vec![barrel]);
//! cats.add_town(world, tabby, town, 3, 7, &ground, &free)?;
//! // Every frame:
//! let me = CatPerson { at: Vec3::new(2.0, 0.0, 2.0), velocity: Vec3::ZERO, still_s: 4.0 };
//! let scene = CatScene { ground: &ground, free: &free, people: &[me], daylight: 1.0 };
//! cats.tick(world, 1.0 / 60.0, &scene)?;
//! # Ok(()) }
//! ```

use crate::angle::wrap_deg as wrap180;
use crate::anim::AnimatedModel;
use crate::crowd::{CrowdAgentId, CrowdId, CrowdProfile};
use crate::error::{EngineError, EngineResult};
use crate::flat;
use crate::place::Place;
use crate::world::World;
use glam::{Vec2, Vec3};
use std::collections::VecDeque;
use std::sync::Arc;

/// The clips a cat plays, by name. The default names are the ones of
/// AssetGenerator's `creature_house_cat`.
#[derive(Clone, Debug)]
pub struct CatClips {
    pub idle: String,
    pub walk: String,
    /// Walking up to someone, tail high.
    pub greet: String,
    pub trot: String,
    pub run: String,
    pub stalk: String,
    /// Crouched, rear wiggling before a pounce.
    pub crouch: String,
    pub pounce: String,
    pub sit_down: String,
    /// Sitting, tail round the paws (a loop).
    pub sit: String,
    pub sit_up: String,
    /// Licking a paw, wiping the face (a loop, played sitting).
    pub groom: String,
    pub loaf_down: String,
    pub loaf: String,
    pub loaf_up: String,
    pub curl_up: String,
    /// Curled asleep (a loop).
    pub sleep: String,
    pub wake_up: String,
    pub stretch: String,
    /// Crouch and spring; ends in the air.
    pub jump: String,
    /// In the air (a loop; the cat is carried along its arc).
    pub air: String,
    pub land: String,
    /// Rubbing against someone's legs (a loop).
    pub rub: String,
    pub startle: String,
}

impl Default for CatClips {
    fn default() -> Self {
        let s = |v: &str| v.to_string();
        Self {
            idle: s("Idle"),
            walk: s("Walk"),
            greet: s("WalkTailUp"),
            trot: s("Trot"),
            run: s("Run"),
            stalk: s("Stalk"),
            crouch: s("Crouch"),
            pounce: s("Pounce"),
            sit_down: s("SitDown"),
            sit: s("Sit"),
            sit_up: s("SitUp"),
            groom: s("Groom"),
            loaf_down: s("LoafDown"),
            loaf: s("Loaf"),
            loaf_up: s("LoafUp"),
            curl_up: s("CurlUp"),
            sleep: s("Sleep"),
            wake_up: s("WakeUp"),
            stretch: s("Stretch"),
            jump: s("Jump"),
            air: s("Air"),
            land: s("Land"),
            rub: s("Rub"),
            startle: s("Startle"),
        }
    }
}

impl CatClips {
    /// The clips that go round and round.
    pub fn round_clips(&self) -> [&String; 12] {
        [
            &self.idle,
            &self.walk,
            &self.greet,
            &self.trot,
            &self.run,
            &self.stalk,
            &self.sit,
            &self.groom,
            &self.loaf,
            &self.sleep,
            &self.air,
            &self.rub,
        ]
    }

    /// The clips played once: getting down and up, springs, a fright.
    pub fn once_clips(&self) -> impl Iterator<Item = &String> {
        let round = self.round_clips();
        (self.all().into_iter()).filter(move |c| !round.contains(c))
    }

    fn all(&self) -> [&String; 24] {
        [
            &self.idle,
            &self.walk,
            &self.greet,
            &self.trot,
            &self.run,
            &self.stalk,
            &self.crouch,
            &self.pounce,
            &self.sit_down,
            &self.sit,
            &self.sit_up,
            &self.groom,
            &self.loaf_down,
            &self.loaf,
            &self.loaf_up,
            &self.curl_up,
            &self.sleep,
            &self.wake_up,
            &self.stretch,
            &self.jump,
            &self.air,
            &self.land,
            &self.rub,
            &self.startle,
        ]
    }
}

/// A kind of cat: its model, clips and speeds.
#[derive(Clone)]
pub struct Cat {
    pub name: String,
    pub model: Arc<AnimatedModel>,
    pub clips: CatClips,
    /// Ground speeds of the walk, trot and run clips (m/s).
    pub walk_mps: f32,
    pub trot_mps: f32,
    pub run_mps: f32,
    /// Ground speed while stalking (m/s): a creep.
    pub stalk_mps: f32,
    /// Size range (1 = the model).
    pub scale: (f32, f32),
    /// Share of cats that visit people who stand still (0..1).
    pub friendly: f32,
    /// Closer than this, cats are full characters (at most `max_near`).
    pub near_m: f32,
    pub max_near: usize,
    /// Not drawn beyond this.
    pub far_m: f32,
}

impl Cat {
    pub fn new(name: impl Into<String>, model: Arc<AnimatedModel>) -> Self {
        Self {
            name: name.into(),
            model,
            clips: CatClips::default(),
            walk_mps: 0.35,
            trot_mps: 0.68,
            run_mps: 2.0,
            stalk_mps: 0.05,
            scale: (0.9, 1.1),
            friendly: 0.6,
            near_m: 25.0,
            max_near: 6,
            far_m: 90.0,
        }
    }
    pub fn clips(mut self, clips: CatClips) -> Self {
        self.clips = clips;
        self
    }
    /// Ground speeds of the walk, trot and run clips (m/s).
    pub fn speeds(mut self, walk: f32, trot: f32, run: f32) -> Self {
        (self.walk_mps, self.trot_mps, self.run_mps) = (walk, trot, run);
        self
    }
    pub fn stalk_speed(mut self, mps: f32) -> Self {
        self.stalk_mps = mps;
        self
    }
    pub fn scale(mut self, min: f32, max: f32) -> Self {
        self.scale = (min, max);
        self
    }
    pub fn friendly(mut self, share: f32) -> Self {
        self.friendly = share;
        self
    }
    pub fn near(mut self, metres: f32, max: usize) -> Self {
        (self.near_m, self.max_near) = (metres, max);
        self
    }
    pub fn far(mut self, metres: f32) -> Self {
        self.far_m = metres;
        self
    }
}

/// A raised place a cat likes: the top of a barrel, a well's rim, a bench, a
/// fence post, a low wall. `at` is where the cat sits (on top); a spot less
/// than 15 cm above the ground is walked to, not jumped onto.
#[derive(Clone, Copy, Debug)]
pub struct CatSpot {
    pub at: Vec3,
    /// The way a cat on it faces (degrees, 0 = +Z); None: any.
    pub yaw: Option<f32>,
    /// How much cats like it against other spots (1 = a barrel lid, a
    /// bench; less for a bare fence post). Liked spots are chosen more often.
    pub liking: f32,
    /// Only room to sit (the top of a post): no cat lies down or sleeps here.
    pub narrow: bool,
}

impl CatSpot {
    pub fn new(at: Vec3) -> Self {
        Self {
            at,
            yaw: None,
            liking: 1.0,
            narrow: false,
        }
    }
    pub fn facing(mut self, yaw_deg: f32) -> Self {
        self.yaw = Some(yaw_deg);
        self
    }
    /// How much cats like the spot (see [`CatSpot::liking`]).
    pub fn liked(mut self, liking: f32) -> Self {
        self.liking = liking;
        self
    }
    /// A top with only room to sit (see [`CatSpot::narrow`]).
    pub fn narrow(mut self) -> Self {
        self.narrow = true;
        self
    }
}

/// Where a town's cats live: round `centre` within `radius`, with the spots
/// they climb onto.
#[derive(Clone, Debug)]
pub struct CatHome {
    pub centre: Vec2,
    pub radius: f32,
    pub spots: Vec<CatSpot>,
}

impl CatHome {
    pub fn new(centre: Vec2, radius: f32) -> Self {
        Self {
            centre,
            radius,
            spots: Vec::new(),
        }
    }
    pub fn spots(mut self, spots: Vec<CatSpot>) -> Self {
        self.spots = spots;
        self
    }
}

/// Someone cats react to (a player).
#[derive(Clone, Copy, Debug)]
pub struct CatPerson {
    /// Their feet.
    pub at: Vec3,
    pub velocity: Vec3,
    /// How long they have stood still (s).
    pub still_s: f32,
}

/// What cats need to know each frame.
pub struct CatScene<'a> {
    /// The ground height at (x, z).
    pub ground: &'a dyn Fn(f32, f32) -> f32,
    /// Can a cat walk at (x, z)? (Not inside a house, a fixture or water.)
    pub free: &'a dyn Fn(f32, f32) -> bool,
    pub people: &'a [CatPerson],
    /// 0 at night .. 1 by day: cats nap and hunt more by day.
    pub daylight: f32,
}

/// A kind added with [`Cats::add_kind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CatKind(pub u32);

/// A town's cats, from [`Cats::add_town`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CatTownId(pub u32);

/// What a cat is doing, for checks and reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatActivity {
    Standing,
    Walking,
    Sitting,
    Grooming,
    Loafing,
    Sleeping,
    Stretching,
    Hunting,
    Jumping,
    Greeting,
    Fleeing,
}

/// One cat as it is now.
#[derive(Clone, Copy, Debug)]
pub struct CatView {
    pub town: CatTownId,
    pub kind: CatKind,
    /// Its place in the town's list (stays while the town does).
    pub index: usize,
    pub at: Vec3,
    pub yaw: f32,
    pub activity: CatActivity,
    /// Up on a spot (its index in the town's spots).
    pub perched: Option<usize>,
}

// Clip slots, in the order of `CatClips::all`.
const IDLE: usize = 0;
const WALK: usize = 1;
const GREET: usize = 2;
const TROT: usize = 3;
const RUN: usize = 4;
const STALK: usize = 5;
const CROUCH: usize = 6;
const POUNCE: usize = 7;
const SIT_DOWN: usize = 8;
const SIT: usize = 9;
const SIT_UP: usize = 10;
const GROOM: usize = 11;
const LOAF_DOWN: usize = 12;
const LOAF: usize = 13;
const LOAF_UP: usize = 14;
const CURL_UP: usize = 15;
const SLEEP: usize = 16;
const WAKE_UP: usize = 17;
const STRETCH: usize = 18;
const JUMP: usize = 19;
const AIR: usize = 20;
const LAND: usize = 21;
const RUB: usize = 22;
const STARTLE: usize = 23;

/// How a step moves the cat.
#[derive(Clone, Copy, Debug)]
enum Move {
    Stay,
    /// Turn to look at a point.
    Face(Vec2),
    /// Walk on the ground to a point at `mps`.
    Walk {
        to: Vec2,
        mps: f32,
    },
    /// Through the air to a point (on a spot, or the ground), `lift` metres
    /// above the straight line at the middle.
    Arc {
        from: Vec3,
        to: Vec3,
        lift: f32,
    },
    /// Forward `m` metres between 30 and 72% of the clip (a pounce).
    Carry {
        m: f32,
    },
}

#[derive(Clone, Copy, Debug)]
struct Step {
    clip: usize,
    /// Seconds (a walk: until it arrives).
    secs: f32,
    mv: Move,
    /// Up on this spot once the step ends (None: on the ground; keeps the
    /// state otherwise).
    lands: Option<Option<usize>>,
}

impl Step {
    fn new(clip: usize, secs: f32) -> Self {
        Self {
            clip,
            secs,
            mv: Move::Stay,
            lands: None,
        }
    }
    fn moving(mut self, mv: Move) -> Self {
        self.mv = mv;
        self
    }
    fn lands(mut self, on: Option<usize>) -> Self {
        self.lands = Some(on);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mood {
    Easy,
    Greeting,
    Fleeing,
}

#[derive(Clone, Debug)]
struct Puss {
    kind: usize,
    agent: CrowdAgentId,
    at: Vec3,
    yaw: f32,
    scale: f32,
    friendly: bool,
    perched: Option<usize>,
    queue: VecDeque<Step>,
    /// The step playing and how far into it (s).
    now: Option<Step>,
    t: f32,
    /// Where the step started.
    start: Vec3,
    mood: Mood,
    /// No visit before this many seconds have passed.
    greet_wait: f32,
    pose: Option<usize>,
}

struct Kind {
    cat: Cat,
    secs: [f32; 24],
    crowd: Option<CrowdId>,
}

struct Town {
    home: CatHome,
    cats: Vec<Puss>,
    rng: u64,
}

/// All cats of a world: kinds and towns. See the module docs.
#[derive(Default)]
pub struct Cats {
    kinds: Vec<Kind>,
    towns: Vec<Option<Town>>,
}

impl Cats {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a kind of cat. Checks its clips now: a misspelt clip is an error
    /// that lists the model's clips.
    pub fn add_kind(&mut self, cat: Cat) -> EngineResult<CatKind> {
        let model = &cat.model;
        let names: Vec<&str> = model.clip_names().collect();
        let mut secs = [0.0; 24];
        for (i, c) in cat.clips.all().into_iter().enumerate() {
            let clip = model.clips.iter().find(|k| &k.name == c).ok_or_else(|| {
                EngineError::InvalidValue(format!(
                    "cat {:?} needs clip {c:?} (its model has {names:?})",
                    cat.name
                ))
            })?;
            secs[i] = clip.duration.max(0.05);
        }
        let speeds = [cat.walk_mps, cat.trot_mps, cat.run_mps, cat.stalk_mps];
        if speeds.iter().any(|v| !(v.is_finite() && *v > 0.0))
            || !(cat.scale.0 > 0.0 && cat.scale.1 >= cat.scale.0)
        {
            return Err(EngineError::InvalidValue(format!(
                "cat {:?}: speeds must be > 0 and its scale range positive",
                cat.name
            )));
        }
        self.kinds.push(Kind {
            cat,
            secs,
            crowd: None,
        });
        Ok(CatKind(self.kinds.len() as u32 - 1))
    }

    /// Puts `count` cats of `kind` into a town. They start by its spots,
    /// some up on one, some already asleep or sitting. A home with too
    /// little free ground gets fewer cats (count them with [`Cats::cats`]
    /// or [`Cats::count`]); that is not an error.
    #[allow(clippy::too_many_arguments)]
    pub fn add_town(
        &mut self,
        world: &mut World,
        kind: CatKind,
        home: CatHome,
        count: usize,
        seed: u32,
        ground: &dyn Fn(f32, f32) -> f32,
        free: &dyn Fn(f32, f32) -> bool,
    ) -> EngineResult<CatTownId> {
        self.add_town_of(world, &[(kind, 1.0)], home, count, seed, ground, free)
    }

    /// Puts `count` cats into a town, each of a kind drawn by its share
    /// (`kinds`: a kind and its share, any positive numbers): a town's
    /// tabbies, gingers and black cats. They share the town's spots.
    #[allow(clippy::too_many_arguments)]
    pub fn add_town_of(
        &mut self,
        world: &mut World,
        kinds: &[(CatKind, f32)],
        home: CatHome,
        count: usize,
        seed: u32,
        ground: &dyn Fn(f32, f32) -> f32,
        free: &dyn Fn(f32, f32) -> bool,
    ) -> EngineResult<CatTownId> {
        let total: f32 = kinds.iter().map(|k| k.1).sum();
        if kinds
            .iter()
            .any(|k| k.0 .0 as usize >= self.kinds.len() || !(k.1.is_finite() && k.1 >= 0.0))
            || total <= 0.0
        {
            return Err(EngineError::InvalidValue(format!(
                "a town's cat kinds must exist and have shares of 0 or more, one above 0: {kinds:?}"
            )));
        }
        if !(home.centre.is_finite() && home.radius.is_finite() && home.radius > 1.0) {
            return Err(EngineError::InvalidValue(
                "a cat home needs a finite centre and a radius over 1 m".into(),
            ));
        }
        let mut rng = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut cats = Vec::new();
        let mut dealt = vec![0usize; kinds.len()];
        let mut pick_j = 0;
        if let Some(s) = home
            .spots
            .iter()
            .find(|s| !(s.at.is_finite() && s.liking.is_finite() && s.liking >= 0.0))
        {
            return Err(EngineError::InvalidValue(format!(
                "a cat spot needs a finite place and a liking of 0 or more, got {s:?}"
            )));
        }
        // Spots taken at the start; those outside the home are never started on.
        let mut on_spot: Vec<usize> = (0..home.spots.len())
            .filter(|&i| {
                let s = home.spots[i].at;
                Vec2::new(s.x, s.z).distance(home.centre) > home.radius - 1.0
            })
            .collect();
        for _ in 0..count {
            // Cats keep to the houses: about two in five start up on a spot
            // they like, the others on the ground close to one. A home
            // without spots has them round its middle.
            let spot = liked_spot(&home.spots, &on_spot, &mut rng);
            let perch = spot.filter(|_| unit(&mut rng) < START_PERCHED);
            let (at, perched) = if let Some(i) = perch {
                on_spot.push(i);
                (home.spots[i].at, Some(i))
            } else {
                // By the spot; where it is walled in, round the home's
                // middle, then anywhere in the home.
                let mut near = |k: usize| {
                    let a = unit(&mut rng) * std::f32::consts::TAU;
                    let v = Vec2::new(a.sin(), a.cos());
                    match spot {
                        Some(i) if k < 40 => {
                            let s = home.spots[i].at;
                            Vec2::new(s.x, s.z) + v * range((1.0, 5.0), &mut rng)
                        }
                        _ => {
                            let reach = if k < 100 { 0.45 } else { 0.95 };
                            home.centre + v * home.radius * reach * unit(&mut rng).sqrt()
                        }
                    }
                };
                let p = (0..220)
                    .map(&mut near)
                    .find(|p| p.distance(home.centre) <= home.radius && free(p.x, p.y));
                // A home with no room on the ground (an islet, a town under
                // water) keeps only the cats its spots hold.
                let Some(p) = p else { continue };
                (Vec3::new(p.x, ground(p.x, p.y), p.y), None)
            };
            // The kind furthest behind its share, with a little chance: a
            // town of four cats and four coats has one of each, a town of
            // two has any two.
            let mut ki = kinds[0].0 .0 as usize;
            let mut most = f32::MIN;
            for (j, (kind, share)) in kinds.iter().enumerate() {
                let behind = share / total * (cats.len() + 1) as f32 - dealt[j] as f32;
                let behind = if kinds.len() > 1 && *share > 0.0 {
                    behind + unit(&mut rng) * 0.3
                } else {
                    behind
                };
                if *share > 0.0 && behind > most {
                    most = behind;
                    ki = kind.0 as usize;
                    pick_j = j;
                }
            }
            dealt[pick_j] += 1;
            let crowd = self.crowd(world, ki)?;
            let k = &self.kinds[ki];
            let scale = range(k.cat.scale, &mut rng);
            let any = unit(&mut rng) * 360.0;
            let yaw = perched.and_then(|i| home.spots[i].yaw).unwrap_or(any);
            let agent = world.add_crowd_agent(crowd, place(at, yaw, scale))?;
            let mut c = Puss {
                kind: ki,
                agent,
                at,
                yaw,
                scale,
                friendly: unit(&mut rng) < k.cat.friendly,
                perched,
                queue: VecDeque::new(),
                now: None,
                t: 0.0,
                start: at,
                mood: Mood::Easy,
                greet_wait: range((5.0, 30.0), &mut rng),
                pose: None,
            };
            // Start in the middle of something, not all at once. A cat up
            // on a spot is settled there; on a narrow one it can only sit.
            let r = unit(&mut rng);
            let held = match perched {
                Some(i) if home.spots[i].narrow => SIT,
                Some(_) if r < 0.3 => SLEEP,
                Some(_) if r < 0.7 => SIT,
                Some(_) => LOAF,
                None if r < 0.2 => SLEEP,
                None if r < 0.45 => SIT,
                None if r < 0.6 => LOAF,
                None => IDLE,
            };
            // Up on a spot a cat has settled for a good while: whoever
            // walks into town finds it there.
            let secs = match (perched, held) {
                (Some(_), SLEEP) => (40.0, 120.0),
                (Some(_), LOAF) => (30.0, 90.0),
                (Some(_), _) => (20.0, 60.0),
                (None, _) => (3.0, 25.0),
            };
            c.queue.push_back(Step::new(held, range(secs, &mut rng)));
            if held != IDLE {
                c.queue.push_back(Step::new(
                    match held {
                        SLEEP => WAKE_UP,
                        SIT => SIT_UP,
                        _ => LOAF_UP,
                    },
                    k.secs[match held {
                        SLEEP => WAKE_UP,
                        SIT => SIT_UP,
                        _ => LOAF_UP,
                    }],
                ));
            }
            cats.push(c);
        }
        let town = Town { home, cats, rng };
        if let Some(i) = self.towns.iter().position(|t| t.is_none()) {
            self.towns[i] = Some(town);
            return Ok(CatTownId(i as u32));
        }
        self.towns.push(Some(town));
        Ok(CatTownId(self.towns.len() as u32 - 1))
    }

    /// How many cats a town has (fewer than asked for where its home had
    /// no room for more).
    pub fn count(&self, id: CatTownId) -> usize {
        (self.towns.get(id.0 as usize))
            .and_then(|t| t.as_ref())
            .map_or(0, |t| t.cats.len())
    }

    /// Makes every kind's crowd now (its far model is simplified from the
    /// near one, which takes a moment): call it while loading, so the first
    /// town does not pay for it in a frame of play. Kinds added later are
    /// made when their first town is.
    pub fn prepare(&mut self, world: &mut World) -> EngineResult<()> {
        for ki in 0..self.kinds.len() {
            self.crowd(world, ki)?;
        }
        Ok(())
    }

    /// The same one kind at a time, where the frames are seen: whether all
    /// of them are ready.
    pub fn prepare_one(&mut self, world: &mut World) -> EngineResult<bool> {
        if let Some(ki) = self.kinds.iter().position(|k| k.crowd.is_none()) {
            self.crowd(world, ki)?;
        }
        Ok(self.kinds.iter().all(|k| k.crowd.is_some()))
    }

    /// Takes a town's cats away.
    pub fn remove_town(&mut self, world: &mut World, id: CatTownId) -> bool {
        let Some(t) = self.towns.get_mut(id.0 as usize).and_then(|t| t.take()) else {
            return false;
        };
        for p in &t.cats {
            if let Some(c) = self.kinds[p.kind].crowd {
                world.remove_crowd_agent(c, p.agent);
            }
        }
        true
    }

    /// Every cat as it is now.
    pub fn cats(&self) -> impl Iterator<Item = CatView> + '_ {
        self.towns.iter().enumerate().flat_map(|(i, t)| {
            t.iter().flat_map(move |t| {
                t.cats.iter().enumerate().map(move |(n, c)| CatView {
                    town: CatTownId(i as u32),
                    kind: CatKind(c.kind as u32),
                    index: n,
                    at: c.at,
                    yaw: c.yaw,
                    activity: activity(c),
                    perched: c.perched,
                })
            })
        })
    }

    /// The spots of a town (for checks and debugging).
    pub fn spots(&self, id: CatTownId) -> &[CatSpot] {
        self.towns
            .get(id.0 as usize)
            .and_then(|t| t.as_ref())
            .map_or(&[], |t| &t.home.spots)
    }

    /// Moves every cat on by `dt` seconds.
    pub fn tick(&mut self, world: &mut World, dt: f32, scene: &CatScene) -> EngineResult<()> {
        if !(dt.is_finite() && dt >= 0.0) {
            return Err(EngineError::InvalidValue("cat tick dt must be >= 0".into()));
        }
        let dt = dt.min(0.25);
        for town in self.towns.iter_mut().flatten() {
            for i in 0..town.cats.len() {
                let mut c = town.cats[i].clone();
                let k = &self.kinds[c.kind];
                let crowd = k.crowd.expect("a cat's kind has a crowd");
                react(town, &mut c, k, scene, dt);
                advance(town, &mut c, scene, dt);
                if c.now.is_none() {
                    plan(town, &mut c, k, scene);
                    start_next(&mut c);
                }
                let pose = c.now.map(|s| s.clip);
                if pose != c.pose {
                    let name = pose.map(|p| k.cat.clips.all()[p].as_str());
                    world.set_crowd_agent_pose(crowd, c.agent, name)?;
                    c.pose = pose;
                }
                let speed = match c.now.map(|s| s.mv) {
                    Some(Move::Walk { mps, .. }) => mps,
                    _ => 0.0,
                };
                world.set_crowd_agent(crowd, c.agent, place(c.at, c.yaw, c.scale), speed)?;
                town.cats[i] = c;
            }
        }
        Ok(())
    }

    fn crowd(&mut self, world: &mut World, ki: usize) -> EngineResult<CrowdId> {
        let k = &mut self.kinds[ki];
        if let Some(c) = k.crowd {
            return Ok(c);
        }
        let cat = &k.cat;
        let tris: usize = cat.model.meshes.iter().map(|m| m.indices.len() / 3).sum();
        let poses: Vec<String> = cat.clips.all().into_iter().cloned().collect();
        let mut profile = CrowdProfile::new(cat.clips.idle.clone(), cat.clips.walk.clone())
            .walk_speed(cat.walk_mps)
            .poses(poses)
            .played_once(cat.clips.once_clips().cloned())
            .near(cat.near_m, cat.max_near)
            .far(cat.far_m)
            .shadows_within(cat.near_m.max(30.0))
            .far_detail((500.0 / tris.max(1) as f32).clamp(0.02, 1.0));
        profile.blend_s = 0.2;
        let c = world.add_crowd(cat.model.clone(), profile)?;
        k.crowd = Some(c);
        Ok(c)
    }
}

fn activity(c: &Puss) -> CatActivity {
    use CatActivity::*;
    if c.mood == Mood::Fleeing {
        return Fleeing;
    }
    let Some(s) = c.now else { return Standing };
    match s.clip {
        GREET | RUB => Greeting,
        WALK | TROT | RUN => Walking,
        STALK | CROUCH | POUNCE => Hunting,
        SIT_DOWN | SIT | SIT_UP => {
            if c.mood == Mood::Greeting {
                Greeting
            } else {
                Sitting
            }
        }
        GROOM => Grooming,
        LOAF_DOWN | LOAF | LOAF_UP => Loafing,
        CURL_UP | SLEEP | WAKE_UP => Sleeping,
        STRETCH => Stretching,
        JUMP | AIR | LAND => Jumping,
        STARTLE => Fleeing,
        _ => Standing,
    }
}

/// Is the straight way from `a` to `b` free?
fn clear(a: Vec2, b: Vec2, free: &dyn Fn(f32, f32) -> bool) -> bool {
    let n = (a.distance(b) / 0.35).ceil().max(1.0) as usize;
    (1..=n).all(|i| {
        let p = a.lerp(b, i as f32 / n as f32);
        free(p.x, p.y)
    })
}

/// How long a walk from `a` to `b` takes.
fn walk_secs(a: Vec2, b: Vec2, mps: f32) -> f32 {
    a.distance(b) / mps.max(1e-3)
}

/// A free point `min..max` metres from `from` (towards `dir` when given),
/// inside the home, reached in a straight line.
fn free_point(
    town: &mut Town,
    from: Vec2,
    dist: (f32, f32),
    dir: Option<Vec2>,
    free: &dyn Fn(f32, f32) -> bool,
) -> Option<Vec2> {
    let mut best: Option<(f32, Vec2)> = None;
    for _ in 0..12 {
        let a = unit(&mut town.rng) * std::f32::consts::TAU;
        let v = Vec2::new(a.sin(), a.cos());
        let p = from + v * range(dist, &mut town.rng);
        if p.distance(town.home.centre) > town.home.radius || !clear(from, p, free) {
            continue;
        }
        let score = dir.map_or(1.0, |d| v.dot(d.normalize_or_zero()));
        if best.is_none_or(|b| score > b.0) {
            best = Some((score, p));
        }
    }
    best.map(|b| b.1)
}

/// Turns, moves and ends steps.
fn advance(town: &mut Town, c: &mut Puss, scene: &CatScene, dt: f32) {
    let Some(step) = c.now else { return };
    c.t += dt;
    let u = (c.t / step.secs.max(1e-3)).clamp(0.0, 1.0);
    let turn = |c: &mut Puss, to: Vec2, dps: f32| {
        let d = to - Vec2::new(c.at.x, c.at.z);
        if d.length_squared() > 1e-6 {
            let want = flat::yaw_of(d);
            let t = dps * dt;
            c.yaw = wrap360(c.yaw + wrap180(want - c.yaw).clamp(-t, t));
        }
    };
    match step.mv {
        Move::Stay => {}
        Move::Face(p) => turn(c, p, 200.0),
        Move::Walk { to, mps } => {
            turn(c, to, 360.0);
            let here = Vec2::new(c.at.x, c.at.z);
            let d = to - here;
            let go = (mps * dt).min(d.length());
            // Walk when roughly facing the way; turn on the spot first.
            let facing = wrap180(flat::yaw_of(d) - c.yaw).abs() < 60.0;
            let next = if facing {
                here + d.normalize_or_zero() * go
            } else {
                here
            };
            if (scene.free)(next.x, next.y) || !(scene.free)(here.x, here.y) {
                c.at = Vec3::new(next.x, (scene.ground)(next.x, next.y), next.y);
            } else {
                // Blocked (someone built here, a person stands there): stop.
                c.t = step.secs;
            }
            if next.distance(to) < 0.02 {
                c.t = c.t.max(step.secs);
            }
        }
        Move::Arc { from, to, lift } => {
            let mut p = from.lerp(to, u);
            p.y += 4.0 * lift * u * (1.0 - u);
            c.at = p;
            turn(c, Vec2::new(to.x, to.z), 720.0);
        }
        Move::Carry { m } => {
            let (a, b) = (0.30, 0.72);
            let w = ((u - a) / (b - a)).clamp(0.0, 1.0);
            let fwd = Vec2::new(c.yaw.to_radians().sin(), c.yaw.to_radians().cos());
            let p = Vec2::new(c.start.x, c.start.z) + fwd * m * w;
            if (scene.free)(p.x, p.y) {
                c.at = Vec3::new(p.x, (scene.ground)(p.x, p.y), p.y);
            }
        }
    }
    // A walk ends when it arrives; any other step when its time is up.
    if c.t >= step.secs {
        if let Some(on) = step.lands {
            c.perched = on;
            if let Some(s) = on.and_then(|i| town.home.spots.get(i)) {
                c.at = s.at;
                if let Some(y) = s.yaw {
                    c.yaw = y;
                }
            }
        }
        c.now = None;
        if c.queue.is_empty() && c.mood != Mood::Easy {
            c.mood = Mood::Easy;
        }
        start_next(c);
    }
}

fn start_next(c: &mut Puss) {
    if c.now.is_some() {
        return;
    }
    if let Some(mut s) = c.queue.pop_front() {
        // Arcs and walks start from where the cat is now.
        if let Move::Arc { to, lift, .. } = s.mv {
            s.mv = Move::Arc {
                from: c.at,
                to,
                lift,
            };
        }
        if let Move::Walk { to, mps } = s.mv {
            let here = Vec2::new(c.at.x, c.at.z);
            s.secs = walk_secs(here, to, mps) + 0.6;
        }
        c.now = Some(s);
        c.t = 0.0;
        c.start = c.at;
    }
}

/// People: a rush sends a cat off; someone standing still gets a visit.
fn react(town: &mut Town, c: &mut Puss, k: &Kind, scene: &CatScene, dt: f32) {
    c.greet_wait -= dt;
    let here = Vec2::new(c.at.x, c.at.z);
    let mut threat: Option<Vec2> = None;
    let mut visit: Option<Vec2> = None;
    for p in scene.people {
        let at = Vec2::new(p.at.x, p.at.z);
        let d = at.distance(here);
        let v = Vec2::new(p.velocity.x, p.velocity.z);
        let speed = v.length();
        let towards = v.dot((here - at).normalize_or_zero());
        let rushed = (d < 4.0 && speed > 2.2 && towards > 0.5 * speed)
            || (d < 1.6 && speed > 0.9 && towards > 0.3 * speed)
            || (!c.friendly && d < 2.5 && speed > 0.6 && towards > 0.5 * speed);
        if rushed {
            threat = Some(at);
        } else if c.friendly && p.still_s > 2.5 && d < 7.0 && d > 0.6 {
            visit = Some(at);
        }
    }
    if let Some(from) = threat {
        if c.mood == Mood::Fleeing {
            return;
        }
        let near = from.distance(here);
        if c.perched.is_some() && near > 1.3 {
            return; // safe up there
        }
        if matches!(c.now.map(|s| s.mv), Some(Move::Arc { .. })) {
            return; // in mid-air: finish the jump
        }
        flee(town, c, k, from, scene);
        return;
    }
    if let Some(to) = visit {
        if c.mood != Mood::Easy || c.perched.is_some() || c.greet_wait > 0.0 {
            return;
        }
        // Not in mid-jump, asleep or on the hunt.
        let clip = c.now.map(|s| s.clip);
        if matches!(
            clip,
            Some(JUMP | AIR | LAND | POUNCE | CURL_UP | SLEEP | STALK | CROUCH)
        ) {
            return;
        }
        greet(town, c, k, to, scene);
    } else if c.mood == Mood::Greeting
        && matches!(c.now.map(|s| s.clip), Some(GREET | RUB))
        && !scene.people.iter().any(|p| p.still_s > 0.5)
    {
        // They walked off: give up, watch them go.
        c.queue.clear();
        c.now = None;
        c.mood = Mood::Easy;
        c.greet_wait = 20.0;
        let watch = scene
            .people
            .first()
            .map(|p| Vec2::new(p.at.x, p.at.z))
            .unwrap_or(here);
        c.queue
            .push_back(Step::new(IDLE, 2.0).moving(Move::Face(watch)));
    }
}

/// The clip that gets a cat up from what it is doing (None: it is up).
fn get_up(c: &Puss) -> Option<usize> {
    match c.now.map(|s| s.clip) {
        Some(SIT | SIT_DOWN | GROOM) => Some(SIT_UP),
        Some(LOAF | LOAF_DOWN) => Some(LOAF_UP),
        Some(SLEEP | CURL_UP) => Some(WAKE_UP),
        _ => None,
    }
}

fn greet(town: &mut Town, c: &mut Puss, k: &Kind, to: Vec2, scene: &CatScene) {
    let here = Vec2::new(c.at.x, c.at.z);
    // Its legs: a little to the cat's side of their feet.
    let side = (here - to).normalize_or_zero();
    let target = to + side * 0.32;
    if !clear(here, target, scene.free) {
        c.greet_wait = 10.0;
        return;
    }
    let up = get_up(c);
    c.queue.clear();
    c.now = None;
    c.mood = Mood::Greeting;
    c.greet_wait = range((60.0, 120.0), &mut town.rng);
    if let Some(u) = up {
        c.queue.push_back(Step::new(u, k.secs[u]));
    }
    let mps = k.cat.walk_mps;
    c.queue
        .push_back(Step::new(GREET, 0.0).moving(Move::Walk { to: target, mps }));
    c.queue.push_back(
        Step::new(RUB, k.secs[RUB] * range((2.0, 3.0), &mut town.rng)).moving(Move::Face(to)),
    );
    c.queue
        .push_back(Step::new(SIT_DOWN, k.secs[SIT_DOWN]).moving(Move::Face(to)));
    c.queue
        .push_back(Step::new(SIT, range((5.0, 12.0), &mut town.rng)).moving(Move::Face(to)));
    c.queue.push_back(Step::new(SIT_UP, k.secs[SIT_UP]));
}

fn flee(town: &mut Town, c: &mut Puss, k: &Kind, from: Vec2, scene: &CatScene) {
    let here = Vec2::new(c.at.x, c.at.z);
    let away = (here - from).normalize_or_zero();
    c.queue.clear();
    c.now = None;
    c.mood = Mood::Fleeing;
    c.greet_wait = c.greet_wait.max(30.0);
    if let Some(on) = c.perched.take() {
        // Down off the far side.
        let s = town.home.spots[on];
        let down = here + away * 0.7;
        let to = Vec3::new(down.x, (scene.ground)(down.x, down.y), down.y);
        c.queue.push_back(Step::new(JUMP, k.secs[JUMP] * 0.6));
        c.queue.push_back(
            Step::new(AIR, 0.42)
                .moving(Move::Arc {
                    from: s.at,
                    to,
                    lift: 0.15,
                })
                .lands(None),
        );
        c.queue.push_back(Step::new(LAND, k.secs[LAND]));
    } else {
        c.queue.push_back(Step::new(STARTLE, k.secs[STARTLE]));
    }
    // Up onto a spot away from them, or off along the ground.
    let spot = best_spot(town, here, (1.5, 8.0), Some(away), scene, Some(from));
    let run = k.cat.run_mps;
    if let Some((i, foot)) = spot {
        c.queue
            .push_back(Step::new(RUN, 0.0).moving(Move::Walk { to: foot, mps: run }));
        jump_up(c, k, town.home.spots[i], i);
        c.queue
            .push_back(Step::new(IDLE, range((4.0, 8.0), &mut town.rng)).moving(Move::Face(from)));
        c.queue
            .push_back(Step::new(SIT_DOWN, k.secs[SIT_DOWN]).moving(Move::Face(from)));
        c.queue
            .push_back(Step::new(SIT, range((8.0, 20.0), &mut town.rng)));
        c.queue.push_back(Step::new(SIT_UP, k.secs[SIT_UP]));
    } else if let Some(to) = free_point(town, here, (5.0, 9.0), Some(away), scene.free) {
        c.queue
            .push_back(Step::new(RUN, 0.0).moving(Move::Walk { to, mps: run }));
        c.queue
            .push_back(Step::new(IDLE, range((3.0, 6.0), &mut town.rng)).moving(Move::Face(from)));
    } else {
        c.queue
            .push_back(Step::new(IDLE, 3.0).moving(Move::Face(from)));
    }
}

/// The share of a town's cats that start up on a spot (where it has spots).
const START_PERCHED: f32 = 0.4;
/// A wandering cat further than this from every spot turns back to the nearest.
const STRAY_M: f32 = 10.0;

/// A spot drawn by how much cats like it, leaving out `taken` ones; None
/// where no spot is left or none is liked.
fn liked_spot(spots: &[CatSpot], taken: &[usize], rng: &mut u64) -> Option<usize> {
    let w = |i: usize| {
        if taken.contains(&i) {
            0.0
        } else {
            spots[i].liking
        }
    };
    let total: f32 = (0..spots.len()).map(w).sum();
    if total <= 0.0 {
        return None;
    }
    let mut r = unit(rng) * total;
    let mut last = None;
    for i in 0..spots.len() {
        let wi = w(i);
        if wi <= 0.0 {
            continue;
        }
        last = Some(i);
        if r < wi {
            return last;
        }
        r -= wi;
    }
    last
}

/// Where a cat at `here` has strayed too far and should turn back to: the
/// nearest spot once all are over [`STRAY_M`] away, or the home's centre
/// (a home without spots) from half its radius out.
fn way_back(home: &CatHome, here: Vec2) -> Option<Vec2> {
    let near = home
        .spots
        .iter()
        .map(|s| Vec2::new(s.at.x, s.at.z))
        .min_by(|a, b| {
            a.distance_squared(here)
                .total_cmp(&b.distance_squared(here))
        });
    match near {
        Some(p) => (p.distance(here) > STRAY_M).then(|| p - here),
        None => (here.distance(home.centre) > home.radius * 0.5).then(|| home.centre - here),
    }
}

/// A free spot within `dist` (preferring `dir`), not taken by another cat
/// and not near `avoid`: its index and the ground point a cat jumps from.
fn best_spot(
    town: &mut Town,
    here: Vec2,
    dist: (f32, f32),
    dir: Option<Vec2>,
    scene: &CatScene,
    avoid: Option<Vec2>,
) -> Option<(usize, Vec2)> {
    let taken: Vec<usize> = town.cats.iter().flat_map(spots_of).collect();
    let mut best: Option<(f32, usize, Vec2)> = None;
    for (i, s) in town.home.spots.iter().enumerate() {
        let top = Vec2::new(s.at.x, s.at.z);
        let d = top.distance(here);
        if d < dist.0 * 0.5 || d > dist.1 || taken.contains(&i) {
            continue;
        }
        if avoid.is_some_and(|a| a.distance(top) < 2.5) {
            continue;
        }
        // Jump from the near side, 0.5 m off.
        let back = (here - top).normalize_or_zero();
        let foot = top + back * 0.5;
        if !(scene.free)(foot.x, foot.y) || !clear(here, foot, scene.free) {
            continue;
        }
        let score = dir.map_or(0.0, |v| (top - here).normalize_or_zero().dot(v) * 4.0) - d * 0.2
            + s.liking * 1.5
            + unit(&mut town.rng);
        if best.is_none_or(|b| score > b.0) {
            best = Some((score, i, foot));
        }
    }
    best.map(|b| (b.1, b.2))
}

/// The spots a cat is on or on its way to.
fn spots_of(c: &Puss) -> impl Iterator<Item = usize> + '_ {
    let heading = c
        .now
        .iter()
        .chain(c.queue.iter())
        .filter_map(|s| s.lands.flatten());
    c.perched.into_iter().chain(heading)
}

/// Jump onto spot `i` from where the cat will be.
fn jump_up(c: &mut Puss, k: &Kind, s: CatSpot, i: usize) {
    let top = Vec2::new(s.at.x, s.at.z);
    c.queue
        .push_back(Step::new(IDLE, 0.25).moving(Move::Face(top)));
    c.queue
        .push_back(Step::new(JUMP, k.secs[JUMP]).moving(Move::Face(top)));
    c.queue.push_back(
        Step::new(AIR, 0.38)
            .moving(Move::Arc {
                from: Vec3::ZERO,
                to: s.at,
                lift: 0.18,
            })
            .lands(Some(i)),
    );
    c.queue.push_back(Step::new(LAND, k.secs[LAND]));
}

/// The cat's next few things to do, when it has nothing queued.
fn plan(town: &mut Town, c: &mut Puss, k: &Kind, scene: &CatScene) {
    let day = scene.daylight.clamp(0.0, 1.0);
    let s = &k.secs;
    let here = Vec2::new(c.at.x, c.at.z);
    let rng = &mut town.rng;
    let r = unit(rng);
    if let Some(on) = c.perched {
        // Up on a spot: settle there a while, then hop down.
        let spot = town.home.spots[on];
        if r < 0.7 {
            match if spot.narrow { 0 } else { pick(3, rng) } {
                0 => {
                    c.queue.push_back(Step::new(SIT_DOWN, s[SIT_DOWN]));
                    c.queue.push_back(Step::new(SIT, range((15.0, 45.0), rng)));
                    if unit(rng) < 0.4 {
                        c.queue.push_back(Step::new(GROOM, s[GROOM] * 2.0));
                    }
                    c.queue.push_back(Step::new(SIT_UP, s[SIT_UP]));
                }
                1 => {
                    c.queue.push_back(Step::new(LOAF_DOWN, s[LOAF_DOWN]));
                    c.queue.push_back(Step::new(LOAF, range((25.0, 70.0), rng)));
                    c.queue.push_back(Step::new(LOAF_UP, s[LOAF_UP]));
                }
                _ => {
                    c.queue.push_back(Step::new(CURL_UP, s[CURL_UP]));
                    c.queue
                        .push_back(Step::new(SLEEP, range((40.0, 120.0), rng)));
                    c.queue.push_back(Step::new(WAKE_UP, s[WAKE_UP]));
                }
            }
            return;
        }
        let a = unit(rng) * std::f32::consts::TAU;
        let mut down = None;
        for t in 0..8 {
            let ang = a + t as f32 * std::f32::consts::FRAC_PI_4;
            let p = Vec2::new(spot.at.x, spot.at.z) + Vec2::new(ang.sin(), ang.cos()) * 0.75;
            if (scene.free)(p.x, p.y) {
                down = Some(p);
                break;
            }
        }
        let Some(p) = down else {
            c.queue.push_back(Step::new(IDLE, 5.0));
            return;
        };
        c.queue
            .push_back(Step::new(IDLE, 0.4).moving(Move::Face(p)));
        c.queue
            .push_back(Step::new(JUMP, s[JUMP] * 0.6).moving(Move::Face(p)));
        let to = Vec3::new(p.x, (scene.ground)(p.x, p.y), p.y);
        c.queue.push_back(
            Step::new(AIR, 0.42)
                .moving(Move::Arc {
                    from: spot.at,
                    to,
                    lift: 0.12,
                })
                .lands(None),
        );
        c.queue.push_back(Step::new(LAND, s[LAND]));
        return;
    }
    // On the ground: weigh what to do by the time of day.
    let weights = [
        ("wander", 0.30),
        ("sit", 0.18),
        ("loaf", 0.10),
        ("nap", 0.06 + 0.10 * day),
        ("perch", 0.20),
        ("hunt", 0.02 + 0.08 * day),
        ("stretch", 0.03),
        ("stand", 0.06),
    ];
    let total: f32 = weights.iter().map(|w| w.1).sum();
    let mut pickw = r * total;
    let mut what = "stand";
    for (n, w) in weights {
        if pickw < w {
            what = n;
            break;
        }
        pickw -= w;
    }
    match what {
        "wander" => {
            let back = way_back(&town.home, here);
            if let Some(to) = free_point(town, here, (2.0, 9.0), back, scene.free) {
                let rng = &mut town.rng;
                let (clip, mps) = if unit(rng) < 0.15 {
                    (TROT, k.cat.trot_mps)
                } else {
                    (WALK, k.cat.walk_mps)
                };
                c.queue
                    .push_back(Step::new(clip, 0.0).moving(Move::Walk { to, mps }));
                c.queue.push_back(Step::new(IDLE, range((1.0, 4.0), rng)));
            } else {
                c.queue.push_back(Step::new(IDLE, 3.0));
            }
        }
        "sit" => {
            c.queue.push_back(Step::new(SIT_DOWN, s[SIT_DOWN]));
            c.queue.push_back(Step::new(SIT, range((4.0, 14.0), rng)));
            if unit(rng) < 0.5 {
                c.queue
                    .push_back(Step::new(GROOM, s[GROOM] * range((1.0, 3.0), rng)));
                c.queue.push_back(Step::new(SIT, range((3.0, 8.0), rng)));
            }
            c.queue.push_back(Step::new(SIT_UP, s[SIT_UP]));
        }
        "loaf" => {
            c.queue.push_back(Step::new(LOAF_DOWN, s[LOAF_DOWN]));
            c.queue.push_back(Step::new(LOAF, range((10.0, 30.0), rng)));
            c.queue.push_back(Step::new(LOAF_UP, s[LOAF_UP]));
        }
        "nap" => {
            c.queue.push_back(Step::new(CURL_UP, s[CURL_UP]));
            c.queue
                .push_back(Step::new(SLEEP, range((20.0, 70.0), rng)));
            c.queue.push_back(Step::new(WAKE_UP, s[WAKE_UP]));
            c.queue.push_back(Step::new(STRETCH, s[STRETCH]));
        }
        "perch" => {
            if let Some((i, foot)) = best_spot(town, here, (1.0, 14.0), None, scene, None) {
                let mps = k.cat.walk_mps;
                c.queue
                    .push_back(Step::new(WALK, 0.0).moving(Move::Walk { to: foot, mps }));
                jump_up(c, k, town.home.spots[i], i);
            } else {
                c.queue.push_back(Step::new(IDLE, 2.0));
            }
        }
        "hunt" => {
            let fwd = Vec2::new(c.yaw.to_radians().sin(), c.yaw.to_radians().cos());
            if let Some(prey) = free_point(town, here, (1.2, 2.0), Some(fwd), scene.free) {
                let rng = &mut town.rng;
                let creep = here.lerp(prey, 0.25);
                let pounce_from = here.lerp(prey, 0.25);
                c.queue
                    .push_back(Step::new(CROUCH, s[CROUCH]).moving(Move::Face(prey)));
                c.queue.push_back(Step::new(STALK, 0.0).moving(Move::Walk {
                    to: creep,
                    mps: k.cat.stalk_mps.max(0.1),
                }));
                c.queue.push_back(
                    Step::new(CROUCH, s[CROUCH] * range((1.0, 2.0), rng)).moving(Move::Face(prey)),
                );
                let m = (prey.distance(pounce_from) - 0.1).clamp(0.2, 0.6);
                c.queue
                    .push_back(Step::new(POUNCE, s[POUNCE]).moving(Move::Carry { m }));
                c.queue.push_back(Step::new(IDLE, 1.0));
                c.queue.push_back(Step::new(SIT_DOWN, s[SIT_DOWN]));
                c.queue.push_back(Step::new(GROOM, s[GROOM]));
                c.queue.push_back(Step::new(SIT_UP, s[SIT_UP]));
            } else {
                c.queue.push_back(Step::new(IDLE, 2.0));
            }
        }
        "stretch" => {
            c.queue.push_back(Step::new(STRETCH, s[STRETCH]));
        }
        _ => {
            c.queue.push_back(Step::new(IDLE, range((2.0, 6.0), rng)));
        }
    }
}

/// An agent's place: on its feet, at its size.
fn place(at: Vec3, yaw: f32, scale: f32) -> Place {
    Place::new(at.x, at.y, at.z)
        .with_yaw_deg(yaw)
        .with_scale(scale)
}

// --- dice ---

fn unit(rng: &mut u64) -> f32 {
    crate::rng::unit_of_u64(crate::rng::xorshift64(rng))
}

fn range((lo, hi): (f32, f32), rng: &mut u64) -> f32 {
    lo + (hi - lo) * unit(rng)
}

fn pick(n: usize, rng: &mut u64) -> usize {
    ((unit(rng) * n as f32) as usize).min(n.saturating_sub(1))
}

fn wrap360(a: f32) -> f32 {
    a.rem_euclid(360.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3Swizzles;

    fn model() -> Arc<AnimatedModel> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        Arc::new(
            AnimatedModel::load_with(path, examples, &crate::limits::EngineLimits::default())
                .unwrap(),
        )
    }

    /// Every clip played by the test model's idle or walk.
    fn clips() -> CatClips {
        let mut c = CatClips::default();
        for (i, n) in [
            &mut c.idle,
            &mut c.walk,
            &mut c.greet,
            &mut c.trot,
            &mut c.run,
            &mut c.stalk,
            &mut c.crouch,
            &mut c.pounce,
            &mut c.sit_down,
            &mut c.sit,
            &mut c.sit_up,
            &mut c.groom,
            &mut c.loaf_down,
            &mut c.loaf,
            &mut c.loaf_up,
            &mut c.curl_up,
            &mut c.sleep,
            &mut c.wake_up,
            &mut c.stretch,
            &mut c.jump,
            &mut c.air,
            &mut c.land,
            &mut c.rub,
            &mut c.startle,
        ]
        .into_iter()
        .enumerate()
        {
            *n = if i % 3 == 1 { "walk" } else { "idle" }.into();
        }
        c
    }

    #[test]
    #[ignore = "full"]
    fn cats_start_among_the_spots_some_up_on_them() {
        let mut world = World::new();
        let mut cats = Cats::new();
        let kind = cats
            .add_kind(Cat::new("tabby", model()).clips(clips()))
            .unwrap();
        let ground = |_x: f32, _z: f32| 0.0;
        let free = |_x: f32, _z: f32| true;
        // The houses (lids, a bench, posts) stand in one corner of a wide home.
        let lids = [Vec3::new(20.0, 0.9, 20.0), Vec3::new(24.0, 0.45, 18.0)];
        let mut spots: Vec<CatSpot> = lids.iter().map(|&p| CatSpot::new(p)).collect();
        for i in 0..20 {
            let post = Vec3::new(16.0 + i as f32, 1.05, 26.0);
            spots.push(CatSpot::new(post).liked(0.2).narrow());
        }
        let (mut up, mut on_lid, mut all) = (0, 0, 0);
        for seed in 0..40 {
            let home = CatHome::new(Vec2::ZERO, 60.0).spots(spots.clone());
            let town = cats
                .add_town(&mut world, kind, home, 4, seed, &ground, &free)
                .unwrap();
            let scene = CatScene {
                ground: &ground,
                free: &free,
                people: &[],
                daylight: 1.0,
            };
            cats.tick(&mut world, 0.0, &scene).unwrap();
            let mut taken = Vec::new();
            for c in cats.cats() {
                all += 1;
                let near = spots
                    .iter()
                    .map(|s| s.at.xz().distance(c.at.xz()))
                    .fold(f32::MAX, f32::min);
                assert!(near <= 5.01, "a cat starts {near} m from every spot");
                if let Some(i) = c.perched {
                    up += 1;
                    on_lid += usize::from(i < lids.len());
                    assert_eq!(c.at, spots[i].at);
                    assert!(!taken.contains(&i), "two cats start on one spot");
                    taken.push(i);
                    let settled = matches!(c.activity, CatActivity::Sitting)
                        || !spots[i].narrow && c.activity != CatActivity::Standing;
                    assert!(settled, "a cat on spot {i} starts {:?}", c.activity);
                }
            }
            assert!(cats.remove_town(&mut world, town));
        }
        assert!(
            up * 4 > all && up * 2 < all,
            "{up} of {all} cats start up on a spot"
        );
        // Two lids against twenty posts of a fifth the liking: about a third.
        assert!(
            on_lid * 5 > up,
            "{on_lid} of {up} perched cats chose a lid over a post"
        );
        // A cat that strayed turns back to the nearest spot, one near it does not.
        let home = CatHome::new(Vec2::ZERO, 60.0).spots(spots.clone());
        let back = way_back(&home, Vec2::new(20.0, 0.0)).unwrap();
        assert!(back.normalize().dot(Vec2::Y) > 0.9, "{back}");
        assert!(way_back(&home, Vec2::new(22.0, 14.0)).is_none());
        // Without spots the middle of the home is the anchor.
        let bare = CatHome::new(Vec2::ZERO, 60.0);
        assert!(way_back(&bare, Vec2::new(10.0, 0.0)).is_none());
        assert!(way_back(&bare, Vec2::new(40.0, 0.0)).unwrap().x < 0.0);
        assert!(add_bad_spot(&mut cats, &mut world, kind).is_err());
        // A town of two kinds (coats) has both, on the same spots.
        let ginger = cats
            .add_kind(Cat::new("ginger", model()).clips(clips()))
            .unwrap();
        let home = CatHome::new(Vec2::ZERO, 60.0).spots(spots.clone());
        let mix = [(kind, 1.0), (ginger, 1.0)];
        let town = cats
            .add_town_of(&mut world, &mix, home.clone(), 16, 5, &ground, &free)
            .unwrap();
        let gingers = cats.cats().filter(|c| c.kind == ginger).count();
        assert!((7..=9).contains(&gingers), "{gingers} of 16 are ginger");
        let mut on: Vec<usize> = cats.cats().filter_map(|c| c.perched).collect();
        let n = on.len();
        on.sort_unstable();
        on.dedup();
        assert_eq!(on.len(), n, "cats of two kinds start on one spot");
        assert!(cats.remove_town(&mut world, town));
        assert_eq!(cats.cats().count(), 0);
        // Four cats of four coats: one of each, whatever the seed.
        let grey = cats
            .add_kind(Cat::new("grey", model()).clips(clips()))
            .unwrap();
        let black = cats
            .add_kind(Cat::new("black", model()).clips(clips()))
            .unwrap();
        let four = [(kind, 3.0), (grey, 3.0), (ginger, 2.0), (black, 2.0)];
        for seed in 0..20 {
            let town = cats
                .add_town_of(&mut world, &four, home.clone(), 4, seed, &ground, &free)
                .unwrap();
            let mut seen: Vec<CatKind> = cats.cats().map(|c| c.kind).collect();
            seen.sort_unstable_by_key(|k| k.0);
            seen.dedup();
            assert_eq!(seen.len(), 4, "seed {seed}: four cats wear {seen:?}");
            assert!(cats.remove_town(&mut world, town));
        }
        // Up on a spot at the start, a cat is still there a quarter of a
        // minute later, and most are after a minute.
        let (mut up0, mut up60) = (0, 0);
        for seed in 100..130 {
            let town = cats
                .add_town(&mut world, kind, home.clone(), 4, seed, &ground, &free)
                .unwrap();
            let scene = CatScene {
                ground: &ground,
                free: &free,
                people: &[],
                daylight: 1.0,
            };
            let start: Vec<bool> = cats.cats().map(|c| c.perched.is_some()).collect();
            for f in 0..60 * 60 {
                cats.tick(&mut world, 1.0 / 60.0, &scene).unwrap();
                if f == 60 * 15 {
                    let stayed = (cats.cats().zip(&start)).all(|(c, s)| !s || c.perched.is_some());
                    assert!(stayed, "seed {seed}: a cat left its spot within 15 s");
                }
            }
            up0 += start.iter().filter(|s| **s).count();
            up60 += (cats.cats().zip(&start))
                .filter(|(c, s)| **s && c.perched.is_some())
                .count();
            assert!(cats.remove_town(&mut world, town));
        }
        assert!(
            up60 * 3 > up0 * 2,
            "{up60} of {up0} cats are still up after a minute"
        );
        // Spots outside the home (a far paddock's posts) and a spot walled in
        // on every side start no cat and stop none from starting.
        let walled = Vec2::new(-20.0, -20.0);
        let open = |x: f32, z: f32| Vec2::new(x, z).distance(walled) > 6.0;
        let odd = CatHome::new(Vec2::ZERO, 40.0).spots(vec![
            CatSpot::new(Vec3::new(walled.x, 0.9, walled.y)),
            CatSpot::new(Vec3::new(80.0, 1.0, 0.0)),
            CatSpot::new(Vec3::new(0.0, 1.0, -90.0)),
        ]);
        for seed in 0..20 {
            let town = cats
                .add_town(&mut world, kind, odd.clone(), 5, seed, &ground, &open)
                .unwrap();
            for c in cats.cats() {
                assert!(
                    c.at.xz().length() <= 40.0,
                    "seed {seed}: a cat starts outside"
                );
                assert!(c.perched.is_none_or(|i| i == 0));
                assert!(c.perched.is_some() || open(c.at.x, c.at.z));
            }
            assert!(cats.remove_town(&mut world, town));
        }
        // No free ground at all: the cats its spots hold, and no error.
        let none = |_x: f32, _z: f32| false;
        for seed in 0..10 {
            let town = cats
                .add_town(&mut world, kind, odd.clone(), 5, seed, &ground, &none)
                .unwrap();
            assert!(cats.count(town) <= 1, "seed {seed}");
            assert!(cats.cats().all(|c| c.perched == Some(0)));
            assert!(cats.remove_town(&mut world, town));
        }
        cats.prepare(&mut world).unwrap();
        for bad in [
            &[][..],
            &[(kind, 0.0)],
            &[(kind, -1.0)],
            &[(CatKind(9), 1.0)],
        ] {
            assert!(cats
                .add_town_of(&mut world, bad, home.clone(), 2, 1, &ground, &free)
                .is_err());
        }
    }

    fn add_bad_spot(cats: &mut Cats, world: &mut World, kind: CatKind) -> EngineResult<CatTownId> {
        let home = CatHome::new(Vec2::ZERO, 20.0)
            .spots(vec![CatSpot::new(Vec3::new(0.0, 1.0, 2.0)).liked(-1.0)]);
        cats.add_town(world, kind, home, 1, 1, &|_, _| 0.0, &|_, _| true)
    }

    #[test]
    #[ignore = "full"]
    fn cats_perch_visit_a_still_person_and_flee_a_rush() {
        let mut world = World::new();
        let mut cats = Cats::new();
        assert!(
            cats.add_kind(Cat::new("bad", model())).is_err(),
            "clip names are checked"
        );
        let kind = cats
            .add_kind(Cat::new("tabby", model()).clips(clips()).friendly(1.0))
            .unwrap();
        let ground = |_x: f32, _z: f32| 0.0;
        // A house at x 5..9 the cats never walk into.
        let free = |x: f32, z: f32| !(5.0..9.0).contains(&x) || !(-2.0..2.0).contains(&z);
        let spots = vec![
            CatSpot::new(Vec3::new(-3.0, 0.9, 0.0)),
            CatSpot::new(Vec3::new(3.0, 0.75, -3.0)),
            CatSpot::new(Vec3::new(0.0, 1.05, 4.0)),
        ];
        let home = CatHome::new(Vec2::ZERO, 12.0).spots(spots);
        let town = cats
            .add_town(&mut world, kind, home, 4, 3, &ground, &free)
            .unwrap();
        assert_eq!(cats.cats().count(), 4);
        let far = CatPerson {
            at: Vec3::new(40.0, 0.0, 40.0),
            velocity: Vec3::ZERO,
            still_s: 0.0,
        };
        let mut perched = 0;
        for _ in 0..60 * 400 {
            let scene = CatScene {
                ground: &ground,
                free: &free,
                people: &[far],
                daylight: 1.0,
            };
            cats.tick(&mut world, 1.0 / 60.0, &scene).unwrap();
            for c in cats.cats() {
                let p = Vec2::new(c.at.x, c.at.z);
                assert!(
                    free(p.x, p.y) || c.perched.is_some(),
                    "a cat walked into the house"
                );
                assert!(p.length() < 13.0, "a cat left home: {p}");
                if let Some(i) = c.perched {
                    if c.activity != CatActivity::Jumping {
                        assert!((c.at - cats.spots(town)[i].at).length() < 1e-3);
                    }
                }
            }
            perched += cats.cats().filter(|c| c.perched.is_some()).count();
        }
        assert!(perched > 0, "no cat ever climbed a spot");
        // Someone stands still next to the cats: a cat on the ground comes over.
        let c0 = cats.cats().find(|c| c.perched.is_none()).unwrap();
        let me = CatPerson {
            at: c0.at + Vec3::new(3.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            still_s: 5.0,
        };
        let me = if free(me.at.x, me.at.z) {
            me
        } else {
            CatPerson {
                at: c0.at - Vec3::new(3.0, 0.0, 0.0),
                ..me
            }
        };
        let mut came = false;
        for _ in 0..60 * 40 {
            let scene = CatScene {
                ground: &ground,
                free: &free,
                people: &[me],
                daylight: 1.0,
            };
            cats.tick(&mut world, 1.0 / 60.0, &scene).unwrap();
            came |= cats.cats().any(|c| {
                c.activity == CatActivity::Greeting
                    && Vec2::new(c.at.x - me.at.x, c.at.z - me.at.z).length() < 0.5
            });
        }
        assert!(came, "no cat came to the still person");
        // Now they run at the nearest cat on the ground: it darts off.
        let target = cats
            .cats()
            .filter(|c| c.perched.is_none() && c.activity != CatActivity::Jumping)
            .min_by(|a, b| (a.at - me.at).length().total_cmp(&(b.at - me.at).length()))
            .unwrap();
        let dir = (target.at - me.at).normalize();
        let rush = CatPerson {
            at: target.at - dir * 2.0,
            velocity: dir * 4.0,
            still_s: 0.0,
        };
        let before = target.at;
        let mut fled = false;
        // (The test model's startle is its idle: a few seconds.)
        for _ in 0..60 * 12 {
            let scene = CatScene {
                ground: &ground,
                free: &free,
                people: &[rush],
                daylight: 1.0,
            };
            cats.tick(&mut world, 1.0 / 60.0, &scene).unwrap();
            let c = cats.cats().find(|c| c.index == target.index).unwrap();
            fled |= c.activity == CatActivity::Fleeing;
        }
        let c = cats.cats().find(|c| c.index == target.index).unwrap();
        assert!(fled, "the rushed cat did not start");
        assert!(
            (c.at - before).length() > 1.0 || c.perched.is_some(),
            "the rushed cat stayed put"
        );
        assert!(cats.remove_town(&mut world, town));
        assert_eq!(cats.cats().count(), 0);
    }
}
