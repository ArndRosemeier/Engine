//! Herds: animals that graze, wander and rest inside a pen.
//!
//! A herd is a few animals of one or more kinds (cows and a calf, hens and a
//! rooster) kept inside a polygon: a paddock's fence line, a farm yard, a
//! common pasture. Each animal picks what to do next on its own: graze on the
//! spot, stand and look round, wander a few metres to a fresh patch (towards
//! the others, keeping its distance from them), go to a trough or a hen
//! house now and then, lie down for a while and get up again. They turn
//! before they walk, tilt with the slope and never leave the pen.
//!
//! Game on open land lives otherwise: [`Herd::wild`] makes a herd of them
//! that wanders from pasture to pasture, minds its young and runs as one.
//!
//! Every kind is one [`crate::crowd`] crowd for all herds, so a hundred cows
//! are one instanced draw far away and full animated characters close by.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # use std::sync::Arc;
//! # fn demo(world: &mut World, cow: Arc<AnimatedModel>) -> EngineResult<()> {
//! let mut herds = Herds::new();
//! let cows = herds.add_animal(
//!     Animal::new("cow", cow, "Idle", "Walk_100")
//!         .graze(["Idle_2", "Idle_3"])
//!         .rest(Rest::lying("Lying").down("IdleToLying").up("LyingToStand")),
//! )?;
//! let pen = vec![Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), Vec2::new(20.0, 15.0), Vec2::new(0.0, 15.0)];
//! let ground = |_x: f32, _z: f32| 0.0;
//! herds.add_herd(world, Herd::new(pen).animals(cows, 3).seed(7), &ground)?;
//! // Every frame:
//! herds.tick(world, 1.0 / 60.0, &ground)?;
//! # Ok(()) }
//! ```

use crate::angle::wrap_deg as wrap180;
use crate::anim::{globals_from_locals, sample_locals, AnimatedModel};
use crate::anim_life::{turn::Turning, LifeRig};
use crate::crowd::{CrowdAgentId, CrowdId, CrowdProfile, FarModel};
use crate::error::{EngineError, EngineResult};
use crate::flat;
use crate::place::Place;
use crate::world::{EntityId, World};
use glam::{Vec2, Vec3};
use std::sync::Arc;

mod wild;
pub use wild::{Danger, HerdEvent, HerdNews, Wild};

/// How an animal lies down and gets up.
#[derive(Clone, Debug, PartialEq)]
pub struct Rest {
    /// The clip it lies in (looping).
    pub lying: String,
    /// Played once from standing to lying.
    pub down: Option<String>,
    /// Played once from lying to standing.
    pub up: Option<String>,
    /// Seconds it stays down (min, max).
    pub seconds: (f32, f32),
}

impl Rest {
    /// Lying in `clip`; without `down` and `up` it fades in and out.
    pub fn lying(clip: impl Into<String>) -> Self {
        Self {
            lying: clip.into(),
            down: None,
            up: None,
            seconds: (25.0, 90.0),
        }
    }

    /// The clip from standing to lying.
    pub fn down(mut self, clip: impl Into<String>) -> Self {
        self.down = Some(clip.into());
        self
    }

    /// The clip from lying to standing.
    pub fn up(mut self, clip: impl Into<String>) -> Self {
        self.up = Some(clip.into());
        self
    }

    /// How long it stays down, in seconds.
    pub fn seconds(mut self, min: f32, max: f32) -> Self {
        self.seconds = (min, max);
        self
    }
}

/// One kind of animal: its model, which clip does what, and its manners.
#[derive(Clone, Debug)]
pub struct Animal {
    /// For messages and reports.
    pub name: String,
    pub model: Arc<AnimatedModel>,
    /// Standing still.
    pub idle: String,
    /// Walking (played faster or slower to match the speed).
    pub walk: String,
    /// The ground speed the walk clip was made for (m/s); measured from the
    /// clip when not given ([`AnimatedModel::stance_speed`]).
    pub walk_mps: Option<f32>,
    /// Other standing loops: looking round, flicking the tail.
    pub idles: Vec<String>,
    /// Head-down loops on the spot.
    pub graze: Vec<String>,
    /// A slow head-down walk (and its ground speed, m/s; measured when 0).
    pub graze_walk: Option<(String, f32)>,
    /// Lying down, for those that do.
    pub rest: Option<Rest>,
    /// Running, for wild animals that bolt (and its ground speed, m/s;
    /// measured when 0). Without it a fleeing animal plays its walk fast.
    pub run: Option<(String, f32)>,
    /// A call at something it is wary of (played once, head up): a bellow.
    pub warn: Option<String>,
    /// How fast it goes from spot to spot (m/s); its walk clip's speed when
    /// not given, so its feet keep to the ground.
    pub wander_mps: Option<f32>,
    /// How far it keeps from the others (m, centre to centre).
    pub space_m: f32,
    /// Turning speed (degrees per second).
    pub turn_dps: f32,
    /// Size spread: each animal is scaled by a value in this range.
    pub scale: (f32, f32),
    /// Share of its time spent grazing (0..1); the rest is standing,
    /// wandering and resting.
    pub grazing: f32,
    /// How much it likes the others' company (0 loner .. 1 sticks close).
    pub flocking: f32,
    /// Full animated characters within this distance (m).
    pub near_m: f32,
    /// At most this many full characters of this kind at once.
    pub max_near: usize,
    /// Not drawn beyond this distance (m).
    pub far_m: f32,
    /// Its far model, simplified ahead of time ([`Animal::prepare_far`]);
    /// without it the first herd of the kind makes it, in that frame.
    pub far: Option<FarModel>,
    /// A far model of one's own ([`Animal::far_model`]), before `far`.
    pub far_own: Option<Arc<AnimatedModel>>,
    /// A lighter full character from this distance on ([`Animal::mid_model`]).
    pub mid: Option<(Arc<AnimatedModel>, f32)>,
}

impl Animal {
    /// A kind from its model and its idle and walk clips.
    pub fn new(
        name: impl Into<String>,
        model: Arc<AnimatedModel>,
        idle: impl Into<String>,
        walk: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            model,
            idle: idle.into(),
            walk: walk.into(),
            walk_mps: None,
            idles: Vec::new(),
            graze: Vec::new(),
            graze_walk: None,
            rest: None,
            run: None,
            warn: None,
            wander_mps: None,
            space_m: 2.5,
            turn_dps: 70.0,
            scale: (0.93, 1.07),
            grazing: 0.55,
            flocking: 0.6,
            near_m: 30.0,
            max_near: 10,
            far_m: 420.0,
            far: None,
            far_own: None,
            mid: None,
        }
    }

    /// Far away it is drawn as `model`, made for that by hand (the same
    /// skeleton and clips), instead of a simplified copy.
    pub fn far_model(mut self, model: Arc<AnimatedModel>) -> Self {
        self.far_own = Some(model);
        self
    }

    /// Full characters `from_m` metres away and farther wear `model`, a
    /// lighter one with the same skeleton and clips.
    pub fn mid_model(mut self, model: Arc<AnimatedModel>, from_m: f32) -> Self {
        self.mid = Some((model, from_m));
        self
    }

    /// It calls at a danger (wild herds): a clip played once.
    pub fn warn(mut self, clip: impl Into<String>) -> Self {
        self.warn = Some(clip.into());
        self
    }

    /// Simplifies its far model now (about 700 triangles, whatever the
    /// model): tens of milliseconds, so call it on a loading thread, not in
    /// a frame of play.
    pub fn prepare_far(mut self) -> Self {
        self.far = Some(FarModel::simplify(&self.model, far_fraction(&self.model)));
        self
    }

    /// The walk clip's own ground speed (m/s), instead of measuring it.
    pub fn walk_speed(mut self, mps: f32) -> Self {
        self.walk_mps = Some(mps);
        self
    }

    /// More standing loops.
    pub fn idles<S: Into<String>>(mut self, clips: impl IntoIterator<Item = S>) -> Self {
        self.idles = clips.into_iter().map(Into::into).collect();
        self
    }

    /// Head-down loops on the spot.
    pub fn graze<S: Into<String>>(mut self, clips: impl IntoIterator<Item = S>) -> Self {
        self.graze = clips.into_iter().map(Into::into).collect();
        self
    }

    /// A slow walk with the head down; `mps` its ground speed (0: measure).
    pub fn graze_walk(mut self, clip: impl Into<String>, mps: f32) -> Self {
        self.graze_walk = Some((clip.into(), mps));
        self
    }

    /// It lies down now and then.
    pub fn rest(mut self, rest: Rest) -> Self {
        self.rest = Some(rest);
        self
    }

    /// It runs (when it flees, [`Herds::alarm`]); `mps` the clip's ground
    /// speed (0: measure).
    pub fn run(mut self, clip: impl Into<String>, mps: f32) -> Self {
        self.run = Some((clip.into(), mps));
        self
    }

    /// Wandering speed (m/s).
    pub fn wander_speed(mut self, mps: f32) -> Self {
        self.wander_mps = Some(mps);
        self
    }

    /// Distance kept from the others (m).
    pub fn space(mut self, metres: f32) -> Self {
        self.space_m = metres;
        self
    }

    /// Turning speed (degrees per second).
    pub fn turn_speed(mut self, dps: f32) -> Self {
        self.turn_dps = dps;
        self
    }

    /// Size spread (each animal gets a scale in `min..max`).
    pub fn scale(mut self, min: f32, max: f32) -> Self {
        self.scale = (min, max);
        self
    }

    /// Share of its time spent grazing (0..1).
    pub fn grazing(mut self, share: f32) -> Self {
        self.grazing = share;
        self
    }

    /// How close it keeps to the others (0..1).
    pub fn flocking(mut self, amount: f32) -> Self {
        self.flocking = amount;
        self
    }

    /// Full characters within `metres`, at most `max` of them.
    pub fn near(mut self, metres: f32, max: usize) -> Self {
        self.near_m = metres;
        self.max_near = max;
        self
    }

    /// Not drawn beyond `metres`.
    pub fn far(mut self, metres: f32) -> Self {
        self.far_m = metres;
        self
    }

    /// Every clip it uses besides idle and walk (the crowd's poses).
    fn poses(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        let mut add = |s: &String| {
            if !v.contains(s) {
                v.push(s.clone());
            }
        };
        self.idles.iter().for_each(&mut add);
        self.graze.iter().for_each(&mut add);
        if let Some((c, _)) = &self.graze_walk {
            add(c);
        }
        if let Some((c, _)) = &self.run {
            add(c);
        }
        self.warn.iter().for_each(&mut add);
        if let Some(r) = &self.rest {
            add(&r.lying);
            r.down.iter().for_each(&mut add);
            r.up.iter().for_each(&mut add);
        }
        v
    }

    fn validate(&self) -> EngineResult<()> {
        let bad = |m: String| {
            Err(EngineError::InvalidValue(format!(
                "animal {:?}: {m}",
                self.name
            )))
        };
        let pos = |v: f32| v.is_finite() && v > 0.0;
        if !self.wander_mps.is_none_or(pos) || !pos(self.space_m) || !pos(self.turn_dps) {
            return bad("wander speed, space and turn speed must be > 0".into());
        }
        if !pos(self.scale.0) || self.scale.1 < self.scale.0 || !self.scale.1.is_finite() {
            return bad("scale must be > 0 and min <= max".into());
        }
        if !(0.0..=1.0).contains(&self.grazing) || !(0.0..=1.0).contains(&self.flocking) {
            return bad("grazing and flocking must be within 0..=1".into());
        }
        if let Some(r) = &self.rest {
            if !pos(r.seconds.0) || r.seconds.1 < r.seconds.0 {
                return bad("rest seconds must be > 0 and min <= max".into());
            }
        }
        if let Some(v) = self.walk_mps {
            if !pos(v) {
                return bad("walk speed must be > 0".into());
            }
        }
        Ok(())
    }
}

/// An animal's set-up as data (a JSON file per game): which clip does
/// what and its manners; [`AnimalSpec::animal`] makes the [`Animal`] once
/// its model is loaded from `file`.
///
/// ```json
/// { "file": "cow.glb", "idle": "Idle_2", "walk": "Walk_100", "walk_mps": 1.0,
///   "graze": ["Idle", "Idle_3"],
///   "rest": { "lying": "Sitting02", "down": "IdleToLying", "up": "LyingToStand" },
///   "space_m": 2.8, "grazing": 0.6 }
/// ```
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimalSpec {
    /// The model file (relative to the folder the game keeps them in).
    pub file: String,
    pub idle: String,
    pub walk: String,
    /// The walk clip's ground speed; measured when left out.
    #[serde(default)]
    pub walk_mps: Option<f32>,
    #[serde(default)]
    pub idles: Vec<String>,
    #[serde(default)]
    pub graze: Vec<String>,
    /// A head-down walk (its speed is measured).
    #[serde(default)]
    pub graze_walk: Option<String>,
    #[serde(default)]
    pub rest: Option<RestSpec>,
    /// A run clip for animals that flee (its speed is measured unless
    /// `run_mps` gives it).
    #[serde(default)]
    pub run: Option<String>,
    #[serde(default)]
    pub run_mps: Option<f32>,
    /// A call at a danger, played once.
    #[serde(default)]
    pub warn: Option<String>,
    #[serde(default)]
    pub wander_mps: Option<f32>,
    #[serde(default)]
    pub space_m: Option<f32>,
    #[serde(default)]
    pub turn_dps: Option<f32>,
    /// Size spread [min, max].
    #[serde(default)]
    pub scale: Option<[f32; 2]>,
    #[serde(default)]
    pub grazing: Option<f32>,
    #[serde(default)]
    pub flocking: Option<f32>,
}

/// [`Rest`] as data.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestSpec {
    pub lying: String,
    #[serde(default)]
    pub down: Option<String>,
    #[serde(default)]
    pub up: Option<String>,
}

impl AnimalSpec {
    /// The clips that go round and round: stands, walks, runs, lying.
    pub fn round_clips(&self) -> impl Iterator<Item = &String> {
        ([&self.idle, &self.walk].into_iter())
            .chain(&self.idles)
            .chain(&self.graze)
            .chain(&self.graze_walk)
            .chain(&self.run)
            .chain(self.rest.iter().map(|r| &r.lying))
    }

    /// The clips played once: lying down, getting up, calling.
    pub fn once_clips(&self) -> impl Iterator<Item = &String> {
        (self.rest.iter())
            .flat_map(|r| r.down.iter().chain(&r.up))
            .chain(&self.warn)
    }

    /// The animal, named `name`, with its loaded `model`.
    pub fn animal(&self, name: &str, model: Arc<AnimatedModel>) -> Animal {
        let mut a = Animal::new(name, model, &self.idle, &self.walk)
            .idles(self.idles.iter().cloned())
            .graze(self.graze.iter().cloned());
        a.walk_mps = self.walk_mps;
        a.wander_mps = self.wander_mps;
        a.graze_walk = self.graze_walk.clone().map(|g| (g, 0.0));
        a.run = self.run.clone().map(|r| (r, self.run_mps.unwrap_or(0.0)));
        a.warn = self.warn.clone();
        a.rest = self.rest.as_ref().map(|r| Rest {
            down: r.down.clone(),
            up: r.up.clone(),
            ..Rest::lying(&r.lying)
        });
        if let Some(v) = self.space_m {
            a.space_m = v;
        }
        if let Some(v) = self.turn_dps {
            a.turn_dps = v;
        }
        if let Some([lo, hi]) = self.scale {
            a.scale = (lo, hi);
        }
        if let Some(v) = self.grazing {
            a.grazing = v;
        }
        if let Some(v) = self.flocking {
            a.flocking = v;
        }
        a
    }
}

/// A kind added with [`Herds::add_animal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AnimalKind(pub u32);

/// A herd added with [`Herds::add_herd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HerdId(pub u32);

/// A herd to put down: its pen, who is in it, and what draws them.
#[derive(Clone, Debug)]
pub struct Herd {
    /// The pen's outline on the ground (x, z), either winding.
    pub pen: Vec<Vec2>,
    /// Kinds and how many of each.
    pub animals: Vec<(AnimalKind, usize)>,
    /// Kinds of young and how many of each, in a wild herd: each keeps to
    /// one of the `animals`.
    pub young: Vec<(AnimalKind, usize)>,
    /// How it lives on open land; None: each for itself in a pen.
    pub wild: Option<Wild>,
    /// Spots they go to now and then (a trough, a gate, a hen house).
    pub draws: Vec<Vec2>,
    /// Picks the starting spots and every choice after.
    pub seed: u32,
}

impl Herd {
    /// An empty herd in `pen` (x, z points).
    pub fn new(pen: Vec<Vec2>) -> Self {
        Self {
            pen,
            animals: Vec::new(),
            young: Vec::new(),
            wild: None,
            draws: Vec::new(),
            seed: 1,
        }
    }

    /// `count` animals of `kind`.
    pub fn animals(mut self, kind: AnimalKind, count: usize) -> Self {
        self.animals.push((kind, count));
        self
    }

    /// `count` young of `kind`, each beside a mother of its own among the
    /// animals (several to one when there are more young). For wild herds.
    pub fn young(mut self, kind: AnimalKind, count: usize) -> Self {
        self.young.push((kind, count));
        self
    }

    /// A herd on open land; the pen is then the range it stays in. It
    /// grazes from pasture to pasture, keeps watch and flees together.
    pub fn wild(mut self, wild: Wild) -> Self {
        self.wild = Some(wild);
        self
    }

    /// A spot that draws them now and then.
    pub fn draw_to(mut self, at: Vec2) -> Self {
        self.draws.push(at);
        self
    }

    pub fn seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }
}

/// What an animal is doing, as [`Herds::animals`] reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnimalState {
    Standing,
    Grazing,
    Walking,
    /// Lying down, lying or getting up.
    Resting,
    /// Head up, facing something it heard ([`Herds::alert`]).
    Alert,
    /// Running away ([`Herds::alarm`]).
    Fleeing,
}

/// One animal of a herd, as [`Herds::animals`] reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimalView {
    /// Its place in the herd (stable while the herd lives).
    pub index: usize,
    pub kind: AnimalKind,
    /// Where it stands (x, z) and which way it faces (degrees).
    pub at: Vec2,
    pub yaw: f32,
    pub scale: f32,
    pub state: AnimalState,
}

/// What an animal is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    /// Standing in a standing loop (index into idles, or the plain idle).
    Stand(Option<usize>),
    /// Grazing on the spot (index into graze).
    Graze(usize),
    /// Going to a spot; head down when `grazing`.
    Walk {
        to: Vec2,
        grazing: bool,
    },
    /// Lying down (the down clip).
    LieDown,
    Lying,
    /// Getting up (the up clip).
    GetUp,
    /// Head up, turned towards a noise.
    Watch {
        from: Vec2,
    },
    /// Running away from `from` for `left_m` more metres (out of the pen
    /// if need be).
    Flee {
        from: Vec2,
        left_m: f32,
    },
    /// Running to a spot (wild herds): from a danger, or a young one that
    /// catches up or plays.
    Run {
        to: Vec2,
        fleeing: bool,
    },
    /// Calling at a danger.
    Warn,
}

impl Act {
    fn state(self) -> AnimalState {
        match self {
            Act::Lying | Act::LieDown | Act::GetUp => AnimalState::Resting,
            Act::Graze(_) => AnimalState::Grazing,
            Act::Walk { .. } | Act::Run { fleeing: false, .. } => AnimalState::Walking,
            Act::Run { fleeing: true, .. } => AnimalState::Fleeing,
            Act::Stand(_) => AnimalState::Standing,
            Act::Warn | Act::Watch { .. } => AnimalState::Alert,
            Act::Flee { .. } => AnimalState::Fleeing,
        }
    }
}

#[derive(Clone, Debug)]
struct Beast {
    // Mutate only via Turning, even while the animal has no close character.
    turning: Turning,
    kind: usize,
    agent: CrowdAgentId,
    at: Vec2,
    yaw: f32,
    scale: f32,
    act: Act,
    /// Seconds left in the act (a walk ends when it arrives).
    left: f32,
    speed: f32,
    /// The pose now set on the crowd agent.
    pose: Option<String>,
    /// Taken out of the herd ([`Herds::take`]): no crowd agent, not ticked.
    taken: bool,
    /// Cached `(at, yaw, place, center_y)` to avoid 3x `ground()` calls while stationary.
    placed: Option<(Vec2, f32, Place, f32)>,
    /// Its mother and the like, in a wild herd.
    kin: wild::Kin,
    /// The line it lies along on the ground and half its width, for the
    /// others to keep clear of (wild herds).
    shape: (Vec2, Vec2, f32),
    /// Whether its full character wears the lighter model, and which
    /// character that is.
    light: Option<(EntityId, bool)>,
}

#[derive(Debug)]
struct HerdState {
    pen: Vec<Vec2>,
    /// The pen shrunk by a margin, where the animals' middles stay.
    inner: Vec<Vec2>,
    draws: Vec<Vec2>,
    beasts: Vec<Beast>,
    rng: u64,
    wild: Option<wild::WildState>,
}

#[derive(Debug)]
struct Kind {
    animal: Animal,
    rig: Option<Arc<LifeRig>>,
    walk_mps: f32,
    graze_walk_mps: f32,
    /// Ground speed of the run (0 without one).
    run_mps: f32,
    /// Seconds of the down and up clips.
    down_s: f32,
    up_s: f32,
    /// Half the body length (m, at scale 1): the pen margin and the slope
    /// probe.
    half_len: f32,
    /// Half the body's width, and where its line begins and ends along the
    /// body (m, at scale 1).
    half_width: f32,
    spine: (f32, f32),
    /// Seconds of the call.
    warn_s: f32,
    crowd: Option<CrowdId>,
}

/// Every herd of a world, and the crowds that draw them.
#[derive(Debug, Default)]
pub struct Herds {
    kinds: Vec<Kind>,
    herds: Vec<Option<HerdState>>,
    dangers: Vec<Danger>,
    barred: Option<wild::Barred>,
    events: Vec<HerdEvent>,
}

impl Herds {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a kind of animal. Checks its clips now: a misspelt clip is an
    /// error that lists the model's clips.
    pub fn add_animal(&mut self, animal: Animal) -> EngineResult<AnimalKind> {
        self.register(animal, None)
    }

    /// Like [`Self::add_animal`], with a rig read once on the loading thread.
    /// Four-legged animals watch with their necks, step round and lean into
    /// curves. Other body plans keep their usual movement.
    pub fn add_rigged_animal(
        &mut self,
        animal: Animal,
        rig: Arc<LifeRig>,
    ) -> EngineResult<AnimalKind> {
        if rig.joints != animal.model.skeleton.joint_names.len() {
            return Err(EngineError::InvalidValue(
                "herd rig does not fit the animal".into(),
            ));
        }
        self.register(
            animal,
            (rig.leg_count() == 4 && rig.leg_m() > 0.0).then_some(rig),
        )
    }

    fn register(&mut self, animal: Animal, rig: Option<Arc<LifeRig>>) -> EngineResult<AnimalKind> {
        animal.validate()?;
        let model = &animal.model;
        let names: Vec<&str> = model.clip_names().collect();
        let has = |c: &str| model.clips.iter().any(|k| k.name == c);
        for c in [&animal.idle, &animal.walk]
            .into_iter()
            .chain(&animal.poses())
        {
            if !has(c) {
                return Err(EngineError::InvalidValue(format!(
                    "animal {:?} needs clip {c:?} (its model has {names:?})",
                    animal.name
                )));
            }
        }
        let measured = |clip: &str, what: &str| {
            model.stance_speed(clip).filter(|v| *v > 0.02).ok_or_else(|| {
                EngineError::InvalidValue(format!(
                    "animal {:?}: cannot measure the ground speed of its {what} clip {clip:?}; give it",
                    animal.name
                ))
            })
        };
        let walk_mps = match animal.walk_mps {
            Some(v) => v,
            None => measured(&animal.walk, "walk")?,
        };
        let graze_walk_mps = match &animal.graze_walk {
            Some((_, v)) if *v > 0.0 => *v,
            Some((c, _)) => measured(c, "graze walk")?,
            None => 0.0,
        };
        let run_mps = match &animal.run {
            Some((_, v)) if *v > 0.0 => *v,
            Some((c, _)) => measured(c, "run")?,
            None => 0.0,
        };
        let secs = |c: &Option<String>| {
            c.as_ref()
                .and_then(|c| model.clips.iter().find(|k| &k.name == c))
                .map_or(0.0, |k| k.duration)
        };
        let (down_s, up_s) = animal
            .rest
            .as_ref()
            .map_or((0.0, 0.0), |r| (secs(&r.down), secs(&r.up)));
        let (lo, hi) = model_bounds(model);
        let half_len = ((hi.z - lo.z) * 0.5).max(0.05);
        let half_width = ((hi.x - lo.x) * 0.4).clamp(0.05, half_len);
        // Short of the nose and the thin end of a tail.
        let spine = (lo.z + half_len * 0.2 + half_width, hi.z - half_width);
        let spine = (spine.0.min(spine.1), spine.1);
        let warn_s = secs(&animal.warn);
        self.kinds.push(Kind {
            animal,
            rig,
            walk_mps,
            graze_walk_mps,
            run_mps,
            down_s,
            up_s,
            half_len,
            half_width,
            spine,
            warn_s,
            crowd: None,
        });
        Ok(AnimalKind(self.kinds.len() as u32 - 1))
    }

    /// The ground speed used for a kind's walk clip (m/s).
    pub fn walk_speed(&self, kind: AnimalKind) -> Option<f32> {
        self.kinds.get(kind.0 as usize).map(|k| k.walk_mps)
    }

    /// Puts a herd down in its pen; `ground` gives the height at (x, z).
    pub fn add_herd(
        &mut self,
        world: &mut World,
        herd: Herd,
        ground: &dyn Fn(f32, f32) -> f32,
    ) -> EngineResult<HerdId> {
        if herd.pen.len() < 3 || herd.pen.iter().any(|p| !p.is_finite()) {
            return Err(EngineError::InvalidValue(
                "a herd's pen needs at least 3 finite points".into(),
            ));
        }
        if let Some(why) = herd.wild.as_ref().and_then(|w| w.problem()) {
            return Err(EngineError::InvalidValue(why.into()));
        }
        if !herd.young.is_empty() && (herd.wild.is_none() || herd.animals.is_empty()) {
            return Err(EngineError::InvalidValue(
                "young need a wild herd with grown animals".into(),
            ));
        }
        for (k, _) in herd.animals.iter().chain(&herd.young) {
            if k.0 as usize >= self.kinds.len() {
                return Err(EngineError::InvalidValue(format!("no animal kind {}", k.0)));
            }
        }
        let mut rng = (herd.seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let widest = (herd.animals.iter())
            .map(|(k, _)| self.kinds[k.0 as usize].half_len)
            .fold(0.0f32, f32::max);
        let inner = inset(&herd.pen, widest * 0.8);
        let inner = if area(&inner).abs() > 1.0 {
            inner
        } else {
            herd.pen.clone()
        };
        let mut beasts: Vec<Beast> = Vec::new();
        // A herd starts together round one spot (the more it flocks, the
        // closer), not scattered over its whole pen.
        let mut centre = random_in(&inner, &mut rng);
        if let Some(w) = herd.wild.as_ref().filter(|w| !w.pastures.is_empty()) {
            centre = w.pastures[pick(w.pastures.len(), &mut rng)];
        }
        let total: usize = herd.animals.iter().map(|a| a.1).sum();
        let watchers =
            (herd.wild.as_ref()).map_or(0, |w| ((total as f32 * w.watch).round() as usize).max(1));
        let groups =
            (herd.animals.iter().map(|g| (g, false))).chain(herd.young.iter().map(|g| (g, true)));
        for (&(kind, count), is_young) in groups {
            let ki = kind.0 as usize;
            let crowd = self.crowd(world, ki)?;
            let a = &self.kinds[ki].animal;
            for _ in 0..count {
                // A free spot: far from the others when it can be.
                let mut best = (f32::MIN, Vec2::ZERO);
                let reach = a.space_m * (total as f32).sqrt() * (2.0 - a.flocking);
                // Young start at their mother's side.
                let mother = is_young.then(|| {
                    let have = beasts.iter().filter(|b| b.kin.mother.is_some()).count();
                    have % total
                });
                for _ in 0..16 {
                    let ang = unit(&mut rng) * std::f32::consts::TAU;
                    let d = reach * unit(&mut rng).sqrt();
                    let near = centre + Vec2::new(ang.sin(), ang.cos()) * d;
                    let p = if point_in(&inner, near) {
                        near
                    } else {
                        random_in(&inner, &mut rng)
                    };
                    let gap = beasts
                        .iter()
                        .map(|b| b.at.distance(p))
                        .fold(f32::MAX, f32::min);
                    let score = gap.min(a.space_m * 2.0);
                    if score > best.0 {
                        best = (score, p);
                    }
                }
                let at = best.1;
                let scale = a.scale.0 + (a.scale.1 - a.scale.0) * unit(&mut rng);
                let mut yaw = unit(&mut rng) * 360.0;
                let at = match mother.map(|m| &beasts[m]) {
                    Some(her) => {
                        yaw = her.yaw + 20.0 * (unit(&mut rng) - 0.5);
                        let side = Vec2::from(flat::toward(her.yaw)).perp();
                        let kinds = &self.kinds;
                        let room = kinds[her.kind].half_width * her.scale * 1.5
                            + kinds[ki].half_width * scale * 1.5;
                        her.at + side * if unit(&mut rng) < 0.5 { room } else { -room }
                    }
                    None => at,
                };
                let place = place_on(at, yaw, scale, self.kinds[ki].half_len, ground);
                let agent = world.add_crowd_agent(crowd, place)?;
                let mut b = Beast {
                    turning: Turning::default(),
                    kind: ki,
                    agent,
                    at,
                    yaw,
                    scale,
                    act: Act::Stand(None),
                    left: 0.0,
                    speed: 0.0,
                    pose: None,
                    taken: false,
                    placed: None,
                    kin: wild::Kin {
                        mother,
                        watches: !is_young && beasts.len() < watchers,
                        ..Default::default()
                    },
                    shape: Default::default(),
                    light: None,
                };
                b.reshape(&self.kinds[ki]);
                // Start in the middle of something, not all at once.
                let k = &self.kinds[ki];
                b.act = if a.rest.is_some() && unit(&mut rng) < 0.2 {
                    Act::Lying
                } else if !a.graze.is_empty() && unit(&mut rng) < a.grazing {
                    Act::Graze(pick(a.graze.len(), &mut rng))
                } else {
                    Act::Stand(None)
                };
                b.left = 2.0 + unit(&mut rng) * 15.0;
                apply_pose(world, crowd, k, &mut b)?;
                beasts.push(b);
            }
        }
        let wild = (herd.wild).map(|w| wild::WildState::new(w, centre, &mut rng));
        let state = HerdState {
            wild,
            pen: herd.pen,
            inner,
            draws: herd.draws,
            beasts,
            rng,
        };
        if let Some(i) = self.herds.iter().position(|h| h.is_none()) {
            self.herds[i] = Some(state);
            return Ok(HerdId(i as u32));
        }
        self.herds.push(Some(state));
        Ok(HerdId(self.herds.len() as u32 - 1))
    }

    /// Takes a herd away (its animals leave the crowds).
    pub fn remove_herd(&mut self, world: &mut World, id: HerdId) -> bool {
        let Some(h) = self.herds.get_mut(id.0 as usize).and_then(|h| h.take()) else {
            return false;
        };
        for b in h.beasts.iter().filter(|b| !b.taken) {
            if let Some(c) = self.kinds[b.kind].crowd {
                world.remove_crowd_agent(c, b.agent);
            }
        }
        true
    }

    /// How many herds and animals there are.
    pub fn counts(&self) -> (usize, usize) {
        let herds = self.herds.iter().flatten();
        let n = herds.clone().count();
        (
            n,
            herds
                .map(|h| h.beasts.iter().filter(|b| !b.taken).count())
                .sum(),
        )
    }

    /// Where each animal of a herd is now (x, z) and what kind it is.
    pub fn positions(&self, id: HerdId) -> Vec<(AnimalKind, Vec2)> {
        self.herds
            .get(id.0 as usize)
            .and_then(|h| h.as_ref())
            .map(|h| {
                h.beasts
                    .iter()
                    .filter(|b| !b.taken)
                    .map(|b| (AnimalKind(b.kind as u32), b.at))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Every animal of a herd: where it is, which way it faces, what it does.
    pub fn animals(&self, id: HerdId) -> impl Iterator<Item = AnimalView> + '_ {
        let beasts = self.herds.get(id.0 as usize).and_then(|h| h.as_ref());
        beasts
            .into_iter()
            .flat_map(|h| h.beasts.iter().enumerate())
            .filter(|(_, b)| !b.taken)
            .map(|(i, b)| AnimalView {
                index: i,
                kind: AnimalKind(b.kind as u32),
                at: b.at,
                yaw: b.yaw,
                scale: b.scale,
                state: b.act.state(),
            })
    }

    /// The herds there are now.
    pub fn herd_ids(&self) -> impl Iterator<Item = HerdId> + '_ {
        (self.herds.iter().enumerate()).filter_map(|(i, h)| h.as_ref().map(|_| HerdId(i as u32)))
    }

    /// A herd's pen as given.
    pub fn pen(&self, id: HerdId) -> Option<&[Vec2]> {
        self.herds
            .get(id.0 as usize)?
            .as_ref()
            .map(|h| h.pen.as_slice())
    }

    /// How many animals of each kind are lying, grazing, walking right now
    /// (for checks and reports): (lying, grazing, walking, standing).
    pub fn activity(&self) -> (usize, usize, usize, usize) {
        let mut n = (0, 0, 0, 0);
        for b in self.herds.iter().flatten().flat_map(|h| &h.beasts) {
            if b.taken {
                continue;
            }
            match b.act.state() {
                AnimalState::Resting => n.0 += 1,
                AnimalState::Grazing => n.1 += 1,
                AnimalState::Walking | AnimalState::Fleeing => n.2 += 1,
                AnimalState::Standing | AnimalState::Alert => n.3 += 1,
            }
        }
        n
    }

    /// Moves every animal on by `dt` seconds; `ground` gives the height.
    /// Animals walk round the world's solids (`World::add_solids`, collider
    /// boxes): trunks, troughs, fences.
    pub fn tick(
        &mut self,
        world: &mut World,
        dt: f32,
        ground: &dyn Fn(f32, f32) -> f32,
    ) -> EngineResult<()> {
        if !(dt.is_finite() && dt >= 0.0) {
            return Err(EngineError::InvalidValue(
                "herd tick dt must be >= 0".into(),
            ));
        }
        let dt = dt.min(0.25);
        let solid_world = world.solid_count().0 > 0;
        for (hi, h) in self.herds.iter_mut().enumerate() {
            let Some(h) = h else { continue };
            let id = HerdId(hi as u32);
            let barred = self.barred.as_ref();
            wild::think(
                h,
                id,
                &self.kinds,
                &self.dangers,
                barred,
                dt,
                &mut self.events,
            );
            let n = h.beasts.len();
            for i in 0..n {
                if h.beasts[i].taken {
                    continue;
                }
                let mut b = h.beasts[i].clone();
                let k = &self.kinds[b.kind];
                let crowd = k.crowd.expect("a herd's kinds have crowds");
                b.left -= dt;
                wild::heed(h, i, &mut b, k, dt, id, &mut self.events);
                let was = b.at;
                let old_yaw = b.yaw;
                let stepping = b.turn_in_place(k, dt);
                if stepping {
                    b.speed = 0.0;
                } else {
                    let level = b.placed.map(|p| p.3);
                    let slide = |from: Vec2, to: Vec2, radius: f32| {
                        if !solid_world {
                            return to;
                        }
                        let y = level.unwrap_or_else(|| ground(from.x, from.y));
                        let at = |p: Vec2| Vec3::new(p.x, y, p.y);
                        let got = world.slide(at(from), at(to), radius);
                        Vec2::new(got.x, got.z)
                    };
                    let way = wild::Way {
                        slide: &slide,
                        barred,
                    };
                    match b.act {
                        Act::Walk { to, grazing } if h.wild.is_some() => {
                            wild::go(h, i, &mut b, k, to, false, grazing, &way, dt)
                        }
                        Act::Run { to, .. } => wild::go(h, i, &mut b, k, to, true, false, &way, dt),
                        Act::Walk { to, grazing } => step_walk(h, i, &mut b, k, to, grazing, dt),
                        Act::Flee { from, left_m } => step_flee(h, &mut b, k, from, left_m, dt),
                        _ => b.speed = 0.0,
                    }
                }
                if solid_world && b.at != was {
                    // Round the trunks, troughs and fences in its way (the
                    // world's solids); held up, it soon thinks of something else.
                    let y = match b.placed {
                        Some((at, _, _, cy)) if at == was => cy,
                        _ => ground(was.x, was.y),
                    };
                    let radius = if h.wild.is_some() {
                        (k.half_width * b.scale).max(0.15)
                    } else {
                        (k.half_len * b.scale * 0.5).clamp(0.15, 0.6)
                    };
                    let got = world.slide(
                        Vec3::new(was.x, y, was.y),
                        Vec3::new(b.at.x, y, b.at.y),
                        radius,
                    );
                    let got = Vec2::new(got.x, got.z);
                    if got.distance(b.at) > was.distance(b.at) * 0.5 {
                        b.left -= dt * 3.0;
                    }
                    b.at = got;
                }
                let goes = matches!(b.act, Act::Walk { .. } | Act::Flee { .. } | Act::Run { .. });
                if b.left <= 0.0 && !goes {
                    if h.wild.is_some() {
                        wild::choose(h, i, &mut b, k);
                    } else {
                        decide(h, i, &mut b, k);
                    }
                }
                apply_pose(world, crowd, k, &mut b)?;
                let place = match b.placed {
                    Some((at, yaw, place, _)) if at == b.at && yaw == b.yaw => place,
                    _ => {
                        let (place, cy) =
                            place_on_with_y(b.at, b.yaw, b.scale, k.half_len * b.scale, ground);
                        b.placed = Some((b.at, b.yaw, place, cy));
                        place
                    }
                };
                world.set_crowd_agent(crowd, b.agent, place, b.speed)?;
                if let Some(rig) = &k.rig {
                    let travel = b.at.distance(was) / b.scale;
                    b.turning.travel(wrap180(b.yaw - old_yaw), travel, dt, rig);
                    if let Some(id) = world.crowd_agent_character(crowd, b.agent) {
                        world.turn_crowd_agent(id, rig, &b.turning);
                    }
                }
                if let Some((model, from_m)) = &k.animal.mid {
                    b.dress(world, crowd, k, model, *from_m)?;
                }
                if h.wild.is_some() {
                    b.reshape(k);
                }
                h.beasts[i] = b;
            }
        }
        Ok(())
    }

    /// Something frightening at `from` (x, z): every animal of `herd` within
    /// `radius` metres bolts away from it for about `flee_m` metres, at its
    /// run (or a fast walk), leaving the pen if it must; then it calms down,
    /// stands and watches a while and drifts back to graze. Returns how many
    /// took flight. Wild game that flees a player: call it when the player
    /// comes too close or strikes one of them. A wild herd ([`Herd::wild`])
    /// runs as one: whoever is within `radius` scares all the others.
    pub fn alarm(&mut self, herd: HerdId, from: Vec2, radius: f32, flee_m: f32) -> usize {
        let Some(h) = self.herds.get_mut(herd.0 as usize).and_then(|h| h.as_mut()) else {
            return 0;
        };
        if !(from.is_finite() && radius.is_finite() && flee_m.is_finite()) {
            return 0;
        }
        if let Some(mut w) = h.wild.take() {
            // One is scared, all run.
            let felt = (h.beasts.iter().enumerate())
                .filter(|(_, b)| !b.taken && b.at.distance(from) <= radius)
                .min_by(|a, b| a.1.at.distance(from).total_cmp(&b.1.at.distance(from)));
            let first = felt.map(|(i, _)| i);
            if let Some(first) = first {
                let flee_m = flee_m.max(1.0);
                let barred = self.barred.as_ref();
                wild::bolt(h, &mut w, &self.kinds, from, first, flee_m, barred);
            }
            h.wild = Some(w);
            return first.map_or(0, |_| h.beasts.iter().filter(|b| !b.taken).count());
        }
        let mut n = 0;
        for b in h.beasts.iter_mut().filter(|b| !b.taken) {
            if b.at.distance(from) <= radius {
                // Each a little different, so the herd scatters.
                let more = 0.8 + 0.4 * unit(&mut h.rng);
                b.act = Act::Flee {
                    from,
                    left_m: flee_m.max(1.0) * more,
                };
                b.left = 60.0;
                n += 1;
            }
        }
        n
    }

    /// A noise at `from` (x, z): animals of `herd` within `radius` that are
    /// not already running stop, lift their heads and turn to it for a few
    /// seconds. Returns how many did. The step before [`Self::alarm`].
    pub fn alert(&mut self, herd: HerdId, from: Vec2, radius: f32) -> usize {
        let Some(h) = self.herds.get_mut(herd.0 as usize).and_then(|h| h.as_mut()) else {
            return 0;
        };
        let mut n = 0;
        for b in h.beasts.iter_mut().filter(|b| !b.taken) {
            let busy = matches!(
                b.act,
                Act::Flee { .. } | Act::Watch { .. } | Act::Lying | Act::LieDown
            );
            if !busy && b.at.distance(from) <= radius {
                b.act = Act::Watch { from };
                b.left = 2.0 + 3.0 * unit(&mut h.rng);
                n += 1;
            }
        }
        n
    }

    /// Takes animal `index` out of `herd` (it leaves the crowd and is no
    /// longer ticked or listed) and says where it stood, so the game can
    /// put its own animated character there: one the player fights, one
    /// that dies. Its index stays reserved for [`Self::put_back`].
    pub fn take(&mut self, world: &mut World, herd: HerdId, index: usize) -> Option<AnimalView> {
        let h = self.herds.get_mut(herd.0 as usize)?.as_mut()?;
        let b = h.beasts.get_mut(index)?;
        if b.taken {
            return None;
        }
        let view = AnimalView {
            index,
            kind: AnimalKind(b.kind as u32),
            at: b.at,
            yaw: b.yaw,
            scale: b.scale,
            state: b.act.state(),
        };
        if let Some(c) = self.kinds[b.kind].crowd {
            world.remove_crowd_agent(c, b.agent);
        }
        b.taken = true;
        b.pose = None;
        Some(view)
    }

    /// Puts animal `index` (taken with [`Self::take`]) back into its herd
    /// at `at` facing `yaw`: a respawn, or one the game let go again.
    pub fn put_back(
        &mut self,
        world: &mut World,
        herd: HerdId,
        index: usize,
        at: Vec2,
        yaw: f32,
        ground: &dyn Fn(f32, f32) -> f32,
    ) -> EngineResult<()> {
        let ki = {
            let h = self
                .herds
                .get(herd.0 as usize)
                .and_then(|h| h.as_ref())
                .ok_or_else(|| EngineError::InvalidValue(format!("no herd {}", herd.0)))?;
            let b = h.beasts.get(index).ok_or_else(|| {
                EngineError::InvalidValue(format!("herd {} has no animal {index}", herd.0))
            })?;
            if !b.taken {
                return Err(EngineError::InvalidValue(format!(
                    "animal {index} of herd {} was not taken",
                    herd.0
                )));
            }
            b.kind
        };
        if !(at.is_finite() && yaw.is_finite()) {
            return Err(EngineError::InvalidValue(
                "put_back needs a finite place".into(),
            ));
        }
        let crowd = self.crowd(world, ki)?;
        let k = &self.kinds[ki];
        let h = self.herds[herd.0 as usize].as_mut().expect("checked above");
        let b = &mut h.beasts[index];
        let place = place_on(at, yaw, b.scale, k.half_len * b.scale, ground);
        b.agent = world.add_crowd_agent(crowd, place)?;
        b.taken = false;
        b.at = at;
        b.yaw = wrap360(yaw);
        b.turning = Turning::default();
        b.act = Act::Stand(None);
        b.left = 1.0 + 2.0 * unit(&mut h.rng);
        b.speed = 0.0;
        b.pose = None;
        apply_pose(world, crowd, k, b)
    }

    /// The crowd of kind `ki`, made on first use.
    fn crowd(&mut self, world: &mut World, ki: usize) -> EngineResult<CrowdId> {
        let k = &mut self.kinds[ki];
        if let Some(c) = k.crowd {
            return Ok(c);
        }
        let a = &k.animal;
        let profile = CrowdProfile::new(a.idle.clone(), a.walk.clone())
            .walk_speed(k.walk_mps)
            .poses(a.poses())
            .played_once(
                a.rest
                    .iter()
                    .flat_map(|r| r.down.iter().chain(&r.up))
                    .chain(&a.warn)
                    .cloned(),
            )
            .near(a.near_m, a.max_near)
            .far(a.far_m)
            .shadows_within(a.near_m.max(60.0))
            .far_detail(far_fraction(&a.model));
        let mut profile = match (&a.far_own, &a.far) {
            (Some(own), _) => profile.far_model(own.clone()),
            (None, Some(f)) => profile.far_simplified(f.clone()),
            (None, None) => profile,
        };
        profile.blend_s = 0.35;
        use crate::crowd::{Feet, POSES};
        let feet = if k.rig.is_some() {
            let run = a.run.as_ref().and_then(|(clip, _)| {
                profile
                    .poses
                    .iter()
                    .position(|p| p == clip)
                    .map(|i| (POSES + i, k.run_mps))
            });
            Feet::Four { run }
        } else {
            Feet::Standard
        };
        let c = world.add_crowd_with_feet(a.model.clone(), profile, feet)?;
        k.crowd = Some(c);
        Ok(c)
    }
}

impl Beast {
    /// Face a sound, or get the nose round before travelling. The simulation
    /// owns the same heading up close and beyond the animation range.
    fn turn_in_place(&mut self, k: &Kind, dt: f32) -> bool {
        use crate::anim_life::turn::Goal;
        let (direction, rate, goal) = match self.act {
            Act::Watch { from } => (from - self.at, 1.5, Goal::Watch),
            Act::Walk { to, .. } => {
                let d = to - self.at;
                (
                    d,
                    1.,
                    Goal::Walk {
                        distance: d.length() / self.scale,
                    },
                )
            }
            Act::Flee { from, .. } => (self.at - from, 3., Goal::Flee),
            Act::Run { to, .. } => (to - self.at, 3., Goal::Flee),
            _ => {
                self.turning.rest(dt);
                return false;
            }
        };
        let error = if direction.length_squared() > 1e-6 {
            wrap180(flat::yaw_of(direction) - self.yaw)
        } else {
            0.
        };
        let speed = k.animal.turn_dps * rate;
        if let Some(rig) = &k.rig {
            let change = self.turning.advance(rig, error, goal, speed, dt);
            self.yaw = wrap360(self.yaw + change);
            if self.turning.stepping() {
                self.left = self.left.max(0.45);
                return true;
            }
        } else if goal == Goal::Watch {
            self.yaw = wrap360(self.yaw + error.clamp(-speed * dt, speed * dt));
        }
        goal == Goal::Watch
    }

    /// The full character wears the light model from `from_m` on.
    fn dress(
        &mut self,
        world: &mut World,
        crowd: CrowdId,
        k: &Kind,
        light: &Arc<AnimatedModel>,
        from_m: f32,
    ) -> EngineResult<()> {
        let Some(id) = world.crowd_agent_character(crowd, self.agent) else {
            self.light = None;
            return Ok(());
        };
        // It comes out of the crowd in the full model.
        let was = self.light.is_some_and(|(who, light)| who == id && light);
        let eye = world.camera().eye();
        let d = self.placed.map_or(0.0, |p| p.2.position.distance(eye));
        // A little stickier for the one it wears.
        let want = d > if was { from_m * 0.9 } else { from_m };
        if want != was {
            let model = if want { light } else { &k.animal.model };
            world.set_animated_model(id, model.clone())?;
        }
        self.light = Some((id, want));
        Ok(())
    }

    fn arc(&mut self, k: &Kind, error: f32, limit: f32, distance: f32) -> Vec2 {
        let limit = k.rig.as_ref().map_or(limit, |rig| {
            limit.min(Turning::arc_limit(rig, distance / self.scale))
        });
        self.yaw = wrap360(self.yaw + error.clamp(-limit, limit));
        self.at + Vec2::from(flat::toward(self.yaw)) * distance
    }
}

/// The share of a model's triangles kept far away: about 700, whatever the
/// model.
fn far_fraction(model: &AnimatedModel) -> f32 {
    let tris: usize = model.meshes.iter().map(|m| m.indices.len() / 3).sum();
    (700.0 / tris.max(1) as f32).clamp(0.02, 1.0)
}

/// Chooses the next act when the last one ends.
fn decide(h: &mut HerdState, i: usize, b: &mut Beast, k: &Kind) {
    let a = &k.animal;
    let rng = &mut h.rng;
    // Lying ends by getting up; getting down ends lying.
    match b.act {
        Act::LieDown => {
            b.act = Act::Lying;
            b.left = range(a.rest.as_ref().map_or((30.0, 60.0), |r| r.seconds), rng);
            return;
        }
        Act::Lying => {
            b.act = Act::GetUp;
            b.left = k.up_s.max(0.6);
            return;
        }
        _ => {}
    }
    let r = unit(rng);
    let rest_share = if a.rest.is_some() { 0.07 } else { 0.0 };
    let graze_share = if a.graze.is_empty() && a.graze_walk.is_none() {
        0.0
    } else {
        a.grazing
    };
    if r < rest_share && b.act != Act::GetUp {
        b.act = Act::LieDown;
        b.left = k.down_s.max(0.6);
        return;
    }
    let r = (r - rest_share) / (1.0 - rest_share);
    if r < graze_share * 0.6 && !a.graze.is_empty() {
        b.act = Act::Graze(pick(a.graze.len(), rng));
        b.left = range((6.0, 22.0), rng);
        return;
    }
    if r < graze_share {
        // A few steps on to fresh grass, head down where it can.
        let to = spot(h, i, b, k, (0.8, 3.5));
        let grazing = a.graze_walk.is_some();
        b.act = Act::Walk { to, grazing };
        b.left = 20.0;
        return;
    }
    if r < graze_share + (1.0 - graze_share) * 0.45 {
        let n = a.idles.len();
        let which = (n > 0 && unit(&mut h.rng) < 0.6).then(|| pick(n, &mut h.rng));
        b.act = Act::Stand(which);
        b.left = range((3.0, 9.0), &mut h.rng);
        return;
    }
    // Off somewhere: towards the others, or to a trough now and then.
    let to = if !h.draws.is_empty() && unit(&mut h.rng) < 0.2 {
        let d = h.draws[pick(h.draws.len(), &mut h.rng)];
        let jitter = Vec2::new(unit(&mut h.rng) - 0.5, unit(&mut h.rng) - 0.5) * a.space_m;
        clamp_into(&h.inner, d + jitter)
    } else {
        spot(h, i, b, k, (3.0, 12.0))
    };
    b.act = Act::Walk { to, grazing: false };
    b.left = 40.0;
}

/// A spot `dist` metres away (min, max) inside the pen, nearer the herd's
/// middle the more it flocks, not on top of another animal.
fn spot(h: &mut HerdState, i: usize, b: &Beast, k: &Kind, dist: (f32, f32)) -> Vec2 {
    let a = &k.animal;
    let others: Vec<Vec2> = (h.beasts.iter().enumerate())
        .filter(|(j, _)| *j != i)
        .map(|(_, o)| o.at)
        .collect();
    let middle = if let Some(w) = &h.wild {
        // Round the herd's pasture; a young one round its mother.
        (b.kin.mother.and_then(|m| h.beasts.get(m))).map_or(w.pasture, |m| m.at)
    } else if others.is_empty() {
        b.at
    } else {
        others.iter().copied().sum::<Vec2>() / others.len() as f32
    };
    let mut best = (f32::MIN, b.at);
    for _ in 0..10 {
        let ang = unit(&mut h.rng) * std::f32::consts::TAU;
        let d = range(dist, &mut h.rng);
        let p = b.at + Vec2::new(ang.sin(), ang.cos()) * d;
        if !point_in(&h.inner, p) {
            continue;
        }
        let crowding = others
            .iter()
            .map(|o| (a.space_m - o.distance(p)).max(0.0))
            .sum::<f32>();
        // Comfortable within a few body spaces of the middle.
        let easy = match &h.wild {
            Some(_) if b.kin.mother.is_none() => wild::spread(h, k),
            _ => a.space_m * 2.5,
        };
        let away = (p.distance(middle) - easy).max(0.0);
        // Ahead is cheaper than behind (less turning on the spot).
        let fwd = Vec2::new(b.yaw.to_radians().sin(), b.yaw.to_radians().cos());
        let turn = 1.0 - (p - b.at).normalize_or_zero().dot(fwd);
        let score = -crowding * 3.0 - away * a.flocking - turn * 0.6 + unit(&mut h.rng) * 0.5;
        if score > best.0 {
            best = (score, p);
        }
    }
    if best.0 == f32::MIN {
        // Nothing inside within reach: back towards the pen's middle.
        let c = h.inner.iter().copied().sum::<Vec2>() / h.inner.len() as f32;
        return clamp_into(&h.inner, b.at + (c - b.at).clamp_length_max(dist.1));
    }
    best.1
}

/// Turns towards `to` and walks; stops at it, at the fence or at a
/// neighbour in the way.
#[allow(clippy::too_many_arguments)]
fn step_walk(
    h: &mut HerdState,
    i: usize,
    b: &mut Beast,
    k: &Kind,
    to: Vec2,
    grazing: bool,
    dt: f32,
) {
    let a = &k.animal;
    let d = to - b.at;
    let dist = d.length();
    let full = if grazing {
        k.graze_walk_mps
    } else {
        a.wander_mps.unwrap_or(k.walk_mps)
    } * b.scale;
    if dist < 0.25 || b.left <= 0.0 {
        b.speed = 0.0;
        stop(h, b, k);
        return;
    }
    let want = flat::yaw_of(d);
    let diff = wrap180(want - b.yaw);
    // Slow while turning a lot; nearly stand when facing away.
    let facing = (1.0 - diff.abs() / 120.0).clamp(0.0, 1.0);
    let mut speed = full * (0.25 + 0.75 * facing);
    // Ease in to the stop.
    speed = speed.min(dist * 1.5 + full * 0.3);
    let fwd = Vec2::from(flat::toward(b.yaw));
    // A neighbour just ahead: wait (or give up if it lasts).
    let blocked = h.beasts.iter().enumerate().any(|(j, o)| {
        j != i && {
            let rel = o.at - b.at;
            rel.length() < a.space_m * 0.7 * b.scale && rel.dot(fwd) > 0.0
        }
    });
    if blocked {
        speed *= 0.15;
        b.left -= dt * 3.0;
    }
    let next = b.arc(k, diff, a.turn_dps * dt, speed * dt);
    if !point_in(&h.inner, next) {
        b.speed = 0.0;
        stop(h, b, k);
        return;
    }
    b.at = next;
    b.speed = speed;
}

/// Runs away from `from`; when the run is done, watches a while, then
/// heads back into the pen if it left it.
fn step_flee(h: &mut HerdState, b: &mut Beast, k: &Kind, from: Vec2, left_m: f32, dt: f32) {
    let a = &k.animal;
    let full = if k.run_mps > 0.0 {
        k.run_mps
    } else {
        a.wander_mps.unwrap_or(k.walk_mps) * 2.2
    } * b.scale;
    if left_m <= 0.0 || b.left <= 0.0 {
        b.speed = 0.0;
        // Out of the pen: walk back in; inside: look back at the danger.
        if !point_in(&h.inner, b.at) {
            let to = clamp_into(&h.inner, b.at);
            let c = h.inner.iter().copied().sum::<Vec2>() / h.inner.len() as f32;
            let to = to + (c - to).clamp_length_max(a.space_m * 2.0);
            b.act = Act::Walk { to, grazing: false };
            b.left = 60.0;
        } else {
            b.act = Act::Watch { from };
            b.left = 3.0 + 4.0 * unit(&mut h.rng);
        }
        return;
    }
    let away = (b.at - from).normalize_or(Vec2::new(
        b.yaw.to_radians().sin(),
        b.yaw.to_radians().cos(),
    ));
    let want = flat::yaw_of(away);
    let diff = wrap180(want - b.yaw);
    // Wheels round fast: three times its walking turn.
    let facing = (1.0 - diff.abs() / 150.0).clamp(0.0, 1.0);
    let speed = full * (0.35 + 0.65 * facing);
    // Brake over the last stride. The crowd plays the run at this same
    // fraction, so an animal can plant a paw before turning back to watch.
    let speed = if k.rig.is_some() {
        speed.min(full * (left_m / (0.18 * full)).sqrt().max(0.35))
    } else {
        speed
    };
    b.at = b.arc(k, diff, a.turn_dps * 3.0 * dt, speed * dt);
    b.speed = speed;
    b.act = Act::Flee {
        from,
        left_m: left_m - speed * dt,
    };
}

/// Arrived (or stuck): graze or stand a while.
fn stop(h: &mut HerdState, b: &mut Beast, k: &Kind) {
    let a = &k.animal;
    if !a.graze.is_empty() && unit(&mut h.rng) < a.grazing {
        b.act = Act::Graze(pick(a.graze.len(), &mut h.rng));
        b.left = range((5.0, 18.0), &mut h.rng);
    } else {
        b.act = Act::Stand(None);
        b.left = range((2.0, 6.0), &mut h.rng);
    }
}

/// Sets the crowd pose the act wants (when it changed).
fn apply_pose(world: &mut World, crowd: CrowdId, k: &Kind, b: &mut Beast) -> EngineResult<()> {
    let a = &k.animal;
    let rest = a.rest.as_ref();
    let want: Option<&String> = if b.turning.stepping() {
        None
    } else {
        match b.act {
            Act::Stand(None) => None,
            Act::Stand(Some(i)) => a.idles.get(i),
            Act::Graze(i) => a.graze.get(i),
            Act::Walk { grazing: true, .. } => a.graze_walk.as_ref().map(|g| &g.0),
            Act::Walk { .. } => None,
            Act::LieDown => rest.and_then(|r| r.down.as_ref().or(Some(&r.lying))),
            Act::Lying => rest.map(|r| &r.lying),
            Act::GetUp => rest.and_then(|r| r.up.as_ref()),
            Act::Watch { .. } => None,
            Act::Warn => a.warn.as_ref(),
            Act::Run { .. } | Act::Flee { .. } => a.run.as_ref().map(|r| &r.0),
        }
    };
    if want != b.pose.as_ref() {
        world.set_crowd_agent_pose(crowd, b.agent, want.map(|s| s.as_str()))?;
        b.pose = want.cloned();
    }
    Ok(())
}

/// Where an animal stands: on the ground, pitched with the slope under it,
/// plus the centre ground height for reuse when sliding round solids.
fn place_on_with_y(
    at: Vec2,
    yaw: f32,
    scale: f32,
    half_len: f32,
    ground: &dyn Fn(f32, f32) -> f32,
) -> (Place, f32) {
    let fwd = Vec2::from(crate::flat::toward(yaw)) * half_len;
    let (f, r) = (at + fwd, at - fwd);
    let (hf, hr) = (ground(f.x, f.y), ground(r.x, r.y));
    let cy = ground(at.x, at.y);
    let y = cy.min((hf + hr) * 0.5);
    let pitch = -((hf - hr) / (2.0 * half_len).max(0.05)).atan().to_degrees();
    (
        Place::new(at.x, y, at.y)
            .with_yaw_deg(yaw)
            .with_pitch_deg(pitch.clamp(-25.0, 25.0))
            .with_scale(scale),
        cy,
    )
}

/// Where an animal stands: on the ground, pitched with the slope under it.
fn place_on(
    at: Vec2,
    yaw: f32,
    scale: f32,
    half_len: f32,
    ground: &dyn Fn(f32, f32) -> f32,
) -> Place {
    place_on_with_y(at, yaw, scale, half_len, ground).0
}

fn model_bounds(model: &AnimatedModel) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for m in &model.meshes {
        for p in &m.positions {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
    }
    if lo.x > hi.x {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    (lo, hi)
}

impl AnimatedModel {
    /// How fast `clip` carries a body of any number of legs over the ground
    /// (m/s, model units): while a foot is planted it moves back under the
    /// body at the ground speed. The feet are the joints that come lowest
    /// in the clip; each is planted while it is near its lowest. `None` for
    /// an unknown clip or one where nothing moves back. Use it to play a
    /// four-legged walk at the rate that keeps its hooves still;
    /// [`AnimatedModel::ground_speed`] does the same for two named legs.
    pub fn stance_speed(&self, clip: &str) -> Option<f32> {
        let ci = self.clips.iter().position(|c| c.name == clip)?;
        let duration = self.clips[ci].duration;
        if duration.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        const N: usize = 120;
        let dt = duration / N as f32;
        let (mut locals, mut global) = (Vec::new(), Vec::new());
        let joints = self.skeleton.joint_names.len();
        let mut track = vec![Vec::with_capacity(N); joints];
        for i in 0..N {
            sample_locals(self, ci, i as f32 * dt, &mut locals);
            globals_from_locals(&self.skeleton, &locals, &mut global);
            for (j, t) in track.iter_mut().enumerate() {
                t.push(global[j].w_axis.truncate());
            }
        }
        let low = |t: &Vec<Vec3>| t.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let high = track.iter().flatten().map(|p| p.y).fold(f32::MIN, f32::max);
        let swing = |t: &Vec<Vec3>| {
            let hi = t.iter().map(|p| p.y).fold(f32::MIN, f32::max);
            hi - low(t)
        };
        let all_low = track.iter().map(low).fold(f32::MAX, f32::min);
        let height = (high - all_low).max(1e-3);
        // The floor is where the swinging joints come down to (a still root
        // bone at the origin is not a foot).
        let floor = (track.iter())
            .filter(|t| swing(t) > height * 0.01)
            .map(low)
            .fold(f32::MAX, f32::min);
        let height = (high - floor).max(1e-3);
        // A foot: a joint that reaches within 6 % of the height of the floor
        // and lifts (swings) at least 1 % of it.
        let mut speeds = Vec::new();
        for t in &track {
            let lo = low(t);
            let hi = t.iter().map(|p| p.y).fold(f32::MIN, f32::max);
            if lo - floor > height * 0.06 || hi - lo < height * 0.01 {
                continue;
            }
            for i in 0..N {
                if t[i].y > lo + height * 0.015 {
                    continue;
                }
                let v = -(t[(i + 1) % N].z - t[(i + N - 1) % N].z) / (2.0 * dt);
                if v > 0.0 {
                    speeds.push(v);
                }
            }
        }
        if speeds.len() < 4 {
            return None;
        }
        speeds.sort_by(f32::total_cmp);
        Some(speeds[speeds.len() / 2])
    }
}

// --- small geometry and dice ---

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

fn area(p: &[Vec2]) -> f32 {
    let n = p.len();
    (0..n).map(|i| p[i].perp_dot(p[(i + 1) % n])).sum::<f32>() * 0.5
}

pub(crate) fn point_in(poly: &[Vec2], p: Vec2) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (poly[i], poly[j]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// The polygon moved in by `d` (each edge pushed in, corners met again);
/// good for the convex-ish pens farms have.
fn inset(poly: &[Vec2], d: f32) -> Vec<Vec2> {
    let ccw = area(poly) > 0.0;
    let n = poly.len();
    let normal = |i: usize| {
        let e = (poly[(i + 1) % n] - poly[i]).normalize_or_zero();
        // Inward: left of the edge for a counter-clockwise polygon.
        if ccw {
            Vec2::new(-e.y, e.x)
        } else {
            Vec2::new(e.y, -e.x)
        }
    };
    (0..n)
        .map(|i| {
            let (n0, n1) = (normal((i + n - 1) % n), normal(i));
            let bis = (n0 + n1).normalize_or_zero();
            let c = bis.dot(n1).max(0.35);
            poly[i] + bis * (d / c)
        })
        .collect()
}

fn random_in(poly: &[Vec2], rng: &mut u64) -> Vec2 {
    let lo = poly.iter().copied().fold(Vec2::splat(f32::MAX), Vec2::min);
    let hi = poly.iter().copied().fold(Vec2::splat(f32::MIN), Vec2::max);
    for _ in 0..64 {
        let p = lo + (hi - lo) * Vec2::new(unit(rng), unit(rng));
        if point_in(poly, p) {
            return p;
        }
    }
    poly.iter().copied().sum::<Vec2>() / poly.len() as f32
}

/// `p` if inside, else the nearest point a little inside the edge.
fn clamp_into(poly: &[Vec2], p: Vec2) -> Vec2 {
    if point_in(poly, p) {
        return p;
    }
    let c = poly.iter().copied().sum::<Vec2>() / poly.len() as f32;
    let mut q = p;
    for _ in 0..24 {
        q = q.lerp(c, 0.2);
        if point_in(poly, q) {
            return q;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn inset_square_stays_inside() {
        let sq = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 10.0),
        ];
        let i = inset(&sq, 1.0);
        assert!((i[0] - Vec2::new(1.0, 1.0)).length() < 1e-4);
        let cw: Vec<Vec2> = sq.iter().rev().copied().collect();
        let j = inset(&cw, 1.0);
        assert!(j.iter().all(|p| point_in(&sq, *p)));
        assert!(point_in(&i, Vec2::new(5.0, 5.0)));
        assert!(!point_in(&i, Vec2::new(0.5, 5.0)));
    }
    fn character() -> Arc<AnimatedModel> {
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

    #[test]
    #[ignore = "full"]
    fn a_far_model_made_ahead_is_the_one_drawn() {
        // Made on another thread, as a game's loader would.
        // seam-ok: a test's own thread
        let animal = crate::platform::thread::spawn(|| {
            Animal::new("deer", character(), "idle", "walk")
                .walk_speed(1.2)
                .prepare_far()
        })
        .join()
        .unwrap();
        let made = animal.far.clone().expect("prepared");
        let full: usize = (animal.model.meshes.iter())
            .map(|m| m.indices.len() / 3)
            .sum();
        assert!(
            made.triangles() > 0 && made.triangles() < full,
            "{} of {full}",
            made.triangles()
        );
        let mut world = World::new();
        let mut herds = Herds::new();
        let kind = herds.add_animal(animal).unwrap();
        let pen = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(20.0, 20.0),
            Vec2::new(0.0, 20.0),
        ];
        let flat = |_x: f32, _z: f32| 0.0;
        herds
            .add_herd(&mut world, Herd::new(pen).animals(kind, 3), &flat)
            .unwrap();
        let crowd = world.crowds.iter().flatten().next().expect("a crowd");
        let far = crowd.far.as_ref().expect("a far model");
        assert!(Arc::ptr_eq(far, &made.model));
        assert_eq!(crowd.far_source, made.source);
        assert!(crowd.profile.far_simplified.is_none());
    }

    #[test]
    #[ignore = "full"]
    fn alarmed_animals_flee_and_taken_ones_come_back() {
        let mut world = World::new();
        let mut herds = Herds::new();
        let kind = herds
            .add_animal(Animal::new("deer", character(), "idle", "walk").walk_speed(1.2))
            .unwrap();
        let pen = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(30.0, 0.0),
            Vec2::new(30.0, 30.0),
            Vec2::new(0.0, 30.0),
        ];
        let flat = |_x: f32, _z: f32| 0.0;
        let id = herds
            .add_herd(&mut world, Herd::new(pen).animals(kind, 5).seed(3), &flat)
            .unwrap();
        let from = Vec2::new(15.0, -5.0);
        let before: Vec<f32> = herds.animals(id).map(|a| a.at.distance(from)).collect();
        assert_eq!(herds.alarm(id, from, 100.0, 12.0), 5);
        assert!(herds.animals(id).all(|a| a.state == AnimalState::Fleeing));
        for _ in 0..240 {
            herds.tick(&mut world, 1.0 / 60.0, &flat).unwrap();
        }
        let after: Vec<f32> = herds.animals(id).map(|a| a.at.distance(from)).collect();
        for (b, a) in before.iter().zip(&after) {
            assert!(a > &(b + 4.0), "ran away: {b} -> {a}");
        }
        // Calm again later.
        for _ in 0..60 * 30 {
            herds.tick(&mut world, 1.0 / 60.0, &flat).unwrap();
        }
        assert!(herds.animals(id).all(|a| a.state != AnimalState::Fleeing));
        // One is taken for a fight, then put back.
        let v = herds.take(&mut world, id, 2).unwrap();
        assert_eq!(herds.counts().1, 4);
        assert!(herds.animals(id).all(|a| a.index != 2));
        assert!(herds.take(&mut world, id, 2).is_none());
        herds.tick(&mut world, 0.1, &flat).unwrap();
        herds
            .put_back(&mut world, id, 2, v.at + Vec2::X, 90.0, &flat)
            .unwrap();
        assert_eq!(herds.counts().1, 5);
        assert!(herds.put_back(&mut world, id, 2, v.at, 0.0, &flat).is_err());
        // Alert turns them to face the noise.
        let noise = Vec2::new(15.0, 50.0);
        let n = herds.alert(id, noise, 200.0);
        assert!(n > 0);
        for _ in 0..30 {
            herds.tick(&mut world, 1.0 / 60.0, &flat).unwrap();
        }
        assert!(herds.animals(id).any(|a| a.state == AnimalState::Alert));
    }

    /// Animals ran through fences and trunks like the player did (Arnd,
    /// 2026-12-07): a herd in flight stops at a fence across its way.
    #[test]
    #[ignore = "full"]
    fn fleeing_animals_do_not_pass_a_fence() {
        let mut world = World::new();
        let mut herds = Herds::new();
        let kind = herds
            .add_animal(Animal::new("deer", character(), "idle", "walk").walk_speed(1.2))
            .unwrap();
        let pen = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(30.0, 0.0),
            Vec2::new(30.0, 30.0),
            Vec2::new(0.0, 30.0),
        ];
        let flat = |_x: f32, _z: f32| 0.0;
        let id = herds
            .add_herd(&mut world, Herd::new(pen).animals(kind, 5).seed(3), &flat)
            .unwrap();
        // A long fence 4 m beyond the pen, across the way they will run.
        world
            .add_solids(vec![crate::solids::Solid::cuboid(
                (15.0, 0.6, 34.0),
                (60.0, 0.6, 0.08),
                0.0,
            )])
            .unwrap();
        assert_eq!(herds.alarm(id, Vec2::new(15.0, -5.0), 100.0, 60.0), 5);
        let mut furthest = f32::MIN;
        for _ in 0..60 * 20 {
            herds.tick(&mut world, 1.0 / 60.0, &flat).unwrap();
            for a in herds.animals(id) {
                furthest = furthest.max(a.at.y);
            }
        }
        assert!(furthest > 30.0, "they ran out of the pen: {furthest}");
        assert!(furthest < 34.0, "and stopped at the fence: {furthest}");
    }
}

#[cfg(test)]
mod probe {
    /// `HERD_PROBE=<folder of .glb> cargo test -p engine --release herd_probe -- --ignored --nocapture`:
    /// prints the measured ground speed of every walk-like clip.
    #[test]
    #[ignore = "full"]
    fn herd_probe() {
        let Some(dir) = crate::env::path("HERD_PROBE") else {
            return;
        };
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        files.sort();
        for p in files {
            let m = crate::anim::AnimatedModel::load_with(
                &p,
                std::path::Path::new(&dir),
                &Default::default(),
            )
            .unwrap();
            for c in &m.clips {
                let n = c.name.to_lowercase();
                if n.contains("walk") || n.contains("trot") {
                    println!(
                        "{:?} {} {:?}",
                        p.file_name().unwrap(),
                        c.name,
                        m.stance_speed(&c.name)
                    );
                }
            }
        }
    }
}
