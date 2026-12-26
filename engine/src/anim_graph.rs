//! Animation state machines: named states that play clips, and rules for
//! when to go from one to the next, driven by values the game sets.
//!
//! ```ignore
//! let graph = AnimGraph::new("idle")
//!     .state(AnimState::looped("idle", "idle"))
//!     .state(AnimState::looped("walk", "walk").match_speed("speed", 1.4))
//!     .state(AnimState::once("attack", "sword attack").then("idle"))
//!     .transition("idle", "walk", When::above("speed", 0.2))
//!     .transition("walk", "idle", When::below("speed", 0.1))
//!     .transition_any("attack", When::trigger("attack"))
//!     .event("walk", 0.3, "footstep");
//! world.set_anim_graph(hero, graph)?;
//! // every frame:
//! world.set_anim_value(hero, "speed", speed)?;
//! if attack_pressed { world.anim_trigger(hero, "attack")?; }
//! for e in world.take_anim_events() { /* play a footstep sound at e.entity */ }
//! ```

use crate::anim::{AnimatedModel, Animator};
use crate::anim_layers::LayerPlay;
use crate::error::{EngineError, EngineResult};
use crate::fast_map::HashMap;
use crate::world::EntityId;
use std::collections::BTreeSet;
use std::sync::Arc;

/// One state: which clip plays, looping or once, and how fast.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimState {
    pub name: String,
    pub clip: String,
    pub looping: bool,
    /// Playback speed (1 = as authored).
    pub speed: f32,
    /// Play at `value / authored_mps` (clamped to 0.5..2) so feet match
    /// the ground: `(value name, how fast the clip moves in m/s)`.
    pub match_speed: Option<(String, f32)>,
    /// For a clip played once: the state to go to when it ends. Without
    /// it, the last frame holds until a transition leaves.
    pub then: Option<String>,
    /// Several clips mixed by one or two values (see [`BlendSpace`]);
    /// `clip` is then its first sample's.
    pub blend: Option<BlendSpace>,
    /// Dead, asleep in stone: a [lively](AnimGraph::lively) body lies still.
    pub lifeless: bool,
    /// More clips for the same state: each time it is entered it plays one
    /// of `clip` and these, never the one it played last.
    pub others: Vec<String>,
    /// What it does now and then instead of a round of `clip`, and the share
    /// of rounds it does so (see [`AnimState::now_and_then`]).
    pub fidgets: (f32, Vec<String>),
    /// Clips by where the last blow drove the body (see [`AnimState::struck`]).
    pub struck: Vec<(glam::Vec3, String)>,
}

/// Clips placed at points of one or two values (speed; or sideways and
/// forward speed), mixed by where the values are now: walk to jog by
/// speed with no hard switch, strafes and walking backwards while facing a
/// target. Gaits keep step: every clip plays at the first sample's phase,
/// so give them the same number of steps per cycle.
///
/// ```ignore
/// // Speed alone: idle, walk, jog.
/// BlendSpace::new("speed").clip("idle", 0.0).clip("walk", 1.4).clip("jog", 3.2)
/// // Moving while facing ahead: x sideways, z forward speed (local m/s).
/// BlendSpace::new_2d("move_x", "move_z")
///     .clip_at("walk", 0.0, 1.4).clip_at("idle", 0.0, 0.0)
///     .clip_at("walk back", 0.0, -1.2)
///     .clip_at("strafe left", -1.3, 0.0).clip_at("strafe right", 1.3, 0.0)
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct BlendSpace {
    pub x: String,
    pub y: Option<String>,
    /// `(clip, at)`: the clip shows fully where the values equal `at`.
    pub clips: Vec<(String, [f32; 2])>,
}

impl BlendSpace {
    /// Clips along one value.
    pub fn new(value: impl Into<String>) -> Self {
        Self {
            x: value.into(),
            y: None,
            clips: Vec::new(),
        }
    }

    /// Clips over two values (x across, y along).
    pub fn new_2d(x: impl Into<String>, y: impl Into<String>) -> Self {
        Self {
            y: Some(y.into()),
            ..Self::new(x)
        }
    }

    /// A clip at a point of the one value.
    pub fn clip(self, clip: impl Into<String>, at: f32) -> Self {
        self.clip_at(clip, at, 0.0)
    }

    /// A clip at a point of the two values.
    pub fn clip_at(mut self, clip: impl Into<String>, x: f32, y: f32) -> Self {
        self.clips.push((clip.into(), [x, y]));
        self
    }

    /// Each clip's weight at `(x, y)`, summing to 1: gradient-band
    /// interpolation, so a clip shows fully at its own point and fades
    /// toward its neighbours; outside the samples the nearest side holds.
    pub fn weights(&self, x: f32, y: f32) -> Vec<f32> {
        let p = glam::Vec2::new(x, if self.y.is_some() { y } else { 0.0 });
        let pts: Vec<glam::Vec2> = self.clips.iter().map(|c| glam::Vec2::from(c.1)).collect();
        let mut w: Vec<f32> = pts
            .iter()
            .enumerate()
            .map(|(i, &pi)| {
                let mut wi = 1.0f32;
                for (j, &pj) in pts.iter().enumerate() {
                    let d = pj - pi;
                    let len2 = d.length_squared();
                    if i == j || len2 < 1e-12 {
                        continue;
                    }
                    wi = wi.min(1.0 - (p - pi).dot(d) / len2);
                }
                wi.max(0.0)
            })
            .collect();
        let sum: f32 = w.iter().sum();
        if sum > 1e-6 {
            w.iter_mut().for_each(|v| *v /= sum);
        } else if let Some(first) = w.first_mut() {
            *first = 1.0;
        }
        w
    }
}

impl AnimState {
    /// A state that loops `clip` (idle, walk, run).
    pub fn looped(name: impl Into<String>, clip: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            clip: clip.into(),
            looping: true,
            speed: 1.0,
            match_speed: None,
            then: None,
            blend: None,
            lifeless: false,
            others: Vec::new(),
            fidgets: (0.0, Vec::new()),
            struck: Vec::new(),
        }
    }

    /// A state that plays one of `clips` once, by the last blow
    /// ([`World::strike`](crate::world::World::strike)) a [lively](AnimGraph::lively)
    /// body took: the one whose direction (model space, over the ground) is
    /// nearest to where the blow drove it, any of them if none ever did. So a
    /// body falls away from what killed it (see [`crate::anim_fall`]).
    pub fn struck<S: Into<String>>(
        name: impl Into<String>,
        clips: impl IntoIterator<Item = (glam::Vec3, S)>,
    ) -> Self {
        let struck: Vec<_> = clips.into_iter().map(|(d, c)| (d, c.into())).collect();
        let first = struck.first().map(|c| c.1.clone()).unwrap_or_default();
        Self {
            struck,
            ..Self::once(name, first)
        }
    }

    /// A looping state that mixes clips by one or two values (see
    /// [`BlendSpace`]): its first clip leads (events, speed matching).
    pub fn blend(name: impl Into<String>, space: BlendSpace) -> Self {
        let first = space.clips.first().map(|c| c.0.clone()).unwrap_or_default();
        Self {
            blend: Some(space),
            ..Self::looped(name, first)
        }
    }

    /// A state that plays `clip` once (attack, jump, hit).
    pub fn once(name: impl Into<String>, clip: impl Into<String>) -> Self {
        Self {
            looping: false,
            ..Self::looped(name, clip)
        }
    }

    pub fn speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }

    /// Small things a body does while a looped state goes on (looks round,
    /// scratches itself, shifts its weight): at the end of each round of its
    /// clip, `share` of the time (0 to 1), it plays one of `clips` once, never
    /// the one it played last. They should start and end as the clip does.
    /// The state stays the same: transitions out of it need not know.
    pub fn now_and_then<S: Into<String>>(
        mut self,
        share: f32,
        clips: impl IntoIterator<Item = S>,
    ) -> Self {
        self.fidgets = (share, clips.into_iter().map(Into::into).collect());
        self
    }

    /// Nothing moves in this state but the clip (death, a statue), however
    /// [lively](AnimGraph::lively) the graph is.
    pub fn lifeless(mut self) -> Self {
        self.lifeless = true;
        self
    }

    /// More clips for the same state: each time it is entered it plays one of
    /// them all, never the one it played last (three ways to swing a club).
    pub fn or<S: Into<String>>(mut self, clips: impl IntoIterator<Item = S>) -> Self {
        self.others.extend(clips.into_iter().map(Into::into));
        self
    }

    /// Play faster or slower with the value `value` (say "speed" in m/s),
    /// for a clip that moves `authored_mps` when played as authored.
    pub fn match_speed(mut self, value: impl Into<String>, authored_mps: f32) -> Self {
        self.match_speed = Some((value.into(), authored_mps));
        self
    }

    /// When this (once) clip ends, go to `state`.
    pub fn then(mut self, state: impl Into<String>) -> Self {
        self.then = Some(state.into());
        self
    }
}

/// A condition on the values the game sets with `World::set_anim_value`,
/// `set_anim_flag` and `anim_trigger`.
#[derive(Clone, Debug, PartialEq)]
pub enum When {
    /// The value is above the threshold.
    Above(String, f32),
    /// The value is below the threshold.
    Below(String, f32),
    /// The flag is set to this.
    Flag(String, bool),
    /// The trigger was fired (it is used up when the transition is taken).
    Trigger(String),
    /// The state's clip played to its end (for clips played once).
    Finished,
    /// Every one of these holds.
    All(Vec<When>),
}

impl When {
    pub fn above(value: impl Into<String>, threshold: f32) -> Self {
        Self::Above(value.into(), threshold)
    }
    pub fn below(value: impl Into<String>, threshold: f32) -> Self {
        Self::Below(value.into(), threshold)
    }
    pub fn flag(name: impl Into<String>, on: bool) -> Self {
        Self::Flag(name.into(), on)
    }
    pub fn trigger(name: impl Into<String>) -> Self {
        Self::Trigger(name.into())
    }
    pub fn all(conditions: impl IntoIterator<Item = When>) -> Self {
        Self::All(conditions.into_iter().collect())
    }

    fn names(
        &self,
        values: &mut BTreeSet<String>,
        flags: &mut BTreeSet<String>,
        triggers: &mut BTreeSet<String>,
    ) {
        match self {
            When::Above(n, _) | When::Below(n, _) => {
                values.insert(n.clone());
            }
            When::Flag(n, _) => {
                flags.insert(n.clone());
            }
            When::Trigger(n) => {
                triggers.insert(n.clone());
            }
            When::Finished => {}
            When::All(all) => all.iter().for_each(|w| w.names(values, flags, triggers)),
        }
    }

    fn holds(&self, run: &AnimGraphRun, finished: bool) -> bool {
        match self {
            When::Above(n, t) => run.values.get(n).is_some_and(|v| v > t),
            When::Below(n, t) => run.values.get(n).is_none_or(|v| v < t),
            When::Flag(n, on) => run.flags.get(n).copied().unwrap_or(false) == *on,
            When::Trigger(n) => run.triggers.contains(n),
            When::Finished => finished,
            When::All(all) => all.iter().all(|w| w.holds(run, finished)),
        }
    }

    fn uses_trigger(&self, out: &mut Vec<String>) {
        match self {
            When::Trigger(n) => out.push(n.clone()),
            When::All(all) => all.iter().for_each(|w| w.uses_trigger(out)),
            _ => {}
        }
    }
}

/// A rule: go from `from` (any state when `None`) to `to` when `when` holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub from: Option<String>,
    pub to: String,
    pub when: When,
    /// Cross-fade seconds for this transition (the entity's blend time,
    /// 0.2 s by default, when `None`).
    pub blend: Option<f32>,
}

/// A named moment in a clip ("footstep" at 0.3 s), reported by
/// `World::take_anim_events` each time playback passes it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipEvent {
    pub clip: String,
    pub at: f32,
    pub name: String,
}

/// A clip event that happened: `name` on `entity`, in `state`.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimEvent {
    pub entity: EntityId,
    pub name: String,
    pub state: String,
}

/// A clip the graph plays on a layer (see [`LayerPlay`]) when `when`
/// starts to hold, while its states go on underneath: a swing on the upper
/// body that leaves the run in the legs. A trigger can start an overlay and
/// a transition in the same frame.
///
/// ```ignore
/// AnimGraph::new("idle")
///     // ... locomotion states ...
///     .overlay(
///         Overlay::new("upper", "sword attack", When::trigger("swing"))
///             .play(LayerPlay::once().upper_body())
///             // Standing still, the whole body swings (feet and all).
///             .whole_body_below("speed", 0.5),
///     )
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Overlay {
    pub layer: String,
    pub clip: String,
    pub when: When,
    pub play: LayerPlay,
    /// `(value, threshold)`: below the threshold the joints outside the
    /// layer's mask take the clip too, fully at 0 (eased in between).
    pub whole_body_below: Option<(String, f32)>,
}

impl Overlay {
    /// Play `clip` once on `layer` when `when` starts to hold.
    pub fn new(layer: impl Into<String>, clip: impl Into<String>, when: When) -> Self {
        Self {
            layer: layer.into(),
            clip: clip.into(),
            when,
            play: LayerPlay::once(),
            whole_body_below: None,
        }
    }

    /// How to play it (once, looped, mask, additive, fades).
    pub fn play(mut self, play: LayerPlay) -> Self {
        self.play = play;
        self
    }

    /// While `value` is below `threshold` the whole body plays the clip,
    /// not only the mask's joints (a swing standing still moves the feet).
    pub fn whole_body_below(mut self, value: impl Into<String>, threshold: f32) -> Self {
        self.whole_body_below = Some((value.into(), threshold));
        self
    }
}

/// An animation state machine. Build it with [`AnimGraph::new`] and the
/// builder methods, then give it to an animated entity with
/// `World::set_anim_graph`. Transitions are checked in the order they were
/// added; the first that holds is taken (one per frame).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnimGraph {
    pub start: String,
    pub states: Vec<AnimState>,
    pub transitions: Vec<Transition>,
    pub events: Vec<ClipEvent>,
    /// Clips played on layers over the states, see [`Overlay`].
    pub overlays: Vec<Overlay>,
    /// Weight, breath and follow-through over the clips.
    pub life: Option<crate::anim_life::Liveliness>,
}

impl AnimGraph {
    /// A graph that starts in state `start`.
    pub fn new(start: impl Into<String>) -> Self {
        Self {
            start: start.into(),
            ..Self::default()
        }
    }

    pub fn state(mut self, state: AnimState) -> Self {
        self.states.push(state);
        self
    }

    /// Go from `from` to `to` when `when` holds.
    pub fn transition(
        mut self,
        from: impl Into<String>,
        to: impl Into<String>,
        when: When,
    ) -> Self {
        self.transitions.push(Transition {
            from: Some(from.into()),
            to: to.into(),
            when,
            blend: None,
        });
        self
    }

    /// Go to `to` from whatever state is playing (but not from `to` itself)
    /// when `when` holds: hit, death, attack.
    pub fn transition_any(mut self, to: impl Into<String>, when: When) -> Self {
        self.transitions.push(Transition {
            from: None,
            to: to.into(),
            when,
            blend: None,
        });
        self
    }

    /// Cross-fade time for the transition added last.
    pub fn blend(mut self, seconds: f32) -> Self {
        if let Some(t) = self.transitions.last_mut() {
            t.blend = Some(seconds);
        }
        self
    }

    /// Play a clip on a layer when a condition starts to hold (see [`Overlay`]).
    pub fn overlay(mut self, overlay: Overlay) -> Self {
        self.overlays.push(overlay);
        self
    }

    /// Give the body life over its clips: weight, breath, swinging tails,
    /// blows that land (see [`crate::anim_life`]).
    pub fn lively(mut self, life: crate::anim_life::Liveliness) -> Self {
        self.life = Some(life);
        self
    }

    /// Report `name` each time `clip` plays past `at` seconds (on a layer
    /// too; the event's `state` is then the layer's name).
    pub fn event(mut self, clip: impl Into<String>, at: f32, name: impl Into<String>) -> Self {
        self.events.push(ClipEvent {
            clip: clip.into(),
            at,
            name: name.into(),
        });
        self
    }

    fn state_index(&self, name: &str) -> Option<usize> {
        self.states.iter().position(|s| s.name == name)
    }

    /// Checks every name against the graph and the model's clips.
    pub fn validate(&self, model: &AnimatedModel) -> EngineResult<()> {
        let bad = |what: String| Err(EngineError::InvalidValue(format!("anim graph: {what}")));
        let clips: Vec<&str> = model.clip_names().collect();
        let state_names: Vec<&str> = self.states.iter().map(|s| s.name.as_str()).collect();
        if self.states.is_empty() {
            return bad("no states (add one with .state(AnimState::looped(..)))".into());
        }
        if let Some(life) = &self.life {
            if let Err(why) = life.check(model.skeleton.joint_names.len()) {
                return bad(why);
            }
        }
        for (i, s) in self.states.iter().enumerate() {
            if state_names[..i].contains(&s.name.as_str()) {
                return bad(format!("two states are called {:?}", s.name));
            }
            let struck = s.struck.iter().map(|(_, clip)| clip);
            let all = [&s.others, &s.fidgets.1].into_iter().flatten();
            for clip in std::iter::once(&s.clip).chain(all).chain(struck) {
                if !clips.contains(&clip.as_str()) {
                    return bad(format!(
                        "state {:?} plays clip {clip:?}, which the model does not have (clips: {clips:?})",
                        s.name
                    ));
                }
            }
            let ways = [
                s.blend.is_some(),
                !s.others.is_empty(),
                !s.struck.is_empty(),
            ];
            if ways.into_iter().filter(|w| *w).count() > 1 {
                return bad(format!(
                    "state {:?} has more than one way to choose its clips",
                    s.name
                ));
            }
            if !(s.fidgets.1.is_empty() || s.looping && (0.0..=1.0).contains(&s.fidgets.0)) {
                return bad(format!(
                    "state {:?}: only a looped state does things now and then, a share of 0 to 1 of its rounds",
                    s.name
                ));
            }
            if let Some((d, clip)) = s.struck.iter().find(|(d, _)| !d.is_finite()) {
                return bad(format!(
                    "state {:?}: {clip:?} for a blow toward {d}",
                    s.name
                ));
            }
            if let Some(b) = &s.blend {
                if b.clips.len() < 2 || b.clips.len() > crate::anim::MAX_PARTNERS + 1 {
                    return bad(format!(
                        "state {:?}: a blend space needs 2 to {} clips, has {}",
                        s.name,
                        crate::anim::MAX_PARTNERS + 1,
                        b.clips.len()
                    ));
                }
                for (clip, at) in &b.clips {
                    if !clips.contains(&clip.as_str()) {
                        return bad(format!(
                            "state {:?} blends clip {clip:?}, which the model does not have (clips: {clips:?})",
                            s.name
                        ));
                    }
                    if !(at[0].is_finite() && at[1].is_finite()) {
                        return bad(format!(
                            "state {:?}: blend point of {clip:?} must be finite",
                            s.name
                        ));
                    }
                }
            }
            if !(s.speed.is_finite() && s.speed >= 0.0) {
                return bad(format!("state {:?} speed must be finite and >= 0", s.name));
            }
            if s.match_speed
                .as_ref()
                .is_some_and(|(_, m)| !(m.is_finite() && *m > 0.0))
            {
                return bad(format!("state {:?} match_speed needs a speed > 0", s.name));
            }
            if let Some(next) = &s.then {
                if self.state_index(next).is_none() {
                    return bad(format!(
                        "state {:?} goes on to unknown state {next:?} (states: {state_names:?})",
                        s.name
                    ));
                }
            }
        }
        if self.state_index(&self.start).is_none() {
            return bad(format!(
                "start state {:?} is not one of {state_names:?}",
                self.start
            ));
        }
        for t in &self.transitions {
            for end in t.from.iter().chain(std::iter::once(&t.to)) {
                if self.state_index(end).is_none() {
                    return bad(format!(
                        "transition names unknown state {end:?} (states: {state_names:?})"
                    ));
                }
            }
            if t.blend.is_some_and(|b| !(b.is_finite() && b >= 0.0)) {
                return bad(format!(
                    "transition to {:?}: blend must be finite and >= 0",
                    t.to
                ));
            }
        }
        for o in &self.overlays {
            if !clips.contains(&o.clip.as_str()) {
                return bad(format!(
                    "overlay on layer {:?} plays clip {:?}, which the model does not have (clips: {clips:?})",
                    o.layer, o.clip
                ));
            }
            o.play.validate()?;
            o.play.mask.resolve(&model.skeleton)?;
            if o.whole_body_below
                .as_ref()
                .is_some_and(|(_, t)| !(t.is_finite() && *t > 0.0))
            {
                return bad(format!(
                    "overlay {:?}: whole_body_below needs a threshold > 0",
                    o.clip
                ));
            }
        }
        for e in &self.events {
            if !clips.contains(&e.clip.as_str()) {
                return bad(format!(
                    "event {:?} is on unknown clip {:?} (clips: {clips:?})",
                    e.name, e.clip
                ));
            }
            if !(e.at.is_finite() && e.at >= 0.0) {
                return bad(format!("event {:?} time must be finite and >= 0", e.name));
            }
        }
        Ok(())
    }

    /// Value, flag and trigger names the graph reads.
    fn names(&self) -> (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>) {
        let (mut values, mut flags, mut triggers) = Default::default();
        for t in &self.transitions {
            t.when.names(&mut values, &mut flags, &mut triggers);
        }
        for s in &self.states {
            if let Some(b) = &s.blend {
                values.insert(b.x.clone());
                values.extend(b.y.clone());
            }
            if let Some((v, _)) = &s.match_speed {
                values.insert(v.clone());
            }
        }
        for o in &self.overlays {
            o.when.names(&mut values, &mut flags, &mut triggers);
            if let Some((v, _)) = &o.whole_body_below {
                values.insert(v.clone());
            }
        }
        (values, flags, triggers)
    }
}

/// A graph running on one entity.
#[derive(Clone, Debug)]
pub(crate) struct AnimGraphRun {
    graph: Arc<AnimGraph>,
    state: usize,
    values: HashMap<String, f32>,
    flags: HashMap<String, bool>,
    triggers: BTreeSet<String>,
    known: (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>),
    /// Where the clip was before this frame's tick, for clip events.
    last_time: f32,
    last_clip: String,
    /// Per overlay: its clip, and whether its condition held last frame.
    overlay_clips: Vec<usize>,
    overlay_held: Vec<bool>,
    /// Per layer playing (by serial): where its clip was last frame.
    layer_last: Vec<(u64, f32)>,
    /// Which of its clips a state with [`AnimState::others`] played last (by
    /// state), and the numbers it picks the next one with.
    picked: HashMap<usize, usize>,
    /// The same for what it does [now and then](AnimState::now_and_then), and
    /// where the clip was a step ago, to see a round end.
    fidgeted: HashMap<usize, usize>,
    round_at: f32,
    luck: crate::rng::SplitMix64,
}

/// One of `n` things but the `last`.
fn pick(luck: &mut crate::rng::SplitMix64, n: usize, last: Option<usize>) -> usize {
    let last = last.filter(|_| n > 1);
    let free = n - usize::from(last.is_some());
    let i = (luck.next_u64() % free as u64) as usize;
    i + usize::from(last.is_some_and(|l| i >= l))
}

impl AnimGraphRun {
    /// Clip events of the clips playing on layers.
    fn layer_events(&mut self, entity: EntityId, animator: &Animator, out: &mut Vec<AnimEvent>) {
        if self.graph.events.is_empty() {
            return;
        }
        let model = animator.model();
        let mut now_at = Vec::new();
        for (layer, clip, now, serial, looping) in animator.layer_clocks() {
            // A layer started this frame: events from its first moment on.
            let before = self
                .layer_last
                .iter()
                .find(|(s, _)| *s == serial)
                .map_or(-1e-6, |l| l.1);
            now_at.push((serial, now));
            let Some(clip) = model.clips.get(clip) else {
                continue;
            };
            let wrapped = looping && now < before;
            for e in self.graph.events.iter().filter(|e| e.clip == clip.name) {
                let passed = if wrapped {
                    (e.at > before && e.at <= clip.duration) || e.at <= now
                } else {
                    e.at > before && e.at <= now
                };
                if passed {
                    out.push(AnimEvent {
                        entity,
                        name: e.name.clone(),
                        state: layer.to_owned(),
                    });
                }
            }
        }
        self.layer_last = now_at;
    }

    pub fn start(graph: AnimGraph, animator: &mut Animator) -> EngineResult<Self> {
        graph.validate(animator.model())?;
        let known = graph.names();
        let state = graph.state_index(&graph.start).expect("validated start");
        let overlay_clips = graph
            .overlays
            .iter()
            .map(|o| {
                let clips = &animator.model().clips;
                clips
                    .iter()
                    .position(|c| c.name == o.clip)
                    .expect("validated clip")
            })
            .collect();
        animator.life = graph
            .life
            .clone()
            .map(|l| Box::new(crate::anim_life::LifeState::new(l)));
        let overlay_held = vec![false; graph.overlays.len()];
        let luck = crate::rng::SplitMix64::new(graph.life.as_ref().map_or(0, |l| l.seed));
        let mut run = Self {
            luck,
            picked: HashMap::default(),
            fidgeted: HashMap::default(),
            round_at: 0.0,
            graph: Arc::new(graph),
            state,
            values: HashMap::default(),
            flags: HashMap::default(),
            triggers: BTreeSet::new(),
            known,
            last_time: 0.0,
            last_clip: String::new(),
            overlay_clips,
            overlay_held,
            layer_last: Vec::new(),
        };
        run.enter(state, None, animator)?;
        // Two of a kind don't move in step: each starts elsewhere in its loop.
        if let (true, Some(life)) = (animator.is_looping(), &run.graph.life) {
            let at = crate::rng::unit_of_u64(crate::rng::mix64(life.seed));
            animator.seek(at * animator.clip_duration().unwrap_or(0.0));
            run.last_time = animator.time();
            run.round_at = run.last_time;
        }
        Ok(run)
    }

    pub fn state_name(&self) -> &str {
        &self.graph.states[self.state].name
    }

    /// What a lively body should know of the state.
    pub fn mood(&self) -> crate::anim_life::Mood {
        let s = &self.graph.states[self.state];
        crate::anim_life::Mood {
            lifeless: s.lifeless,
            busy: !s.looping,
        }
    }

    fn unknown(kind: &str, name: &str, known: &BTreeSet<String>) -> EngineError {
        EngineError::InvalidValue(format!(
            "anim graph has no {kind} called {name:?} (its {kind}s: {known:?})"
        ))
    }

    pub fn set_value(&mut self, name: &str, value: f32) -> EngineResult<()> {
        if !self.known.0.contains(name) {
            return Err(Self::unknown("value", name, &self.known.0));
        }
        if !value.is_finite() {
            return Err(EngineError::InvalidValue(format!(
                "anim value {name:?} must be finite, got {value}"
            )));
        }
        self.values.insert(name.to_owned(), value);
        Ok(())
    }

    pub fn set_flag(&mut self, name: &str, on: bool) -> EngineResult<()> {
        if !self.known.1.contains(name) {
            return Err(Self::unknown("flag", name, &self.known.1));
        }
        self.flags.insert(name.to_owned(), on);
        Ok(())
    }

    pub fn trigger(&mut self, name: &str) -> EngineResult<()> {
        if !self.known.2.contains(name) {
            return Err(Self::unknown("trigger", name, &self.known.2));
        }
        self.triggers.insert(name.to_owned());
        Ok(())
    }

    /// One of all the clips of a state but the last played.
    fn one_of<'a>(&mut self, state: usize, s: &'a AnimState) -> &'a String {
        if s.others.is_empty() {
            return &s.clip;
        }
        let last = self.picked.get(&state).copied();
        let pick = pick(&mut self.luck, s.others.len() + 1, last);
        self.picked.insert(state, pick);
        pick.checked_sub(1).map_or(&s.clip, |i| &s.others[i])
    }

    fn enter(
        &mut self,
        state: usize,
        blend: Option<f32>,
        animator: &mut Animator,
    ) -> EngineResult<()> {
        let graph = Arc::clone(&self.graph);
        let s = &graph.states[state];
        let blow = animator.life.as_ref().and_then(|l| l.last_blow());
        let clip = match (s.struck.len(), blow) {
            (0, _) => self.one_of(state, s),
            (n, None) => &s.struck[(self.luck.next_u64() % n as u64) as usize].1,
            (_, Some(blow)) => {
                let near = |d: glam::Vec3| d.normalize_or_zero().dot(blow);
                let nearest = s
                    .struck
                    .iter()
                    .max_by(|a, b| near(a.0).total_cmp(&near(b.0)));
                nearest.map_or(&s.clip, |(_, clip)| clip)
            }
        };
        // Two states may share a loop (a guard that is the idle stand): it
        // goes on where it is instead of starting anew.
        let plain = s.blend.is_none() && graph.states[self.state].blend.is_none();
        if plain && s.looping && animator.is_looping() && self.last_clip == *clip {
            self.state = state;
            return Ok(());
        }
        let normal = animator.blend_time();
        if let Some(b) = blend {
            animator.set_blend_time(b);
        }
        let played = if s.looping {
            animator.play(clip)
        } else {
            animator.play_once(clip)
        };
        animator.set_blend_time(normal);
        played?;
        self.state = state;
        // Just before 0, so an event at 0 s fires on entry.
        self.last_time = -1e-6;
        self.last_clip = clip.clone();
        self.round_at = 0.0;
        Ok(())
    }

    /// A looped state between two rounds: goes on with its clip, or does one
    /// of the things it does now and then.
    fn next_round(&mut self, animator: &mut Animator, finished: bool) {
        let graph = Arc::clone(&self.graph);
        let s = &graph.states[self.state];
        let (share, clips) = &s.fidgets;
        let round = animator.time() < self.round_at;
        self.round_at = animator.time();
        // Clips were checked when the graph was set.
        if finished {
            let _ = animator.play(&s.clip);
        } else if round && crate::rng::unit_of_u64(self.luck.next_u64()) < *share {
            let last = self.fidgeted.get(&self.state).copied();
            let i = pick(&mut self.luck, clips.len(), last);
            self.fidgeted.insert(self.state, i);
            let _ = animator.play_once(&clips[i]);
        } else {
            return;
        }
        self.round_at = 0.0;
    }

    /// Before the clocks move: take at most one transition and set the speed.
    pub fn step(&mut self, animator: &mut Animator) {
        let finished = !animator.is_looping()
            && animator
                .clip_duration()
                .is_some_and(|d| animator.time() >= d - 1e-4);
        let graph = Arc::clone(&self.graph);
        // What a looped state does now and then is no end of the state.
        let resting = graph.states[self.state].looping;
        let round_done = finished && resting;
        let finished = finished && !resting;
        // Overlays first, while this frame's triggers are all still there.
        for (i, o) in graph.overlays.iter().enumerate() {
            let holds = o.when.holds(self, finished);
            let mut triggers = Vec::new();
            o.when.uses_trigger(&mut triggers);
            let starts = holds && (!self.overlay_held[i] || !triggers.is_empty());
            if starts {
                // Clip and mask were checked when the graph was set.
                let _ = animator.play_layer(&o.layer, &o.clip, o.play.clone());
            }
            self.overlay_held[i] = holds;
            if let Some((value, threshold)) = &o.whole_body_below {
                let v = self.values.get(value).copied().unwrap_or(0.0);
                let rest = 1.0 - crate::ease::ease(v / threshold);
                animator.set_layer_rest(&o.layer, self.overlay_clips[i], rest);
                if starts && rest > 0.0 {
                    // The legs go along: they count for how long it takes.
                    animator.pace_layer(&o.layer);
                }
            }
        }
        let current = &graph.states[self.state];
        let mut next = None;
        for t in &graph.transitions {
            let from_ok = match &t.from {
                Some(f) => *f == current.name,
                None => t.to != current.name,
            };
            if from_ok && t.when.holds(self, finished) {
                next = Some((t.to.as_str(), t.blend, Some(&t.when)));
                break;
            }
        }
        if next.is_none() && finished {
            if let Some(then) = &current.then {
                next = Some((then.as_str(), None, None));
            }
        }
        if let Some((to, blend, when)) = next {
            if let Some(when) = when {
                let mut used = Vec::new();
                when.uses_trigger(&mut used);
                for u in used {
                    self.triggers.remove(&u);
                }
            }
            let index = graph.state_index(to).expect("validated transition");
            // Clips were checked when the graph was set.
            let _ = self.enter(index, blend, animator);
        } else if !current.fidgets.1.is_empty() {
            self.next_round(animator, round_done);
        }
        // A trigger nothing took this frame is dropped, not saved for later.
        self.triggers.clear();
        let s = &graph.states[self.state];
        let matched = s.match_speed.as_ref().map_or(1.0, |(value, authored)| {
            (self.values.get(value).copied().unwrap_or(0.0) / authored).clamp(0.5, 2.0)
        });
        animator.set_speed(s.speed * matched);
        if let Some(b) = &s.blend {
            let value = |n: &str| self.values.get(n).copied().unwrap_or(0.0);
            let y = b.y.as_deref().map_or(0.0, value);
            let w = b.weights(value(&b.x), y);
            let clips = &animator.model().clips;
            let mut partners = [(0usize, 0.0f32); crate::anim::MAX_PARTNERS];
            for (slot, ((clip, _), &wi)) in partners.iter_mut().zip(b.clips.iter().zip(&w).skip(1))
            {
                let index = clips
                    .iter()
                    .position(|c| c.name == *clip)
                    .expect("validated clip");
                *slot = (index, wi);
            }
            animator.set_partners(&partners);
        }
    }

    /// After the clocks moved: the clip events playback passed.
    pub fn events(&mut self, entity: EntityId, animator: &Animator, out: &mut Vec<AnimEvent>) {
        self.layer_events(entity, animator, out);
        let (now, clip) = (animator.time(), animator.clip_name());
        if clip != self.last_clip {
            self.last_clip = clip.to_owned();
            self.last_time = now;
            return;
        }
        let before = self.last_time;
        self.last_time = now;
        let wrapped = animator.is_looping() && now < before;
        let duration = animator.clip_duration().unwrap_or(0.0);
        for e in self.graph.events.iter().filter(|e| e.clip == clip) {
            let passed = if wrapped {
                (e.at > before && e.at <= duration) || e.at <= now
            } else {
                e.at > before && e.at <= now
            };
            if passed {
                out.push(AnimEvent {
                    entity,
                    name: e.name.clone(),
                    state: self.state_name().to_owned(),
                });
            }
        }
    }
}
