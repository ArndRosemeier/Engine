//! Moves for any body: a bite, a swipe, a leap, written once as a few keys
//! that say what the trunk, head, feet, arms and tail do, and made into a
//! clip of a model by [`Move::bake`]. A dog and a dragon share one bite.
//!
//! The keys are in the body's own measure (see [`LifeRig`]), so a move fits
//! every size and build. Feet that a key does not lift stay on the ground.
//!
//! ```ignore
//! let bite: Move = serde_json::from_str(r#"{
//!   "name": "bite", "plans": ["beast"], "hit": 0.42,
//!   "keys": [
//!     { "at": 0.22, "shift": [0, -0.05, -0.14], "neck": [-18, 0, 0] },
//!     { "at": 0.42, "shift": [0, -0.03, 0.26], "neck": [22, 0, 0], "jaw": 25 }
//!   ] }"#)?;
//! model.clips.push(bite.bake(&model, &rig, "Idle", 1.1)?);
//! ```

use crate::anim::{
    globals_from_locals, sample_locals, AnimatedModel, AnimationClip, JointChannels, QuatTrack,
    Vec3Track,
};
use crate::anim_life::{hold, share_turn};
use crate::anim_life_rig::{BodyPlan, LifeRig, Limb};
use crate::error::{EngineError, EngineResult};
use crate::shared::Shared;
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::Deserialize;

/// One pose of a [`Move`]. What a key leaves out is as the body stands.
///
/// Turns are degrees about the body's own x (positive bows forward), y
/// (positive to its left) and z (positive onto its right side). Lengths are
/// in the body's measure, x to its left, y up, z ahead.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Key {
    /// When, from 0 (the start) to 1 (the end).
    pub at: f32,
    /// The whole body moved, and turned about its middle.
    pub shift: [f32; 3],
    pub turn: [f32; 3],
    /// The back up to the neck; the neck and head together.
    pub spine: [f32; 3],
    pub neck: [f32; 3],
    /// The mouth opened (degrees).
    pub jaw: f32,
    /// The tail, all of it together.
    pub tail: [f32; 3],
    /// Feet moved from where they stand. A crawler's second pair of legs
    /// follows its first halfway.
    pub fore_l: [f32; 3],
    pub fore_r: [f32; 3],
    pub hind_l: [f32; 3],
    pub hind_r: [f32; 3],
    /// Arms turned at the shoulder, and at the elbow.
    pub arm_l: [f32; 3],
    pub arm_r: [f32; 3],
    pub elbow_l: [f32; 3],
    pub elbow_r: [f32; 3],
    /// Wings raised (degrees).
    pub wings: f32,
    /// A body without bones stretched (0.2 is a fifth longer) in x, y and z.
    pub stretch: [f32; 3],
}

const CHANNELS: usize = 44;

impl Key {
    fn flat(&self) -> [f32; CHANNELS] {
        let mut out = [0.0; CHANNELS];
        let parts: [&[f32]; 16] = [
            &self.shift,
            &self.turn,
            &self.spine,
            &self.neck,
            &self.tail,
            &self.fore_l,
            &self.fore_r,
            &self.hind_l,
            &self.hind_r,
            &self.arm_l,
            &self.arm_r,
            &self.elbow_l,
            &self.elbow_r,
            &self.stretch,
            &[self.jaw],
            &[self.wings],
        ];
        for (slot, v) in out.iter_mut().zip(parts.into_iter().flatten()) {
            *slot = *v;
        }
        out
    }

    fn of(at: f32, v: &[f32; CHANNELS]) -> Self {
        let three = |i: usize| [v[i * 3], v[i * 3 + 1], v[i * 3 + 2]];
        Self {
            at,
            shift: three(0),
            turn: three(1),
            spine: three(2),
            neck: three(3),
            tail: three(4),
            fore_l: three(5),
            fore_r: three(6),
            hind_l: three(7),
            hind_r: three(8),
            arm_l: three(9),
            arm_r: three(10),
            elbow_l: three(11),
            elbow_r: three(12),
            stretch: three(13),
            jaw: v[42],
            wings: v[43],
        }
    }

    /// The same pose with left and right exchanged.
    fn mirrored(self) -> Self {
        let slide = |v: [f32; 3]| [-v[0], v[1], v[2]];
        let turn = |v: [f32; 3]| [v[0], -v[1], -v[2]];
        Self {
            shift: slide(self.shift),
            turn: turn(self.turn),
            spine: turn(self.spine),
            neck: turn(self.neck),
            tail: turn(self.tail),
            fore_l: slide(self.fore_r),
            fore_r: slide(self.fore_l),
            hind_l: slide(self.hind_r),
            hind_r: slide(self.hind_l),
            arm_l: turn(self.arm_r),
            arm_r: turn(self.arm_l),
            elbow_l: turn(self.elbow_r),
            elbow_r: turn(self.elbow_l),
            ..self
        }
    }
}

/// A move for every body of some [`BodyPlan`]s (see the [module docs](self)).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Move {
    pub name: String,
    pub plans: Vec<BodyPlan>,
    /// Only for bodies that carry their tail over the back.
    #[serde(default)]
    pub sting: bool,
    /// It comes with left and right exchanged too ([`sides`](Self::sides)).
    #[serde(default)]
    pub both: bool,
    /// When the blow lands, from 0 to 1 (a move without a blow: 0.5).
    pub hit: f32,
    /// Poses in order; it starts and ends as the body stands.
    pub keys: Vec<Key>,
}

/// Clips are baked at this rate.
const FPS: f32 = 30.0;
/// How far an arm rolls about its own length from one sample to the next, at most.
const ROLL: f32 = 0.14;

impl Move {
    pub fn check(&self) -> EngineResult<()> {
        let bad = |why: &str| {
            Err(EngineError::InvalidValue(format!(
                "move {:?}: {why}",
                self.name
            )))
        };
        if self.plans.is_empty() || self.keys.is_empty() {
            return bad("needs a body plan and a key");
        }
        if !(self.hit > 0.0 && self.hit < 1.0) {
            return bad("its hit must lie between 0 and 1");
        }
        let times = self.keys.iter().map(|k| k.at);
        if !times.clone().all(|t| t > 0.0 && t < 1.0) || !times.is_sorted_by(|a, b| a < b) {
            return bad("its keys must rise from above 0 to below 1");
        }
        if !self
            .keys
            .iter()
            .all(|k| k.flat().iter().all(|v| v.is_finite()))
        {
            return bad("a key is not a number");
        }
        Ok(())
    }

    /// Whether `rig` can do it.
    pub fn suits(&self, rig: &LifeRig) -> bool {
        self.plans.contains(&rig.plan) && (!self.sting || rig.sting)
    }

    /// The same move with left and right exchanged.
    pub fn mirrored(&self, name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            keys: self.keys.iter().map(|k| k.mirrored()).collect(),
            ..self.clone()
        }
    }

    /// The move, and its other side if it has one.
    pub fn sides(self) -> Vec<Self> {
        let other = self
            .both
            .then(|| self.mirrored(format!("{} (other side)", self.name)));
        std::iter::once(self).chain(other).collect()
    }

    /// The pose at `t` (0 to 1): a smooth way through the keys that rests at
    /// its extremes and never swings past them.
    fn at(&self, poses: &[(f32, [f32; CHANNELS])], t: f32) -> Key {
        let i = poses
            .windows(2)
            .position(|w| t <= w[1].0)
            .unwrap_or(poses.len() - 2);
        let slope = |k: usize, c: usize| {
            (poses[k + 1].1[c] - poses[k].1[c]) / (poses[k + 1].0 - poses[k].0)
        };
        // The slope through a key: none at a turning point, else the
        // harmonic mean of both sides (Fritsch and Carlson).
        let through = |k: usize, c: usize| {
            if k == 0 || k + 1 == poses.len() {
                return 0.0;
            }
            let (a, b) = (slope(k - 1, c), slope(k, c));
            if a * b <= 0.0 {
                0.0
            } else {
                2.0 * a * b / (a + b)
            }
        };
        let ((t0, a), (t1, b)) = (&poses[i], &poses[i + 1]);
        let w = t1 - t0;
        let u = ((t - t0) / w).clamp(0.0, 1.0);
        let (u2, u3) = (u * u, u * u * u);
        let mut out = [0.0; CHANNELS];
        for (c, o) in out.iter_mut().enumerate() {
            *o = (2.0 * u3 - 3.0 * u2 + 1.0) * a[c]
                + (u3 - 2.0 * u2 + u) * w * through(i, c)
                + (3.0 * u2 - 2.0 * u3) * b[c]
                + (u3 - u2) * w * through(i + 1, c);
        }
        Key::of(t, &out)
    }

    /// The move as a clip of `model`, `seconds` long, from and back to how it
    /// stands at the start of its clip `stand`.
    pub fn bake(
        &self,
        model: &AnimatedModel,
        rig: &LifeRig,
        stand: &str,
        seconds: f32,
    ) -> EngineResult<AnimationClip> {
        self.check()?;
        let mut poses = vec![(0.0, [0.0; CHANNELS])];
        poses.extend(self.keys.iter().map(|k| (k.at, k.flat())));
        poses.push((1.0, [0.0; CHANNELS]));
        clip_of(
            model,
            rig,
            &self.name,
            stand,
            seconds,
            |t, stands, locals| {
                pose(&model.skeleton, rig, stands, &self.at(&poses, t), locals);
            },
        )
    }
}

/// Samples `posed` (at 0 to 1, over the standing pose) into a clip.
fn clip_of(
    model: &AnimatedModel,
    rig: &LifeRig,
    name: &str,
    stand: &str,
    seconds: f32,
    mut posed: impl FnMut(f32, &[Mat4], &mut [(Vec3, Quat, Vec3)]),
) -> EngineResult<AnimationClip> {
    let bad = |why: String| Err(EngineError::InvalidValue(format!("move {name:?}: {why}")));
    let Some(clip) = model.clips.iter().position(|c| c.name == stand) else {
        return bad(format!("the model has no clip {stand:?} to start from"));
    };
    if rig.joints != model.skeleton.joint_names.len() {
        return bad("the body was read from another model".into());
    }
    if !(seconds.is_finite() && seconds > 0.0) {
        return bad(format!("{seconds} seconds long"));
    }
    let mut rest = Vec::new();
    sample_locals(model, clip, 0.0, &mut rest);
    let mut stands = Vec::new();
    globals_from_locals(&model.skeleton, &rest, &mut stands);
    let frames = ((seconds * FPS).ceil() as usize).max(2);
    let times: Shared<f32> = (0..=frames)
        .map(|i| seconds * i as f32 / frames as f32)
        .collect::<Vec<_>>()
        .into();
    let mut turns: Vec<Vec<Quat>> = vec![Vec::with_capacity(frames + 1); rest.len()];
    let (mut moved, mut stretched) = (Vec::new(), Vec::new());
    for i in 0..=frames {
        let mut locals = rest.clone();
        posed(i as f32 / frames as f32, &stands, &mut locals);
        moved.push(locals[rig.body].0);
        stretched.push(locals[rig.body].2);
        for (track, l) in turns.iter_mut().zip(&locals) {
            // One side of the sphere all through.
            let q = match track.last() {
                Some(last) if last.dot(l.1) < 0.0 => -l.1,
                _ => l.1,
            };
            track.push(q);
        }
    }
    let track = |values: Vec<Vec3>| Vec3Track {
        times: times.clone(),
        values: values.into(),
    };
    let mut channels: Vec<JointChannels> = turns
        .into_iter()
        .zip(&rest)
        .map(|(values, stands)| JointChannels {
            translation: Some(Vec3Track {
                times: vec![0.0].into(),
                values: vec![stands.0].into(),
            }),
            rotation: Some(QuatTrack {
                times: times.clone(),
                values: values.into(),
            }),
            scale: None,
        })
        .collect();
    channels[rig.body].translation = Some(track(moved));
    if rig.plan == BodyPlan::Blob {
        channels[rig.body].scale = Some(track(stretched));
    }
    Ok(AnimationClip {
        name: name.to_owned(),
        duration: seconds,
        channels: channels.into(),
    })
}

/// Where an arm of a [`Posture`] points (in the body's own space).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmPosture {
    pub upper: Vec3,
    pub lower: Vec3,
    /// Where the weapon in the hand points; `None` keeps it as the forearm
    /// carries it. A shield always lies as the forearm carries it.
    pub held: Option<Vec3>,
}

impl Default for ArmPosture {
    fn default() -> Self {
        Self {
            upper: Vec3::NEG_Y,
            lower: Vec3::NEG_Y,
            held: None,
        }
    }
}

/// One moment of a two-legged body, as a filmed clip gives it, for a body of
/// quite another build (see [`lend`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Posture {
    /// How much of it shows (0 the creature's own stand, 1 all of it).
    pub weight: f32,
    /// The hips moved from where they stood, in leg lengths.
    pub shift: Vec3,
    pub hips: Quat,
    pub chest: Quat,
    pub neck: Quat,
    pub head: Quat,
    /// Left and right arm.
    pub arms: [ArmPosture; 2],
    /// Left and right foot.
    pub feet: [FootPosture; 2],
}

/// Where an actor's foot is ([`Posture`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FootPosture {
    /// Moved over the ground from where it stood, in leg lengths; its height
    /// is `clear`.
    pub moved: Vec3,
    /// Turned from how it stood.
    pub turned: Quat,
    /// How far the lowest point of its sole is off the ground, in leg lengths:
    /// 0 for a foot that stands, on its heel or on its toes.
    pub clear: f32,
}

impl Posture {
    /// The same moment with left and right exchanged.
    pub fn mirrored(self) -> Self {
        let turn = |q: Quat| Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
        let way = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
        let arm = |a: ArmPosture| ArmPosture {
            upper: way(a.upper),
            lower: way(a.lower),
            held: a.held.map(way),
        };
        let foot = |f: FootPosture| FootPosture {
            moved: way(f.moved),
            turned: turn(f.turned),
            clear: f.clear,
        };
        Self {
            weight: self.weight,
            shift: way(self.shift),
            hips: turn(self.hips),
            chest: turn(self.chest),
            neck: turn(self.neck),
            head: turn(self.head),
            arms: [arm(self.arms[1]), arm(self.arms[0])],
            feet: [foot(self.feet[1]), foot(self.feet[0])],
        }
    }
}

/// Lends a two-legged creature a filmed move: `posture` (asked at 0 to 1)
/// says what the actor does, and its trunk, arms and weapon do the same while
/// its feet step as far as its own legs go. The clip starts and ends as the
/// creature stands in its clip `stand`.
pub fn lend(
    model: &AnimatedModel,
    rig: &LifeRig,
    name: &str,
    stand: &str,
    seconds: f32,
    posture: impl Fn(f32) -> Posture,
) -> EngineResult<AnimationClip> {
    if rig.plan != BodyPlan::Biped {
        return Err(EngineError::InvalidValue(format!(
            "move {name:?}: only a body on two legs can be lent a filmed move, this is a {:?}",
            rig.plan
        )));
    }
    let mut before = Before::default();
    if posture(0.0).weight > 0.0 {
        // It shows from its first moment, so it goes round: its first moment
        // follows its last.
        clip_of(model, rig, name, stand, seconds, |t, stands, locals| {
            act(
                &model.skeleton,
                rig,
                stands,
                &posture(t),
                &mut before,
                locals,
            );
        })?;
    }
    clip_of(model, rig, name, stand, seconds, |t, stands, locals| {
        act(
            &model.skeleton,
            rig,
            stands,
            &posture(t),
            &mut before,
            locals,
        );
    })
}

/// How every joint was turned a moment before (by joint, from its stand). An
/// arm that points straight away from where it hangs could get there about any
/// axis: it goes on from where it was, or it would flip between two moments.
#[derive(Default)]
struct Before(Vec<Option<Quat>>);

impl Before {
    /// The turn of joint `j` that points its bone (`from`, as it stands) to
    /// `to`: carried along with the joint above it, but rolled about its own
    /// length no faster than an arm rolls.
    fn aimed(&self, j: usize, above: Quat, from: Vec3, to: Vec3) -> Quat {
        let from = from.normalize_or(Vec3::Y);
        let to = to.normalize_or(Vec3::Y);
        let pointed = |turn: Quat| Quat::from_rotation_arc((turn * from).normalize(), to) * turn;
        let want = pointed(above);
        let Some(was) = self.0.get(j).copied().flatten() else {
            return want;
        };
        let on = pointed(was);
        let apart = want * on.inverse();
        let roll = 2.0 * Vec3::new(apart.x, apart.y, apart.z).dot(to).atan2(apart.w);
        let roll = crate::angle::wrap_rad(roll);
        Quat::from_axis_angle(to, (roll * 0.2).clamp(-ROLL, ROLL)) * on
    }

    /// Share `weight` of `turn` of joint `j`. A turn that has grown past half
    /// a circle goes back the way it came.
    fn share(&mut self, j: usize, turn: Quat, weight: f32) -> Quat {
        if self.0.len() <= j {
            self.0.resize(j + 1, None);
        }
        let turn = match self.0[j] {
            Some(was) if was.dot(turn) < 0.0 => -turn,
            None if turn.w < 0.0 => -turn,
            _ => turn,
        };
        self.0[j] = Some(turn);
        let axis = Vec3::new(turn.x, turn.y, turn.z);
        let angle = 2.0 * axis.length().atan2(turn.w);
        Quat::from_axis_angle(axis.normalize_or(Vec3::Y), angle * weight)
    }
}

/// Poses a standing two-legged body as `p` says.
fn act(
    sk: &crate::anim::Skeleton,
    rig: &LifeRig,
    stands: &[Mat4],
    p: &Posture,
    before: &mut Before,
    locals: &mut [(Vec3, Quat, Vec3)],
) {
    let at = |j: usize| stands[j].w_axis.truncate();
    let mut turns: Vec<Option<Quat>> = vec![None; locals.len()];
    turns[rig.body] = Some(p.hips);
    // A body that is hunched as it stands (a gnoll) has done some of the
    // actor's leaning already.
    let forward = |v: Vec3| v.z.atan2(v.y).max(0.0);
    let own = (rig.neck.first()).map_or(0.0, |&n| forward(at(n) - at(rig.body)));
    let chest = Quat::from_rotation_x(-own.min(forward(p.chest * Vec3::Y))) * p.chest;
    let n = rig.spine.len() as f32;
    for (i, &j) in rig.spine.iter().enumerate() {
        turns[j] = Some(p.hips.slerp(chest, (i + 1) as f32 / n));
    }
    if let Some((&head, neck)) = rig.neck.split_last() {
        neck.iter().for_each(|&j| turns[j] = Some(p.neck));
        turns[head] = Some(p.head);
    }
    for arm in &rig.arms {
        let to = &p.arms[usize::from(!arm.left)];
        let Some(lower) = arm.lower else { continue };
        let upper = before.aimed(arm.upper, chest, at(lower) - at(arm.upper), to.upper);
        turns[arm.upper] = Some(upper);
        let Some(hand) = arm.hand else { continue };
        let forearm = before.aimed(lower, upper, at(hand) - at(lower), to.lower);
        turns[lower] = Some(forearm);
        turns[hand] = Some(match (arm.held, to.held) {
            (Some((held, tip)), Some(to)) if arm.points => before.aimed(
                hand,
                forearm,
                stands[held].transform_point3(tip) - at(hand),
                to,
            ),
            _ => forearm,
        });
    }
    let mut globals: Vec<Mat4> = Vec::with_capacity(locals.len());
    let mut facing: Vec<Quat> = Vec::with_capacity(locals.len());
    for j in 0..locals.len() {
        let (parent, turned) = match sk.parents[j] {
            Some(p) => (globals[p], facing[p]),
            None => (
                sk.root_transforms.get(j).copied().unwrap_or(Mat4::IDENTITY),
                crate::anim_life_rig::root_turn(sk, j),
            ),
        };
        let l = &mut locals[j];
        if let Some(turn) = turns[j] {
            let turn = before.share(j, turn, p.weight);
            let stood = crate::anim::rotation_of(stands[j]);
            l.1 = (turned.inverse() * turn * stood).normalize();
        }
        if j == rig.body {
            l.0 += parent
                .inverse()
                .transform_vector3(p.shift * (rig.leg * p.weight));
        }
        globals.push(parent * Mat4::from_scale_rotation_translation(l.2, l.1, l.0));
        facing.push((turned * l.1).normalize());
    }
    step(sk, rig, stands, p, locals, &mut globals);
}

/// Puts the feet of a posed body where the actor's are. Its feet are not the
/// actor's: what counts is how far the sole is off the ground, and where the
/// legs are too short for that, the body goes down until they reach.
fn step(
    sk: &crate::anim::Skeleton,
    rig: &LifeRig,
    stands: &[Mat4],
    p: &Posture,
    locals: &mut [(Vec3, Quat, Vec3)],
    globals: &mut [Mat4],
) {
    let soles = |l: &Limb| l.sole.map(|s| stands[l.end].transform_point3(s).y);
    let floor = (rig.legs.iter().flat_map(soles)).fold(f32::MAX, f32::min);
    let feet: Vec<(Vec3, Quat)> = (rig.legs.iter())
        .map(|limb| {
            let f = p.feet[usize::from(limb.stands.x <= 0.0)];
            let stood = stands[limb.end];
            let at = stood.transform_point3(limb.tip);
            let own = crate::anim::rotation_of(stood);
            let under = |s: Vec3| (f.turned * stood.transform_vector3(s - limb.tip)).y;
            let low = under(limb.sole[0]).min(under(limb.sole[1]));
            let to = (at + f.moved * rig.leg).with_y(floor + f.clear * rig.leg - low);
            let facing = Quat::IDENTITY.slerp(f.turned, p.weight) * own;
            (at.lerp(to, p.weight), facing)
        })
        .collect();
    let short = |(limb, &(to, _)): (&Limb, &(Vec3, Quat))| {
        let at = |j: usize| globals[j].w_axis.truncate();
        let (hip, knee) = (at(limb.upper), at(limb.lower));
        let foot = globals[limb.end].transform_point3(limb.tip);
        let long = (hip.distance(knee) + knee.distance(foot)) * 0.98;
        let beside = hip.with_y(0.0).distance(to.with_y(0.0)).min(long * 0.9);
        hip.y - to.y - (long * long - beside * beside).sqrt()
    };
    let down = (rig.legs.iter().zip(&feet)).map(short).fold(0.0, f32::max) * p.weight;
    if down > 0.0 {
        let above = sk.parents[rig.body].map_or_else(
            || {
                let root = sk.root_transforms.get(rig.body);
                root.copied().unwrap_or(Mat4::IDENTITY)
            },
            |p| globals[p],
        );
        locals[rig.body].0 += above.inverse().transform_vector3(Vec3::NEG_Y * down);
        crate::anim::refresh_below(sk, locals, globals, rig.body);
    }
    for (limb, (to, facing)) in rig.legs.iter().zip(feet) {
        hold(sk, limb, to, facing, locals, globals);
    }
}

fn turn_of(deg: [f32; 3]) -> Quat {
    let [x, y, z] = deg.map(f32::to_radians);
    Quat::from_euler(EulerRot::YXZ, y, x, z)
}

/// Poses a standing body by one key.
fn pose(
    sk: &crate::anim::Skeleton,
    rig: &LifeRig,
    stands: &[Mat4],
    key: &Key,
    locals: &mut [(Vec3, Quat, Vec3)],
) {
    let unit = rig.measure;
    let mut turns = vec![Quat::IDENTITY; locals.len()];
    // A serpent lies on its tail: what turns it bends its back.
    let (whole, back) = if rig.plan == BodyPlan::Serpent {
        let [a, b] = [key.turn, key.spine];
        (
            Quat::IDENTITY,
            turn_of([a[0] + b[0], a[1] + b[1], a[2] + b[2]]),
        )
    } else {
        (turn_of(key.turn), turn_of(key.spine))
    };
    turns[rig.body] = whole;
    share_turn(&rig.spine, back, &mut turns);
    share_turn(&rig.neck, turn_of(key.neck), &mut turns);
    share_turn(&rig.tail, turn_of(key.tail), &mut turns);
    if let Some(jaw) = rig.jaw {
        turns[jaw] = turn_of([key.jaw, 0.0, 0.0]);
    }
    for arm in &rig.arms {
        let (shoulder, elbow) = if arm.left {
            (key.arm_l, key.elbow_l)
        } else {
            (key.arm_r, key.elbow_r)
        };
        turns[arm.upper] = turn_of(shoulder);
        if let Some(lower) = arm.lower {
            turns[lower] = turn_of(elbow);
        }
    }
    for wing in &rig.wings {
        let up = if wing.left { key.wings } else { -key.wings };
        turns[wing.upper] = turn_of([0.0, 0.0, up]);
    }

    // Down the skeleton: each turn is the body's own frame at that joint.
    let mut globals: Vec<Mat4> = Vec::with_capacity(locals.len());
    let mut facing: Vec<Quat> = Vec::with_capacity(locals.len());
    for j in 0..locals.len() {
        let (parent, turned) = match sk.parents[j] {
            Some(p) => (globals[p], facing[p]),
            None => (
                sk.root_transforms.get(j).copied().unwrap_or(Mat4::IDENTITY),
                crate::anim_life_rig::root_turn(sk, j),
            ),
        };
        let l = &mut locals[j];
        l.1 = (turned.inverse() * turns[j] * turned * l.1).normalize();
        if j == rig.body {
            l.0 += parent
                .inverse()
                .transform_vector3(Vec3::from(key.shift) * unit);
            if rig.plan == BodyPlan::Blob {
                l.2 *= Vec3::ONE + Vec3::from(key.stretch);
            }
        }
        globals.push(parent * Mat4::from_scale_rotation_translation(l.2, l.1, l.0));
        facing.push((turned * l.1).normalize());
    }
    feet(sk, rig, stands, key, locals, &mut globals);
}

/// Puts every foot where the key wants it.
fn feet(
    sk: &crate::anim::Skeleton,
    rig: &LifeRig,
    stands: &[Mat4],
    key: &Key,
    locals: &mut [(Vec3, Quat, Vec3)],
    globals: &mut [Mat4],
) {
    let mut legs: Vec<&Limb> = rig.legs.iter().collect();
    legs.sort_by(|a, b| b.stands.z.total_cmp(&a.stands.z));
    let n = legs.len();
    for (i, leg) in legs.into_iter().enumerate() {
        let left = leg.stands.x > 0.0;
        let pick = |l: [f32; 3], r: [f32; 3]| Vec3::from(if left { l } else { r });
        let fore = pick(key.fore_l, key.fore_r);
        let hind = pick(key.hind_l, key.hind_r);
        let off = match (i, n) {
            (_, 2) => hind,
            (0 | 1, _) => fore,
            (2 | 3, 6..) => fore * 0.5,
            (i, n) if i + 2 >= n => hind,
            _ => Vec3::ZERO,
        } * rig.measure;
        let at = stands[leg.end].transform_point3(leg.tip) + off;
        // A foot in the air hangs.
        let hangs = (off.y / rig.measure * 3.0).clamp(0.0, 1.0) * 0.9;
        let facing = Quat::from_rotation_x(hangs) * crate::anim::rotation_of(stands[leg.end]);
        hold(sk, leg, at, facing, locals, globals);
    }
}
