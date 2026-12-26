//! How a body gets from what it was doing into a new clip. A cross-fade between
//! two moving poses can turn a joint the short way in one frame and the other
//! way round in the next, and a bite that follows a cast 0.08 s later throws a
//! whole body about. So the old clip is left at once, and what the body showed
//! beyond the new clip (where every joint was and how fast it went) dies away on
//! top of it, over as long as a body needs for that much.
use crate::anim::{
    rotation_of, sample_quat, sample_vec3, AnimatedModel, JointChannels, Leg, QuatTrack, Skeleton,
    Vec3Track,
};
use crate::error::{EngineError, EngineResult};
use crate::shared::Shared;
use glam::{Mat4, Quat, Vec3, Vec4};

pub(crate) type Locals = Vec<(Vec3, Quat, Vec3)>;

/// Seconds between the two moments a joint's speed is taken from.
pub(crate) const AHEAD: f32 = 1.0 / 60.0;
/// Seconds in which the swing a joint had runs out. This and the times below
/// are a man's; a bigger body takes longer ([`crate::jitter::slower`]).
const SWING_S: f32 = 0.2;
/// The fastest swing that is carried over (radians a second).
const SWING: f32 = 14.0;
/// A limb that must turn by one radian takes this long at least.
const RADIAN_S: f32 = 0.18;
/// A body that is a metre from where the new clip has it takes this long at
/// least, about as long as it would fall; from higher up it comes down under
/// its wings, so many seconds a metre.
const METRE_S: f32 = 0.54;
const GLIDE_S: f32 = 0.4;

/// A joint this far (radians) from where the new clip has it, or farther, gives
/// way to the clip's own swing in full; one that is right already not at all.
const APART: f32 = 0.35;
/// It gives way by about this much (radians) at the most.
const GIVES: f32 = 1.8;

/// How far a knee folds (radians), unless the clip or the pose shown has it
/// folded farther.
const FOLD: f32 = 2.6;

/// What a joint showed beyond the new clip.
#[derive(Clone, Copy, Debug)]
struct Off {
    moved: Vec3,
    turned: Vec3,
    scaled: Vec3,
    moving: Vec3,
    turning: Vec3,
    /// The way from where the new clip began to where the body had the joint,
    /// as long as [`Off::gone`] counts.
    toward: Vec3,
    /// How far the clip has turned the joint that way until the last tick, and
    /// how it stood then. Followed from tick to tick, a wide blow is known to
    /// go on past half a turn, where a turn from the start changes sides.
    went: f32,
    stood: Quat,
}

impl Off {
    fn went(&self, clip: Quat) -> f32 {
        self.went + turn_vector(clip * self.stood.inverse(), Quat::IDENTITY).dot(self.toward)
    }

    /// How far the clip itself has turned the joint since it began, towards
    /// where the body had it: what is left of the old pose gives way by that
    /// much. Laid on top of the clip whole, a shoulder that swings back in the
    /// walk and in the run would swing twice as far as in either, and tear the
    /// skin at the flank.
    fn gone(&self, clip: Quat) -> Vec3 {
        if self.toward == Vec3::ZERO {
            return Vec3::ZERO;
        }
        self.toward * (GIVES * (self.went(clip) / GIVES).tanh())
    }
}

/// A knee, which turns one way and only so far. What is left of one pose over
/// another turns thigh and shin on their own: laid over a leg that the new clip
/// has just folded, it would fold it through the thigh, and over one just
/// stretched, bend it backwards.
#[derive(Clone, Copy, Debug)]
struct Knee {
    calf: usize,
    /// In the space the calf turns in: its axis, and the way the thigh points.
    hinge: Vec3,
    thigh: Vec3,
    /// The way the shin points, in the calf's own space.
    shin: Vec3,
    /// The least and the most it is bent.
    least: f32,
    most: f32,
}

impl Knee {
    fn of(sk: &Skeleton, stands: &[Mat4], leg: &Leg) -> Option<Self> {
        let turned = rotation_of(stands[sk.parents[leg.calf]?]).inverse();
        let at = |j: usize| stands[j].w_axis.truncate();
        let thigh = turned * (at(leg.calf) - at(leg.thigh));
        let shin = stands[leg.foot].transform_point3(leg.tip) - at(leg.calf);
        let hinge = turned * rotation_of(stands[leg.thigh]) * leg.hinge;
        Some(Self {
            calf: leg.calf,
            hinge: (hinge.reject_from(thigh.try_normalize()?)).try_normalize()?,
            thigh,
            shin: rotation_of(stands[leg.calf]).inverse() * shin,
            least: 0.0,
            most: FOLD,
        })
    }

    /// How far it is bent with the calf turned like this, below zero for a
    /// bend to the wrong side.
    fn bent(&self, calf: Quat) -> f32 {
        let shin = calf * self.shin;
        let across = self.thigh.cross(shin).dot(self.hinge);
        across.atan2(self.thigh.dot(shin))
    }

    /// `off`, to be laid over the calf's turn in the clip, without what would
    /// take the knee farther than it goes.
    fn held(&self, calf: Quat, off: Vec3) -> Vec3 {
        let clip = self.bent(calf);
        let asked = clip + off.dot(self.hinge);
        let goes = asked.clamp(self.least.min(clip), self.most.max(clip));
        // Folded right up, a leg lies near both sides at once, and which it is
        // on says nothing.
        let known = 1.0 - crate::ease::smoothstep(FOLD, std::f32::consts::PI, clip.abs());
        off + self.hinge * ((goes - asked) * known)
    }
}

#[derive(Clone, Debug)]
enum What {
    /// The pose shown, and the one it was about to show, until the new clip
    /// and what is mixed with it are known (the next tick).
    Shown(Locals, Locals),
    Off(Vec<Off>, Vec<Knee>),
}

#[derive(Clone, Debug)]
pub(crate) struct Change {
    what: What,
    elapsed: f32,
    seconds: f32,
    /// [`SWING_S`] for this body.
    swing_s: f32,
}

/// A turn as axis times angle, on the side `like` is on.
fn turn_vector(q: Quat, like: Quat) -> Vec3 {
    let q = if q.dot(like) < 0.0 { -q } else { q };
    let axis = Vec3::new(q.x, q.y, q.z);
    let long = axis.length();
    if long < 1e-7 {
        return Vec3::ZERO;
    }
    axis * (2.0 * long.atan2(q.w) / long)
}

impl Change {
    /// From the pose `shown`, on its way to `next` [`AHEAD`] later.
    pub fn new(shown: Locals, next: Locals, seconds: f32) -> Self {
        Self {
            what: What::Shown(shown, next),
            elapsed: 0.0,
            seconds,
            swing_s: SWING_S,
        }
    }

    pub fn is_new(&self) -> bool {
        matches!(self.what, What::Shown(..))
    }

    /// The new clip is `now` and will be `next`; the body stands on `legs` and
    /// is drawn at `scale`.
    pub fn meet(&mut self, sk: &Skeleton, legs: &[Leg], scale: f32, now: &Locals, next: &Locals) {
        let What::Shown(shown, went) = &self.what else {
            return;
        };
        let mut offs: Vec<Off> = (0..now.len())
            .map(|j| {
                let at = shown[j].1 * now[j].1.inverse();
                let at = if at.w < 0.0 { -at } else { at };
                let turned = turn_vector(at, at);
                let then = turn_vector(went[j].1 * next[j].1.inverse(), at);
                let moved = shown[j].0 - now[j].0;
                let apart = crate::ease::smoothstep(0.0, APART, turned.length());
                let toward = turned.normalize_or_zero() * apart.sqrt();
                // Where the old pose gives way, the clip's own speed is missing.
                let clip = turn_vector(next[j].1 * now[j].1.inverse(), Quat::IDENTITY);
                Off {
                    moved,
                    turned,
                    scaled: shown[j].2 - now[j].2,
                    moving: (went[j].0 - next[j].0 - moved) / AHEAD,
                    turning: (then - turned + toward * clip.dot(toward)) / AHEAD,
                    toward,
                    went: 0.0,
                    stood: now[j].1,
                }
            })
            .collect();
        let mut stands = Vec::new();
        crate::anim::globals_from_locals(sk, now, &mut stands);
        let joints: Vec<Vec3> = stands.iter().map(|g| g.w_axis.truncate()).collect();
        let slower = crate::jitter::slower(crate::jitter::extent(&joints) * scale);
        let swing = SWING / slower;
        // How far, and how fast, everything down to a joint turns: the tip of
        // a tail goes with every joint before it.
        let mut chain = vec![(0.0f32, 0.0f32); offs.len()];
        // Metres to a joint's own unit, and the most any joint has to go.
        let mut unit = vec![1.0f32; offs.len()];
        let mut away = 0.0f32;
        for (j, off) in offs.iter_mut().enumerate() {
            let (far, fast) = sk.parents[j].map_or((0.0, 0.0), |p| chain[p]);
            let above = sk.parents[j].map_or_else(
                || {
                    sk.root_transforms
                        .get(j)
                        .map_or(1.0, |m| m.x_axis.truncate().length())
                },
                |p| unit[p],
            );
            unit[j] = above * now[j].2.x.abs();
            away = away.max(above * off.moved.length());
            let fast = fast + off.turning.length();
            off.turning *= swing / fast.max(swing);
            chain[j] = (far + off.turned.length(), fast);
        }
        let most = chain.into_iter().fold(0.0, |m: f32, c| m.max(c.0));
        let needs = most.min(std::f32::consts::TAU).sqrt() * RADIAN_S * slower;
        away *= scale;
        let comes = (away.sqrt() * METRE_S).max(away * GLIDE_S);
        self.seconds = self.seconds.max(needs).max(comes);
        self.swing_s = SWING_S * slower;
        let knees = legs.iter().filter_map(|leg| {
            let knee = Knee::of(sk, &stands, leg)?;
            let shown = knee.bent(now[knee.calf].1) + offs[knee.calf].turned.dot(knee.hinge);
            Some(Knee {
                least: knee.least.min(shown),
                most: knee.most.max(shown),
                ..knee
            })
        });
        let knees = knees.collect();
        self.what = What::Off(offs, knees);
    }

    /// The new clip as it stands before the next [`Change::tick`].
    pub fn follow(&mut self, now: &Locals) {
        let What::Off(offs, _) = &mut self.what else {
            return;
        };
        for (off, l) in offs.iter_mut().zip(now) {
            if off.toward != Vec3::ZERO {
                off.went = off.went(l.1);
                off.stood = l.1;
            }
        }
    }

    /// Goes on; false once the body does the new clip and nothing else.
    pub fn tick(&mut self, dt: f32) -> bool {
        self.elapsed += dt;
        self.elapsed < self.seconds.max(self.swing_s)
    }

    /// Lays what is left, `ahead` seconds from now, over the new clip.
    pub fn show(&self, ahead: f32, locals: &mut Locals) {
        let (offs, knees) = match &self.what {
            What::Shown(now, next) => {
                locals.clone_from(if ahead > 0.0 { next } else { now });
                return;
            }
            What::Off(offs, knees) => (offs, knees),
        };
        let t = self.elapsed + ahead;
        let u = (t / self.seconds.max(1e-6)).min(1.0);
        let left = 1.0 - u * u * u * (10.0 - u * (15.0 - 6.0 * u));
        let u = (t / self.swing_s).min(1.0);
        let swing = self.swing_s * u * (1.0 - u * u * (6.0 - u * (8.0 - 3.0 * u)));
        for (j, (l, off)) in locals.iter_mut().zip(offs).enumerate() {
            l.0 += off.moved * left + off.moving * swing;
            let mut turn = (off.turned - off.gone(l.1)) * left + off.turning * swing;
            if let Some(knee) = knees.iter().find(|k| k.calf == j) {
                turn = knee.held(l.1, turn);
            }
            l.1 = (Quat::from_scaled_axis(turn) * l.1).normalize();
            l.2 += off.scaled * left;
        }
    }
}

/// Seconds over which a loop is led back to its first moment, and the most of
/// the clip that may take.
const CLOSE_S: f32 = 0.25;
const CLOSE_SHARE: f32 = 0.4;
/// Keys a second of a smoothed clip, and how wide it is smoothed (seconds).
const KEYS_S: f32 = 30.0;
const SOFT_S: f32 = 0.022;
/// The moments a smoothed key is made of (in [`SOFT_S`]) and their weights.
const TAPS: [(f32, f32); 7] = [
    (-2.1, 0.11),
    (-1.4, 0.375),
    (-0.7, 0.783),
    (0.0, 1.0),
    (0.7, 0.783),
    (1.4, 0.375),
    (2.1, 0.11),
];

/// A clip's values at any moment, led back to where they began if it goes round.
struct Course<'a, T, D> {
    at: &'a dyn Fn(f32) -> T,
    seconds: f32,
    looping: bool,
    gap: D,
    /// Lays a share of the gap over a value.
    on: &'a dyn Fn(&D, f32, T) -> T,
}

impl<T: Copy, D> Course<'_, T, D> {
    fn value(&self, t: f32) -> T {
        if !self.looping {
            return (self.at)(t);
        }
        let t = t.rem_euclid(self.seconds);
        let over = CLOSE_S.min(self.seconds * CLOSE_SHARE);
        let u = crate::ease::smoothstep(self.seconds - over, self.seconds, t);
        (self.on)(&self.gap, u, (self.at)(t))
    }

    /// New keys for the whole clip: each the mean of the moments round it.
    fn keys(
        &self,
        mean: impl Fn(&mut dyn Iterator<Item = (T, f32)>) -> T,
    ) -> (Shared<f32>, Shared<T>) {
        let n = ((self.seconds * KEYS_S).ceil() as usize).max(2);
        let (times, values): (Vec<f32>, Vec<T>) = (0..=n)
            .map(|i| {
                let t = self.seconds * i as f32 / n as f32;
                // A clip that plays once begins and ends just where it did.
                let room = if self.looping {
                    f32::MAX
                } else {
                    t.min(self.seconds - t)
                };
                let soft = SOFT_S.min(room / TAPS[6].0);
                let mut near = TAPS.iter().map(|&(x, w)| (self.value(t + x * soft), w));
                (t, mean(&mut near))
            })
            .unzip();
        (times.into(), values.into())
    }
}

fn smooth_vec3(t: &Vec3Track, seconds: f32, looping: bool) -> Vec3Track {
    if t.values.iter().all(|v| v.abs_diff_eq(t.values[0], 1e-6)) {
        return t.clone();
    }
    let at = |s| sample_vec3(t, s);
    let course = Course {
        at: &at,
        seconds,
        looping,
        gap: at(0.0) - at(seconds),
        on: &|gap: &Vec3, u, v| v + *gap * u,
    };
    let (times, values) = course.keys(|near| {
        let (sum, of) = near.fold((Vec3::ZERO, 0.0), |(s, o), (v, w)| (s + v * w, o + w));
        sum / of
    });
    Vec3Track { times, values }
}

fn smooth_quat(t: &QuatTrack, seconds: f32, looping: bool) -> QuatTrack {
    if t.values
        .iter()
        .all(|v| v.dot(t.values[0]).abs() > 1.0 - 1e-7)
    {
        return t.clone();
    }
    let at = |s| sample_quat(t, s);
    let gap = at(0.0) * at(seconds).inverse();
    let course = Course {
        at: &at,
        seconds,
        looping,
        gap: turn_vector(gap, Quat::IDENTITY),
        on: &|gap: &Vec3, u, v| (Quat::from_scaled_axis(*gap * u) * v).normalize(),
    };
    let (times, mut values) = course.keys(|near| {
        let mut sum = Vec4::ZERO;
        for (q, w) in near {
            let q = Vec4::from(q) * w;
            sum += if sum.dot(q) < 0.0 { -q } else { q };
        }
        Quat::from_vec4(sum).normalize()
    });
    let mut last = values[0];
    for q in values.iter_mut() {
        if last.dot(*q) < 0.0 {
            *q = -*q;
        }
        last = *q;
    }
    QuatTrack { times, values }
}

impl AnimatedModel {
    /// Takes the jerks out of the clip `name`: corners between two of its keys
    /// are rounded (over about a fiftieth of a second, so a blow keeps its
    /// snap), and with `looping` it goes round without a jump, led over its
    /// last quarter of a second to where it begins. For clips whose joints
    /// start and stop from one key to the next, as those of baked leg IK do,
    /// and for loops that end a frame early. Do it once, on the loading thread.
    pub fn smooth_clip(&mut self, name: &str, looping: bool) -> EngineResult<()> {
        let Some(clip) = self.clips.iter_mut().find(|c| c.name == name) else {
            return Err(EngineError::Model(format!(
                "unknown animation clip {name:?}"
            )));
        };
        let seconds = clip.duration;
        if seconds <= 0.0 {
            return Ok(());
        }
        let vec3 = |t: &Option<Vec3Track>| {
            let t = t.as_ref().filter(|t| !t.times.is_empty())?;
            Some(smooth_vec3(t, seconds, looping))
        };
        let channels: Vec<JointChannels> = (clip.channels.iter())
            .map(|c| JointChannels {
                translation: vec3(&c.translation),
                rotation: (c.rotation.as_ref())
                    .filter(|t| !t.times.is_empty())
                    .map(|t| smooth_quat(t, seconds, looping)),
                scale: vec3(&c.scale),
            })
            .collect();
        clip.channels = channels.into();
        Ok(())
    }

    /// [`AnimatedModel::smooth_clip`] for all the clips a body uses: those
    /// that go `round` (a walk, a stand, a way of lying) and those it plays
    /// `once` (getting up, a bite). A name may come twice; round wins.
    pub fn smooth_clips<'a>(
        &mut self,
        round: impl IntoIterator<Item = &'a String>,
        once: impl IntoIterator<Item = &'a String>,
    ) -> EngineResult<()> {
        let mut clips: std::collections::BTreeMap<&String, bool> =
            once.into_iter().map(|c| (c, false)).collect();
        clips.extend(round.into_iter().map(|c| (c, true)));
        for (clip, looping) in clips {
            self.smooth_clip(clip, looping)?;
        }
        Ok(())
    }
}
