//! Find bodies that jump or shake: what an eye calls rubberbanding.
//!
//! A body may start, stop, turn and strike as fast as it likes. What it may
//! not do is move far in one frame and hardly in the frames on both sides of
//! it (a **jump**), or go back and forth several times a second (a
//! **shake**). Both are measured for its place and its heading, and jumps for
//! every joint of its pose as well, in the body's own frame, so that a report
//! says whether the game moves the body wrongly or its animation does.
//!
//! - **In a running app, no code:** `ENGINE_JITTER=1` (or a radius in metres,
//!   `all` for everything) prints each find as it happens, and a verify run
//!   fails with them.
//! - **In a test, without a window:** a [`JitterCheck`] looks at the world
//!   after each step, or a [`Track`] follows a place that a rule gives:
//!
//! ```
//! use engine::jitter::Track;
//! use engine::glam::Vec3;
//!
//! let mut track = Track::new(2.0); // a body of 2 m
//! for i in 0..60 {
//!     // It walks, and is set back half a metre in frame 30.
//!     let back = if i >= 30 { 0.5 } else { 0.0 };
//!     track.step(Vec3::new(0.0, 0.0, i as f32 / 30.0 - back), 0.0, 1.0 / 60.0);
//! }
//! assert_eq!(track.finds().len(), 1);
//! ```
use crate::fast_map::HashMap;
use crate::world::{EntityId, World};
use glam::{Mat4, Vec3};
use std::collections::VecDeque;
use std::fmt;

/// How hard a joint may be thrown by a blow, over the body's size up to
/// [`MAN_M`] (a big body is thrown no harder than a man), and how hard a body
/// by its legs or wings: metres a second a second. A frame takes that much
/// off the smooth line however short it is.
const JOINT_ACCEL: f32 = 110.0;
const BODY_ACCEL: f32 = 40.0;
/// How big a man is (m). What is bigger moves more slowly for its size.
const MAN_M: f32 = 1.8;
/// What an eye lets pass in one frame, over the body's size.
const JOINT_SLACK: f32 = 0.02;
const BODY_SLACK: f32 = 0.006;
/// The same for a heading: degrees, and degrees a second a second.
const TURN_SLACK_DEG: f32 = 4.0;
const TURN_ACCEL_DEG: f32 = 9000.0;
/// A swing back and forth that counts: over the size, and never less than
/// this many metres; for a heading, degrees.
const SWING: f32 = 0.006;
const LEAST_SWING_M: f32 = 0.01;
const SWING_DEG: f32 = 2.0;
/// So many turns round within a second are a shake: a body that bobs with
/// its steps on a slope makes four.
const TURNS_ROUND: usize = 6;

/// What was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Fault {
    /// Its place jumped in one frame.
    Jump,
    /// Its place goes back and forth.
    Shake,
    /// Its heading jumped in one frame.
    Spin,
    /// Its heading goes back and forth.
    Waver,
    /// A joint of its pose jumped in one frame.
    Snap,
}

/// One fault of one body, the worst of its kind and how often it came.
#[derive(Clone, Debug, PartialEq)]
pub struct Find {
    pub fault: Fault,
    /// Seconds the track was followed when it was worst.
    pub at_s: f32,
    /// Metres, or degrees for [`Fault::Spin`] and [`Fault::Waver`].
    pub size: f32,
    pub times: u32,
    /// The joint that jumped farthest ([`Fault::Snap`]).
    pub joint: Option<usize>,
}

/// The turning points of one number: whether it goes back and forth.
#[derive(Clone, Debug, Default)]
struct Swings {
    /// The farthest it got since it last turned, and which way it goes.
    far: f32,
    up: Option<bool>,
    /// When it turned within the last second, and how far it had come.
    turns: VecDeque<(f32, f32)>,
}

impl Swings {
    /// The mean swing, once it has turned round too often.
    fn step(&mut self, v: f32, least: f32, now_s: f32) -> Option<f32> {
        let come = v - self.far;
        match self.up {
            None if come.abs() < least => {}
            None => (self.up, self.far) = (Some(come > 0.0), v),
            Some(up) if (come > 0.0) == up => self.far = v,
            Some(up) if come.abs() >= least => {
                self.turns.push_back((now_s, come.abs()));
                (self.up, self.far) = (Some(!up), v);
            }
            Some(_) => {}
        }
        while self.turns.front().is_some_and(|t| now_s - t.0 > 1.0) {
            self.turns.pop_front();
        }
        (self.turns.len() >= TURNS_ROUND)
            .then(|| self.turns.iter().map(|t| t.1).sum::<f32>() / self.turns.len() as f32)
    }
}

/// How far the middle one of three steps lies off everything between the
/// other two: 0 for a body that sets off, stops or lands within it.
fn stands_out(steps: [Vec3; 3]) -> f32 {
    let [a, b, c] = steps;
    let along = c - a;
    let share = (b - a).dot(along) / along.length_squared().max(1e-12);
    b.distance(a + along * share.clamp(0.0, 1.0))
}

/// One body, followed from frame to frame.
#[derive(Clone, Debug)]
pub struct Track {
    size_m: f32,
    at_s: f32,
    /// The last places, headings (unwound) and joints, oldest first.
    places: VecDeque<Vec3>,
    yaws: VecDeque<f32>,
    joints: VecDeque<Vec<Vec3>>,
    /// Its three axes and its heading.
    swings: [Swings; 4],
    finds: Vec<Find>,
    /// Faults that go on now: a shake counts once until it is over.
    shaking: [bool; 2],
}

impl Track {
    /// `size_m`: how tall or long the body is.
    pub fn new(size_m: f32) -> Self {
        Self {
            size_m: size_m.max(0.1),
            at_s: 0.0,
            places: VecDeque::new(),
            yaws: VecDeque::new(),
            joints: VecDeque::new(),
            swings: Default::default(),
            finds: vec![],
            shaking: [false; 2],
        }
    }

    /// Its place and heading in the next frame, `dt` seconds on.
    pub fn step(&mut self, place: Vec3, yaw_deg: f32, dt: f32) {
        self.at_s += dt;
        let unwound = self
            .yaws
            .back()
            .map_or(yaw_deg, |&y| y + crate::angle::turn_deg(y, yaw_deg));
        push(&mut self.places, place);
        push(&mut self.yaws, unwound);
        if let [a, b, c, d] = *self.places.make_contiguous() {
            let out = stands_out([b - a, c - b, d - c]);
            if out > BODY_SLACK * self.size_m + LEAST_SWING_M + BODY_ACCEL * dt * dt {
                self.found(Fault::Jump, out, None);
            }
        }
        if let [a, b, c, d] = *self.yaws.make_contiguous() {
            let out = stands_out([b - a, c - b, d - c].map(|v| Vec3::X * v));
            if out > TURN_SLACK_DEG + TURN_ACCEL_DEG * dt * dt {
                self.found(Fault::Spin, out, None);
            }
        }
        let least = (SWING * self.size_m).max(LEAST_SWING_M);
        let mut worst = [None::<f32>; 2];
        for (i, v) in [place.x, place.y, place.z, unwound].into_iter().enumerate() {
            let turns = i == 3;
            let least = if turns { SWING_DEG } else { least };
            let swing = self.swings[i].step(v, least, self.at_s);
            let of = &mut worst[usize::from(turns)];
            if swing > *of {
                *of = swing;
            }
        }
        for (i, fault) in [Fault::Shake, Fault::Waver].into_iter().enumerate() {
            if let Some(size) = worst[i].filter(|_| !self.shaking[i]) {
                self.found(fault, size, None);
            }
            self.shaking[i] = worst[i].is_some();
        }
    }

    /// Its joints in this frame, in the body's own frame. Call it after
    /// [`Self::step`].
    pub fn pose(&mut self, joints: Vec<Vec3>, dt: f32) {
        if self.joints.back().is_some_and(|j| j.len() != joints.len()) {
            self.joints.clear();
        }
        self.joints.push_back(joints);
        if self.joints.len() > 4 {
            self.joints.pop_front();
        }
        let [a, b, c, d] = self.joints.make_contiguous() else {
            return;
        };
        let worst = (0..a.len())
            .map(|i| (i, stands_out([b[i] - a[i], c[i] - b[i], d[i] - c[i]])))
            .max_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((i, out)) = worst {
            let thrown = JOINT_ACCEL * dt * dt * self.size_m.min(MAN_M);
            if out > JOINT_SLACK * self.size_m + thrown {
                self.found(Fault::Snap, out, Some(i));
            }
        }
    }

    fn found(&mut self, fault: Fault, size: f32, joint: Option<usize>) {
        let at_s = self.at_s;
        match self.finds.iter_mut().find(|f| f.fault == fault) {
            Some(f) => {
                f.times += 1;
                if size > f.size {
                    (f.size, f.at_s, f.joint) = (size, at_s, joint);
                }
            }
            None => self.finds.push(Find {
                fault,
                at_s,
                size,
                times: 1,
                joint,
            }),
        }
    }

    pub fn finds(&self) -> &[Find] {
        &self.finds
    }
}

fn push<T>(last: &mut VecDeque<T>, v: T) {
    last.push_back(v);
    if last.len() > 4 {
        last.pop_front();
    }
}

/// Whose movement is followed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Who {
    Body(EntityId),
    /// Crowd and agent: it keeps its track as it changes between a full
    /// character and one of the crowd.
    Agent(u32, u32),
}

#[derive(Debug)]
struct Followed {
    track: Track,
    /// Who it is, and the clip it played when its worst fault came.
    name: String,
    clips: HashMap<Fault, String>,
    joint_names: Vec<String>,
    /// The entity whose pose was looked at last.
    posed: Option<EntityId>,
    seen: u64,
}

/// Follows every moving body of a world: call [`Self::look`] after each step.
#[derive(Debug, Default)]
pub struct JitterCheck {
    radius_m: Option<f32>,
    frame: u64,
    followed: HashMap<Who, Followed>,
    names: HashMap<EntityId, String>,
    gone: Vec<Line>,
}

/// One line of a report.
#[derive(Clone, Debug)]
pub struct Line {
    pub who: String,
    pub find: Find,
    /// The clip it played.
    pub clip: String,
    pub joint: Option<String>,
    pub place: Vec3,
}

impl fmt::Display for Line {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Find {
            fault,
            at_s,
            size,
            times,
            ..
        } = self.find;
        let p = self.place;
        write!(f, "{}: ", self.who)?;
        match fault {
            Fault::Jump => write!(f, "jumps {size:.2} m in one frame")?,
            Fault::Shake => write!(f, "shakes by {size:.3} m")?,
            Fault::Spin => write!(f, "turns {size:.0} degrees in one frame")?,
            Fault::Waver => write!(f, "wavers by {size:.1} degrees")?,
            Fault::Snap => write!(
                f,
                "its {} snaps {size:.2} m in one frame",
                self.joint.as_deref().unwrap_or("pose")
            )?,
        }
        write!(
            f,
            " ({times} times, worst after {at_s:.2} s in clip {:?} at {:.0} {:.0} {:.0})",
            self.clip, p.x, p.y, p.z
        )
    }
}

impl JitterCheck {
    /// Follows what is within `radius_m` of the camera, or everything.
    pub fn new(radius_m: Option<f32>) -> Self {
        Self {
            radius_m,
            ..Default::default()
        }
    }

    /// What `id` is called in the report (its model's clips say little).
    pub fn name(&mut self, id: EntityId, name: impl Into<String>) {
        self.names.insert(id, name.into());
    }

    /// Looks at the world as it stands after a step of `dt` seconds. Returns
    /// what was found for the first time in this one.
    pub fn look(&mut self, world: &World, dt: f32) -> Vec<Line> {
        if dt <= 0.0 {
            return vec![];
        }
        self.frame += 1;
        let eye = world.camera().eye();
        let near = |p: Vec3| self.radius_m.is_none_or(|r| p.distance(eye) < r);
        let mut standing_in = HashMap::default();
        let mut here = vec![];
        for (crowd, c) in world.crowds() {
            for (i, a) in c.agents.iter().enumerate() {
                let Some(a) = a.as_ref().filter(|a| near(a.place.position)) else {
                    continue;
                };
                if let Some(id) = a.near {
                    standing_in.insert(id, ());
                }
                let who = Who::Agent(crowd.0, i as u32);
                here.push((who, a.near, a.place.to_matrix(), c.clip_name(a.clip).into()));
            }
        }
        for (&id, e) in world.animated_entities() {
            let to_world = e.transform();
            if standing_in.contains_key(&id) || !near(to_world.w_axis.truncate()) {
                continue;
            }
            here.push((
                Who::Body(id),
                Some(id),
                to_world,
                e.animator().clip_name().into(),
            ));
        }
        let mut new = vec![];
        for (who, id, to_world, clip) in here {
            new.extend(self.follow(world, who, id, to_world, clip, dt));
        }
        let (frame, gone) = (self.frame, &mut self.gone);
        self.followed.retain(|_, f| {
            let stays = f.seen == frame;
            if !stays {
                gone.extend(f.lines());
            }
            stays
        });
        new
    }

    fn follow(
        &mut self,
        world: &World,
        who: Who,
        id: Option<EntityId>,
        to_world: Mat4,
        clip: String,
        dt: f32,
    ) -> Vec<Line> {
        let posed = id.and_then(|id| Some((id, world.animated_entity(id).ok()?.animator())));
        let (scale, turn, place) = to_world.to_scale_rotation_translation();
        let joints: Option<Vec<Vec3>> = posed.map(|(_, a)| {
            let of = |g: &Mat4| turn * (scale * g.w_axis.truncate());
            match a.cached_globals() {
                Some(g) => g.iter().map(of).collect(),
                None => a.joint_globals().iter().map(of).collect(),
            }
        });
        let f = self.followed.entry(who).or_insert_with(|| {
            let own = id.and_then(|id| self.names.get(&id).cloned());
            let size = joints.as_ref().map_or(1.7, |j| {
                let whole = posed.map_or(0.0, |(_, a)| longest(a.model()) * scale.max_element());
                measure(extent(j), whole)
            });
            Followed {
                track: Track::new(size),
                name: own.unwrap_or_else(|| match who {
                    Who::Body(id) => format!("body {} ({size:.1} m)", id.raw()),
                    Who::Agent(c, a) => format!("agent {a} of crowd {c}"),
                }),
                clips: HashMap::default(),
                joint_names: vec![],
                posed: None,
                seen: 0,
            }
        });
        f.seen = self.frame;
        let before: Vec<(Fault, u32)> = f.track.finds.iter().map(|x| (x.fault, x.times)).collect();
        let ahead = turn * Vec3::Z;
        f.track.step(place, crate::flat::yaw_of(ahead), dt);
        if let (Some((id, a)), Some(joints)) = (posed, joints) {
            if f.posed != Some(id) {
                f.posed = Some(id);
                f.joint_names = a.model().skeleton.joint_names.clone();
                f.track.joints.clear();
            }
            // In the body's own frame, or a quick turn would count twice.
            let own = turn.inverse();
            f.track
                .pose(joints.into_iter().map(|p| own * p).collect(), dt);
        }
        let mut new = vec![];
        let changed: Vec<Find> = (f.track.finds.iter())
            .filter(|x| !before.contains(&(x.fault, x.times)))
            .cloned()
            .collect();
        for find in changed {
            if find.at_s == f.track.at_s {
                f.clips.insert(find.fault, clip.clone());
            }
            if find.times == 1 {
                new.push(f.line(&find));
            }
        }
        new
    }

    /// Everything found so far, the bodies that are gone too.
    pub fn report(&self) -> Vec<Line> {
        let mut all: Vec<Line> = self.gone.clone();
        all.extend(self.followed.values().flat_map(Followed::lines));
        all.sort_by(|a, b| (a.find.fault, &a.who).cmp(&(b.find.fault, &b.who)));
        all
    }
}

impl Followed {
    fn line(&self, find: &Find) -> Line {
        Line {
            who: self.name.clone(),
            find: find.clone(),
            clip: self.clips.get(&find.fault).cloned().unwrap_or_default(),
            joint: find.joint.and_then(|j| self.joint_names.get(j).cloned()),
            place: self.track.places.back().copied().unwrap_or_default(),
        }
    }

    fn lines(&self) -> Vec<Line> {
        self.track.finds.iter().map(|f| self.line(f)).collect()
    }
}

/// How much longer than a man a body of this size takes for the same move: as
/// a long pendulum swings more slowly than a short one.
pub(crate) fn slower(size_m: f32) -> f32 {
    (size_m / MAN_M).max(1.0).sqrt()
}

/// The longest side of the box round `joints`.
pub(crate) fn extent(joints: &[Vec3]) -> f32 {
    let lo = joints.iter().copied().fold(Vec3::INFINITY, Vec3::min);
    let hi = joints.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
    if joints.is_empty() {
        return 1.0;
    }
    (hi - lo).max_element()
}

/// How long a model is as it was made: the longest side of a box round it.
fn longest(model: &crate::anim::AnimatedModel) -> f32 {
    let points = || {
        model
            .meshes
            .iter()
            .flat_map(|m| m.positions.iter().copied())
    };
    let lo = points().fold(Vec3::INFINITY, Vec3::min);
    let hi = points().fold(Vec3::NEG_INFINITY, Vec3::max);
    if lo.is_finite() && hi.is_finite() {
        (hi - lo).max_element()
    } else {
        0.0
    }
}

/// How big a body is whose joints span `joints` metres and whose skin spans
/// `whole`. Joints say it for all that has limbs. A lid on one bone or a
/// slime on two or three spans next to nothing, and would be held to the
/// measure of a mouse: there the skin says it.
fn measure(joints: f32, whole: f32) -> f32 {
    if joints < whole * 0.5 {
        whole
    } else {
        joints
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn faults(track: &Track) -> Vec<Fault> {
        track.finds().iter().map(|f| f.fault).collect()
    }

    fn walked(at: impl Fn(f32) -> (Vec3, f32)) -> Track {
        let mut t = Track::new(2.0);
        for i in 0..180 {
            let (p, yaw) = at(i as f32 * DT);
            t.step(p, yaw, DT);
        }
        t
    }

    /// What a body may do: set off and stop at once, turn round quickly, bob
    /// with its steps, leap, and pass from 359 degrees to 0.
    #[test]
    fn honest_movement_is_let_be() {
        let runs = walked(|t| (Vec3::Z * (t - 1.0).clamp(0.0, 1.0) * 9.0, 0.0));
        let turns = walked(|t| (Vec3::ZERO, 300.0 + (t * 400.0).min(180.0)));
        let bobs = walked(|t| (Vec3::new(0.0, (t * 12.0).sin() * 0.03, t * 3.0), 0.0));
        let leaps = walked(|t| (Vec3::Y * (6.0 * t - 9.8 * 0.5 * t * t).max(0.0), 0.0));
        for t in [runs, turns, bobs, leaps] {
            assert_eq!(faults(&t), [], "{:?}", t.finds());
        }
    }

    /// The faults of December 2026, each as it was seen: a soldier set back,
    /// a whale on its own ripples, a stag that changed sides.
    #[test]
    fn jumps_and_shakes_are_found() {
        let back = walked(|t| (Vec3::Z * (t * 3.0 - if t > 1.0 { 2.0 } else { 0.0 }), 0.0));
        assert_eq!(faults(&back), [Fault::Jump]);
        assert!((back.finds()[0].size - 2.0).abs() < 0.1 && back.finds()[0].times == 1);
        let ripples = walked(|t| {
            (
                Vec3::new(0.0, (t * 4.5 * std::f32::consts::TAU).sin() * 0.05, t),
                0.0,
            )
        });
        assert_eq!(faults(&ripples), [Fault::Shake]);
        let flips = walked(|t| {
            (
                Vec3::ZERO,
                if ((t * 8.0) as u32).is_multiple_of(2) {
                    20.0
                } else {
                    -20.0
                },
            )
        });
        assert_eq!(faults(&flips), [Fault::Spin, Fault::Waver]);
    }

    /// A joint that is somewhere else from one frame to the next is found, and
    /// which one; one that is swung as fast as a blow goes is not.
    #[test]
    fn a_snapping_joint_is_named() {
        let mut t = Track::new(2.0);
        for i in 0..60 {
            let s = i as f32 * DT;
            let swung = Vec3::new((s * 9.0).sin(), 1.0, (s * 9.0).cos());
            let head = Vec3::Y * if i < 30 { 1.0 } else { 1.8 };
            t.pose(vec![swung, head], DT);
        }
        assert_eq!(faults(&t), [Fault::Snap]);
        assert_eq!((t.finds()[0].joint, t.finds()[0].times), (Some(1), 1));
    }

    /// A lid two metres long on a single bone may shiver by a centimetre when
    /// it is struck. That it is somewhere else at once is still found.
    #[test]
    fn a_body_on_one_bone_is_measured_by_its_skin() {
        assert_eq!((measure(1.6, 1.8), measure(0.0, 2.0)), (1.6, 2.0));
        let struck = |far: f32| {
            let mut t = Track::new(measure(0.0, 2.0));
            for i in 0..60 {
                t.pose(vec![Vec3::Y * if i < 30 { 0.0 } else { far }], DT);
            }
            faults(&t)
        };
        assert_eq!((struck(0.012), struck(0.12)), (vec![], vec![Fault::Snap]));
    }

    /// A dragon's head that is a metre and a half off for a picture is found
    /// at 30 frames a second, though that is a small part of its length.
    #[test]
    fn a_big_body_is_allowed_no_more_haste_than_a_man() {
        let mut t = Track::new(15.0);
        for i in 0..60 {
            let ahead = if i < 30 { 0.0 } else { 1.5 };
            t.pose(vec![Vec3::ZERO, Vec3::Z * ahead], 1.0 / 30.0);
        }
        assert_eq!(faults(&t), [Fault::Snap]);
        assert_eq!((slower(1.0), slower(1.8 * 4.0)), (1.0, 2.0));
    }
}
