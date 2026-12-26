//! Turning a character toward things after its clips: the head and neck
//! look at a point ([`LookAt`]), the spine turns so a hand or the chest
//! points at a target ([`Aim`]), and a hand reaches a point or a place on
//! another joint ([`HandIk`]). All three ease in and out, keep within
//! limits a body can turn, and sit on top of clips, layers and foot IK.
//!
//! Set with [`crate::world::World::set_look_at`],
//! [`crate::world::World::set_aim`] and [`crate::world::World::set_hand_ik`].
//! Targets are world points; the world turns them into the character's own
//! space every frame, so the character can move and turn under them.

use crate::anim::{globals_from_locals, Skeleton};
use crate::error::{EngineError, EngineResult};
use crate::rng::smoothstep;
use glam::{Mat4, Quat, Vec3};

/// Within this share of a body's size from its head a point is at the head
/// itself, and the look at it fades.
const NOSE: f32 = 0.15;

/// The head (and some of the neck and upper spine) turns toward a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LookAt {
    /// The point to look at, in world space.
    pub target: Vec3,
    /// 0..1: how far to turn (1 looks straight at it).
    pub weight: f32,
    /// Most the head turns left or right of the body, in degrees. Past it
    /// the head stops; a target well behind (45 degrees further) fades out,
    /// as nobody looks over their own back.
    pub max_yaw_deg: f32,
    /// Most the head looks up or down, in degrees.
    pub max_pitch_deg: f32,
    /// Share of the turn the upper spine takes (0 head and neck only).
    pub spine: f32,
    /// How quickly the gaze follows a moving target and eases in or out
    /// (per second; higher is snappier).
    pub response: f32,
}

impl LookAt {
    pub fn at(target: impl Into<Vec3>) -> Self {
        Self {
            target: target.into(),
            weight: 1.0,
            max_yaw_deg: 75.0,
            max_pitch_deg: 45.0,
            spine: 0.25,
            response: 6.0,
        }
    }
    pub fn weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
    pub fn limits(mut self, max_yaw_deg: f32, max_pitch_deg: f32) -> Self {
        self.max_yaw_deg = max_yaw_deg;
        self.max_pitch_deg = max_pitch_deg;
        self
    }
    pub fn spine(mut self, share: f32) -> Self {
        self.spine = share;
        self
    }
    pub fn response(mut self, per_second: f32) -> Self {
        self.response = per_second;
        self
    }
    fn validate(&self) -> EngineResult<()> {
        check_common(
            "look_at",
            self.target,
            self.weight,
            self.max_yaw_deg,
            self.max_pitch_deg,
            self.response,
        )?;
        if !(0.0..=1.0).contains(&self.spine) {
            return Err(EngineError::InvalidValue(
                "look_at spine share must be within 0..1".into(),
            ));
        }
        Ok(())
    }
}

/// The spine turns so that an axis of a joint (a bow hand, a staff, a
/// gun) or, by default, the chest points at a target: an aim offset over
/// whatever the legs do. A [`LookAt`] set as well turns the head after it.
#[derive(Clone, Debug, PartialEq)]
pub struct Aim {
    /// The point to aim at, in world space.
    pub target: Vec3,
    pub weight: f32,
    /// The joint whose axis must point at the target, and that axis in the
    /// joint's own space. `None`: the chest's forward.
    pub pointer: Option<(String, Vec3)>,
    pub max_yaw_deg: f32,
    pub max_pitch_deg: f32,
    pub response: f32,
}

impl Aim {
    pub fn at(target: impl Into<Vec3>) -> Self {
        Self {
            target: target.into(),
            weight: 1.0,
            pointer: None,
            max_yaw_deg: 60.0,
            max_pitch_deg: 60.0,
            response: 8.0,
        }
    }
    /// Aim with `axis` of `joint` (in the joint's space): `Aim::at(p).with("hand_l", Vec3::Y)`.
    pub fn with(mut self, joint: &str, axis: impl Into<Vec3>) -> Self {
        self.pointer = Some((joint.to_string(), axis.into()));
        self
    }
    pub fn weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
    pub fn limits(mut self, max_yaw_deg: f32, max_pitch_deg: f32) -> Self {
        self.max_yaw_deg = max_yaw_deg;
        self.max_pitch_deg = max_pitch_deg;
        self
    }
    pub fn response(mut self, per_second: f32) -> Self {
        self.response = per_second;
        self
    }
    fn validate(&self) -> EngineResult<()> {
        check_common(
            "aim",
            self.target,
            self.weight,
            self.max_yaw_deg,
            self.max_pitch_deg,
            self.response,
        )?;
        if let Some((_, axis)) = &self.pointer {
            if !axis.is_finite() || axis.length_squared() < 1e-8 {
                return Err(EngineError::InvalidValue(
                    "aim axis must be a finite, non-zero vector".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Which hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Hand {
    Left,
    Right,
}

/// Where a hand reaches.
#[derive(Clone, Debug, PartialEq)]
pub enum HandTarget {
    /// A point in world space (a door handle, a lever, a wall to lean on).
    Point(Vec3),
    /// A place on another joint of the same character, in that joint's
    /// space: the second grip on a two-handed weapon held in the other
    /// hand, a hand on the own hip.
    Joint { joint: String, offset: Vec3 },
}

/// A hand reaches for a target; the elbow bends in the plane the arm
/// already bends in, and the hand keeps the clip's turn.
#[derive(Clone, Debug, PartialEq)]
pub struct HandIk {
    pub target: HandTarget,
    pub weight: f32,
    /// How quickly it eases in and out (per second).
    pub response: f32,
}

impl HandIk {
    pub fn to_point(target: impl Into<Vec3>) -> Self {
        Self {
            target: HandTarget::Point(target.into()),
            weight: 1.0,
            response: 10.0,
        }
    }
    /// Reach a place on `joint` (`offset` in that joint's space).
    pub fn to_joint(joint: &str, offset: impl Into<Vec3>) -> Self {
        Self {
            target: HandTarget::Joint {
                joint: joint.to_string(),
                offset: offset.into(),
            },
            weight: 1.0,
            response: 10.0,
        }
    }
    pub fn weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
    pub fn response(mut self, per_second: f32) -> Self {
        self.response = per_second;
        self
    }
    fn validate(&self) -> EngineResult<()> {
        let finite = match &self.target {
            HandTarget::Point(p) => p.is_finite(),
            HandTarget::Joint { offset, .. } => offset.is_finite(),
        };
        if !finite
            || !(0.0..=1.0).contains(&self.weight)
            || !(self.response.is_finite() && self.response > 0.0)
        {
            return Err(EngineError::InvalidValue(
                "hand IK needs a finite target, weight 0..1 and response > 0".into(),
            ));
        }
        Ok(())
    }
}

fn check_common(
    what: &str,
    target: Vec3,
    weight: f32,
    yaw: f32,
    pitch: f32,
    response: f32,
) -> EngineResult<()> {
    if !target.is_finite()
        || !(0.0..=1.0).contains(&weight)
        || !(yaw.is_finite() && (0.0..=180.0).contains(&yaw))
        || !(pitch.is_finite() && (0.0..=90.0).contains(&pitch))
        || !(response.is_finite() && response > 0.0)
    {
        return Err(EngineError::InvalidValue(format!(
            "{what} needs a finite target, weight 0..1, yaw limit 0..180, pitch limit 0..90 and response > 0"
        )));
    }
    Ok(())
}

/// One arm: shoulder, elbow and wrist joints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Arm {
    pub upper: usize,
    pub lower: usize,
    pub hand: usize,
}

/// The joints from just above the hips to the head, and the facing of the
/// body, chest and head in their own joints' space.
#[derive(Clone, Debug)]
pub(crate) struct Torso {
    /// Spine joints, hips side first (at most the top three).
    pub spine: Vec<usize>,
    /// Neck joints, lowest first, then the head last.
    pub neck: Vec<usize>,
    pub head: usize,
    /// Joint the limits are measured from (the hips, or the lowest spine).
    pub base: usize,
    /// Model forward (+Z) and up (+Y) at bind, in each joint's space.
    pub base_frame: (Vec3, Vec3),
    pub chest_forward: Vec3,
    pub head_forward: Vec3,
}

impl Skeleton {
    /// The joint of the head, by the names the usual rigs give it.
    pub(crate) fn head_joint(&self) -> Option<usize> {
        ["head", "mixamorig:head", "head.x", "def-head", "bip01head"]
            .iter()
            .find_map(|n| self.joint_index(n))
    }

    pub(crate) fn find_torso(&self, bind_global: &[Mat4]) -> Option<Torso> {
        let head = self.head_joint()?;
        let hips = self.find_legs().and_then(|legs| {
            let h = self.parents[legs[0].thigh];
            (h == self.parents[legs[1].thigh]).then_some(h).flatten()
        });
        // Up from the head to the hips (or the root).
        let mut chain = Vec::new();
        let mut j = self.parents[head];
        while let Some(i) = j {
            if Some(i) == hips || chain.len() > 12 {
                break;
            }
            chain.push(i);
            j = self.parents[i];
        }
        chain.reverse(); // hips side first
        let named_neck = |i: &usize| self.joint_names[*i].to_lowercase().contains("neck");
        let mut neck: Vec<usize> = chain.iter().copied().filter(named_neck).collect();
        let mut spine: Vec<usize> = chain.iter().copied().filter(|i| !named_neck(i)).collect();
        if neck.is_empty() {
            if let Some(last) = spine.pop() {
                neck.push(last);
            }
        }
        // The lowest spine joints barely turn in a real back.
        if spine.len() > 3 {
            spine.drain(..spine.len() - 3);
        }
        neck.push(head);
        let base = hips.or_else(|| spine.first().copied()).unwrap_or(head);
        let rot = |i: usize| rotation_of(bind_global[i]);
        let chest = spine.last().copied().unwrap_or(base);
        Some(Torso {
            base_frame: (rot(base).inverse() * Vec3::Z, rot(base).inverse() * Vec3::Y),
            chest_forward: rot(chest).inverse() * Vec3::Z,
            head_forward: rot(head).inverse() * Vec3::Z,
            spine,
            neck,
            head,
            base,
        })
    }

    pub(crate) fn find_arm(&self, hand: Hand) -> Option<Arm> {
        let names: &[&str] = match hand {
            Hand::Left => &[
                "hand_l",
                "hand.l",
                "lefthand",
                "mixamorig:lefthand",
                "l_hand",
                "hand_left",
                "lhand",
                "wrist_l",
                // Four-legged rigs: the front paw is the hand.
                "fore_paw.l",
                "fore_paw_l",
                "front_paw.l",
                "forepaw.l",
            ],
            Hand::Right => &[
                "hand_r",
                "hand.r",
                "righthand",
                "mixamorig:righthand",
                "r_hand",
                "hand_right",
                "rhand",
                "wrist_r",
                "fore_paw.r",
                "fore_paw_r",
                "front_paw.r",
                "forepaw.r",
            ],
        };
        let hand = names.iter().find_map(|n| self.joint_index(n))?;
        let lower = self.parents[hand]?;
        let upper = self.parents[lower]?;
        Some(Arm { upper, lower, hand })
    }
}

/// An eased weight and an eased model-space point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ease {
    pub weight: f32,
    pub point: Vec3,
    pub fresh: bool,
}

impl Ease {
    fn new() -> Self {
        Self {
            weight: 0.0,
            point: Vec3::ZERO,
            fresh: true,
        }
    }
    /// Move toward `want` (weight) and `point` at `response` per second.
    fn step(&mut self, want: f32, point: Option<Vec3>, response: f32, dt: f32) {
        let k = 1.0 - (-response * dt.max(0.0)).exp();
        self.weight += (want - self.weight) * k;
        if let Some(p) = point {
            if self.fresh {
                self.point = p;
                self.fresh = false;
            } else {
                self.point += (p - self.point) * k;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LookState {
    pub settings: LookAt,
    pub on: bool,
    /// Where it looks, for the eyes: they get there first.
    pub ease: Ease,
    /// The turn of the head from where the clip has it (axis times angle, in
    /// model space) and how fast that changes. The clip throws the head about
    /// and the target runs under it, so the turn follows what it should be on
    /// a damped spring and never takes a step of its own.
    turn: Vec3,
    turning: Vec3,
    /// The target in model space.
    at: Vec3,
    /// Seconds the turn still has to follow, and how much longer than a man
    /// this body takes for it.
    behind_s: f32,
    slower: f32,
}

impl LookState {
    fn gone(&self) -> bool {
        !self.on && self.ease.weight < 1e-3 && self.turn.length() < 1e-3
    }

    /// The turn that would have the head look at the target now.
    fn wanted(&self, torso: &Torso, extent: f32, global: &[Mat4]) -> Vec3 {
        if !self.on {
            return Vec3::ZERO;
        }
        let s = &self.settings;
        let head = global[torso.head];
        let from = head.w_axis.truncate();
        let at = clamp_to_body(torso, global, from, self.at, s.max_yaw_deg, s.max_pitch_deg);
        let now = (rotation_of(head) * torso.head_forward).normalize_or_zero();
        let want = (at - from).normalize_or_zero();
        if now == Vec3::ZERO || want == Vec3::ZERO {
            return Vec3::ZERO;
        }
        // What is right at the head lies in no direction, and a head that
        // points straight away has no side to turn over.
        let near = smoothstep(0.0, NOSE * extent, (self.at - from).length());
        let turn = Quat::from_rotation_arc(now, want).to_scaled_axis();
        let back = 1.0 - smoothstep(100.0, 170.0, turn.length().to_degrees());
        turn * (s.weight * near * back)
    }

    /// The turn follows the pose the clips made.
    fn follow(&mut self, torso: &Torso, extent: f32, global: &[Mat4]) {
        let dt = std::mem::take(&mut self.behind_s);
        if dt <= 0.0 {
            return;
        }
        let want = self.wanted(torso, extent, global);
        // A critically damped spring, exact for any step.
        let quick = 2.0 * self.settings.response / self.slower;
        let (off, left) = (self.turn - want, (-quick * dt).exp());
        let push = (self.turning + off * quick) * dt;
        self.turn = want + (off + push) * left;
        self.turning = (self.turning - push * quick) * left;
    }
}

#[derive(Clone, Debug)]
pub(crate) struct AimState {
    pub settings: Aim,
    /// The pointer joint and its axis (resolved), or the chest.
    pub pointer: (usize, Vec3),
    pub on: bool,
    pub ease: Ease,
}

#[derive(Clone, Debug)]
pub(crate) struct HandState {
    pub settings: HandIk,
    pub arm: Arm,
    /// For [`HandTarget::Joint`]: the joint, resolved.
    pub joint: Option<usize>,
    pub on: bool,
    pub ease: Ease,
}

/// Everything that turns the upper body toward targets.
#[derive(Clone, Debug)]
pub(crate) struct UpperIk {
    /// The body's longest side at bind, in model units.
    extent: f32,
    pub torso: Option<Torso>,
    pub look: Option<LookState>,
    pub aim: Option<AimState>,
    pub hands: [Option<HandState>; 2],
}

impl UpperIk {
    pub(crate) fn new(skeleton: &Skeleton, bind_local: &[(Vec3, Quat, Vec3)]) -> Self {
        let mut bind = Vec::new();
        globals_from_locals(skeleton, bind_local, &mut bind);
        let joints: Vec<Vec3> = bind.iter().map(|g| g.w_axis.truncate()).collect();
        Self {
            extent: crate::jitter::extent(&joints),
            torso: skeleton.find_torso(&bind),
            look: None,
            aim: None,
            hands: [None, None],
        }
    }

    /// Nothing on and nothing still easing out.
    pub(crate) fn idle(&self) -> bool {
        let gone = |on: bool, w: f32| !on && w < 1e-3;
        self.look.as_ref().is_none_or(LookState::gone)
            && self.aim.as_ref().is_none_or(|s| gone(s.on, s.ease.weight))
            && self
                .hands
                .iter()
                .all(|h| h.as_ref().is_none_or(|s| gone(s.on, s.ease.weight)))
    }

    pub(crate) fn set_look(&mut self, look: Option<LookAt>) -> EngineResult<()> {
        match look {
            Some(l) => {
                l.validate()?;
                if self.torso.is_none() {
                    return Err(EngineError::InvalidValue(
                        "look_at: no head found (looked for head, mixamorig:Head, head.x)".into(),
                    ));
                }
                match self.look.as_mut() {
                    Some(s) => (s.settings, s.on) = (l, true),
                    None => {
                        self.look = Some(LookState {
                            settings: l,
                            on: true,
                            ease: Ease::new(),
                            turn: Vec3::ZERO,
                            turning: Vec3::ZERO,
                            at: Vec3::ZERO,
                            behind_s: 0.0,
                            slower: 1.0,
                        })
                    }
                }
            }
            None => {
                if let Some(s) = self.look.as_mut() {
                    s.on = false;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn set_aim(&mut self, skeleton: &Skeleton, aim: Option<Aim>) -> EngineResult<()> {
        let Some(a) = aim else {
            if let Some(s) = self.aim.as_mut() {
                s.on = false;
            }
            return Ok(());
        };
        a.validate()?;
        let Some(torso) = self.torso.as_ref().filter(|t| !t.spine.is_empty()) else {
            return Err(EngineError::InvalidValue(
                "aim: no spine found between the hips and the head".into(),
            ));
        };
        let pointer = match &a.pointer {
            Some((name, axis)) => {
                let j = skeleton.joint_index(name).ok_or_else(|| {
                    EngineError::InvalidValue(format!("aim: no joint named {name}"))
                })?;
                (j, axis.normalize())
            }
            None => (*torso.spine.last().expect("checked"), torso.chest_forward),
        };
        let ease = self.aim.as_ref().map_or_else(Ease::new, |s| s.ease);
        self.aim = Some(AimState {
            settings: a,
            pointer,
            on: true,
            ease,
        });
        Ok(())
    }

    pub(crate) fn set_hand(
        &mut self,
        skeleton: &Skeleton,
        hand: Hand,
        ik: Option<HandIk>,
    ) -> EngineResult<()> {
        let slot = hand as usize;
        let Some(ik) = ik else {
            if let Some(s) = self.hands[slot].as_mut() {
                s.on = false;
            }
            return Ok(());
        };
        ik.validate()?;
        let arm = skeleton.find_arm(hand).ok_or_else(|| {
            EngineError::InvalidValue(format!(
                "hand IK: no {hand:?} hand found (looked for hand_l/hand_r, LeftHand/RightHand, hand.L/hand.R, fore_paw.L/fore_paw.R)"
            ))
        })?;
        let joint = match &ik.target {
            HandTarget::Point(_) => None,
            HandTarget::Joint { joint, .. } => {
                Some(skeleton.joint_index(joint).ok_or_else(|| {
                    EngineError::InvalidValue(format!("hand IK: no joint named {joint}"))
                })?)
            }
        };
        if joint.is_some_and(|j| j == arm.hand || j == arm.lower || j == arm.upper) {
            return Err(EngineError::InvalidValue(
                "hand IK: a hand can't reach for a joint of its own arm".into(),
            ));
        }
        let ease = self.hands[slot].as_ref().map_or_else(Ease::new, |s| s.ease);
        self.hands[slot] = Some(HandState {
            settings: ik,
            arm,
            joint,
            on: true,
            ease,
        });
        Ok(())
    }

    /// Ease weights and targets; `to_model` takes world points into the
    /// character's own space.
    pub(crate) fn tick(&mut self, dt: f32, to_model: Mat4) {
        if let Some(s) = self.look.as_mut() {
            let want = if s.on { s.settings.weight } else { 0.0 };
            let p = to_model.transform_point3(s.settings.target);
            s.ease.step(want, Some(p), s.settings.response, dt);
            s.at = p;
            s.behind_s += dt.max(0.0);
            // The body as drawn: `to_model` takes its scale out.
            let scale = to_model.x_axis.truncate().length().max(1e-6).recip();
            s.slower = crate::jitter::slower(self.extent * scale);
        }
        if let Some(s) = self.aim.as_mut() {
            let want = if s.on { s.settings.weight } else { 0.0 };
            let p = to_model.transform_point3(s.settings.target);
            s.ease.step(want, Some(p), s.settings.response, dt);
        }
        for s in self.hands.iter_mut().flatten() {
            let want = if s.on { s.settings.weight } else { 0.0 };
            let p = match s.settings.target {
                HandTarget::Point(p) => Some(to_model.transform_point3(p)),
                HandTarget::Joint { .. } => None,
            };
            s.ease.step(want, p, s.settings.response, dt);
        }
        let off = |on: bool, w: f32| !on && w < 1e-3;
        if self.look.as_ref().is_some_and(LookState::gone) {
            self.look = None;
        }
        if self.aim.as_ref().is_some_and(|s| off(s.on, s.ease.weight)) {
            self.aim = None;
        }
        for h in &mut self.hands {
            if h.as_ref().is_some_and(|s| off(s.on, s.ease.weight)) {
                *h = None;
            }
        }
    }

    /// Lay the turns over the pose: aim (spine), look (neck and head), then
    /// the hands (their targets may be on joints the spine just moved).
    pub(crate) fn apply(
        &self,
        skeleton: &Skeleton,
        locals: &mut [(Vec3, Quat, Vec3)],
        global: &mut [Mat4],
    ) {
        self.turn_spine(skeleton, locals, global);
        self.turn_head_and_hands(skeleton, locals, global);
    }

    /// The same for the pose of this frame: the gaze follows it first.
    pub(crate) fn follow_and_apply(
        &mut self,
        skeleton: &Skeleton,
        locals: &mut [(Vec3, Quat, Vec3)],
        global: &mut [Mat4],
    ) {
        self.turn_spine(skeleton, locals, global);
        if let (Some(torso), Some(look)) = (self.torso.as_ref(), self.look.as_mut()) {
            look.follow(torso, self.extent, global);
        }
        self.turn_head_and_hands(skeleton, locals, global);
    }

    fn turn_spine(
        &self,
        skeleton: &Skeleton,
        locals: &mut [(Vec3, Quat, Vec3)],
        global: &mut [Mat4],
    ) {
        if let (Some(torso), Some(aim)) = (self.torso.as_ref(), self.aim.as_ref()) {
            let w = aim.ease.weight;
            if w > 1e-4 {
                let s = &aim.settings;
                let target = clamp_to_body(
                    torso,
                    global,
                    global[aim.pointer.0].w_axis.truncate(),
                    aim.ease.point,
                    s.max_yaw_deg,
                    s.max_pitch_deg,
                );
                let shares_buf = [1.0f32; 16];
                let shares = &shares_buf[..torso.spine.len().min(shares_buf.len())];
                // Twice: turning the spine moves the pointer (a hand held
                // out to the side), so a second pass settles it.
                for _ in 0..2 {
                    turn_chain(
                        skeleton,
                        locals,
                        global,
                        &torso.spine[..shares.len()],
                        shares,
                        aim.pointer,
                        target,
                        w,
                    );
                }
            }
        }
    }

    fn turn_head_and_hands(
        &self,
        skeleton: &Skeleton,
        locals: &mut [(Vec3, Quat, Vec3)],
        global: &mut [Mat4],
    ) {
        if let (Some(torso), Some(look)) = (self.torso.as_ref(), self.look.as_ref()) {
            if look.turn.length_squared() > 1e-8 {
                // An aim already turned the spine: the head does the rest.
                let aimed = self.aim.as_ref().map_or(0.0, |a| a.ease.weight);
                let spine = if torso.spine.is_empty() {
                    0.0
                } else {
                    look.settings.spine * (1.0 - aimed.clamp(0.0, 1.0))
                };
                for (joints, share) in [(&torso.spine, spine), (&torso.neck, 1.0 - spine)] {
                    let each = look.turn * share / joints.len().max(1) as f32;
                    for &j in joints.iter().filter(|_| share > 0.0) {
                        turn_joint(skeleton, locals, global, j, Quat::from_scaled_axis(each));
                    }
                }
            }
        }
        // Hands reaching for points first: a hand reaching for a joint may
        // reach for the other hand.
        let mut order: [Option<&HandState>; 2] = [self.hands[0].as_ref(), self.hands[1].as_ref()];
        if let (Some(a), Some(b)) = (order[0], order[1]) {
            if a.joint.is_some() && b.joint.is_none() {
                order.swap(0, 1);
            }
        }
        for s in order.into_iter().flatten() {
            let w = s.ease.weight;
            if w <= 1e-4 {
                continue;
            }
            let target = match (&s.settings.target, s.joint) {
                (HandTarget::Joint { offset, .. }, Some(j)) => global[j].transform_point3(*offset),
                _ => s.ease.point,
            };
            let hand = global[s.arm.hand].w_axis.truncate();
            let keep = rotation_of(global[s.arm.hand]);
            reach(skeleton, s.arm, hand.lerp(target, w), locals, global);
            let lower = rotation_of(global[s.arm.lower]);
            locals[s.arm.hand].1 = (lower.inverse() * keep).normalize();
            crate::anim::refresh_below(skeleton, locals, global, s.arm.hand);
        }
    }
}

fn rotation_of(m: Mat4) -> Quat {
    m.to_scale_rotation_translation().1.normalize()
}

/// `target` moved so that, seen from `from`, it lies within the limits
/// around the body's facing; it fades toward straight ahead when it is
/// well behind.
fn clamp_to_body(
    torso: &Torso,
    global: &[Mat4],
    from: Vec3,
    target: Vec3,
    max_yaw_deg: f32,
    max_pitch_deg: f32,
) -> Vec3 {
    let base = rotation_of(global[torso.base]);
    let fwd = (base * torso.base_frame.0).normalize_or_zero();
    let up = (base * torso.base_frame.1).normalize_or_zero();
    let right = up.cross(fwd).normalize_or_zero();
    let to = target - from;
    let dist = to.length();
    if dist < 1e-4 || fwd == Vec3::ZERO || right == Vec3::ZERO {
        return from + fwd;
    }
    let d = to / dist;
    let yaw = d.dot(right).atan2(d.dot(fwd));
    let pitch = d.dot(up).clamp(-1.0, 1.0).asin();
    let max_yaw = max_yaw_deg.to_radians();
    // Right above or below there is no left and right: a step to the side
    // there must not throw the head from one shoulder to the other.
    let level = smoothstep(0.0, 0.5, d.dot(right).hypot(d.dot(fwd)));
    // Behind the shoulder: ease back to straight ahead.
    let fade = 1.0 - crate::ease::ease((yaw.abs() - max_yaw) / 45f32.to_radians());
    let yaw = yaw.clamp(-max_yaw, max_yaw) * fade * level;
    let max_pitch = max_pitch_deg.to_radians();
    let pitch = pitch.clamp(-max_pitch, max_pitch) * fade;
    let flat = fwd * yaw.cos() + right * yaw.sin();
    from + (flat * pitch.cos() + up * pitch.sin()) * dist
}

/// Turn `joints` (lowest first) so the `pointer` (joint, axis in its space)
/// points at `target`, each joint taking its share of what is left; the
/// last takes the rest. `weight` < 1 turns part of the way.
#[allow(clippy::too_many_arguments)]
fn turn_chain(
    skeleton: &Skeleton,
    locals: &mut [(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
    joints: &[usize],
    shares: &[f32],
    pointer: (usize, Vec3),
    target: Vec3,
    weight: f32,
) {
    let dir = |global: &[Mat4]| {
        let g = global[pointer.0];
        (
            g.w_axis.truncate(),
            (rotation_of(g) * pointer.1).normalize_or_zero(),
        )
    };
    // With a weight under 1, aim at a point part of the way.
    let (from, now) = dir(global);
    let want = (target - from).normalize_or_zero();
    if want == Vec3::ZERO || now == Vec3::ZERO {
        return;
    }
    let goal =
        Quat::IDENTITY.slerp(Quat::from_rotation_arc(now, want), weight.clamp(0.0, 1.0)) * now;
    let goal_point = from + goal * (target - from).length();
    let total: f32 = shares.iter().sum();
    let mut left = total;
    for (k, &j) in joints.iter().enumerate() {
        let (from, now) = dir(global);
        let want = (goal_point - from).normalize_or_zero();
        if want == Vec3::ZERO {
            return;
        }
        let frac = if k + 1 == joints.len() || left <= 1e-6 {
            1.0
        } else {
            (shares[k] / left).clamp(0.0, 1.0)
        };
        left -= shares[k];
        let turn = Quat::IDENTITY.slerp(Quat::from_rotation_arc(now, want), frac);
        turn_joint(skeleton, locals, global, j, turn);
    }
}

/// Rotation part of `j`'s parent (or root transform).
fn parent_rotation(skeleton: &Skeleton, global: &[Mat4], j: usize) -> Quat {
    match skeleton.parents[j] {
        Some(p) => rotation_of(global[p]),
        None => skeleton
            .root_transforms
            .get(j)
            .map_or(Quat::IDENTITY, |m| rotation_of(*m)),
    }
}

/// Turn joint `j` by `turn` (model space) about itself.
pub(crate) fn turn_joint(
    skeleton: &Skeleton,
    locals: &mut [(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
    j: usize,
    turn: Quat,
) {
    let parent = parent_rotation(skeleton, global, j);
    locals[j].1 = (parent.inverse() * turn * rotation_of(global[j])).normalize();
    crate::anim::refresh_below(skeleton, locals, global, j);
}

/// Two-bone IK for an arm: first bend the elbow (in the plane the arm
/// already bends in) so the hand is as far from the shoulder as the
/// target, then swing the whole arm onto it. Exact wherever it can reach.
fn reach(
    skeleton: &Skeleton,
    arm: Arm,
    target: Vec3,
    locals: &mut [(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
) {
    let pos = |global: &[Mat4], j: usize| global[j].w_axis.truncate();
    let (a, b, c) = (
        pos(global, arm.upper),
        pos(global, arm.lower),
        pos(global, arm.hand),
    );
    let (lab, lbc) = ((b - a).length(), (c - b).length());
    if lab < 1e-5 || lbc < 1e-5 {
        return;
    }
    let eps = 1e-3 * (lab + lbc);
    let want = (target - a)
        .length()
        .clamp((lab - lbc).abs() + eps, lab + lbc - eps);
    // The elbow's bend plane; a straight arm bends its elbow back and down.
    let mut axis = (b - a).cross(c - b);
    if axis.length_squared() < 1e-8 {
        axis = (c - a).cross(Vec3::new(0.0, -0.5, -1.0));
    }
    let axis = axis.normalize_or_zero();
    if axis == Vec3::ZERO {
        return;
    }
    let angle = |u: Vec3, v: Vec3| {
        u.normalize_or_zero()
            .dot(v.normalize_or_zero())
            .clamp(-1.0, 1.0)
            .acos()
    };
    // Interior elbow angle now and wanted (law of cosines).
    let now = angle(a - b, c - b);
    let goal = ((lab * lab + lbc * lbc - want * want) / (2.0 * lab * lbc))
        .clamp(-1.0, 1.0)
        .acos();
    // Opening the elbow turns the forearm about the bend axis.
    turn_joint(
        skeleton,
        locals,
        global,
        arm.lower,
        Quat::from_axis_angle(axis, now - goal),
    );
    // If that went the wrong way (axis sign), the hand ends at the wrong
    // distance: turn back twice as far.
    let c1 = pos(global, arm.hand);
    if ((c1 - a).length() - want).abs() > 1e-3 * (lab + lbc) {
        turn_joint(
            skeleton,
            locals,
            global,
            arm.lower,
            Quat::from_axis_angle(axis, 2.0 * (goal - now)),
        );
    }
    let c2 = pos(global, arm.hand);
    let swing = Quat::from_rotation_arc(
        (c2 - a).normalize_or_zero(),
        (target - a).normalize_or_zero(),
    );
    turn_joint(skeleton, locals, global, arm.upper, swing);
}
