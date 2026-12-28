//! Life on top of the clips, for any skeleton: a body that leans into its
//! turns, starts and stops with weight, breathes, looks about, takes blows
//! from where they came, and whose tail, ears, wings, skirts and weapons
//! follow late and swing on. Feet follow the clip unless a herd is stepping
//! through a turn (see [`crate::herd::Herds::add_rigged_animal`]).
//!
//! Nothing is authored per creature. [`LifeRig::of`] reads a model's body
//! from its joints and skin once, and an [`AnimGraph`](crate::anim_graph::AnimGraph)
//! that is [`lively`](crate::anim_graph::AnimGraph::lively) carries the rest:
//!
//! ```ignore
//! let life = Liveliness::of(&model); // once per model, on the loading thread
//! world.set_anim_graph(wolf, graph.lively(life.clone().seed(n)))?;
//! world.strike(wolf, hit_point, direction, 0.6)?; // a blow lands
//! ```
//!
//! It all follows from how the entity moves (its place in the world) and
//! from the seed, so the same steps give the same picture.

pub use crate::anim_life_rig::{BodyPlan, LifeRig};
pub(crate) mod turn;

use crate::anim::{globals_from_locals, refresh_below, rotation_of, Leg, Skeleton};
use crate::anim_life_rig::{root_turn, Limb, Soft};
use crate::rng::SplitMix64;
use glam::{Mat4, Quat, Vec2, Vec3};
use std::sync::Arc;

type Locals = [(Vec3, Quat, Vec3)];

/// How much life a body has (see the [module docs](self)).
#[derive(Clone, Debug, PartialEq, engine_shelf::Keep)]
pub struct Liveliness {
    pub rig: Arc<LifeRig>,
    /// Tells one of a kind from the next: when it breathes, where it looks.
    /// Every entity adds its own id, so equal seeds still differ.
    pub seed: u64,
    /// How strongly the body moves with its weight (1 is natural, 0 none).
    pub weight: f32,
    /// How far tails, ears, skirts and the like swing.
    pub swing: f32,
    /// How deep it breathes (0 for what has no breath: bones, stone).
    pub breath: f32,
    /// How much it shifts and looks about while it stands.
    pub fidget: f32,
}

impl Liveliness {
    /// Natural life for a model. Goes over its skin: once per model, then clone.
    pub fn of(model: &crate::anim::AnimatedModel) -> Self {
        Self {
            rig: Arc::new(LifeRig::of(model)),
            seed: 0,
            weight: 1.0,
            swing: 1.0,
            breath: 1.0,
            fidget: 1.0,
        }
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    pub fn weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
    pub fn swing(mut self, swing: f32) -> Self {
        self.swing = swing;
        self
    }
    pub fn breath(mut self, breath: f32) -> Self {
        self.breath = breath;
        self
    }
    pub fn fidget(mut self, fidget: f32) -> Self {
        self.fidget = fidget;
        self
    }

    pub(crate) fn check(&self, joints: usize) -> Result<(), String> {
        if self.rig.joints != joints {
            return Err(format!(
                "its liveliness was read from a model of {} joints, this one has {joints}",
                self.rig.joints
            ));
        }
        for (what, v) in [
            ("weight", self.weight),
            ("swing", self.swing),
            ("breath", self.breath),
            ("fidget", self.fidget),
        ] {
            if !(0.0..=3.0).contains(&v) {
                return Err(format!("liveliness {what} must be 0 to 3, got {v}"));
            }
        }
        Ok(())
    }
}

/// What the state machine tells the body this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Mood {
    /// Dead or a statue: nothing moves but the clip.
    pub lifeless: bool,
    /// A clip played once (an attack): no looking about.
    pub busy: bool,
}

/// A value on a spring.
#[derive(Clone, Copy, Debug, Default)]
struct Sprung {
    x: Vec3,
    v: Vec3,
}

impl Sprung {
    fn step(&mut self, to: Vec3, pace: f32, damping: f32, dt: f32) {
        self.v += ((to - self.x) * pace * pace - self.v * (2.0 * damping * pace)) * dt;
        self.x += self.v * dt;
    }
}

/// A hanging joint's tip in the world.
#[derive(Clone, Copy, Debug, Default)]
struct Swing {
    /// Where it is, and where the pose last wanted it.
    at: Vec3,
    want: Vec3,
    v: Vec3,
}

/// One body's life as it goes.
#[derive(Clone, Debug)]
pub(crate) struct LifeState {
    // Mutate only via Turning::animate. Other lively bodies follow their clips.
    footwork: Option<turn::Footwork>,
    pub settings: Liveliness,
    rng: SplitMix64,
    /// 1 alive, fading to 0 when lifeless.
    awake: f32,
    last: Option<Mat4>,
    /// Smoothed movement over the ground, in the world (m/s).
    velocity: Vec3,
    /// Smoothed turning (radians a second, positive toward +X from +Z).
    turning: f32,
    /// Lean of the whole body (radians, toward x and z of the model).
    lean: Sprung,
    /// Turn of the back into a bend (y), and of the head while it looks about.
    bend: Sprung,
    look: Sprung,
    look_to: Vec3,
    look_left: f32,
    /// A blow: how the back is thrown (turn about x, y, z) and the hips moved.
    jolt: Sprung,
    shove: Sprung,
    /// What the last blows have yet to give them (speed): no body is at full
    /// speed from one frame to the next.
    blows: (Vec3, Vec3),
    /// How firmly each foot stands on the ground, 0 to 1.
    grips: Vec<f32>,
    /// Where the last blow drove it over the ground (model space, length 1).
    blow: Option<Vec3>,
    breath_at: f32,
    effort: f32,
    clock: f32,
    phase: f32,
    swings: Vec<Swing>,
    /// What it comes to: a turn in front of each joint's own, and the body's move.
    turns: Vec<Quat>,
    shift: Vec3,
}

/// How long a blow pushes a man (seconds, most of it), and a bigger body
/// longer ([`crate::jitter::slower`]).
const BLOW_S: f32 = 0.06;
/// How soon a foot lets go of the ground, or takes hold of it (seconds).
const GRIP_S: f32 = 0.05;
/// Longest step the springs take at once (seconds).
const STEP: f32 = 1.0 / 60.0;
/// Further than this in one frame is a jump to another place, not a move (metres).
const JUMP_M: f32 = 4.0;

impl LifeState {
    /// The legs of the body.
    pub fn legs(&self) -> impl Iterator<Item = Leg> + '_ {
        self.settings.rig.legs.iter().map(Limb::joints)
    }

    pub fn new(settings: Liveliness) -> Self {
        let mut rng = SplitMix64::new(settings.seed ^ 0x11FE_11FE);
        let phase = rng.range(0.0, 100.0);
        let breath_at = rng.unit();
        let look_left = rng.range(0.5, 4.0);
        Self {
            rng,
            footwork: None,
            awake: 1.0,
            last: None,
            velocity: Vec3::ZERO,
            turning: 0.0,
            lean: Sprung::default(),
            bend: Sprung::default(),
            look: Sprung::default(),
            look_to: Vec3::ZERO,
            look_left,
            jolt: Sprung::default(),
            shove: Sprung::default(),
            blows: (Vec3::ZERO, Vec3::ZERO),
            grips: Vec::new(),
            blow: None,
            breath_at,
            effort: 0.0,
            clock: 0.0,
            phase,
            swings: Vec::new(),
            turns: vec![Quat::IDENTITY; settings.rig.joints],
            shift: Vec3::ZERO,
            settings,
        }
    }

    /// Slower for a big body, quicker for a small one: `pace` is what a body
    /// 1 m tall does.
    fn paced(&self, pace: f32, scale: f32) -> f32 {
        pace / (self.settings.rig.height * scale).clamp(0.15, 12.0).sqrt()
    }

    /// A blow lands: `push` is where it drives the body (model space, length
    /// 0 to 1), `at` where it hits (model space); the body is drawn at `scale`.
    pub fn strike(&mut self, at: Vec3, push: Vec3, scale: f32) {
        let h = self.settings.rig.height;
        let strength = push.length().min(1.5);
        let pace = self.paced(15.0, scale);
        let flat = Vec3::new(push.x, 0.0, push.z);
        self.blow = flat.try_normalize().or(self.blow);
        // Off its middle it spins the body; a blow dead on picks a side.
        let side = at.cross(push).y / h;
        let side = if side.abs() < 0.05 * strength {
            0.12 * strength * if self.rng.chance(0.5) { 1.0 } else { -1.0 }
        } else {
            side
        };
        let throw = Vec3::Y.cross(flat) * 0.42 + Vec3::Y * (side * 1.6).clamp(-0.45, 0.45);
        self.blows.0 += throw * pace;
        self.blows.1 += (flat * 0.11 - Vec3::Y * 0.035 * strength) * h * pace;
        self.effort = (self.effort + 0.3 * strength).min(1.0);
        self.look_left = self.look_left.max(1.5);
        self.look_to = Vec3::ZERO;
    }

    pub fn last_blow(&self) -> Option<Vec3> {
        self.blow
    }

    /// Takes the clips' pose and works out this frame's life in it.
    pub fn step(&mut self, dt: f32, to_world: Mat4, sk: &Skeleton, locals: &Locals, mood: Mood) {
        let rig = Arc::clone(&self.settings.rig);
        let scale = to_world.x_axis.truncate().length().max(1e-4);
        let Some(last) = self.last.replace(to_world) else {
            return;
        };
        if dt <= 0.0 {
            return;
        }
        let mut moved = to_world.w_axis.truncate() - last.w_axis.truncate();
        if moved.length() > JUMP_M {
            moved = Vec3::ZERO;
            self.swings.clear();
            self.velocity = Vec3::ZERO;
        }
        let gone = if mood.lifeless { -dt / 0.35 } else { dt / 0.35 };
        self.awake = (self.awake + gone).clamp(0.0, 1.0);
        self.body(dt, moved, last, to_world, scale, mood);
        self.place(dt, &rig, sk, locals, scale);
        self.hang(dt, moved, &rig, sk, locals, to_world, scale);
    }

    /// The body as a weight: lean, bend, blows, breath and restlessness.
    fn body(&mut self, dt: f32, moved: Vec3, last: Mat4, to_world: Mat4, scale: f32, mood: Mood) {
        let h = self.settings.rig.height * scale;
        let legs = self.settings.rig.legs.len();
        let turn = rotation_of(to_world);
        let ease = |tau: f32| 1.0 - (-dt / tau).exp();
        let before = self.velocity;
        self.velocity += (Vec3::new(moved.x, 0.0, moved.z) / dt - before) * ease(0.1);
        let gain = turn.inverse() * ((self.velocity - before) / dt);
        let spin = (turn * rotation_of(last).inverse()).to_scaled_axis().y / dt;
        self.turning += (spin - self.turning) * ease(0.09);
        let speed = self.velocity.length();
        let ahead = (turn.inverse() * self.velocity).z;

        let (most, share) = match legs {
            0 | 1 => (0.34, 0.7),
            2 => (0.24, 0.55),
            3 | 4 => (0.16, 0.35),
            _ => (0.10, 0.25),
        };
        let on = self.settings.weight;
        let into = Vec3::new(gain.x, 0.0, gain.z) * (share / 9.81)
            + Vec3::Z * (ahead / h.max(0.4).sqrt() * 0.02).clamp(-0.05, 0.09);
        let into = into.clamp_length_max(most) * on;
        let bend = (self.turning * 0.16).clamp(-0.6, 0.6) * on;
        let lean_pace = self.paced(9.0, scale);
        let hit_pace = self.paced(15.0, scale);
        let blow_s = BLOW_S * crate::jitter::slower(h);
        let steps = (dt / STEP).ceil().max(1.0);
        for _ in 0..steps as u32 {
            let dt = dt / steps;
            let lands = 1.0 - (-dt / blow_s).exp();
            let (throw, push) = self.blows;
            self.jolt.v += throw * lands;
            self.shove.v += push * lands;
            self.blows = (throw * (1.0 - lands), push * (1.0 - lands));
            self.lean.step(into, lean_pace, 0.5, dt);
            self.bend.step(Vec3::Y * bend, lean_pace * 1.2, 0.7, dt);
            self.look
                .step(self.look_to, self.paced(6.0, scale), 0.9, dt);
            self.jolt.step(Vec3::ZERO, hit_pace, 0.42, dt);
            self.shove.step(Vec3::ZERO, hit_pace, 0.5, dt);
        }

        // Breath comes faster after effort and slows down again.
        let work = if mood.busy {
            1.0
        } else {
            (speed / (4.0 * h.sqrt())).min(1.0)
        };
        self.effort += (work - self.effort) * ease(if work > self.effort { 2.5 } else { 6.0 });
        let rate = 0.27 / h.clamp(0.3, 9.0).sqrt() * (1.0 + 1.9 * self.effort);
        self.breath_at = (self.breath_at + dt * rate).fract();
        self.clock += dt;

        // Standing about, it looks here and there and forgets it again.
        self.look_left -= dt;
        if self.look_left <= 0.0 {
            let idle = speed < 0.3 && !mood.busy;
            let away = idle && self.rng.chance(0.6);
            self.look_to = if away {
                Vec3::new(
                    self.rng.range(-0.12, 0.16),
                    self.rng.range(-0.75, 0.75),
                    0.0,
                )
            } else {
                Vec3::ZERO
            };
            self.look_left = self.rng.range(0.8, if away { 2.6 } else { 5.0 }) * h.max(0.5).sqrt();
        }
        if mood.busy || speed > 0.5 {
            self.look_to = Vec3::ZERO;
        }
    }

    /// A foot on the ground stays there. One in the air goes with the body:
    /// held back, its leg would be pulled straight and let go.
    fn grip(&mut self, dt: f32, globals: &[Mat4], scale: f32) {
        let rig = &self.settings.rig;
        let fresh = self.grips.len() != rig.legs.len();
        self.grips.resize(rig.legs.len(), 0.0);
        let grip_s = GRIP_S * crate::jitter::slower(rig.height * scale);
        let goes = if fresh {
            1.0
        } else {
            1.0 - (-dt / grip_s).exp()
        };
        for (leg, grip) in rig.legs.iter().zip(&mut self.grips) {
            let up = globals[leg.end].transform_point3(leg.tip).y - leg.stands.y;
            let on = 1.0 - crate::ease::smoothstep(0.0, 0.4, up / rig.leg);
            *grip += (on - *grip) * goes;
        }
    }

    /// Lays the body's state on its joints: `turns` for the trunk, `shift`.
    fn place(&mut self, dt: f32, rig: &LifeRig, sk: &Skeleton, locals: &Locals, scale: f32) {
        let mut globals = Vec::new();
        globals_from_locals(sk, locals, &mut globals);
        self.grip(dt, &globals, scale);
        let h = rig.height;
        let speed = self.velocity.length() / (h * scale).sqrt();
        let still = (1.0 - speed / 0.8).clamp(0.0, 1.0);
        let moving = (speed / 1.2).clamp(0.0, 1.0) * self.settings.weight;
        let stride = Stride::of(rig, &globals, moving);

        // Two slow waves that never quite repeat.
        let t = self.clock / (h * scale).max(0.3).sqrt() + self.phase;
        let sway = Vec2::new(
            (t * 0.83).sin() + 0.6 * (t * 1.37 + 1.0).sin(),
            (t * 0.61 + 2.0).sin() + 0.6 * (t * 1.13).sin(),
        ) * (0.6 * still * self.settings.fidget);
        let breath = (self.breath_at * std::f32::consts::TAU).sin()
            * self.settings.breath
            * (0.018 + 0.035 * self.effort);
        let hover = if rig.plan != BodyPlan::Floating {
            0.0
        } else {
            0.012 * h * (t * 1.9).sin()
        };

        let lean = self.lean.x + Vec3::new(sway.x * 0.014, 0.0, sway.y * 0.008);
        let whole = Vec3::Y.cross(lean) + self.jolt.x * 0.3 + stride.body;
        let shift = Vec3::new(sway.x * 0.008 * h, 0.0, 0.0)
            + self.shove.x
            + Vec3::Y * (hover + stride.rise * h + breath * 0.06 * h - lean.length() * 0.04 * h);

        // Shares of the back and the neck, each joint's own part of the turn.
        let back = self.jolt.x * 0.7 + self.bend.x * 0.6 + stride.chest - Vec3::X * breath
            // The chest stays a little upright while the legs lean.
            - Vec3::Y.cross(self.lean.x) * 0.25;
        // The head keeps level and leads the turn.
        let head = self.bend.x * 0.7 + self.look.x * self.settings.fidget + Vec3::X * breath * 0.8
            - (whole + stride.chest) * 0.5;
        self.turns.fill(Quat::IDENTITY);
        // A serpent lies on its tail: its back does what a body on legs does.
        let (whole, back) = match rig.plan {
            BodyPlan::Serpent => (Vec3::ZERO, whole + back),
            _ if rig.spine.is_empty() => (whole + back * 0.5, Vec3::ZERO),
            _ => (whole, back),
        };
        let on = self.awake;
        self.turns[rig.body] = Quat::from_scaled_axis(whole * on);
        share_turn(
            &rig.spine,
            Quat::from_scaled_axis(back * on),
            &mut self.turns,
        );
        share_turn(
            &rig.neck,
            Quat::from_scaled_axis(head * on),
            &mut self.turns,
        );
        // A body on legs leans about its feet, any other about itself.
        let at = globals[rig.body].w_axis.truncate();
        let about = if rig.legged() {
            Quat::from_scaled_axis(whole * self.awake) * at - at
        } else {
            Vec3::ZERO
        };
        self.shift = about + shift * self.awake;
        if let Some(steps) = &self.footwork {
            steps.carry(rig, &mut self.turns, &mut self.shift);
        }
    }

    /// Everything that hangs follows the body late. Also turns `turns` from
    /// the model's space into each joint's parent's, where [`Self::apply`]
    /// uses them.
    #[allow(clippy::too_many_arguments)]
    fn hang(
        &mut self,
        dt: f32,
        moved: Vec3,
        rig: &LifeRig,
        sk: &Skeleton,
        locals: &Locals,
        to_world: Mat4,
        scale: f32,
    ) {
        let world_turn = rotation_of(to_world);
        let fresh = self.swings.len() != rig.soft.len();
        if fresh {
            self.swings = vec![Swing::default(); rig.soft.len()];
        }
        let amount = self.settings.swing * self.awake;
        let mut soft = rig.soft.iter().enumerate().peekable();
        let n = sk.parents.len();
        let mut globals: Vec<Mat4> = Vec::with_capacity(n);
        let mut facing: Vec<Quat> = Vec::with_capacity(n);
        for (j, &(mut t, r, s)) in locals.iter().enumerate().take(n) {
            let (parent, turned) = match sk.parents[j] {
                Some(p) => (globals[p], facing[p]),
                None => (
                    sk.root_transforms.get(j).copied().unwrap_or(Mat4::IDENTITY),
                    root_turn(sk, j),
                ),
            };
            if j == rig.body {
                t += parent.inverse().transform_vector3(self.shift);
            }
            let mut turn = turned.inverse() * self.turns[j] * turned;
            let mut mat = parent * Mat4::from_scale_rotation_translation(s, turn * r, t);
            if let Some((i, part)) = soft.next_if(|(_, p)| p.joint == j) {
                let pace = self.paced(part.pace, scale);
                let more = self.swings[i].follow(part, mat, to_world, moved, dt, pace, fresh);
                let more = world_turn.inverse() * more * world_turn;
                let more = Quat::IDENTITY.slerp(more, amount.min(1.0));
                turn = turned.inverse() * more * turned * turn;
                mat = parent * Mat4::from_scale_rotation_translation(s, turn * r, t);
            }
            self.turns[j] = turn.normalize();
            globals.push(mat);
            facing.push((turned * turn * r).normalize());
        }
    }

    /// Lays this frame's life on a pose. Pure: the same pose gives the same.
    pub fn apply(&self, sk: &Skeleton, locals: &mut Locals, globals: &mut Vec<Mat4>) {
        let rig = &self.settings.rig;
        if self.last.is_none() || locals.len() != self.turns.len() {
            return;
        }
        let stand: Vec<(Vec3, Quat)> = rig
            .legs
            .iter()
            .map(|l| {
                (
                    globals[l.end].transform_point3(l.tip),
                    rotation_of(globals[l.end]),
                )
            })
            .collect();
        let above = sk.parents[rig.body].map_or_else(
            || {
                sk.root_transforms
                    .get(rig.body)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
            },
            |p| globals[p],
        );
        locals[rig.body].0 += above.inverse().transform_vector3(self.shift);
        for (l, turn) in locals.iter_mut().zip(&self.turns) {
            l.1 = (*turn * l.1).normalize();
        }
        globals_from_locals(sk, locals, globals);
        for ((leg, &on), (at, facing)) in rig.legs.iter().zip(&self.grips).zip(stand) {
            let carried = globals[leg.end].transform_point3(leg.tip);
            let turned = rotation_of(globals[leg.end]);
            let (at, facing) = (carried.lerp(at, on), turned.slerp(facing, on));
            if let Some(steps) = &self.footwork {
                let (at, facing) = steps.place(leg, at, facing, rig.leg);
                set_foot(sk, leg, at, facing, locals, globals);
            } else {
                hold(sk, leg, at, facing, locals, globals);
            }
        }
    }
}

/// Bends a chain of joints by `turn` in all.
pub(crate) fn share_turn(chain: &[usize], turn: Quat, turns: &mut [Quat]) {
    let part = Quat::IDENTITY.slerp(turn, 1.0 / chain.len().max(1) as f32);
    for &j in chain {
        turns[j] = part;
    }
}

impl Swing {
    /// Moves the tip on and returns the turn (in the world) that points the
    /// joint at it.
    #[allow(clippy::too_many_arguments)]
    fn follow(
        &mut self,
        part: &Soft,
        joint: Mat4,
        to_world: Mat4,
        moved: Vec3,
        dt: f32,
        pace: f32,
        fresh: bool,
    ) -> Quat {
        let base = to_world.transform_point3(joint.w_axis.truncate());
        let want = to_world.transform_point3(joint.transform_point3(part.tip));
        if fresh {
            *self = Self {
                at: want,
                want,
                v: Vec3::ZERO,
            };
            return Quat::IDENTITY;
        }
        // Most of the way it is carried along: only what the body does beyond
        // going steadily is left behind.
        let carried = moved * 0.94;
        self.at += carried;
        let from = self.want + carried;
        let steps = (dt / STEP).ceil().max(1.0);
        for i in 1..=steps as u32 {
            let to = from.lerp(want, i as f32 / steps);
            let dt = dt / steps;
            self.v += ((to - self.at) * pace * pace - self.v * (2.0 * part.damping * pace)) * dt;
            self.at += self.v * dt;
        }
        self.want = want;
        let (aim, len) = (want - base, (want - base).length());
        let now = (self.at - base).normalize_or(aim / len.max(1e-6));
        let (axis, angle) = Quat::from_rotation_arc(aim / len.max(1e-6), now).to_axis_angle();
        // A soft end to the reach: it slows down toward it, never knocks on it.
        let held = part.limit * (angle / part.limit).tanh();
        let turn = Quat::from_axis_angle(axis, held);
        self.at = base + turn * aim;
        turn
    }
}

/// What the legs of the clip say the trunk should do: hips and shoulders go
/// with them, the body sinks as they spread, the back of a galloping beast
/// folds and stretches.
#[derive(Clone, Copy, Debug, Default)]
struct Stride {
    body: Vec3,
    chest: Vec3,
    /// Up or down, in body heights.
    rise: f32,
}

impl Stride {
    fn of(rig: &LifeRig, globals: &[Mat4], amount: f32) -> Self {
        if amount <= 0.0 || !matches!(rig.legs.len(), 2 | 4) {
            return Self::default();
        }
        // Each leg: how far its foot is ahead of where it stands, and lifted.
        let off = |l: &Limb| (globals[l.end].transform_point3(l.tip) - l.stands) / rig.height;
        // A pair: (left ahead of right, both ahead, left above right).
        let pair = |a: &Limb, b: &Limb| {
            let (l, r) = if a.stands.x > b.stands.x {
                (a, b)
            } else {
                (b, a)
            };
            let (l, r) = (off(l), off(r));
            Vec3::new(l.z - r.z, (l.z + r.z) * 0.5, l.y - r.y)
        };
        let mut legs = rig.legs.clone();
        legs.sort_by(|a, b| a.stands.z.total_cmp(&b.stands.z));
        let rear = pair(&legs[0], &legs[1]);
        let yaw = |p: Vec3| -Vec3::Y * (p.x * 0.45).clamp(-0.2, 0.2);
        let roll = |p: Vec3| Vec3::Z * (p.z * 0.35).clamp(-0.09, 0.09);
        let spread = rear.x * rear.x;
        if legs.len() == 2 {
            return Self {
                body: (yaw(rear) + roll(rear)) * amount,
                chest: (yaw(rear) * -2.1 - roll(rear) * 1.4) * amount,
                rise: -(spread * 0.10).min(0.04) * amount,
            };
        }
        let front = pair(&legs[2], &legs[3]);
        // Hind feet forward under the body and fore feet back: the back is round.
        let gather = ((rear.y - front.y) * 0.45).clamp(-0.2, 0.2);
        Self {
            body: (yaw(rear) * 0.6 + roll(rear) - Vec3::X * gather * 0.5) * amount,
            chest: (yaw(front) * 0.6 - yaw(rear) * 0.6 + roll(front) + Vec3::X * gather) * amount,
            rise: (gather * 0.1 - (spread * 0.05).min(0.03)) * amount,
        }
    }
}

/// Bends a leg so that its foot stands at `at`, facing as it did.
pub(crate) fn hold(
    sk: &Skeleton,
    leg: &Limb,
    at: Vec3,
    facing: Quat,
    locals: &mut Locals,
    globals: &mut [Mat4],
) {
    crate::anim::right_knee(sk, leg.joints(), locals, globals);
    set_foot(sk, leg, at, facing, locals, globals);
}

/// [`hold`] for a leg whose knee is right as it is.
pub(crate) fn set_foot(
    sk: &Skeleton,
    leg: &Limb,
    at: Vec3,
    facing: Quat,
    locals: &mut Locals,
    globals: &mut [Mat4],
) {
    crate::anim::bend_to(sk, leg.joints(), at, locals, globals);
    if leg.end != leg.lower {
        let above = sk.parents[leg.end].map_or(Quat::IDENTITY, |p| rotation_of(globals[p]));
        locals[leg.end].1 = (above.inverse() * facing).normalize();
        refresh_below(sk, locals, globals, leg.end);
    }
}
