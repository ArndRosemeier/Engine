//! One step of each diagonal pair per cycle. The heading and the stance
//! come from the same clock, including when a distant herd comes into view.
use super::{share_turn, LifeRig, LifeState, Limb, Liveliness};
use crate::anim::Animator;
use crate::ease::ease;
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

/// How much of the change in heading can be completed while moving.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Goal {
    Watch,
    Walk { distance: f32 },
    Flee,
}

impl Goal {
    fn arc(self, rig: &LifeRig) -> f32 {
        match self {
            Self::Watch => 0.,
            Self::Flee => 75.,
            // Inside the turning circle, pivot first to avoid orbiting the goal.
            Self::Walk { distance } => (Turning::arc_limit(rig, distance) * 0.4).min(55.),
        }
    }
}

/// Mutate only via Turning::advance, travel and rest.
#[derive(Clone, Debug, Default)]
pub(crate) struct Turning {
    pivot: Option<Pivot>,
    pose: Footwork,
}

/// Mutate only via Pivot::step. Angles in degrees, time in cycles.
#[derive(Clone, Debug)]
struct Pivot {
    angle: f32,
    cycle_s: f32,
    cycles: f32,
    time: f32,
    goal: Goal,
}

impl Pivot {
    fn new(rig: &LifeRig, error: f32, goal: Goal, speed: f32) -> Self {
        // A long stance needs smaller angular steps for the same leg reach.
        let reach = radius(rig);
        let span = (0.36 * rig.leg / reach).to_degrees().clamp(10., 29.);
        let angle = error.signum() * (error.abs() - goal.arc(rig));
        let cycles = (angle.abs() / span).ceil().max(1.);
        let angle = angle / cycles;
        let cycle_s = (angle.abs() / speed).max(if goal == Goal::Flee { 0.3 } else { 0.4 });
        Self {
            angle,
            cycle_s,
            cycles,
            goal,
            // Look first, even before a quick getaway.
            time: -if goal == Goal::Flee { 0.07 } else { 0.19 } / cycle_s,
        }
    }

    fn step(&mut self, dt: f32, goal: Goal, feet: &mut Footwork) -> f32 {
        // Interrupted by flight: finish setting the raised feet down.
        if goal != self.goal {
            self.cycles = self.time.max(0.).ceil();
        }
        let old = self.time.max(0.);
        self.time = (self.time + dt / self.cycle_s).min(self.cycles);
        let now = self.time.max(0.);
        let phase = now.fract();
        // The middle of the body follows the two supports, slowing a little
        // each time the weight passes between diagonals.
        let body = |t: f32| t.floor() + 0.45 * t.fract() + 0.55 * ease(t.fract());
        feet.phase = phase;
        feet.step = self.angle.to_radians();
        feet.body = body(phase);
        (body(now) - body(old)) * self.angle
    }
}

fn radius(rig: &LifeRig) -> f32 {
    rig.legs
        .iter()
        .map(|l| l.stands.with_y(0.).length())
        .fold(0.01, f32::max)
}

impl Turning {
    #[cfg(test)]
    pub(crate) fn paw(&self, leg: &Limb, length: f32) -> Vec3 {
        self.pose.place(leg, leg.stands, Quat::IDENTITY, length).0
    }

    pub(crate) fn stepping(&self) -> bool {
        self.pivot.is_some()
    }

    /// What remains of the heading error after the pivot can be taken on
    /// the move (arc), or with the neck alone while watching (arc zero).
    pub(crate) fn advance(
        &mut self,
        rig: &LifeRig,
        error: f32,
        goal: Goal,
        speed: f32,
        dt: f32,
    ) -> f32 {
        let gaze = error.clamp(-32., 32.).to_radians();
        self.pose.look += (gaze - self.pose.look) * (1. - (-dt / 0.115).exp());
        let plan = |remaining: f32| {
            (remaining.abs() > goal.arc(rig) + 18.).then(|| Pivot::new(rig, remaining, goal, speed))
        };
        if self.pivot.is_none() {
            self.pivot = plan(error);
        }
        let Some(p) = &mut self.pivot else {
            return 0.;
        };
        let yaw = p.step(dt, goal, &mut self.pose);
        if p.time >= p.cycles {
            // A scare can reverse a turn. Decide before returning control to
            // the run clip, or the animal lunges for one frame between steps.
            self.pivot = plan(error - yaw);
            self.pose.step = 0.;
        }
        yaw
    }

    pub(crate) fn rest(&mut self, dt: f32) {
        self.pivot = None;
        self.pose.step = 0.;
        self.pose.look *= (-dt / 0.16).exp();
    }

    /// No tighter than the circle through the paws, even on a slow walk.
    pub(crate) fn arc_limit(rig: &LifeRig, distance: f32) -> f32 {
        (distance / (1.35 * radius(rig))).to_degrees()
    }

    pub(crate) fn travel(&mut self, degrees: f32, distance: f32, dt: f32, rig: &LifeRig) {
        let limit = 0.8 / radius(rig);
        let curve = if distance > 1e-5 {
            (degrees.to_radians() / distance).clamp(-limit, limit)
        } else {
            0.
        };
        self.pose.curve += (curve - self.pose.curve) * (1. - (-dt / 0.12).exp());
    }

    /// Only close, turning characters pay for a pose. Leave the loop and
    /// its clock alone so a turn cannot restart a walk or a fidget.
    pub(crate) fn animate(&self, animator: &mut Animator, rig: &Arc<LifeRig>, last: Mat4) {
        let amount = (self.pose.look.abs() * 5. + self.pose.curve.abs() * rig.leg).min(1.);
        if self.pivot.is_none() && amount < 0.002 {
            if animator.life.take().is_some() {
                animator.invalidate_fk();
            }
            return;
        }
        let life = animator.life.get_or_insert_with(|| {
            let mut life = LifeState::new(Liveliness {
                rig: rig.clone(),
                seed: 0,
                weight: 0.,
                swing: 0.,
                breath: 0.,
                fidget: 0.,
            });
            life.last = Some(last);
            Box::new(life)
        });
        life.settings.swing = 0.24 * amount;
        life.footwork = Some(self.pose);
    }
}

/// Local offsets over the clip. Mutate only via Turning.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Footwork {
    look: f32,
    phase: f32,
    step: f32,
    body: f32,
    curve: f32,
}

impl Footwork {
    pub(super) fn carry(&self, rig: &LifeRig, turns: &mut [Quat], shift: &mut Vec3) {
        let yaw = |a| Quat::from_rotation_y(a);
        let lead = self.look * 0.24;
        let hips = -self.look * 0.065;
        turns[rig.body] *= yaw(hips);
        share_turn(&rig.spine, yaw(lead), turns);
        share_turn(&rig.neck, yaw(self.look - lead - hips), turns);
        let wave = self.phase * std::f32::consts::TAU;
        let weight = self.step * wave.sin();
        shift.x -= rig.leg * weight * 0.07;
        shift.y -= rig.leg * weight.abs() * 0.09;
    }

    pub(super) fn place(&self, leg: &Limb, at: Vec3, facing: Quat, length: f32) -> (Vec3, Quat) {
        let p = leg.stands;
        // A planted foot turns back exactly as far as the body turns.
        // On the swing it traces the arc to its next foothold.
        let first = p.x * p.z * self.step >= 0.;
        let swing = (self.phase * 2. - if first { 0. } else { 1. }).clamp(0., 1.);
        let lift = (swing * std::f32::consts::PI).sin().powi(2);
        let pivot = (ease(swing) - self.body) * self.step;
        // The forward excursion of the clip corresponds to this much yaw
        // along a curve. The outside paw travels farther than the inside one.
        let stride = ((at.z - p.z) * self.curve).clamp(-0.25, 0.25);
        let turn = Quat::from_rotation_y(pivot + stride);
        let up = length * lift * (self.step.abs() * 0.39).min(0.15);
        (turn * at + Vec3::Y * up, turn * facing)
    }
}
