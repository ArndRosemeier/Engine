//! Any body on the ground as it is, not as if it were level: feet stand on a
//! slope and on a step, a body on four legs tips with the hill, a slime and a
//! snake lie on it, and so does whatever has died there.
//!
//! [`crate::anim::FootIk`] does this for the two feet of a person. This is for
//! any [`LifeRig`], however many legs it has. Turn it on with
//! [`crate::world::World::set_footing`].

use crate::anim::{globals_from_locals, refresh_below, rotation_of, Skeleton};
use crate::anim_life::set_foot;
use crate::anim_life_rig::{root_turn, BodyPlan, LifeRig};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

type Locals = [(Vec3, Quat, Vec3)];

/// How soon a body follows the ground under it (seconds), and a foot that
/// comes to stand higher.
const FOLLOW_S: f32 = 0.09;
const UP_S: f32 = 0.03;
/// How soon a foot that comes down finds its height on the slope (seconds).
const SWING_S: f32 = 0.03;
/// How soon the dead lie down on the slope.
const FALLS_S: f32 = 0.35;
/// The steepest ground a body tips to (radians).
const STEEPEST: f32 = 0.7;
/// How far a foot is moved up or down at most, of the leg's length.
const REACH: f32 = 0.55;
/// How far a body sinks at most so that its lowest foot stands, of the leg.
const SINKS: f32 = 0.25;
/// A point is asked for again when it has moved so far (metres).
const MOVED_M: f32 = 0.015;
/// Further than this in one frame is another place, not a step (metres).
const JUMP_M: f32 = 4.0;
/// And however still it is after so many frames.
const ASK_AGAIN: u32 = 40;

/// The ground at one point: where it was asked for and what it was.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ask {
    pub at: Vec3,
    asked: Option<Vec3>,
    /// Frames since then.
    age: u32,
    pub ground: Option<f32>,
    /// How far over and under the body's place it is looked for (metres).
    pub deep: f32,
}

impl Ask {
    fn new() -> Self {
        Self {
            at: Vec3::ZERO,
            asked: None,
            age: 0,
            ground: None,
            deep: 0.0,
        }
    }

    pub fn due(&self) -> bool {
        self.age >= ASK_AGAIN
            || self
                .asked
                .is_none_or(|a| (a - self.at).abs().max_element() > MOVED_M)
    }

    pub fn answer(&mut self, ground: Option<f32>) {
        (self.asked, self.age, self.ground) = (Some(self.at), 0, ground);
    }
}

/// One foot: what the ground did to it this frame.
#[derive(Clone, Copy, Debug, Default)]
struct Foot {
    /// How much higher than the slope round the body the ground is under heel
    /// and toe (metres), as followed. On an even slope that is nothing, however
    /// fast a foot goes up it.
    over: Option<[f32; 2]>,
    /// How much higher than in the clip the foot goes, as followed (model space).
    goes: Option<f32>,
    /// How the pose's foot is moved and turned (model space).
    moved: Vec3,
    turned: Quat,
}

/// How one body stands on the ground.
#[derive(Clone, Debug)]
pub(crate) struct Footing {
    rig: Arc<LifeRig>,
    /// The ground at the body's place, round its middle (ahead, behind, left,
    /// right) and under every heel and toe.
    pub asks: Vec<Ask>,
    pub patch: Option<(Vec3, u64, crate::ground_probe::GroundPatch)>,
    feet: Vec<Foot>,
    /// 1 on its feet, going to 0 as it dies.
    alive: f32,
    /// 1 on the ground, 0 in the air.
    down: f32,
    /// The slope round it: up over the world's x and z, and in `y` how far it
    /// passes over the body's place (metres); `None` before the first look. In
    /// the world, so that a body that turns on it has nothing to follow.
    slope: Option<Vec3>,
    /// That slope as the body is tipped to it: up over left and over ahead, and
    /// in `y` how far its place is raised (model space).
    tipped: Vec3,
    /// The body lowered so that every foot can reach (model space).
    drop: f32,
    /// Where it was: far from there it has not walked, it begins anew.
    last: Vec3,
}

impl Footing {
    pub fn new(rig: Arc<LifeRig>) -> Self {
        Self {
            asks: vec![Ask::new(); 5 + 2 * rig.legs.len()],
            feet: vec![Foot::default(); rig.legs.len()],
            patch: None,
            alive: 1.0,
            down: 1.0,
            slope: None,
            tipped: Vec3::ZERO,
            drop: 0.0,
            last: Vec3::ZERO,
            rig,
        }
    }

    /// How far from its place the body looks at the ground (model space).
    pub fn reach(&self) -> f32 {
        self.rig.height * 1.2 + self.rig.leg
    }

    /// How far over and under its place the ground counts (model space).
    fn depth(&self) -> f32 {
        self.rig.leg.max(self.rig.measure) * REACH
    }

    /// Half its length and half its width on the ground, as it stands or lies.
    fn half(&self) -> (f32, f32) {
        let lies = self.rig.height * 0.35;
        let (mut long, mut wide) = (0.0f32, 0.0f32);
        for l in &self.rig.legs {
            long = long.max(l.stands.z.abs());
            wide = wide.max(l.stands.x.abs());
        }
        if self.rig.legs.is_empty() {
            (long, wide) = (self.rig.measure * 0.7, self.rig.measure * 0.5);
        }
        let dead = 1.0 - self.alive;
        let least = self.rig.height * 0.1;
        (
            long.max(least) + (lies - long.max(least)).max(0.0) * dead,
            wide.max(least) + (lies - wide.max(least)).max(0.0) * dead,
        )
    }

    /// Where its middle is, over the ground: its place, and the body itself
    /// once it lies somewhere beside that.
    fn middle(&self, globals: &[Mat4]) -> Vec3 {
        let body = globals[self.rig.body].w_axis.truncate();
        body.with_y(0.0) * (1.0 - self.alive)
    }

    /// Says where the ground has to be known, for the pose `globals`.
    pub fn look(&mut self, globals: &[Mat4], to_world: Mat4) {
        let deep = self.depth() * to_world.y_axis.truncate().length();
        let middle = self.middle(globals);
        let (long, wide) = self.half();
        let round = [
            Vec3::Z * long,
            -Vec3::Z * long,
            Vec3::X * wide,
            -Vec3::X * wide,
        ];
        let mut at = vec![Vec3::ZERO];
        at.extend(round.map(|r| middle + r));
        for l in &self.rig.legs {
            at.extend(l.sole.map(|s| globals[l.end].transform_point3(s)));
        }
        for (ask, at) in self.asks.iter_mut().zip(at) {
            ask.age += 1;
            // Its height is its place's: only where it is counts.
            let up = to_world.w_axis.y;
            ask.at = to_world.transform_point3(at).with_y(up);
            // Out from its place a slope goes up and down by more.
            let out = ask.at.distance(to_world.w_axis.truncate());
            ask.deep = deep.max(out * STEEPEST.tan());
        }
    }

    /// Follows the ground that was found, for the pose `globals`.
    pub fn settle(&mut self, globals: &[Mat4], to_world: Mat4, lifeless: bool, dt: f32) {
        let scale = to_world.y_axis.truncate().length().max(1e-4);
        let at = to_world.w_axis.truncate();
        let place = at.y;
        if std::mem::replace(&mut self.last, at).distance(at) > JUMP_M {
            self.slope = None;
            self.feet.fill(Foot::default());
        }
        let first = self.slope.is_none();
        if first {
            self.alive = if lifeless { 0.0 } else { 1.0 };
        }
        let ease = |s: f32| if first { 1.0 } else { 1.0 - (-dt / s).exp() };
        let big = crate::jitter::slower(self.rig.height * scale);
        let step = dt / (FALLS_S * big);
        self.alive = (self.alive + if lifeless { -step } else { step }).clamp(0.0, 1.0);
        // A body far over the ground (a jump, a flight, a swim) is left alone.
        let depth = self.depth();
        let near = self.asks[0].ground.map_or(0.0, |g| {
            let off = (g - place).abs() / scale;
            1.0 - crate::ease::smoothstep(0.35, 0.8, off / depth)
        });
        self.down += (near - self.down) * ease(FOLLOW_S * big);

        let found = self.found(at, scale);
        let was = self.slope.unwrap_or(found);
        let slope = was + (found - was) * ease(FOLLOW_S * big);
        self.slope = Some(slope);
        let share = match self.rig.plan {
            BodyPlan::Floating => 0.0,
            // On two legs one stands upright on any slope.
            BodyPlan::Biped => 1.0 - self.alive,
            _ => 1.0,
        };
        let over = |axis: Vec3| axis.normalize_or_zero().dot(slope.with_y(0.0));
        let (left, ahead) = (to_world.x_axis.truncate(), to_world.z_axis.truncate());
        self.tipped = Vec3::new(over(left), slope.y / scale, over(ahead)) * share * self.down;
        let swing = ease(SWING_S * big);
        self.stand(
            globals,
            to_world,
            [ease(FOLLOW_S * big), ease(UP_S * big), swing],
        );
    }

    /// How the ground lies round the body ([`Self::slope`]).
    fn found(&self, at: Vec3, scale: f32) -> Vec3 {
        let mut round = [Vec3::ZERO; 4];
        for (r, ask) in round.iter_mut().zip(&self.asks[1..5]) {
            let (Some(p), Some(g)) = (ask.asked, ask.ground) else {
                // An edge: it hangs over it as it stood.
                return Vec3::ZERO;
            };
            *r = (p - at).with_y(g - at.y);
        }
        let [front, back, left, right] = round;
        // The plane through both of its lengths, whichever way it faces.
        let (long, wide) = (front - back, left - right);
        let level = long.x * wide.z - long.z * wide.x;
        if level.abs() < 1e-6 * scale * scale {
            return Vec3::ZERO;
        }
        let steep = Vec3::new(
            (long.y * wide.z - long.z * wide.y) / level,
            0.0,
            (long.x * wide.y - long.y * wide.x) / level,
        )
        .clamp_length_max(STEEPEST.tan());
        let middle = round.iter().sum::<Vec3>() / 4.0;
        steep.with_y(middle.y - steep.dot(middle))
    }

    /// How the whole body is tipped, and raised at its place.
    fn tip(&self) -> (Quat, Vec3) {
        let s = self.tipped;
        let up = Vec3::new(-s.x, 1.0, -s.z).normalize();
        (Quat::from_rotation_arc(Vec3::Y, up), Vec3::Y * s.y)
    }

    /// Sets every foot on the ground under it.
    fn stand(&mut self, globals: &[Mat4], to_world: Mat4, [down, up, swing]: [f32; 3]) {
        let (tip, raised) = self.tip();
        let scale = to_world.y_axis.truncate().length().max(1e-4);
        let at_world = to_world.w_axis.truncate();
        let slope = self.slope.unwrap_or_default();
        let lies = |p: Vec3| {
            let off = p - at_world;
            at_world.y + slope.y + slope.x * off.x + slope.z * off.z
        };
        let depth = self.depth();
        let on = self.alive * self.down;
        // Of each foot: how far the ground raises it over the tipped body, how
        // much it stands, and how far the clip lifts it.
        let mut raises = Vec::with_capacity(self.feet.len());
        for (i, (leg, foot)) in self.rig.legs.iter().zip(&mut self.feet).enumerate() {
            let g = globals[leg.end];
            let at = g.transform_point3(leg.tip);
            let sole = leg.sole.map(|s| g.transform_point3(s));
            let lifted = sole[0].y.min(sole[1].y);
            let tipped = tip * at + raised;
            let asks = &self.asks[5 + 2 * i..7 + 2 * i];
            // Nothing under it: as if the slope went on.
            let now = [0, 1].map(|k| match (asks[k].asked, asks[k].ground) {
                (Some(p), Some(g)) => g - lies(p),
                _ => 0.0,
            });
            let was = foot.over.unwrap_or(now);
            let over = [0, 1].map(|k| {
                let k_to = if now[k] > was[k] { up } else { down };
                was[k] + (now[k] - was[k]) * k_to
            });
            foot.over = Some(over);
            let [heel, toe] = [0, 1].map(|k| {
                let slope = (lies(asks[k].at) - at_world.y) / scale;
                slope + (over[k] / scale).clamp(-depth, depth)
            });
            // A foot that stands lies along the ground; one in the air is
            // carried as the clip has it.
            let stands = 1.0 - crate::ease::smoothstep(0.0, 0.3, lifted / self.rig.leg);
            let near = 1.0 - crate::ease::smoothstep(0.0, 0.5, lifted / self.rig.leg);
            let long = sole[1] - sole[0];
            let flat = long.with_y(0.0);
            // One on the tips of its toes points nowhere along the ground.
            let level = flat.length() / long.length().max(1e-5);
            let points = crate::ease::smoothstep(0.3, 0.7, level);
            let turned = if points > 0.0 {
                let steep = ((toe - heel) / flat.length()).clamp(-0.7, 0.7);
                let axis = flat.cross(Vec3::Y).normalize_or(Vec3::X);
                Quat::from_axis_angle(axis, steep.atan() * near * points)
            } else {
                Quat::IDENTITY
            };
            // How high the ankle has to be for heel and toe to clear theirs by
            // as much as they clear the clip's floor: level ground changes
            // nothing.
            let high = [heel, toe]
                .into_iter()
                .zip(sole)
                .map(|(g, s)| g - (turned * (s - at)).y)
                .fold(f32::MIN, f32::max)
                + lifted;
            raises.push(((high - tipped.y) * on, stands, lifted.max(0.0) * on));
            *foot = Foot {
                over: foot.over,
                goes: foot.goes,
                moved: tipped - at,
                turned: Quat::IDENTITY
                    .slerp(tip, 1.0 - on)
                    .slerp(turned * tip_of(tip, 1.0 - near), on),
            };
        }
        // The body goes with the lowest foot it stands on, a foot in the air
        // goes with the body, and never through the ground.
        let lowest = (raises.iter())
            .map(|(raise, stands, _)| raise * stands)
            .reduce(f32::min)
            .unwrap_or(0.0)
            // Short legs fold only so far: then the lowest foot hangs.
            .max(-SINKS * self.rig.leg);
        self.drop += (lowest - self.drop) * down;
        for (foot, (raise, stands, lifted)) in self.feet.iter_mut().zip(raises) {
            let goes = self.drop + (raise - self.drop) * stands;
            let to = goes.max(raise - lifted);
            let was = foot.goes.unwrap_or(to);
            let now = was + (to - was) * swing;
            foot.goes = Some(now);
            foot.moved.y += now;
        }
    }

    /// Whether it changes nothing: level ground and feet on it.
    fn idle(&self) -> bool {
        let still = |f: &Foot| f.moved.length() < 1e-5 && f.turned.w.abs() > 1.0 - 1e-7;
        self.tipped.length() < 1e-5 && self.drop.abs() < 1e-5 && self.feet.iter().all(still)
    }

    /// Lays it on a pose. Pure: the same pose gives the same.
    pub fn apply(&self, sk: &Skeleton, locals: &mut Locals, globals: &mut Vec<Mat4>) {
        if self.slope.is_none() || self.idle() {
            return;
        }
        let stood: Vec<(Vec3, Quat)> = (self.rig.legs.iter())
            .map(|l| {
                let g = globals[l.end];
                (g.transform_point3(l.tip), rotation_of(g))
            })
            .collect();
        let (tip, raised) = self.tip();
        for j in (0..locals.len()).filter(|&j| sk.parents[j].is_none()) {
            // What holds everything turns about the body's place.
            let above = sk.root_transforms.get(j).copied().unwrap_or(Mat4::IDENTITY);
            let l = &mut locals[j];
            let at = above.transform_point3(l.0);
            l.0 = above.inverse().transform_point3(tip * at + raised);
            let turned = root_turn(sk, j);
            l.1 = (turned.inverse() * tip * turned * l.1).normalize();
        }
        globals_from_locals(sk, locals, globals);
        if self.drop.abs() > 1e-6 {
            let body = self.rig.body;
            let above = sk.parents[body].map_or_else(
                || {
                    let root = sk.root_transforms.get(body);
                    root.copied().unwrap_or(Mat4::IDENTITY)
                },
                |p| globals[p],
            );
            locals[body].0 += above.inverse().transform_vector3(Vec3::Y * self.drop);
            refresh_below(sk, locals, globals, body);
        }
        for ((leg, foot), (at, facing)) in self.rig.legs.iter().zip(&self.feet).zip(stood) {
            set_foot(
                sk,
                leg,
                at + foot.moved,
                foot.turned * facing,
                locals,
                globals,
            );
        }
    }
}

/// Share `s` of a turn.
fn tip_of(tip: Quat, s: f32) -> Quat {
    Quat::IDENTITY.slerp(tip, s)
}
