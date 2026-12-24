//! Deaths for any skeleton: the last blow drives a body, its muscles let go
//! and it falls as its own weight takes it. [`fall`] works one out with the
//! physics engine, once per model on the loading thread, and keeps it as a
//! clip: nothing is simulated while the game runs, and a body falls the same
//! way on every machine of a party.
//!
//! ```ignore
//! let rig = LifeRig::of(&model);
//! // Struck from ahead it goes over backwards.
//! let blow = Vec3::NEG_Z;
//! model.clips.push(fall(&model, &rig, "death.back", "Idle", blow)?);
//! ```

use crate::anim::{
    globals_from_locals, rotation_of, sample_locals, AnimatedModel, AnimationClip, JointChannels,
    QuatTrack, Skeleton, Vec3Track,
};
use crate::anim_life_rig::{root_turn, BodyPlan, LifeRig};
use crate::error::{EngineError, EngineResult};
use crate::rng::{name_hash, SplitMix64};
use crate::shared::Shared;
use glam::{Mat4, Quat, Vec3};
use rapier3d::prelude::{
    ColliderBuilder, Group, ImpulseJointHandle, InteractionGroups, InteractionTestMode, JointAxis,
    MotorModel, PhysicsWorld, RigidBodyBuilder, RigidBodyHandle, SphericalJointBuilder,
};

/// Physics steps in a second, and how many make one frame of the clip.
const STEPS: usize = 120;
const PER_FRAME: usize = 4;
/// A fall is cut off here even if something still rolls (seconds).
const LONGEST: f32 = 4.0;
const GRAVITY: f32 = 9.81;

/// A piece of the body that falls as one: a joint and the small ones it
/// carries along (fingers, an ear).
struct Part {
    joint: usize,
    parent: Option<usize>,
    /// The skin it moves, about the joint as the body stands.
    points: Vec<Vec3>,
    /// Which way and how far it gives: least and most turn about the model's
    /// x, y and z (radians), and where its muscles draw it once it is dead.
    limits: [[f32; 2]; 3],
    slack: Vec3,
    /// How long its muscles hold (seconds).
    holds: f32,
}

/// The fall of a body struck dead by a blow toward `blow` (model space, only
/// its direction over the ground counts), as a clip called `name`. It starts
/// from how the body stands at the start of its clip `stand` and ends lying
/// still on the ground (y = 0).
///
/// Refuses a body without bones ([`BodyPlan::Blob`]): it has nothing to fall.
pub fn fall(
    model: &AnimatedModel,
    rig: &LifeRig,
    name: &str,
    stand: &str,
    blow: Vec3,
) -> EngineResult<AnimationClip> {
    let bad = |why: String| Err(EngineError::InvalidValue(format!("fall {name:?}: {why}")));
    let Some(clip) = model.clips.iter().position(|c| c.name == stand) else {
        return bad(format!("the model has no clip {stand:?} to start from"));
    };
    if rig.joints != model.skeleton.joint_names.len() {
        return bad("the body was read from another model".into());
    }
    if rig.plan == BodyPlan::Blob {
        return bad("a body without bones has nothing to fall".into());
    }
    let toward = Vec3::new(blow.x, 0.0, blow.z).normalize_or_zero();
    if !blow.is_finite() || toward == Vec3::ZERO {
        return bad(format!("a blow toward {blow} drives it nowhere"));
    }
    let sk = &model.skeleton;
    let mut rest = Vec::new();
    sample_locals(model, clip, 0.0, &mut rest);
    let mut stands = Vec::new();
    globals_from_locals(sk, &rest, &mut stands);
    let mut rng = SplitMix64::new(name_hash(0, name));
    let parts = parts(model, rig, &stands, &mut rng);
    let mut tumble = Tumble::new(&parts, &stands, rig, toward);
    let mut poses = vec![tumble.pose()];
    while poses.len() < (LONGEST * STEPS as f32) as usize / PER_FRAME {
        for _ in 0..PER_FRAME {
            tumble.step(&parts);
        }
        poses.push(tumble.pose());
        if tumble.still_for > 0.35 {
            break;
        }
    }
    Ok(record(sk, rig, name, &rest, &stands, &parts, &poses))
}

/// Cuts the body into the parts that fall.
fn parts(model: &AnimatedModel, rig: &LifeRig, stands: &[Mat4], rng: &mut SplitMix64) -> Vec<Part> {
    let sk = &model.skeleton;
    let n = stands.len();
    let at = |j: usize| stands[j].w_axis.truncate();
    let mut skin: Vec<Vec<Vec3>> = vec![Vec::new(); n];
    for m in &model.meshes {
        for ((p, js), ws) in m.positions.iter().zip(&m.joints).zip(&m.weights) {
            let mut q = Vec3::ZERO;
            for (&j, &w) in js.iter().zip(ws) {
                if w > 0.0 {
                    let j = j as usize;
                    q += (stands[j] * sk.inverse_bind[j]).transform_point3(*p) * w;
                }
            }
            if let Some(most) = (0..4).max_by(|&a, &b| ws[a].total_cmp(&ws[b])) {
                skin[js[most] as usize].push(q);
            }
        }
    }
    let kinds = Kind::of(sk, rig);
    // The joint of the part each joint falls with.
    let mut with: Vec<usize> = vec![rig.body; n];
    let mut of: Vec<usize> = Vec::new();
    for j in 0..n {
        let above = sk.parents[j].map_or(rig.body, |p| with[p]);
        let (low, high) = bounds(&skin[j]);
        let size = (high - low).max_element();
        let own = j == rig.body
            || (kinds[j] != Kind::Carried
                && under(sk, j, rig.body)
                && skin[j].len() >= 4
                && size > 0.05 * rig.height);
        with[j] = if own { j } else { above };
        if own {
            of.push(j);
        }
    }
    let mut points: Vec<Vec<Vec3>> = vec![Vec::new(); n];
    for j in 0..n {
        points[with[j]].extend(skin[j].iter().map(|p| *p - at(with[j])));
    }
    // The body first: every part comes after the one it hangs on.
    of.sort_by_key(|&j| (j != rig.body, j));
    let index = |j: usize| of.iter().position(|&k| k == j);
    let mut out: Vec<Part> = Vec::with_capacity(of.len());
    for &j in &of {
        let parent = if j == rig.body {
            None
        } else {
            sk.parents[j].and_then(|p| index(with[p]))
        };
        let (limits, slack) = kinds[j].gives(sk, rig, j, &at);
        out.push(Part {
            joint: j,
            parent,
            points: corners(&points[j], rig.height),
            limits,
            slack,
            holds: kinds[j].holds() * rng.range(0.75, 1.35),
        });
    }
    out
}

fn under(sk: &Skeleton, j: usize, body: usize) -> bool {
    std::iter::successors(Some(j), |&i| sk.parents[i]).any(|i| i == body)
}

fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    points.iter().fold((Vec3::ZERO, Vec3::ZERO), |(a, b), p| {
        if a == b && a == Vec3::ZERO {
            (*p, *p)
        } else {
            (a.min(*p), b.max(*p))
        }
    })
}

/// The points that stick out furthest, all round: enough for a hull, and for
/// knowing what touches the ground. A part without skin gets a small box.
fn corners(points: &[Vec3], height: f32) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = Vec::new();
    let r = 0.015 * height;
    if points.is_empty() {
        return (0..8)
            .map(|i| Vec3::new([-r, r][i & 1], [-r, r][i >> 1 & 1], [-r, r][i >> 2]))
            .collect();
    }
    let n = 48;
    for i in 0..n {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
        let around = i as f32 * 2.399_963;
        let flat = (1.0 - y * y).sqrt();
        let dir = Vec3::new(around.cos() * flat, y, around.sin() * flat);
        let far = points
            .iter()
            .max_by(|a, b| a.dot(dir).total_cmp(&b.dot(dir)))
            .copied()
            .unwrap_or_default();
        if !out.contains(&far) {
            out.push(far);
        }
    }
    out
}

/// What a joint is to a falling body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Body,
    Back,
    Neck,
    /// A thigh or an upper arm.
    Limb,
    /// A knee or an elbow: it folds one way.
    Hinge,
    End,
    Tail,
    /// What hangs: a skirt, a wing, a weapon in the hand.
    Loose,
    /// Goes along with the joint above it.
    Carried,
}

impl Kind {
    fn of(sk: &Skeleton, rig: &LifeRig) -> Vec<Self> {
        let mut kinds = vec![Kind::Carried; sk.joint_names.len()];
        for s in &rig.soft {
            kinds[s.joint] = Kind::Loose;
        }
        for &j in &rig.tail {
            kinds[j] = Kind::Tail;
        }
        for w in &rig.wings {
            kinds[w.upper] = Kind::Loose;
            if let Some(l) = w.lower {
                kinds[l] = Kind::Loose;
            }
        }
        for a in &rig.arms {
            kinds[a.upper] = Kind::Limb;
            if let Some(l) = a.lower {
                kinds[l] = Kind::Hinge;
            }
            if let Some(h) = a.hand {
                kinds[h] = Kind::End;
            }
            // A weapon stays in the grip of a dead hand.
            if let Some((h, _)) = a.held {
                if Some(h) != a.hand {
                    kinds[h] = Kind::Carried;
                }
            }
        }
        for &j in &rig.spine {
            kinds[j] = Kind::Back;
        }
        for &j in &rig.neck {
            kinds[j] = Kind::Neck;
        }
        for l in &rig.legs {
            // Every joint of the leg below its first hinge.
            for (j, kind) in kinds.iter_mut().enumerate() {
                if j != l.upper && under(sk, j, l.upper) && under(sk, l.end, j) {
                    *kind = if j == l.end { Kind::End } else { Kind::Hinge };
                }
            }
            if l.lower == l.end {
                kinds[l.lower] = Kind::Hinge;
            }
            kinds[l.upper] = Kind::Limb;
        }
        kinds[rig.body] = Kind::Body;
        kinds
    }

    /// How long its muscles hold after the blow (seconds).
    fn holds(self) -> f32 {
        match self {
            Kind::Body => 0.0,
            Kind::Back | Kind::Neck => 0.55,
            Kind::Limb => 0.3,
            Kind::Hinge => 0.22,
            _ => 0.3,
        }
    }

    /// Its [`Part::limits`] and [`Part::slack`].
    fn gives(
        self,
        sk: &Skeleton,
        rig: &LifeRig,
        j: usize,
        at: &dyn Fn(usize) -> Vec3,
    ) -> ([[f32; 2]; 3], Vec3) {
        let round = |x: f32, y: f32, z: f32| [[-x, x], [-y, y], [-z, z]];
        match self {
            Kind::Body | Kind::Carried => (round(0.0, 0.0, 0.0), Vec3::ZERO),
            Kind::Back => {
                let k = 1.0 / (rig.spine.len().max(1) as f32).sqrt();
                (round(0.5 * k, 0.35 * k, 0.35 * k), Vec3::ZERO)
            }
            Kind::Neck => {
                let k = 1.0 / (rig.neck.len().max(1) as f32).sqrt();
                (round(0.75 * k, 0.6 * k, 0.55 * k), Vec3::ZERO)
            }
            Kind::Limb => (round(1.0, 0.5, 0.6), Vec3::ZERO),
            Kind::Hinge => {
                // It folds further the way it is bent already.
                let up = sk.parents[j].map_or(Vec3::Y, |p| at(j) - at(p));
                let next = (0..sk.parents.len()).find(|&c| {
                    sk.parents[c] == Some(j)
                        && (rig.legs.iter().any(|l| under(sk, l.end, c))
                            || rig.arms.iter().any(|a| a.hand == Some(c)))
                });
                let foot = rig.legs.iter().find(|l| l.end == j).map(|l| l.stands);
                let down = next.map(at).or(foot).map_or(Vec3::NEG_Y, |t| t - at(j));
                let bend = up.normalize_or(Vec3::Y).cross(down.normalize_or(Vec3::Y));
                let bent = bend.length().asin();
                let axis = if bend.length() > 0.08 {
                    bend.normalize()
                } else {
                    Vec3::X
                };
                // Dead, a spider's legs curl up; others lie as they fall.
                let (most, drawn) = match rig.plan {
                    BodyPlan::Crawler => (1.1, 0.85),
                    _ => (1.5, 0.25),
                };
                let fold = axis * most;
                let open = -axis * bent.min(0.6);
                let range = |a: f32, b: f32| [a.min(b) - 0.12, a.max(b) + 0.12];
                (
                    [
                        range(fold.x, open.x),
                        range(fold.y, open.y),
                        range(fold.z, open.z),
                    ],
                    fold * drawn,
                )
            }
            Kind::End => (round(0.5, 0.25, 0.3), Vec3::ZERO),
            Kind::Tail => (round(0.45, 0.45, 0.2), Vec3::ZERO),
            Kind::Loose => (round(0.5, 0.35, 0.5), Vec3::ZERO),
        }
    }
}

/// The body as physics has it.
struct Tumble {
    world: PhysicsWorld,
    bodies: Vec<RigidBodyHandle>,
    links: Vec<(usize, ImpulseJointHandle)>,
    clock: f32,
    still_for: f32,
    height: f32,
}

impl Tumble {
    fn new(parts: &[Part], stands: &[Mat4], rig: &LifeRig, toward: Vec3) -> Self {
        let mut world = PhysicsWorld::new();
        world.gravity = Vec3::new(0.0, -GRAVITY, 0.0);
        world.integration_parameters.dt = 1.0 / STEPS as f32;
        let (ground, flesh) = (Group::GROUP_1, Group::GROUP_2);
        let groups = |of, with| InteractionGroups::new(of, with, InteractionTestMode::And);
        let far = 40.0 * rig.height;
        world.insert_collider(
            ColliderBuilder::cuboid(far, rig.height, far)
                .translation(Vec3::NEG_Y * rig.height)
                .friction(1.0)
                .collision_groups(groups(ground, flesh)),
            None,
        );
        // Going over about its feet, faster than it would topple by itself: a
        // tall body has far to go before its knees give, and a low one on
        // many legs is thrown over onto its back.
        let h = rig.height;
        let (over, up, along) = match rig.plan {
            BodyPlan::Biped => (1.0, 0.0, 1.0),
            BodyPlan::Crawler => (1.9, 0.6, 0.35),
            _ => (0.75, 0.0, 1.0),
        };
        let pace = (GRAVITY / h).sqrt();
        let spin = Vec3::Y.cross(toward) * over * pace;
        let thrown = Vec3::Y * up * h * pace;
        let at = |p: &Part| stands[p.joint].w_axis.truncate();
        // About its feet, or nearer its middle: then it stays where it was.
        let turned_about = at(&parts[0]) * Vec3::new(1.0, 1.0 - along, 1.0);
        let mut bodies: Vec<RigidBodyHandle> = Vec::with_capacity(parts.len());
        let mut masses: Vec<f32> = Vec::with_capacity(parts.len());
        for p in parts {
            let (low, high) = bounds(&p.points);
            let size = (high - low).max(Vec3::splat(0.02 * h));
            // Light parts on heavy ones make joints soft: none is under an
            // eighth of what it hangs on.
            let least = p.parent.map_or(0.0, |k| masses[k] / 8.0);
            let mass = (size.x * size.y * size.z * 500.0)
                .max(least)
                .max(1e-3 * h.powi(3));
            masses.push(mass);
            let body = world.insert_body(
                RigidBodyBuilder::dynamic()
                    .translation(at(p))
                    .linvel(spin.cross(at(p) - turned_about) + thrown)
                    .angvel(spin)
                    .linear_damping(0.05)
                    .angular_damping(1.2)
                    .can_sleep(false)
                    .additional_solver_iterations(6),
            );
            let mid = (low + high) * 0.5;
            let shrunk: Vec<Vec3> = p.points.iter().map(|q| mid + (*q - mid) * 0.94).collect();
            let shape = ColliderBuilder::convex_hull(&shrunk).unwrap_or_else(|| {
                let half = size * 0.47;
                ColliderBuilder::cuboid(half.x, half.y, half.z).translation(mid)
            });
            world.insert_collider(
                shape
                    .mass(mass)
                    .friction(0.9)
                    .restitution(0.0)
                    .collision_groups(groups(flesh, ground)),
                Some(body),
            );
            bodies.push(body);
        }
        let mut links = Vec::new();
        for (i, p) in parts.iter().enumerate() {
            let Some(k) = p.parent else { continue };
            let mut joint = SphericalJointBuilder::new()
                .local_anchor1(at(p) - at(&parts[k]))
                .local_anchor2(Vec3::ZERO)
                .contacts_enabled(false);
            for (axis, range) in AXES.into_iter().zip(p.limits) {
                joint = joint
                    .limits(axis, range)
                    .motor_model(axis, MotorModel::AccelerationBased)
                    .motor_position(axis, 0.0, HOLD, 2.0 * HOLD.sqrt());
            }
            links.push((i, world.insert_impulse_joint(bodies[k], bodies[i], joint)));
        }
        Self {
            world,
            bodies,
            links,
            clock: 0.0,
            still_for: 0.0,
            height: h,
        }
    }

    fn step(&mut self, parts: &[Part]) {
        let dt = 1.0 / STEPS as f32;
        // A big body does everything slower.
        let pace = (self.height / 1.8).sqrt();
        for &(i, link) in &self.links {
            let p = &parts[i];
            let held = 1.0 - (self.clock / (p.holds * pace)).clamp(0.0, 1.0);
            let stiff = LIMP + (HOLD - LIMP) * held * held;
            if let Some(joint) = self.world.impulse_joints.get_mut(link, true) {
                for (axis, to) in AXES.into_iter().zip(p.slack.to_array()) {
                    joint.data.set_motor_position(
                        axis,
                        to * (1.0 - held),
                        stiff,
                        2.4 * stiff.sqrt(),
                    );
                }
            }
        }
        // What has come down rolls to rest, and lies still at the end.
        let settling = ((self.clock / pace.max(1.0) - 1.1) / 1.2).clamp(0.0, 1.0)
            + 6.0 * ((self.clock - LONGEST + 1.2) / 0.8).clamp(0.0, 1.0);
        let mut fastest = 0.0f32;
        for &b in &self.bodies {
            let body = &mut self.world.bodies[b];
            body.set_angular_damping(1.2 + 18.0 * settling);
            body.set_linear_damping(0.05 + 5.0 * settling);
            fastest = fastest
                .max(body.linvel().length() / self.height)
                .max(body.angvel().length() * 0.2);
        }
        self.world.step();
        self.clock += dt;
        self.still_for = if fastest < 0.1 {
            self.still_for + dt
        } else {
            0.0
        };
    }

    fn pose(&self) -> Vec<(Vec3, Quat)> {
        self.bodies
            .iter()
            .map(|&b| {
                let body = &self.world.bodies[b];
                (body.translation(), *body.rotation())
            })
            .collect()
    }
}

const AXES: [JointAxis; 3] = [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ];
/// How hard muscles hold a pose, alive and dead (1/s²).
const HOLD: f32 = 900.0;
const LIMP: f32 = 6.0;

/// Makes the clip: every joint turned as its part lies, the whole kept on
/// the ground.
fn record(
    sk: &Skeleton,
    rig: &LifeRig,
    name: &str,
    rest: &[(Vec3, Quat, Vec3)],
    stands: &[Mat4],
    parts: &[Part],
    poses: &[Vec<(Vec3, Quat)>],
) -> AnimationClip {
    let times: Shared<f32> = (0..poses.len())
        .map(|i| (i * PER_FRAME) as f32 / STEPS as f32)
        .collect::<Vec<_>>()
        .into();
    let mut turns: Vec<Vec<Quat>> = vec![Vec::with_capacity(poses.len()); rest.len()];
    let mut moved = Vec::with_capacity(poses.len());
    let mut globals: Vec<Mat4> = Vec::with_capacity(rest.len());
    for pose in poses {
        globals.clear();
        let mut facing: Vec<Quat> = Vec::with_capacity(rest.len());
        let mut body_at = rest[rig.body].0;
        for (j, r) in rest.iter().enumerate() {
            let (parent, turned) = match sk.parents[j] {
                Some(p) => (globals[p], facing[p]),
                None => (
                    sk.root_transforms.get(j).copied().unwrap_or(Mat4::IDENTITY),
                    root_turn(sk, j),
                ),
            };
            let (mut to, mut turn) = (r.0, r.1);
            if let Some(i) = parts.iter().position(|p| p.joint == j) {
                turn = (turned.inverse() * pose[i].1 * rotation_of(stands[j])).normalize();
                if j == rig.body {
                    to = parent.inverse().transform_point3(pose[i].0);
                    body_at = to;
                }
            }
            if turns[j].last().is_some_and(|l: &Quat| l.dot(turn) < 0.0) {
                turn = -turn;
            }
            turns[j].push(turn);
            globals.push(parent * Mat4::from_scale_rotation_translation(r.2, turn, to));
            facing.push((turned * turn).normalize());
        }
        // Joints pulled apart a little in the physics are whole again here:
        // what that put under the ground comes up.
        let low = parts
            .iter()
            .zip(pose)
            .flat_map(|(p, (_, q))| {
                let at = globals[p.joint].w_axis.truncate();
                p.points.iter().map(move |c| (at + *q * *c).y)
            })
            .fold(f32::MAX, f32::min);
        let up = sk.parents[rig.body].map_or_else(
            || {
                sk.root_transforms
                    .get(rig.body)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
            },
            |p| globals[p],
        );
        moved.push(body_at + up.inverse().transform_vector3(Vec3::Y * (-low).max(0.0)));
    }
    let mut channels: Vec<JointChannels> = turns
        .into_iter()
        .zip(rest)
        .map(|(values, r)| JointChannels {
            translation: Some(Vec3Track {
                times: vec![0.0].into(),
                values: vec![r.0].into(),
            }),
            rotation: Some(QuatTrack {
                times: times.clone(),
                values: values.into(),
            }),
            scale: None,
        })
        .collect();
    channels[rig.body].translation = Some(Vec3Track {
        times: times.clone(),
        values: moved.into(),
    });
    AnimationClip {
        name: name.to_owned(),
        duration: times[times.len() - 1],
        channels: channels.into(),
    }
}
