//! What a body is made of, read from its joints and skin: the back, the neck
//! and head, legs that carry it, and everything that hangs or trails.
//! [`crate::anim_life`] moves it by that, whatever kind of creature it is.

use crate::anim::{globals_from_locals, AnimatedModel, Skeleton};
use glam::{Mat4, Quat, Vec3};

/// A joint that follows the body late and swings past it: a tail, an ear, a
/// wing, a skirt, a weapon in the hand.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Soft {
    pub joint: usize,
    /// The point that swings, in the joint's space.
    pub(crate) tip: Vec3,
    /// How fast it swings, in radians a second for a body 1 m tall.
    pub(crate) pace: f32,
    /// How little it swings on (1 comes to rest at once).
    pub(crate) damping: f32,
    /// Furthest it is left behind, in radians.
    pub(crate) limit: f32,
}

/// A leg that stands on the ground: it is kept where the clip put its foot
/// while the body moves above it.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Limb {
    pub(crate) upper: usize,
    pub(crate) lower: usize,
    /// The joint that ends the leg (the lower one itself where a rig has no
    /// foot, as with a spider's), and the point of it that stands.
    pub(crate) end: usize,
    pub(crate) tip: Vec3,
    /// Where it stands in the bind pose, in the model's space.
    pub(crate) stands: Vec3,
    /// Which way it bends ([`crate::anim::hinge_of`]).
    pub(crate) hinge: Vec3,
    /// Heel and toe, in the space of the joint that ends it.
    pub(crate) sole: [Vec3; 2],
}

impl Limb {
    pub(crate) fn joints(&self) -> crate::anim::Leg {
        crate::anim::Leg {
            thigh: self.upper,
            calf: self.lower,
            foot: self.end,
            tip: self.tip,
            hinge: self.hinge,
        }
    }
}

/// An arm (its shoulder and elbow) or a wing (its root).
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Arm {
    pub(crate) left: bool,
    pub(crate) upper: usize,
    pub(crate) lower: Option<usize>,
    /// The hand, and what is in it: the joint and its far end (a blade's
    /// point, a shield's boss), in that joint's space.
    pub(crate) hand: Option<usize>,
    pub(crate) held: Option<(usize, Vec3)>,
    /// Whether that is a weapon, which points somewhere. A shield does not:
    /// it lies as the forearm carries it.
    pub(crate) points: bool,
}

/// How a body is built, by what carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Deserialize, engine_shelf::Keep)]
#[serde(rename_all = "snake_case")]
pub enum BodyPlan {
    /// Two legs: people, giants, gnolls.
    Biped,
    /// Four legs: dogs, cats, drakes, griffins.
    Beast,
    /// Six legs and more: spiders, scorpions, crabs.
    Crawler,
    /// No legs, a raised body on a long tail: nagas.
    Serpent,
    /// No legs, a trunk or arms in the air: wraiths, spirits.
    Floating,
    /// No bones to speak of: slimes.
    Blob,
}

/// See the [module docs](self).
#[derive(Clone, Debug, PartialEq, engine_shelf::Keep)]
pub struct LifeRig {
    pub(crate) plan: BodyPlan,
    pub(crate) joints: usize,
    /// The joint that carries everything.
    pub(crate) body: usize,
    /// From the body up to the neck, and from there to the head.
    pub(crate) spine: Vec<usize>,
    pub(crate) neck: Vec<usize>,
    pub(crate) legs: Vec<Limb>,
    pub(crate) soft: Vec<Soft>,
    /// From its root to its end; empty without one.
    pub(crate) tail: Vec<usize>,
    /// It carries its tail over its back.
    pub(crate) sting: bool,
    pub(crate) jaw: Option<usize>,
    pub(crate) arms: Vec<Arm>,
    pub(crate) wings: Vec<Arm>,
    /// Height of the bind pose (metres at scale 1).
    pub(crate) height: f32,
    /// Half its height and half its length from body to head: what a step or
    /// a lunge is measured by, in low long bodies as in tall ones.
    pub(crate) measure: f32,
    /// From where the longest leg stands up to the body.
    pub(crate) leg: f32,
}

fn has(name: &str, any: &[&str]) -> bool {
    any.iter().any(|a| name.contains(a))
}

const FOOT: &[&str] = &[
    "foot", "paw", "hoof", "ankle", "tibia", "toe", "digit", "leg", "hand", "shin", "calf", "claw",
];
const FINGER: &[&str] = &[
    "hand",
    "finger",
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
    "digit",
    "metacarpal",
    "claw",
];
/// Joints between the trunk and a leg's first hinge.
const GIRDLE: &[&str] = &["clavicle", "collarbone", "shoulder", "scapula", "hip"];

/// The bind pose of a model and where each joint's skin reaches.
struct Bind {
    globals: Vec<Mat4>,
    /// Lowest point of the skin a joint moves, and the point of it furthest
    /// from the joint; `None` for a joint that moves none.
    skin: Vec<Option<(Vec3, Vec3)>>,
    /// Where the middle of that skin's points is.
    middle: Vec<Vec3>,
    floor: f32,
    height: f32,
}

impl Bind {
    fn of(model: &AnimatedModel) -> Self {
        let sk = &model.skeleton;
        let mut globals = Vec::new();
        globals_from_locals(sk, &model.bind_local, &mut globals);
        let to_rest: Vec<Mat4> = globals
            .iter()
            .zip(&sk.inverse_bind)
            .map(|(g, ib)| *g * *ib)
            .collect();
        let mut skin: Vec<Option<(Vec3, Vec3)>> = vec![None; globals.len()];
        let mut sums = vec![(Vec3::ZERO, 0.0f32); globals.len()];
        let (mut floor, mut top) = (f32::MAX, f32::MIN);
        for m in &model.meshes {
            for ((p, js), ws) in m.positions.iter().zip(&m.joints).zip(&m.weights) {
                let Some(most) = (0..4).max_by(|&a, &b| ws[a].total_cmp(&ws[b])) else {
                    continue;
                };
                let j = js[most] as usize;
                let Some(to) = to_rest.get(j) else { continue };
                let q = to.transform_point3(*p);
                floor = floor.min(q.y);
                top = top.max(q.y);
                sums[j] = (sums[j].0 + q, sums[j].1 + 1.0);
                let from = globals[j].w_axis.truncate();
                let (low, far) = skin[j].get_or_insert((q, q));
                if q.y < low.y {
                    *low = q;
                }
                if q.distance_squared(from) > far.distance_squared(from) {
                    *far = q;
                }
            }
        }
        if floor > top {
            // A model without skin: its joints alone.
            for g in &globals {
                floor = floor.min(g.w_axis.y);
                top = top.max(g.w_axis.y);
            }
        }
        Self {
            globals,
            skin,
            middle: sums.into_iter().map(|(s, n)| s / n.max(1.0)).collect(),
            floor,
            height: (top - floor).max(0.05),
        }
    }

    fn at(&self, j: usize) -> Vec3 {
        self.globals[j].w_axis.truncate()
    }
}

/// `j` and the joints above it, up to the root.
fn upward(sk: &Skeleton, j: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(j), |&i| sk.parents[i])
}

impl LifeRig {
    /// Reads a model's body. It goes over the whole skin: do it once per
    /// model, where the model is loaded.
    pub fn of(model: &AnimatedModel) -> Self {
        let sk = &model.skeleton;
        let names: Vec<String> = sk.joint_names.iter().map(|n| n.to_lowercase()).collect();
        let (mut bind, mut standing) = (Bind::of(model), None);
        let mut feet = feet_of(sk, &names, &bind);
        // Some files rest in the middle of a leap: such a body is read as it
        // stands about.
        if let Some(posed) = standing_pose(model) {
            let as_it_stands = Bind::of(&posed);
            let more = feet_of(sk, &names, &as_it_stands);
            // A folded leg can put its shin on the floor instead of its
            // ankle. The same number of legs, but longer chains in idle.
            let depth = |ends: &[usize]| ends.iter().map(|&j| upward(sk, j).count()).sum::<usize>();
            if more.len() > feet.len()
                || (more.len() == 4 && feet.len() == 4 && depth(&more) > depth(&feet))
            {
                (bind, feet, standing) = (as_it_stands, more, Some(posed));
            }
        }
        let model = standing.as_ref().unwrap_or(model);
        // How many legs hang below each joint: a leg ends where one joint
        // carries a second.
        let mut below = vec![0usize; names.len()];
        for &f in &feet {
            upward(sk, f).for_each(|j| below[j] += 1);
        }
        let mut legs: Vec<Limb> = feet
            .iter()
            .filter_map(|&f| limb(sk, &names, &bind, &below, f))
            .map(|l| Limb {
                hinge: crate::anim::hinge_of(model, l.upper, l.lower, l.end, l.tip),
                sole: if l.end == l.lower {
                    [l.tip; 2]
                } else {
                    model.sole_points(l.end)
                },
                ..l
            })
            .collect();
        // Nothing stands on one leg: that is a snail's sole, a post's foot.
        if legs.len() == 1 {
            legs.clear();
        }
        let body = if legs.len() > 1 {
            (0..names.len()).rfind(|&j| below[j] == feet.len())
        } else {
            carrier(sk, &bind)
        }
        .unwrap_or(0);
        let head = names.iter().position(|n| n.ends_with("head"));
        let (mut spine, mut neck) = (Vec::new(), Vec::new());
        if let Some(head) = head {
            let mut up: Vec<usize> = upward(sk, head).take_while(|&j| j != body).collect();
            up.reverse();
            for j in up {
                let to = if j == head || !neck.is_empty() || names[j].contains("neck") {
                    &mut neck
                } else {
                    &mut spine
                };
                to.push(j);
            }
        }
        let tail = tail(sk, &names);
        let arms = arms(sk, &names, &bind, &legs);
        let plan = match legs.len() {
            2 | 3 => BodyPlan::Biped,
            4 | 5 => BodyPlan::Beast,
            6.. => BodyPlan::Crawler,
            _ if spine.is_empty() && arms.is_empty() => BodyPlan::Blob,
            _ if tail.len() > 2 => BodyPlan::Serpent,
            _ => BodyPlan::Floating,
        };
        let reach = head.map_or(bind.height, |h| bind.at(h).distance(bind.at(body)));
        let mut rig = Self {
            plan,
            sting: tail.last().is_some_and(|&t| {
                bind.at(t).y > bind.at(body).y + 0.25 * bind.height && legs.len() > 3
            }),
            tail,
            jaw: names.iter().position(|n| n.contains("jaw")),
            arms,
            wings: wings(sk, &names, &bind),
            measure: 0.5 * (bind.height + reach),
            joints: names.len(),
            leg: (legs.iter())
                .map(|l| (bind.at(body).y - l.stands.y).abs())
                .fold(0.0, f32::max),
            body,
            spine,
            neck,
            legs,
            soft: Vec::new(),
            height: bind.height,
        };
        rig.soft = rig.hanging(sk, &names, &bind);
        rig
    }

    /// Everything that swings, parents first.
    fn hanging(&self, sk: &Skeleton, names: &[String], bind: &Bind) -> Vec<Soft> {
        let in_leg = |j: usize| {
            self.legs
                .iter()
                .any(|l| j == l.upper || upward(sk, j).any(|i| i == l.upper))
        };
        let shapeless = self.plan == BodyPlan::Blob;
        (0..names.len())
            .filter_map(|j| {
                let n = names[j].as_str();
                let parent = names[sk.parents[j]?].as_str();
                let (pace, damping, limit_deg) = if n.contains("tail") {
                    (10.0, 0.45, 32.0)
                } else if n.contains("ear") && parent.ends_with("head") && !n.contains("beard") {
                    (17.0, 0.35, 30.0)
                } else if has(n, &["skirt", "cloak", "cape", "robe"]) {
                    (8.0, 0.5, 26.0)
                } else if has(n, &["tentacle", "stalk", "palp", "antenna", "feeler"]) {
                    (9.0, 0.35, 24.0)
                } else if has(n, &["wing", "sail"]) && !n.contains("scale") {
                    (13.0, 0.5, 10.0)
                } else if in_leg(j) || j == self.body {
                    return None;
                } else if self.neck.contains(&j) {
                    (15.0, 0.55, 9.0)
                } else if n.contains("abdomen") {
                    (9.0, 0.4, 12.0)
                } else if has(n, &["upper_arm", "upperarm"]) {
                    (16.0, 0.5, 9.0)
                } else if parent.contains("hand") && !has(n, FINGER) {
                    (24.0, 0.45, 8.0)
                } else if shapeless {
                    (9.0, 0.28, 16.0)
                } else {
                    return None;
                };
                let tip = tip_of(sk, bind, j, self.height)?;
                Some(Soft {
                    joint: j,
                    tip,
                    pace,
                    damping,
                    limit: f32::to_radians(limit_deg),
                })
            })
            .collect()
    }

    pub fn plan(&self) -> BodyPlan {
        self.plan
    }

    /// Whether the body stands on legs (or hovers, crawls or flows).
    pub fn legged(&self) -> bool {
        self.legs.len() > 1
    }

    /// The joints that end the legs it stands on: feet, paws, or the shins of
    /// a body without feet.
    pub fn feet(&self) -> impl Iterator<Item = usize> + '_ {
        self.legs.iter().map(|l| l.end)
    }

    /// How long its legs are (metres at scale 1; 0 without any): what the
    /// steps of a [lent](crate::anim_moves::lend) walk are measured by.
    pub fn leg_m(&self) -> f32 {
        self.leg
    }

    /// How many legs hold it up.
    pub fn leg_count(&self) -> usize {
        self.legs.len()
    }

    /// Names of what its hands hold and its forearms carry (`"sword"`,
    /// `"shield"`): the joints that hang there and are no hand or finger.
    pub fn held<'a>(&'a self, model: &'a AnimatedModel) -> impl Iterator<Item = &'a str> {
        let sk = &model.skeleton;
        let arms = || self.arms.iter();
        sk.joint_names
            .iter()
            .zip(&sk.parents)
            .filter_map(move |(name, &on)| {
                let on = on?;
                let low = name.to_ascii_lowercase();
                (arms().any(|a| a.hand == Some(on) || (a.hand.is_some() && a.lower == Some(on)))
                    && !has(&low, FINGER)
                    && !has(&low, &["hand", "arm", "wrist"]))
                .then_some(name.as_str())
            })
    }

    /// Whether it has arms that bend at the elbow, on both sides.
    pub fn armed(&self) -> bool {
        [true, false].iter().all(|&left| {
            self.arms
                .iter()
                .any(|a| a.left == left && a.lower.is_some())
        })
    }

    /// Names of the joints that swing, for checks and tools.
    pub fn swinging<'a>(&'a self, model: &'a AnimatedModel) -> impl Iterator<Item = &'a str> {
        self.soft
            .iter()
            .map(|s| model.skeleton.joint_names[s.joint].as_str())
    }
}

/// The joint a body without legs hangs from: past the bare joints on top.
fn carrier(sk: &Skeleton, bind: &Bind) -> Option<usize> {
    let mut at = sk.parents.iter().position(Option::is_none)?;
    loop {
        let mut below = (0..sk.parents.len()).filter(|&j| sk.parents[j] == Some(at));
        match (bind.skin[at], below.next(), below.next()) {
            (None, Some(only), None) => at = only,
            _ => return Some(at),
        }
    }
}

fn tail(sk: &Skeleton, names: &[String]) -> Vec<usize> {
    let is = |j: usize| names[j].contains("tail");
    let Some(end) = (0..names.len()).filter(|&j| is(j)).max_by_key(|&j| {
        (
            upward(sk, j).filter(|&i| is(i)).count(),
            std::cmp::Reverse(j),
        )
    }) else {
        return Vec::new();
    };
    let mut chain: Vec<usize> = upward(sk, end).take_while(|&j| is(j)).collect();
    chain.reverse();
    chain
}

fn arms(sk: &Skeleton, names: &[String], bind: &Bind, legs: &[Limb]) -> Vec<Arm> {
    let upper = |j: usize| {
        let n = &names[j];
        n.contains("arm")
            && !has(n, &["fore", "lower"])
            && !sk.parents[j].is_some_and(|p| names[p].contains("arm"))
            && !legs.iter().any(|l| upward(sk, l.end).any(|i| i == j))
    };
    (0..names.len())
        .filter(|&j| upper(j))
        .map(|j| {
            let child = |of: usize, any: &[&str]| {
                (of + 1..names.len()).find(|&k| sk.parents[k] == Some(of) && has(&names[k], any))
            };
            let lower = child(j, &["arm", "elbow"]);
            let hand = lower.and_then(|l| child(l, &["hand"]));
            let held = hand.and_then(|h| {
                (h + 1..names.len())
                    .filter(|&k| sk.parents[k] == Some(h) && !has(&names[k], FINGER))
                    .find_map(|k| {
                        let far = bind.skin[k]?.1;
                        // The business end is where most of it is: a staff's
                        // carved head, though its foot is further from the hand.
                        let (hand, way) = (bind.at(h), far - bind.at(h));
                        let heavy = (bind.middle[k] - hand).dot(way) >= 0.0;
                        let tip = if heavy { far } else { hand - way };
                        Some((k, bind.globals[k].inverse().transform_point3(tip)))
                    })
            });
            Arm {
                left: bind.at(j).x > 0.0,
                upper: j,
                lower,
                hand,
                held,
                points: held.is_some_and(|(k, _)| !names[k].contains("shield")),
            }
        })
        .collect()
}

fn wings(sk: &Skeleton, names: &[String], bind: &Bind) -> Vec<Arm> {
    (0..names.len())
        .filter(|&j| {
            names[j].contains("wing") && !sk.parents[j].is_some_and(|p| names[p].contains("wing"))
        })
        .map(|j| Arm {
            left: bind.skin[j].map_or(bind.at(j).x, |s| s.1.x) > 0.0,
            upper: j,
            lower: None,
            hand: None,
            held: None,
            points: false,
        })
        .collect()
}

/// The model resting as its idle clip begins; `None` without such a clip.
fn standing_pose(model: &AnimatedModel) -> Option<AnimatedModel> {
    let idle = (model.clips.iter()).position(|c| c.name.eq_ignore_ascii_case("idle"))?;
    let mut posed = model.clone();
    crate::anim::sample_locals(model, idle, 0.0, &mut posed.bind_local);
    Some(posed)
}

/// The joints that stand on the ground, one per leg: named like the end of a
/// leg, with their skin at the floor.
fn feet_of(sk: &Skeleton, names: &[String], bind: &Bind) -> Vec<usize> {
    let stands = |j: usize| {
        has(&names[j], FOOT)
            && !has(&names[j], &["wing", "tail"])
            && bind.skin[j].is_some_and(|(low, _)| low.y < bind.floor + 0.08 * bind.height)
    };
    let low = |j: usize| bind.at(j).y < bind.floor + 0.22 * bind.height;
    let standing: Vec<usize> = (0..names.len()).filter(|&j| stands(j)).collect();
    let carries = |j: usize| {
        standing
            .iter()
            .any(|&k| k != j && upward(sk, k).any(|i| i == j))
    };
    // A shin whose skin reaches the floor is no foot while there is one below.
    // In a tall animal even a shin can pass the height test (antlers).
    let above_ankle = |j| {
        standing
            .iter()
            .any(|&k| sk.parents[k] == Some(j) && names[k].contains("ankle"))
    };
    let foot: Vec<usize> = standing
        .iter()
        .copied()
        .filter(|&j| (low(j) && !above_ankle(j)) || !carries(j))
        .collect();
    // Feet come in pairs. A hand that alone reaches the floor leans on a
    // staff, but of two paws the one that is lifted is a foot all the same.
    let mut foot: Vec<usize> = foot
        .iter()
        .flat_map(|&j| {
            let other = other_side(names, j);
            let alone = other.is_some_and(|o| !foot.contains(&o));
            let hand = names[j].contains("hand");
            [
                (!alone || !hand).then_some(j),
                other.filter(|_| alone && !hand),
            ]
        })
        .flatten()
        .collect();
    foot.sort_unstable();
    foot.iter()
        .copied()
        .filter(|&j| !upward(sk, j).skip(1).any(|i| foot.contains(&i)))
        .collect()
}

/// The joint of the same name on the other side of the body.
fn other_side(names: &[String], j: usize) -> Option<usize> {
    let n = &names[j];
    let swapped = [(".l", ".r"), ("_l", "_r")]
        .into_iter()
        .flat_map(|(l, r)| [(l, r), (r, l)])
        .find_map(|(a, b)| n.strip_suffix(a).map(|stem| format!("{stem}{b}")))
        .or_else(|| {
            [("left", "right"), ("right", "left")]
                .into_iter()
                .find_map(|(a, b)| n.contains(a).then(|| n.replacen(a, b, 1)))
        })?;
    names.iter().position(|o| *o == swapped)
}

fn limb(
    sk: &Skeleton,
    names: &[String],
    bind: &Bind,
    below: &[usize],
    foot: usize,
) -> Option<Limb> {
    let mut chain: Vec<usize> = upward(sk, foot).take_while(|&j| below[j] == 1).collect();
    chain.reverse();
    let hinge = |c: &[usize]| c.len() > 3 && has(&names[c[0]], GIRDLE);
    while hinge(&chain) {
        chain.remove(0);
    }
    let floor_of = |j: usize| bind.skin[j].map_or(bind.at(j), |s| s.0);
    match chain[..] {
        [] | [_] => None,
        [upper, lower] => {
            let stands = floor_of(lower);
            Some(Limb {
                upper,
                lower,
                end: lower,
                tip: bind.globals[lower].inverse().transform_point3(stands),
                stands,
                hinge: Vec3::ZERO,
                sole: [Vec3::ZERO; 2],
            })
        }
        [upper, ref between @ .., end] => {
            let (a, c) = (bind.at(upper), bind.at(end));
            let bend = |j: &usize| bind.at(*j).distance(a).min(bind.at(*j).distance(c));
            let lower = *between.iter().max_by(|x, y| bend(x).total_cmp(&bend(y)))?;
            Some(Limb {
                upper,
                lower,
                end,
                tip: Vec3::ZERO,
                stands: c,
                hinge: Vec3::ZERO,
                sole: [Vec3::ZERO; 2],
            })
        }
    }
}

/// The point of a joint that swings: its child's place, or the far end of its
/// own skin. `None` for a joint too small to see.
fn tip_of(sk: &Skeleton, bind: &Bind, j: usize, height: f32) -> Option<Vec3> {
    let at = bind.at(j);
    let child = (j + 1..sk.parents.len())
        .filter(|&k| sk.parents[k] == Some(j))
        .map(|k| bind.at(k))
        .max_by(|a, b| a.distance(at).total_cmp(&b.distance(at)));
    let far = bind.skin[j].map(|s| s.1);
    let tip = child
        .filter(|c| c.distance(at) > 0.02 * height)
        .or(far)
        .filter(|t| t.distance(at) > 0.02 * height)?;
    Some(bind.globals[j].inverse().transform_point3(tip))
}

/// The turn a joint's parent gives it in the model's space.
pub(crate) fn root_turn(sk: &Skeleton, j: usize) -> Quat {
    sk.root_transforms
        .get(j)
        .map_or(Quat::IDENTITY, |m| crate::anim::rotation_of(*m))
}
