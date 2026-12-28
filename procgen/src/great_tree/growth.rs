use super::{Crown, GreatTree, Habit, Joint, Landing, Limb, LimbKind, TreePlan};
use crate::rng::{mix64, SplitMix64};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

const UP: Vec3 = Vec3::Y;
const GOLDEN_ANGLE: f32 = 2.3999631;
/// How deep the foot and the roots of a forest tree go, of its height: the
/// ground may fall 3 m under a tree of 75 m before a root shows its end.
const FOREST_ROOT: f32 = 0.046;
/// The girth of a forest tree beside that of a tree that bears a terrace.
const FOREST_GIRTH: f32 = 0.8;

fn radial(a: f32) -> Vec3 {
    Vec3::new(a.sin(), 0., a.cos())
}

/// Work in fractions of mature height so the whole silhouette scales together.
pub(super) fn plan(tree: GreatTree, habit: Habit) -> TreePlan {
    let terrace = habit == Habit::Terrace;
    let spread = match habit {
        Habit::Forest(spread) => spread,
        _ => 1.,
    };
    let a = tree.heading_deg.rem_euclid(360.).to_radians();
    let out = radial(a);
    let mut plan = TreePlan {
        tree,
        limbs: Vec::new(),
        crowns: Vec::new(),
        landing: Landing {
            deck: out * 0.257 + UP * 0.32,
            out,
            radius: 0.043,
            limb: 0,
        },
    };
    let mut rng = SplitMix64(tree.seed);
    let phase = rng.range(0., TAU);
    plan.limbs.push(trunk(phase, rng.range(0., TAU)));
    if let Habit::Forest(_) = habit {
        // Its foot stands in the ground of a slope too.
        plan.limbs[0].joints[0].center.y = -FOREST_ROOT;
        for j in &mut plan.limbs[0].joints {
            j.radius *= FOREST_GIRTH;
        }
        low_bough(&mut plan, tree.seed);
        roots(&mut plan, phase, FOREST_ROOT, &mut rng);
    } else {
        bearing(&mut plan);
        roots(&mut plan, phase, 0.012, &mut rng);
    }
    for i in 0..15 {
        let angle = phase + i as f32 * GOLDEN_ANGLE + rng.range(-0.19, 0.19);
        let mut branch = SplitMix64(mix64(tree.seed ^ (i + 1)));
        bough(&mut plan, i as usize, angle, &mut branch, habit);
    }
    // Short, lower fans on the flanks, away from the open approach.
    for sign in [-1., 1.] {
        let d = radial(a + sign * rng.range(1.42, 2.16));
        let (base, lift) = if terrace {
            ((0, if sign < 0. { 13 } else { 14 }), 0.215)
        } else {
            ((0, if sign < 0. { 6 } else { 8 }), 0.)
        };
        let end = d * rng.range(0.17, 0.29) * spread + UP * (rng.range(0.30, 0.39) + lift);
        let limb = plan.grow(
            base,
            LimbKind::Bough,
            [
                d * 0.085 + UP * (0.34 + lift),
                end - d * 0.095 - UP * 0.047,
                end,
            ],
            0.028,
            UP.cross(d) * 0.019,
        );
        for n in 0..4 {
            fork(
                &mut plan,
                (limb, 6 + n * 3),
                (d + UP.cross(d) * rng.range(-1., 1.)).normalize(),
                &mut rng,
            );
        }
        cap(&mut plan, limb, 0.043);
    }
    cap(&mut plan, 0, 0.052);
    for limb in &mut plan.limbs {
        for p in &mut limb.joints {
            p.center *= tree.height;
            p.radius *= tree.height;
        }
    }
    for crown in &mut plan.crowns {
        crown.radii *= tree.height;
    }
    plan.landing.deck *= tree.height;
    plan.landing.radius *= tree.height;
    plan
}

fn trunk(phase: f32, twist: f32) -> Limb {
    let joints = (0..=24)
        .map(|i| {
            let t = i as f32 / 24.;
            let bend = radial(phase + 2.2 * t) * t * 0.112
                + radial(twist) * (t * 10.).sin() * t.sqrt() * 0.054
                + radial(twist + 1.4) * (t * 16.).sin() * 0.013;
            let radius = 0.054 * (1. - t.powf(1.4) * 0.96) + 0.064 * (-t * 11.).exp();
            Joint {
                center: bend + UP * (0.915 * t - 0.018),
                radius,
            }
        })
        .collect();
    Limb {
        kind: LimbKind::Trunk,
        parent: None,
        joints,
    }
}

impl TreePlan {
    /// A cubic borne by an existing joint, with a damped sideways bend.
    fn grow(
        &mut self,
        from: (usize, usize),
        kind: LimbKind,
        controls: [Vec3; 3],
        radius: f32,
        bend: Vec3,
    ) -> usize {
        let start = self.limbs[from.0].joints[from.1].center;
        let [a, b, end] = controls;
        let steps = match kind {
            LimbKind::Bough => 16,
            LimbKind::Root => 10,
            LimbKind::Fork => 8,
            _ => 4,
        };
        let joints = (0..=steps)
            .map(|i| {
                let t = i as f32 / steps as f32;
                let u = 1. - t;
                let curve =
                    start * u.powi(3) + 3. * a * u * u * t + 3. * b * u * t * t + end * t.powi(3);
                let center = curve + bend * ((TAU * t).sin() * (PI * t).sin());
                let taper = 0.065 + 0.76 * u.powf(0.82) + 0.175 * u.powi(9);
                Joint {
                    center,
                    radius: radius * taper,
                }
            })
            .collect();
        let k = self.limbs.len();
        self.limbs.push(Limb {
            kind,
            parent: Some(from.0),
            joints,
        });
        k
    }
}

fn bearing(plan: &mut TreePlan) {
    let Landing { deck, out, .. } = plan.landing;
    let side = UP.cross(out);
    let end = deck - UP * 0.003;
    plan.landing.limb = plan.grow(
        (0, 5),
        LimbKind::Bough,
        [out * 0.093 + UP * 0.252, end - out * 0.09 - UP * 0.018, end],
        0.031,
        side * 0.009,
    );
    // Two buttresses reach the outer edge, leaving the approach clear.
    for sign in [-1., 1.] {
        let offset = side * sign;
        let tip = deck + offset * 0.031 - UP * 0.0025;
        plan.grow(
            (plan.landing.limb, 10),
            LimbKind::Fork,
            [
                deck - out * 0.07 + offset * 0.03 - UP * 0.025,
                tip - out * 0.038 - UP * 0.009,
                tip,
            ],
            0.013,
            Vec3::ZERO,
        );
    }
}

/// In a wood the lowest bough bears leaves where it would bear a deck.
fn low_bough(plan: &mut TreePlan, seed: u64) {
    let mut rng = SplitMix64(mix64(seed ^ 0x10B0));
    let Landing { deck, out, .. } = plan.landing;
    let limb = plan.grow(
        (0, 6),
        LimbKind::Bough,
        [
            out * 0.093 + UP * 0.262,
            deck - out * 0.09 - UP * 0.018,
            deck,
        ],
        0.026,
        UP.cross(out) * 0.02,
    );
    plan.landing.limb = limb;
    cap(plan, limb, 0.047);
    for n in 0..4 {
        let turn = if n % 2 == 0 { 1. } else { -1. };
        let aim = (out + UP.cross(out) * turn * rng.range(0.5, 1.4)).normalize();
        fork(plan, (limb, 7 + n * 3), aim, &mut rng);
    }
}

/// `deep`: how far under the foot of the tree the roots end.
fn roots(plan: &mut TreePlan, phase: f32, deep: f32, rng: &mut SplitMix64) {
    for i in 0..11 {
        let d = radial(phase + i as f32 * TAU / 11. + rng.range(-0.15, 0.15));
        let side = UP.cross(d) * rng.range(-0.038, 0.038);
        let end = d * rng.range(0.127, 0.205) + side - UP * deep;
        let root = plan.grow(
            (0, 3 + i % 4),
            LimbKind::Root,
            [d * 0.067 + UP * 0.104, d * 0.060 + side + UP * 0.009, end],
            rng.range(0.021, 0.039),
            side * 0.18,
        );
        let fork = end + UP.cross(d) * 0.042;
        plan.grow(
            (root, 6),
            LimbKind::Root,
            [fork - d * 0.04 + UP * 0.016, fork - d * 0.02, fork],
            0.009,
            Vec3::ZERO,
        );
    }
}

fn bough(plan: &mut TreePlan, i: usize, angle: f32, rng: &mut SplitMix64, habit: Habit) {
    let base = if habit == Habit::Terrace {
        14 + (i * 9 / 15)
    } else {
        11 + (i * 12 / 15)
    };
    let start = plan.limbs[0].joints[base];
    let d = radial(angle);
    let t = i as f32 / 14.;
    let spread = match habit {
        Habit::Forest(spread) => spread,
        _ => 1.,
    };
    let reach = rng.range(0.28, 0.41) * (1. - 0.74 * t.powi(3)) * spread;
    let end = start.center + d * reach + UP * rng.range(0.052, 0.20) * (1. - 0.6 * t);
    let side = UP.cross(d) * rng.range(-0.082, 0.082);
    let limb = plan.grow(
        (0, base),
        LimbKind::Bough,
        [
            start.center + d * reach * 0.25 + UP * rng.range(0.066, 0.194),
            end - d * reach * 0.36 + side - UP * rng.range(0.002, 0.085),
            end,
        ],
        start.radius * rng.range(0.49, 0.74),
        UP.cross(d) * rng.range(-0.036, 0.036) + UP * rng.range(-0.027, 0.027),
    );
    cap(plan, limb, rng.range(0.037, 0.065));
    for n in 0..5 {
        let turn = if n == 4 {
            0.
        } else if n % 2 == 0 {
            1.
        } else {
            -1.
        };
        let aim = radial(angle + turn * rng.range(0.71, 1.52));
        fork(plan, (limb, 6 + n * 2), aim, rng);
    }
}

fn cap(plan: &mut TreePlan, limb: usize, size: f32) {
    plan.crowns.push(Crown {
        limb,
        radii: Vec3::new(size, size * 0.61, size),
    });
}

fn fork(plan: &mut TreePlan, base: (usize, usize), aim: Vec3, rng: &mut SplitMix64) {
    let start = plan.limbs[base.0].joints[base.1];
    let delta = aim * rng.range(0.052, 0.118) + UP * rng.range(0.018, 0.111);
    let end = start.center + delta;
    let limb = plan.grow(
        base,
        LimbKind::Fork,
        [
            start.center + delta * 0.39 + UP * rng.range(-0.008, 0.039),
            end - aim * 0.037,
            end,
        ],
        start.radius * 0.7,
        UP.cross(aim) * rng.range(-0.014, 0.014),
    );
    for j in 0..4 {
        let dir = radial(j as f32 * GOLDEN_ANGLE + rng.range(-0.3, 0.3));
        let at = plan.limbs[limb].joints[5 + j];
        let tip = at.center + dir * rng.range(0.027, 0.059) + UP * rng.range(0.012, 0.041);
        let twig = plan.grow(
            (limb, 5 + j),
            LimbKind::Twig,
            [at.center + dir * 0.017, tip - UP * 0.014, tip],
            at.radius.max(0.0026) * 0.62,
            Vec3::ZERO,
        );
        let radii = Vec3::new(
            rng.range(0.042, 0.073),
            rng.range(0.026, 0.048),
            rng.range(0.041, 0.066),
        );
        plan.crowns.push(Crown { limb: twig, radii });
    }
}
