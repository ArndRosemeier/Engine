use super::super::{
    grow::{add_card, far_masses, far_push, icosahedron, Part},
    rng::Rng,
    Bloom,
};
use crate::{
    rng::{mix64, SplitMix64},
    tree::TreeLod,
};
use engine_procgen::great_tree::TreePlan;
use glam::Vec3;
use std::f32::consts::TAU;

pub(super) const SPRAY: u32 = 17;

/// How a crown is drawn: the leaf cards of each cluster and their size,
/// and how far the plain mass inside it reaches.
pub(super) struct Leafage {
    cards: usize,
    scale: f32,
    core: f32,
    /// The mass inside, in the crown's colour (sRGB) all year. `None`: green
    /// that turns in autumn.
    tone: Option<Vec3>,
}

impl Leafage {
    pub(super) fn alone(detail: TreeLod) -> Self {
        let (cards, scale, core) = match detail {
            TreeLod::Hero => (39, 0.65, 0.61),
            TreeLod::Mid => (10, 1.01, 0.85),
            TreeLod::Far => (0, 0., 1.12),
        };
        Self {
            cards,
            scale,
            core,
            tone: None,
        }
    }

    /// A tree in a wood of such trees, near and at middle distance.
    pub(super) fn in_a_wood(near: bool, bloom: Option<Bloom>) -> Self {
        let (cards, scale, core) = if near {
            (20, 0.92, 0.33)
        } else {
            (5, 1.42, 0.5)
        };
        Self {
            cards,
            scale,
            core,
            // Small and nearly as light as the leaves round it: a dark ball shows between them.
            tone: bloom.map(|b| Vec3::from(b.color) * 0.95),
        }
    }
}

pub(super) fn build(leaves: &mut Part, core: &mut Part, plan: &TreePlan, look: &Leafage) {
    let (dirs, faces) = icosahedron();
    for crown in plan.crowns() {
        let mut rng = SplitMix64(mix64(plan.seed() ^ crown.limb as u64));
        let limb = &plan.limbs()[crown.limb];
        let tip = limb.joints.last().expect("every limb has a tip").center;
        let center = tip + Vec3::Y * crown.radii.y * 0.36;
        let base = core.verts.len() as u32;
        let tint = rng.range(0.76, 1.08);
        let size = look.core;
        for d in &dirs {
            let p = center + *d * crown.radii * size * rng.range(0.81, 1.21);
            let light = tint * (0.90 + 0.16 * d.y);
            let green = Vec3::new(0.28, 0.41, 0.16) * light;
            let amber = Vec3::new(0.71, 0.355, 0.093) * light;
            let (green, amber) = match look.tone {
                Some(tone) => (tone * light, tone * light),
                None => (green, amber),
            };
            far_push(
                core,
                p,
                *d,
                1.,
                1.,
                green.to_array(),
                amber.to_array(),
                0.20,
            );
        }
        for [a, b, c] in faces {
            core.tri(base + a, base + b, base + c);
        }
        for _ in 0..look.cards {
            tuft(leaves, center, crown.radii, look.scale, &mut rng);
        }
    }
}

/// The crown from afar: its clusters gathered into masses of foliage.
pub(super) fn masses(part: &mut Part, plan: &TreePlan) {
    let clusters: Vec<_> = (plan.crowns().iter())
        .map(|c| {
            let tip = plan.limbs()[c.limb].joints.last().expect("a tip").center;
            (tip + Vec3::Y * c.radii.y * 0.36, c.radii.max_element())
        })
        .collect();
    let mut rng = Rng::from(&["great tree", "masses"], plan.seed() as u32);
    far_masses(part, &clusters, MASSES, &mut rng);
}

/// Masses of foliage in a far crown: about one to a bough and its forks.
const MASSES: usize = 40;

fn tuft(part: &mut Part, center: Vec3, radii: Vec3, scale: f32, rng: &mut SplitMix64) {
    let y = rng.range(-1., 1.);
    let (s, c) = rng.range(0., TAU).sin_cos();
    let h = (1. - y * y).sqrt();
    let d = Vec3::new(s * h, y, c * h);
    let axis = (d + Vec3::Y * rng.range(-0.15, 0.42)).normalize();
    let side = axis.any_orthonormal_vector();
    let side = glam::Quat::from_axis_angle(axis, rng.range(0., TAU)) * side;
    let size = radii.max_element() * rng.range(0.68, 1.16) * scale;
    let base = center + radii * d * rng.range(0.69, 1.04) - axis * size * 0.44;
    add_card(
        part,
        base,
        axis,
        side,
        size * 1.18,
        size,
        SPRAY,
        d,
        side.cross(axis),
        0.39,
        rng.unit(),
        0.37 - 0.31 * y,
        rng.chance(0.5),
    );
}

/// Knots of small leaves on old branches and curtains below them. The
/// supports under the landing only grow down, keeping the deck clear.
pub(super) fn undergrowth(leaves: &mut Part, plan: &TreePlan, detail: TreeLod) -> Part {
    use super::super::grow::CELL_MOSS;
    use engine_procgen::great_tree::LimbKind;
    let mut moss = Part::default();
    if detail == TreeLod::Far {
        return moss;
    }
    let h = plan.height();
    for (i, limb) in plan.limbs().iter().enumerate() {
        if limb.kind != LimbKind::Bough {
            continue;
        }
        let mut rng = SplitMix64(mix64(plan.seed().wrapping_add(i as u64)));
        for pair in limb.joints[4..].windows(2) {
            if rng.chance(0.5) {
                continue;
            }
            let tangent = pair[1].center - pair[0].center;
            let side = Vec3::Y.cross(tangent).normalize_or(Vec3::X);
            let r = pair[0].radius;
            let p = pair[0].center + side * rng.range(-0.49, 0.49) * r;
            let length = rng.range(0.015, 0.086) * h;
            let mut fan = SplitMix64(rng.next_u64());
            for _ in 0..if detail == TreeLod::Hero { 14 } else { 5 } {
                let base = p + tangent * fan.unit() + side * fan.range(-0.32, 0.32) * r;
                let down = (-Vec3::Y + side * fan.range(-0.1, 0.1)).normalize();
                let across = if fan.chance(0.5) {
                    side
                } else {
                    down.cross(side).normalize()
                };
                let normal = across.cross(down);
                let safe = (base.y - plan.landing().deck.y - h * 0.038).max(0.);
                let len = if i == plan.landing().limb {
                    length
                } else {
                    length.min(safe)
                };
                if len > h * 0.012 {
                    add_card(
                        &mut moss,
                        base - Vec3::Y * r * 0.55,
                        down,
                        across,
                        fan.range(0.003, 0.009) * h,
                        len * fan.range(0.48, 1.),
                        CELL_MOSS,
                        normal,
                        normal,
                        0.45,
                        fan.range(0.12, 0.45),
                        0.27,
                        fan.chance(0.5),
                    );
                }
                if i != plan.landing().limb && safe > r {
                    tuft(
                        leaves,
                        base + Vec3::Y * r * 0.77,
                        Vec3::new(1., 0.71, 1.) * h * 0.014,
                        1.22,
                        &mut fan,
                    );
                }
            }
        }
    }
    moss
}
