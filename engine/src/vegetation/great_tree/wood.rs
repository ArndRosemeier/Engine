use super::super::grow::{branch_frames, Part};
use crate::ease::smoothstep;
use crate::tree::TreeLod;
use engine_procgen::great_tree::{Limb, LimbKind};
use glam::Vec3;
use std::f32::consts::TAU;

/// How finely each kind of limb is drawn: corners round it, and every
/// so many joints a ring. No corners: that kind is left out.
pub(super) type Cuts = fn(LimbKind) -> (usize, usize);

/// The cuts of a tree that stands alone, by level.
pub(super) fn alone(detail: TreeLod) -> Cuts {
    match detail {
        TreeLod::Hero => |kind| match kind {
            LimbKind::Trunk => (64, 1),
            LimbKind::Root => (12, 1),
            LimbKind::Bough => (20, 1),
            LimbKind::Fork => (8, 1),
            LimbKind::Twig => (4, 2),
        },
        TreeLod::Mid => |kind| match kind {
            LimbKind::Trunk => (32, 1),
            LimbKind::Root => (8, 2),
            LimbKind::Bough => (10, 1),
            LimbKind::Fork => (6, 2),
            LimbKind::Twig => (3, 4),
        },
        TreeLod::Far => |kind| match kind {
            LimbKind::Trunk => (14, 2),
            LimbKind::Root => (5, 5),
            LimbKind::Bough => (6, 2),
            LimbKind::Fork => (3, 4),
            LimbKind::Twig => (3, 4),
        },
    }
}

/// The cuts of a tree in a wood of such trees: dozens stand in view.
pub(super) fn in_a_wood(detail: TreeLod) -> Cuts {
    match detail {
        TreeLod::Hero => |kind| match kind {
            LimbKind::Trunk => (48, 1),
            LimbKind::Root => (10, 1),
            LimbKind::Bough => (12, 1),
            LimbKind::Fork => (5, 2),
            LimbKind::Twig => (3, 4),
        },
        TreeLod::Mid => |kind| match kind {
            LimbKind::Trunk => (24, 2),
            LimbKind::Root => (5, 2),
            LimbKind::Bough => (6, 2),
            LimbKind::Fork => (3, 4),
            LimbKind::Twig => (0, 1),
        },
        TreeLod::Far => |kind| match kind {
            LimbKind::Trunk => (8, 4),
            LimbKind::Bough => (3, 8),
            _ => (0, 1),
        },
    }
}

pub(super) fn build(part: &mut Part, limbs: &[Limb], cuts: Cuts) {
    for (i, limb) in limbs.iter().enumerate() {
        let (sides, step) = cuts(limb.kind);
        if sides > 0 {
            branch(part, limb, sides, step, i as f32 * 2.4);
        }
    }
}

/// Bark in the damp shade of a wood: darker and warmer than the city trees'
/// up in the sun, with moss on the roots and the foot of the trunk.
pub(super) fn weather(part: &mut Part) {
    for v in &mut part.verts {
        let bark = Vec3::from(v.color) * Vec3::new(0.78, 0.68, 0.57);
        let damp = 0.6 * (1. - smoothstep(0.5, 9., v.p.y));
        let mossy = bark * Vec3::new(0.6, 0.98, 0.42);
        v.color = bark.lerp(mossy, damp).to_array();
    }
}

/// A few deep buttresses run into finer winding flutes. Return the radial
/// offset and its angular derivative so the normals follow the ridges.
fn relief(a: f32, t: f32, phase: f32, lobes: f32) -> (f32, f32) {
    let x = a * lobes + phase + 1.8 * (t * 4. + phase).sin();
    let y = a * (lobes * 2. + 1.) - 6. * t + phase;
    let (sx, cx) = x.sin_cos();
    let (sy, cy) = y.sin_cos();
    let strength = 0.106 + 0.045 * (-t * 5.).exp();
    (
        strength * sx + 0.033 * sy,
        strength * lobes * cx + 0.033 * (lobes * 2. + 1.) * cy,
    )
}

fn grain(p: Vec3, u: f32, v: f32, offset: f32) -> ([f32; 2], f32) {
    let a = (0.35 * p.x + 0.22 * p.y - 0.27 * p.z).sin();
    let b = (0.48 * p.z + 0.24 * p.x - 0.16 * p.y).cos();
    let shift = 0.5 + 0.18 * a + 0.14 * b + offset * 0.63;
    let rise = 0.34 * b - 0.19 * a + offset * 1.6;
    (
        [u + shift, v + rise],
        (0.45 + 0.39 * a + 0.31 * b).clamp(0., 1.),
    )
}

fn branch(part: &mut Part, limb: &Limb, sides: usize, step: usize, phase: f32) {
    let pts: Vec<_> = limb.joints.iter().map(|j| j.center).collect();
    let frames = branch_frames(&pts);
    let base = part.verts.len() as u32;
    let r0 = limb.joints[0].radius;
    // Wrap the linden strip in sectors on broad trunks. Any U >= 16
    // selects a different bark in the shared atlas. Split just the UVs
    // at a sector boundary and repeat an integer number of tiles there.
    let repeats = TAU * r0 / 3.2;
    let sectors = if repeats > 30. && sides.is_multiple_of(4) {
        4
    } else if repeats > 15. && sides.is_multiple_of(2) {
        2
    } else {
        1
    };
    let span = sides / sectors;
    let wraps = (repeats / sectors as f32).round().clamp(1., 14.);
    let mut v = phase.fract();
    let lobes = match limb.kind {
        LimbKind::Trunk => 8.,
        LimbKind::Bough => 4.,
        _ => 2.,
    };
    for (i, joint) in limb.joints.iter().enumerate() {
        if i > 0 {
            v += pts[i].distance(pts[i - 1]) / 5.2;
        }
        if i % step != 0 {
            continue;
        }
        let t = i as f32 / (pts.len() - 1) as f32;
        let (x, y) = frames[i];
        for j in 0..=sides {
            let f = j as f32 / sides as f32;
            let a = TAU * (f % 1.);
            let (s, c) = a.sin_cos();
            let radial = x * c + y * s;
            let (offset, slope) = relief(a, t, phase, lobes);
            let normal = (radial * (1. + offset) - (y * c - x * s) * slope).normalize();
            let p = joint.center + radial * joint.radius * (1. + offset);
            let shade = (0.24 - offset * 1.6 + 0.14 * (1. - normal.y)).clamp(0., 0.88);
            let u = if j == 0 {
                0.
            } else {
                ((j - 1) % span + 1) as f32 / span as f32 * wraps
            };
            // Vary the grain with position to avoid tiling over a hundred
            // metres of bark. The seam copies use the same local offset.
            let (uv, lichen) = grain(p, u, v, offset);
            let id = part.vert(p, normal, uv, 0., 0., shade);
            // Pale sun-bleached bark and lichen on the upward faces.
            let moss = (0.23 + normal.y.max(0.).powi(3) * 0.7) * lichen;
            part.verts[id as usize].color = Vec3::new(1.26, 1.18, 1.05)
                .lerp(Vec3::new(0.58, 1.04, 0.35), moss)
                .to_array();
            if j != 0 && j != sides && j.is_multiple_of(span) {
                let mut next = part.verts[id as usize];
                next.uv[0] -= wraps;
                part.verts.push(next);
            }
        }
    }
    stitch(part, base, (pts.len() - 1) / step, sides, span);
}

fn stitch(part: &mut Part, base: u32, rings: usize, sides: usize, span: usize) {
    let stride = (sides + sides / span) as u32;
    let column = |j: usize| (j + j / span) as u32;
    for ring in 0..rings as u32 {
        for j in 0..sides {
            let a = base + ring * stride + column(j);
            part.tri(a, a + 1, a + stride);
            part.tri(a + 1, a + stride + 1, a + stride);
        }
    }
    let tip = base + rings as u32 * stride;
    for j in 1..sides - 1 {
        part.tri(tip, tip + column(j), tip + column(j + 1));
        part.tri(base, base + column(j + 1), base + column(j));
    }
}
