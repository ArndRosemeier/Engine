//! Cloth under a belt goes with the belt.
//!
//! A belt rides stiffly on one joint, the coat under it follows the skin. Where
//! the body bends at the waist the coat's back bulges out over the belt, and
//! the belt sinks into it. A real belt holds the cloth to the body: near the
//! belt the cloth takes the belt's joint, fading out above and below it.

use super::wrap::{short_of, SkinSurface, Worn};
use super::{key, rigid_joint, Layered};
use crate::anim::{AnimatedModel, SkinMesh};
use crate::fast_map::HashMap;
use glam::Vec3;

/// Cloth this close (metres) to a strap is held by it altogether...
const HELD: f32 = 0.02;
/// ...and this far from it not at all.
const FREE: f32 = 0.09;

/// Cloth goes with a strap only where joints this few steps from the strap's
/// move it. A sleeve or a glove that hangs beside a belt is not under it.
const NEAR_JOINTS: usize = 3;

/// Parts of a strap this close (metres) rise together: buckle and leather.
const TOGETHER: f32 = 0.03;
/// A strap is never lifted further than this (metres).
const HIGHEST: f32 = 0.05;
/// What a strap keeps over the layers under it beyond the gap all layers keep:
/// cloth shifts under it in a stride.
const SLACK: f32 = 0.002;

/// Lifts a strap over the layers worn under it: they are laid on each other
/// after it was made, and stand higher than it knows. It keeps its thickness:
/// each part rises as far as the lowest part near it must.
pub(super) fn lift(m: &mut SkinMesh, skin: &SkinSurface, worn: &Worn) {
    let short: Vec<Option<(f32, Vec3)>> = m
        .positions
        .iter()
        .map(|&p| short_of(skin, worn, p))
        .collect();
    let near = Near::new(&m.positions, TOGETHER);
    let most: Vec<f32> = (0..m.positions.len())
        .map(|v| {
            near.within(m.positions[v])
                .filter_map(|(k, _)| short[k].map(|s| s.0 + SLACK))
                .fold(0.0, f32::max)
                .min(HIGHEST)
        })
        .collect();
    // Evened out, and all of one part the same way.
    let moved: Vec<Vec3> = (0..m.positions.len())
        .map(|v| {
            let (mut by, mut way, mut sum) = (0.0, Vec3::ZERO, 0.0);
            for (k, d) in near.within(m.positions[v]) {
                let w = 1.0 - d / TOGETHER;
                by += most[k] * w;
                way += short[k].map_or(Vec3::ZERO, |s| s.1) * w;
                sum += w;
            }
            m.positions[v] + way.normalize_or_zero() * (by / sum.max(1e-6))
        })
        .collect();
    m.positions = moved.into();
}

/// Ties the garments under each strap (one bound to a single joint) to it.
pub(super) fn hold_under(model: &mut AnimatedModel, layers: &[Layered], straps: &[usize]) {
    for &s in straps {
        let Some(joint) = rigid_joint(&model.meshes[s]) else {
            continue;
        };
        let Some(top) = layers.iter().find(|l| l.mesh == s).map(|l| l.layer) else {
            continue;
        };
        let heights: Vec<f32> = model
            .skeleton
            .inverse_bind
            .iter()
            .map(|m| m.inverse().w_axis.y)
            .collect();
        // What hangs from the strap's joint and leads down: a skirt goes with
        // the thighs, also right under the belt.
        let below = |j: u16| heights[j as usize] < heights[joint as usize] - 1e-3;
        let trunk = joints_near(&model.skeleton.parents, joint as usize);
        let strap = model.meshes[s].positions.clone();
        let near = Near::new(&strap, FREE);
        for l in layers.iter().filter(|l| l.layer > 0.0 && l.layer < top) {
            let m = &mut model.meshes[l.mesh];
            if rigid_joint(m).is_some() {
                continue;
            }
            for v in 0..m.positions.len() {
                let Some(d) = near.distance(m.positions[v]) else {
                    continue;
                };
                let (joints, weights) = (m.joints[v], m.weights[v]);
                let own: f32 = (0..4)
                    .filter(|&k| {
                        weights[k] > 0.0 && (below(joints[k]) || !trunk[joints[k] as usize])
                    })
                    .map(|k| weights[k])
                    .sum();
                let held = (1.0 - crate::ease::smoothstep(HELD, FREE, d)) * (1.0 - own).max(0.0);
                if held > 0.0 {
                    (m.joints[v], m.weights[v]) = toward(joints, weights, joint, held);
                }
            }
        }
    }
}

/// Which joints are at most [`NEAR_JOINTS`] steps from `joint`.
fn joints_near(parents: &[Option<usize>], joint: usize) -> Vec<bool> {
    let mut near = vec![false; parents.len()];
    near[joint] = true;
    for _ in 0..NEAR_JOINTS {
        let before = near.clone();
        for (child, parent) in parents.iter().enumerate() {
            let Some(parent) = *parent else { continue };
            near[child] |= before[parent];
            near[parent] |= before[child];
        }
    }
    near
}

/// The weights with a share `held` of the whole given to `joint`.
fn toward(joints: [u16; 4], weights: [f32; 4], joint: u16, held: f32) -> ([u16; 4], [f32; 4]) {
    let (mut j, mut w) = (joints, weights.map(|w| w * (1.0 - held)));
    let slot = (0..4)
        .find(|&k| j[k] == joint && w[k] > 0.0)
        .unwrap_or_else(|| {
            // Four at most: the lightest makes room.
            let k = (0..4).min_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap_or(0);
            (j[k], w[k]) = (joint, 0.0);
            k
        });
    w[slot] += held;
    let sum: f32 = w.iter().sum();
    (j, w.map(|x| x / sum))
}

/// Points in cells of `reach`, to find those within it.
pub(super) struct Near<'a> {
    points: &'a [Vec3],
    reach: f32,
    cells: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl<'a> Near<'a> {
    pub(super) fn new(points: &'a [Vec3], reach: f32) -> Self {
        let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::default();
        for (i, p) in points.iter().enumerate() {
            cells.entry(key(*p, reach)).or_default().push(i as u32);
        }
        Near {
            points,
            reach,
            cells,
        }
    }

    /// The points within reach of `p`, and how far each is.
    fn within(&self, p: Vec3) -> impl Iterator<Item = (usize, f32)> + '_ {
        let (x, y, z) = key(p, self.reach);
        (0..27)
            .map(move |i| (x + i % 3 - 1, y + i / 3 % 3 - 1, z + i / 9 - 1))
            .filter_map(|c| self.cells.get(&c))
            .flatten()
            .map(move |&k| (k as usize, self.points[k as usize].distance(p)))
            .filter(|(_, d)| *d < self.reach)
    }

    pub(super) fn distance(&self, p: Vec3) -> Option<f32> {
        self.within(p).map(|(_, d)| d).min_by(f32::total_cmp)
    }
}
