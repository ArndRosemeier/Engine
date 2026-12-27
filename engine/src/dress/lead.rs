//! Loose cloth led round a limb it would else be pierced by.
//!
//! Where a skirt hangs off the legs, its points follow the skin near them,
//! blended smoothly in between ([`super::follow_skin`]). In the middle of a
//! thigh of a short, stout body that blend holds so much of the other leg that
//! the raised knee goes straight through the front of the skirt. The cloth
//! simulation starts from there and cannot always bring it round again. So
//! the cloth over such a place takes on more of the limb's own motion, step by
//! step until the limb stays inside in the checked poses.

use super::strap::strongest;
use super::{shown_poses, swings_free, Layered, Posed, TriGrid, LOOSE_THROUGH, LOOSE_WATCH};
use crate::anim::{AnimatedModel, SkinMesh};
use crate::error::EngineResult;
use crate::fast_map::HashMap;
use glam::{Mat4, Vec3};
use std::collections::BTreeMap;

/// How often the cloth is asked and led on...
const ROUNDS: usize = 5;
/// ...how much of the way each time...
const SHARE: f32 = 0.3;
/// ...and how many points further the change fades out.
const SPREAD: usize = 6;
/// How often the changed cloth is evened out after each time.
const EVEN: usize = 10;
/// When a smaller share of what the cloth covers comes out, it is a fold or a
/// rim and no limb: leading the cloth would not help.
const FEW: f32 = 0.025;

/// A point's joints and how much it follows each.
type Hold = BTreeMap<u16, f32>;

fn hold(m: &SkinMesh, v: usize) -> Hold {
    let mut h = Hold::new();
    for (j, w) in m.joints[v].iter().zip(&m.weights[v]) {
        if *w > 0.0 {
            *h.entry(*j).or_default() += w;
        }
    }
    h
}

fn add(to: &mut Hold, from: &Hold, share: f32) {
    for (j, w) in from {
        *to.entry(*j).or_default() += w * share;
    }
}

/// `a`, `share` of the way to `b`.
fn blend(a: &Hold, b: &Hold, share: f32) -> Hold {
    let mut h = Hold::new();
    add(&mut h, a, 1.0 - share);
    add(&mut h, b, share);
    h
}

/// Leads the loose cloth of `model` round what lies under it in `clips`.
pub(super) fn round_limbs(
    model: &mut AnimatedModel,
    layers: &[Layered],
    clips: &[(&str, &[f32])],
) -> EngineResult<()> {
    let loose: Vec<Layered> = layers
        .iter()
        .filter(|l| swings_free(&model.meshes[l.mesh]))
        .copied()
        .collect();
    if loose.is_empty() || clips.is_empty() {
        return Ok(());
    }
    // As skinned: where the cloth is before it swings.
    let mut still = model.clone();
    still.cloth = None;
    let poses: Vec<Vec<Mat4>> = shown_poses(&still, clips, "dress", false)?
        .into_iter()
        .map(|p| p.0)
        .collect();
    drop(still);
    for l in loose {
        let under: Vec<usize> = layers
            .iter()
            .filter(|i| i.layer < l.layer && !swings_free(&model.meshes[i.mesh]))
            .map(|i| i.mesh)
            .collect();
        lead(model, l.mesh, &under, &poses);
    }
    Ok(())
}

/// Which points of the cloth lie in one place (a seam), and what is beside them.
struct Net {
    /// Per vertex, its place.
    at: Vec<usize>,
    beside: Vec<Vec<usize>>,
    /// Which places swing.
    free: Vec<bool>,
    holds: Vec<Hold>,
}

impl Net {
    fn of(m: &SkinMesh) -> Self {
        let mut ids: HashMap<[i32; 3], usize> = HashMap::default();
        let at: Vec<usize> = m
            .positions
            .iter()
            .map(|p| {
                let next = ids.len();
                let place = (*p * 1e4).round().as_ivec3().to_array();
                *ids.entry(place).or_insert(next)
            })
            .collect();
        let mut net = Net {
            at,
            beside: vec![vec![]; ids.len()],
            free: vec![false; ids.len()],
            holds: vec![Hold::new(); ids.len()],
        };
        for (v, &r) in net.at.iter().enumerate() {
            net.free[r] = m.push[v][0] > 0.0;
            net.holds[r] = hold(m, v);
        }
        for t in m.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|v| net.at[v as usize]);
            for (a, b) in [(a, b), (b, c), (c, a)] {
                net.beside[a].push(b);
                net.beside[b].push(a);
            }
        }
        net
    }

    /// `change` (toward which joints, and how much of the way) spread one step
    /// to the cloth beside it.
    fn spread(&self, change: &[Option<(Hold, f32)>]) -> Vec<Option<(Hold, f32)>> {
        let one = |r: usize| {
            let (mut mean, mut sum) = (Hold::new(), 0.0);
            for (to, much) in self.beside[r].iter().filter_map(|&b| change[b].as_ref()) {
                add(&mut mean, to, *much);
                sum += much;
            }
            if !self.free[r] || sum <= 0.0 {
                return change[r].clone();
            }
            mean.values_mut().for_each(|w| *w /= sum);
            let much = sum / self.beside[r].len() as f32;
            Some(match &change[r] {
                None => (mean, much),
                Some((to, own)) => (blend(to, &mean, 0.5), own.max(much)),
            })
        };
        (0..change.len()).map(one).collect()
    }

    /// Evens out how the changed cloth follows the joints: two neighbours that
    /// go with different legs would tear apart.
    fn even(&mut self, change: &[Option<(Hold, f32)>]) {
        let one = |r: usize| {
            let own = &self.holds[r];
            if change[r].is_none() || self.beside[r].is_empty() {
                return own.clone();
            }
            let mut mean = Hold::new();
            let share = 1.0 / self.beside[r].len() as f32;
            for &b in &self.beside[r] {
                add(&mut mean, &self.holds[b], share);
            }
            blend(own, &mean, 0.5)
        };
        self.holds = (0..self.holds.len()).map(one).collect();
    }
}

/// Changes how `cloth` follows the joints until what is `under` it stays
/// inside in `poses`, or comes out no further.
fn lead(model: &mut AnimatedModel, cloth: usize, under: &[usize], poses: &[Vec<Mat4>]) {
    // Each point the cloth covers at rest.
    let rest = Posed::rest(&model.meshes[cloth]);
    let grid = TriGrid::new(&rest, LOOSE_WATCH);
    let mut watch: Vec<(usize, u32)> = vec![];
    for &i in under {
        let here = Posed::rest(&model.meshes[i]);
        watch.extend(here.drawn.iter().filter_map(|&v| {
            let (p, n) = (here.p[v as usize], here.n[v as usize]);
            grid.hit(&rest, p - n * 1e-4, n, LOOSE_WATCH)?;
            Some((i, v))
        }));
    }
    let mut net = Net::of(&model.meshes[cloth]);
    for round in 0..ROUNDS {
        let found = pierced(model, cloth, &watch, poses);
        let out = found.iter().filter(|d| d.0 > 0.0).count();
        if out == 0 || (round == 0 && (out as f32) < FEW * found.len() as f32) {
            return;
        }
        // The cloth that is pierced goes the way of what comes through it.
        let mut to: Vec<Option<(Hold, f32)>> = vec![None; net.holds.len()];
        for (&(i, v), &(d, face)) in watch.iter().zip(&found).filter(|x| x.1 .0 > 0.0) {
            let limb = hold(&model.meshes[i], v as usize);
            for c in rest.tris[face] {
                let (h, sum) = to[net.at[c as usize]].get_or_insert_default();
                add(h, &limb, d);
                *sum += d;
            }
        }
        let mut change: Vec<Option<(Hold, f32)>> = to
            .into_iter()
            .zip(&net.free)
            .map(|(to, free)| {
                let (mut h, sum) = to.filter(|_| *free)?;
                h.values_mut().for_each(|w| *w /= sum);
                Some((h, SHARE))
            })
            .collect();
        for _ in 0..SPREAD {
            change = net.spread(&change);
        }
        let m = &mut model.meshes[cloth];
        for (h, c) in net.holds.iter_mut().zip(&change) {
            if let Some((to, much)) = c {
                *h = blend(h, to, *much);
            }
        }
        for _ in 0..EVEN {
            net.even(&change);
        }
        for (v, &r) in net.at.iter().enumerate() {
            if change[r].is_some() {
                let all = net.holds[r].iter().map(|(j, w)| (*j, *w));
                (m.joints[v], m.weights[v]) = strongest(all);
            }
        }
    }
}

/// Per watched point, how far out of the cloth it comes at worst, and through
/// which face.
fn pierced(
    model: &AnimatedModel,
    cloth: usize,
    watch: &[(usize, u32)],
    poses: &[Vec<Mat4>],
) -> Vec<(f32, usize)> {
    let threads = crate::platform::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = poses.len().div_ceil(threads.clamp(1, 8)).max(1);
    crate::platform::thread::scope(|s| {
        let parts: Vec<_> = poses
            .chunks(chunk)
            .map(|poses| {
                s.spawn(move || {
                    let mut deep = vec![(0.0f32, 0usize); watch.len()];
                    for mats in poses {
                        let outer = Posed::skinned(&model.meshes[cloth], mats, None);
                        let grid = TriGrid::new(&outer, LOOSE_THROUGH);
                        for (&(i, v), deep) in watch.iter().zip(&mut deep) {
                            let (p, n): (Vec3, Vec3) =
                                super::skin_vertex(&model.meshes[i], v as usize, mats);
                            let hit = grid
                                .hit(&outer, p, -n, LOOSE_THROUGH)
                                .filter(|(_, f)| outer.face_normal(*f).dot(n) > 0.2);
                            if let Some((d, f)) = hit {
                                if d > deep.0 {
                                    *deep = (d, f);
                                }
                            }
                        }
                    }
                    deep
                })
            })
            .collect();
        let mut all = vec![(0.0f32, 0usize); watch.len()];
        for part in parts {
            let found = part.join().expect("a dressing thread panicked");
            for (a, d) in all.iter_mut().zip(found) {
                if d.0 > a.0 {
                    *a = d;
                }
            }
        }
        all
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dress::{clipping, tests::limb_in_a_skirt};

    #[test]
    fn a_loose_skirt_is_led_round_a_limb_that_bends_out_of_it() {
        let (mut model, layers) = limb_in_a_skirt();
        let out = |m: &AnimatedModel| clipping(m, &layers, "bend", &[0.15]).unwrap().total();
        let before = out(&model);
        round_limbs(&mut model, &layers, &[("bend", &[0.15])]).unwrap();
        let after = out(&model);
        assert!(after * 3 < before, "{before} through, then {after}");
        let sums = model.meshes[1]
            .weights
            .iter()
            .map(|w| w.iter().sum::<f32>());
        assert!(sums.into_iter().all(|s| (s - 1.0).abs() < 1e-4));
    }
}
