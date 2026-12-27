//! Inner cloth pulled in where it comes through an outer garment.
//!
//! Dressing leaves covered cloth out, but not where some pose shows it: hose
//! under a stiff skirt is out in the open in a stride and comes through the
//! skirt in a crouch. Such cloth is laid a little closer to the limb instead,
//! by as much as it came through in the checked poses, fading out round it.

use super::strap::Near;
use super::{key, rigid_joint, shown_poses, Layered, Posed, TriGrid, THROUGH_REACH};
use crate::anim::AnimatedModel;
use crate::error::EngineResult;
use crate::fast_map::HashMap;
use glam::Vec3;

/// The furthest cloth is pulled in (metres).
const MOST: f32 = 0.025;
/// Pulled in under [`super::DressStyle::drawn_in`], it stays this far (metres)
/// over what is under it.
const LEFT: f32 = 0.002;
/// Pulled in this much more (metres) than it came through.
const SPARE: f32 = 0.003;
/// How often the pull spreads to the neighbours, and how much of it is left.
const SPREAD: usize = 4;
const KEPT: f32 = 0.75;

/// Pulls in what comes through in `clips` (clip, times). `reach`: how far out
/// an outer garment still covers a point at rest. `on_top`: never into what
/// lies under it.
pub(super) fn pull_in(
    model: &mut AnimatedModel,
    layers: &[Layered],
    straps: &[usize],
    clips: &[(&str, &[f32])],
    reach: f32,
    on_top: bool,
) -> EngineResult<()> {
    let garments: Vec<&Layered> = layers
        .iter()
        .filter(|l| l.layer > 0.0 && !straps.contains(&l.mesh))
        .collect();
    let rest: Vec<(Posed, TriGrid)> = garments
        .iter()
        .map(|l| {
            let p = Posed::rest(&model.meshes[l.mesh]);
            let g = TriGrid::new(&p, reach);
            (p, g)
        })
        .collect();
    // What to watch: (inner, vertex, outer), covered at rest.
    let mut watch: Vec<(usize, u32, usize)> = vec![];
    for (i, inner) in garments.iter().enumerate() {
        if rigid_joint(&model.meshes[inner.mesh]).is_some() {
            continue;
        }
        for (o, outer) in garments.iter().enumerate() {
            if outer.layer <= inner.layer {
                continue;
            }
            let (here, (cover, grid)) = (&rest[i].0, &rest[o]);
            watch.extend(here.drawn.iter().filter_map(|&v| {
                let (p, n) = (here.p[v as usize], here.n[v as usize]);
                grid.hits_any(cover, p - n * 0.002, n, reach, |_| true)
                    .then_some((i, v, o))
            }));
        }
    }
    if watch.is_empty() {
        return Ok(());
    }
    let poses = shown_poses(model, clips, "dress", false)?;
    let threads = crate::platform::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = poses.len().div_ceil(threads.clamp(1, 8)).max(1);
    let deepest: Vec<f32> = crate::platform::thread::scope(|s| {
        let (model, garments, watch) = (&*model, &garments, &watch);
        let parts: Vec<_> = poses
            .chunks(chunk)
            .map(|poses| {
                s.spawn(move || {
                    let mut deep = vec![0.0f32; watch.len()];
                    for (mats, cloth) in poses {
                        let posed: Vec<(Posed, TriGrid)> = garments
                            .iter()
                            .map(|l| {
                                let m = &model.meshes[l.mesh];
                                let p = Posed::skinned(m, mats, cloth.get(&l.mesh));
                                let g = TriGrid::new(&p, THROUGH_REACH);
                                (p, g)
                            })
                            .collect();
                        for (&(i, v, o), deep) in watch.iter().zip(&mut deep) {
                            let (p, n) = (posed[i].0.p[v as usize], posed[i].0.n[v as usize]);
                            let (outer, grid) = &posed[o];
                            let hit = grid.hit_where(outer, p, -n, THROUGH_REACH, |f| {
                                outer.face_normal(f).dot(n) > 0.2
                            });
                            if let Some((d, _)) = hit {
                                *deep = deep.max(d + SPARE);
                            }
                        }
                    }
                    deep
                })
            })
            .collect();
        let mut all = vec![0.0f32; watch.len()];
        for part in parts {
            let found = part.join().expect("a tucking thread panicked");
            for (a, d) in all.iter_mut().zip(found) {
                *a = a.max(d);
            }
        }
        all
    });
    for (i, inner) in garments.iter().enumerate() {
        let mut pull: HashMap<u32, f32> = HashMap::default();
        for (&(k, v, _), &d) in watch.iter().zip(&deepest) {
            if k == i && d > 0.0 {
                let most = pull.entry(v).or_default();
                *most = most.max(d);
            }
        }
        if on_top {
            // What comes through further than it can go in would still show.
            pull.retain(|_, d| *d <= MOST);
        }
        for d in pull.values_mut() {
            *d = d.min(MOST);
        }
        if !pull.is_empty() {
            let room = on_top.then(|| room_under(model, layers, inner));
            lay_in(model, inner.mesh, &pull, room.as_deref());
        }
    }
    Ok(())
}

/// How far each point of `inner` may move inwards before it is [`LEFT`] over
/// the layers under it (the skin and the garments further in), at rest: as far
/// as nothing of them is near on any side. Straight inwards is not enough: a
/// hood hangs beside an ear.
fn room_under(model: &AnimatedModel, layers: &[Layered], inner: &Layered) -> Vec<f32> {
    let here = Posed::rest(&model.meshes[inner.mesh]);
    let mut room = vec![MOST; here.p.len()];
    for under in layers.iter().filter(|l| l.layer < inner.layer) {
        let below = Posed::rest(&model.meshes[under.mesh]);
        let grid = TriGrid::new(&below, MOST + LEFT);
        let points = Near::new(&below.p, MOST + LEFT);
        for (room, (&p, &n)) in room.iter_mut().zip(here.p.iter().zip(&here.n)) {
            let facing = |f: usize| below.face_normal(f).dot(n) > 0.0;
            let straight = grid.hit_where(&below, p, -n, MOST + LEFT, facing);
            for d in straight.map(|h| h.0).into_iter().chain(points.distance(p)) {
                *room = room.min((d - LEFT).max(0.0));
            }
        }
    }
    room
}

/// Moves the points of mesh `mi` inwards by `pull`, spread over its faces, by
/// no more than the `room` there; points at one place (a seam) move as one.
fn lay_in(model: &mut AnimatedModel, mi: usize, pull: &HashMap<u32, f32>, room: Option<&[f32]>) {
    let m = &mut model.meshes[mi];
    let mut ids = HashMap::default();
    let weld: Vec<usize> = m
        .positions
        .iter()
        .map(|&p| {
            let next = ids.len();
            *ids.entry(key(p, 1e-4)).or_insert(next)
        })
        .collect();
    let mut by = vec![0.0f32; ids.len()];
    let mut out = vec![Vec3::ZERO; ids.len()];
    for (v, &w) in weld.iter().enumerate() {
        out[w] += m.normals[v];
        by[w] = by[w].max(pull.get(&(v as u32)).copied().unwrap_or(0.0));
    }
    for _ in 0..SPREAD {
        let last = by.clone();
        for t in m.indices.chunks_exact(3) {
            let t = [t[0], t[1], t[2]].map(|v| weld[v as usize]);
            let most = t.map(|w| last[w]).into_iter().fold(0.0, f32::max);
            for w in t {
                by[w] = by[w].max(most * KEPT);
            }
        }
    }
    for (v, &w) in weld.iter().enumerate() {
        by[w] = by[w].min(room.map_or(MOST, |r| r[v]));
    }
    for (v, &w) in weld.iter().enumerate() {
        let inwards = out[w].normalize_or_zero() * by[w];
        m.positions[v] -= inwards;
    }
}
