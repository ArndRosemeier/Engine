//! Fitted garments wrapped on the body: each garment point near the skin is
//! pinned to a spot of the skin (a triangle and a place in it) at a height
//! above it, and every layer sits strictly higher than the layers under it
//! at that spot. The point then takes exactly that spot's skin weights, so
//! in any pose it is that skin spot moved out along the skin's normal: two
//! layers over the same spot keep their order however the body moves.
//!
//! Heights are measured along a smoothed skin normal (over a few
//! centimetres), so the layers fold together in tight bends (the back of
//! the knee, the inside of the elbow) instead of crossing. All of it is done
//! once, when dressing; nothing runs per frame.

use super::key;
use crate::anim::{Skeleton, SkinMesh};
use glam::Vec3;
use std::collections::HashMap;

/// Space (metres) between a layer and the one under it.
pub(crate) const LAYER_GAP: f32 = 0.002;

/// How far (metres) skin normals are smoothed over.
const SMOOTH: f32 = 0.04;

/// Skin point grid cell (metres).
const CELL: f32 = 0.02;
/// Coarse skin point grid cell (metres), for points further from the skin.
const COARSE: f32 = 0.08;

/// The body's skin as triangles, with smoothed normals and each point's
/// joints and weights.
pub(crate) struct SkinSurface {
    p: Vec<Vec3>,
    n: Vec<Vec3>,
    w: Vec<[(u16, f32); 4]>,
    /// Per skin point: how much of it moves with the legs (0..1).
    leg: Vec<f32>,
    tris: Vec<[u32; 3]>,
    /// Per skin point: the triangles round it and round its neighbours.
    fan: Vec<Vec<u32>>,
    /// Skin points by grid cell, fine ([`CELL`]) and coarse ([`COARSE`]).
    fine: HashMap<(i32, i32, i32), Vec<u32>>,
    coarse: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl SkinSurface {
    pub(crate) fn new(meshes: &[SkinMesh], skin: &[usize], skeleton: &Skeleton) -> Self {
        let joints = skeleton.joint_names.len();
        let legs = leg_joints(skeleton);
        let mut s = SkinSurface {
            p: vec![],
            n: vec![],
            w: vec![],
            leg: vec![],
            tris: vec![],
            fan: vec![],
            fine: HashMap::new(),
            coarse: HashMap::new(),
        };
        for &mi in skin {
            let m = &meshes[mi];
            let base = s.p.len() as u32;
            for v in 0..m.positions.len() {
                let mut w = [(0u16, 0.0f32); 4];
                let sum: f32 = m.weights[v].iter().sum();
                for (c, slot) in w.iter_mut().enumerate() {
                    let j = m.joints[v][c];
                    if (j as usize) < joints && sum > 0.0 {
                        *slot = (j, m.weights[v][c] / sum);
                    }
                }
                s.p.push(m.positions[v]);
                s.n.push(m.normals.get(v).copied().unwrap_or(Vec3::Y));
                s.leg.push(
                    w.iter()
                        .filter(|(j, _)| legs[*j as usize])
                        .map(|e| e.1)
                        .sum(),
                );
                s.w.push(w);
            }
            for t in m.indices.chunks_exact(3) {
                s.tris.push([base + t[0], base + t[1], base + t[2]]);
            }
        }
        s.n = smoothed_normals(&s.p, &s.n);
        // Triangles round each point, then round its neighbours too.
        let mut round: Vec<Vec<u32>> = vec![vec![]; s.p.len()];
        for (f, t) in s.tris.iter().enumerate() {
            for &v in t {
                round[v as usize].push(f as u32);
            }
        }
        s.fan = (0..s.p.len())
            .map(|v| {
                let mut fan: Vec<u32> = round[v]
                    .iter()
                    .flat_map(|&f| s.tris[f as usize])
                    .flat_map(|u| round[u as usize].iter().copied())
                    .collect();
                fan.sort_unstable();
                fan.dedup();
                fan
            })
            .collect();
        for (v, &q) in s.p.iter().enumerate() {
            s.fine.entry(key(q, CELL)).or_default().push(v as u32);
            s.coarse.entry(key(q, COARSE)).or_default().push(v as u32);
        }
        s
    }

    /// Skin points.
    pub(crate) fn points(&self) -> usize {
        self.p.len()
    }

    /// The nearest point of the skin to `p` within `max`: its triangle, place
    /// in it and distance. Found from the nearest skin point, on the
    /// triangles round it and its neighbours.
    fn closest(&self, p: Vec3, max: f32) -> Option<(u32, [f32; 3], f32)> {
        let v = self
            .nearest_point(&self.fine, CELL, p, 2, |_| true)
            .or_else(|| {
                let rings = (max / COARSE).ceil() as i32 + 1;
                self.nearest_point(&self.coarse, COARSE, p, rings, |_| true)
            })?;
        self.on_fan(v, p).filter(|e| e.2 <= max)
    }

    /// The skin point nearest `p` among those `ok` allows, searching `rings`
    /// rings of `grid` (cell `cell`) round it.
    fn nearest_point(
        &self,
        grid: &HashMap<(i32, i32, i32), Vec<u32>>,
        cell: f32,
        p: Vec3,
        rings: i32,
        ok: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        let c = key(p, cell);
        let mut best: Option<(f32, u32)> = None;
        for ring in 0..=rings {
            for x in -ring..=ring {
                for y in -ring..=ring {
                    // Only the shell of this ring.
                    let edge = x.abs() == ring || y.abs() == ring;
                    let zs: Vec<i32> = if edge {
                        (-ring..=ring).collect()
                    } else {
                        vec![-ring, ring]
                    };
                    for z in zs {
                        for &v in grid.get(&(c.0 + x, c.1 + y, c.2 + z)).into_iter().flatten() {
                            let d = self.p[v as usize].distance_squared(p);
                            if best.is_none_or(|e| d < e.0) && ok(v) {
                                best = Some((d, v));
                            }
                        }
                    }
                }
            }
            // Everything nearer than `ring` cells has been seen.
            if best.is_some_and(|(d, _)| d.sqrt() < ring as f32 * cell) {
                break;
            }
        }
        best.map(|e| e.1)
    }

    /// The nearest point to `p` on the triangles round skin point `v`.
    fn on_fan(&self, v: u32, p: Vec3) -> Option<(u32, [f32; 3], f32)> {
        let mut best: Option<(u32, [f32; 3], f32)> = None;
        for &f in &self.fan[v as usize] {
            let t = self.tris[f as usize];
            let (q, b) = closest_on_triangle(
                p,
                self.p[t[0] as usize],
                self.p[t[1] as usize],
                self.p[t[2] as usize],
            );
            let d = p.distance(q);
            if best.is_none_or(|e| d < e.2) {
                best = Some((f, b, d));
            }
        }
        best
    }

    /// The nearest point of the skin to `p` among the skin within `radius` of
    /// `center`.
    fn closest_around(&self, p: Vec3, center: Vec3, radius: f32) -> Option<(u32, [f32; 3])> {
        let rings = ((p.distance(center) + radius) / CELL).ceil() as i32 + 1;
        let v = self.nearest_point(&self.fine, CELL, p, rings, |v| {
            self.p[v as usize].distance_squared(center) <= radius * radius
        })?;
        self.on_fan(v, p).map(|(f, b, _)| (f, b))
    }

    /// The skin point and smoothed normal at a pin's place.
    fn at(&self, tri: u32, b: [f32; 3]) -> (Vec3, Vec3) {
        let t = self.tris[tri as usize];
        let mut p = Vec3::ZERO;
        let mut n = Vec3::ZERO;
        for k in 0..3 {
            p += self.p[t[k] as usize] * b[k];
            n += self.n[t[k] as usize] * b[k];
        }
        (p, n.normalize_or(Vec3::Y))
    }

    /// The skin's joints and weights at a pin's place (the strongest four).
    fn weights(&self, tri: u32, b: [f32; 3]) -> ([u16; 4], [f32; 4]) {
        let t = self.tris[tri as usize];
        let mut sum: Vec<(u16, f32)> = Vec::with_capacity(12);
        for k in 0..3 {
            for &(j, w) in &self.w[t[k] as usize] {
                if w <= 0.0 {
                    continue;
                }
                match sum.iter_mut().find(|e| e.0 == j) {
                    Some(e) => e.1 += w * b[k],
                    None => sum.push((j, w * b[k])),
                }
            }
        }
        sum.sort_by(|a, b| b.1.total_cmp(&a.1));
        sum.truncate(4);
        let total: f32 = sum.iter().map(|e| e.1).sum();
        let mut joints = [0u16; 4];
        let mut weights = [0.0f32; 4];
        for (k, &(j, w)) in sum.iter().enumerate() {
            joints[k] = j;
            weights[k] = if total > 0.0 { w / total } else { 0.0 };
        }
        (joints, weights)
    }

    /// How far over the layers under it a garment still lies on the body at
    /// a pin's place: near on the legs (what stands off them is a skirt,
    /// which must swing free between them), far on the body and arms (a
    /// cuirass, a padded coat, a wide sleeve move with what they cover).
    fn reach(&self, tri: u32, b: [f32; 3]) -> (f32, f32) {
        let t = self.tris[tri as usize];
        let leg: f32 = (0..3).map(|k| self.leg[t[k] as usize] * b[k]).sum();
        let lerp = |a: f32, c: f32| a + (c - a) * leg.clamp(0.0, 1.0);
        (
            lerp(BODY_HELD_TO, HELD_TO),
            lerp(BODY_LOOSE_FROM, LOOSE_FROM),
        )
    }

    /// The height the layers already put on `tri` at `b` (`floors`: per skin point).
    fn floor(&self, floors: &[f32], tri: u32, b: [f32; 3]) -> f32 {
        let t = self.tris[tri as usize];
        (0..3).map(|k| floors[t[k] as usize] * b[k]).sum()
    }
}

/// Wraps the points of `mesh` that `wrap(v)` allows on the skin: each point
/// that lies on the layers under it (see [`give_way`]) is pinned to its spot
/// (`spots`, from [`spots`]),
/// raised (along the smoothed normal) to at least [`LAYER_GAP`] above the
/// layers under it (`floors`), and given that spot's joints and weights.
pub(crate) fn wrap_mesh(
    mesh: &mut SkinMesh,
    skin: &SkinSurface,
    worn: &Worn,
    spots: &[Option<Spot>],
    wrap: impl Fn(usize) -> bool,
) {
    for v in 0..mesh.positions.len() {
        if !wrap(v) {
            continue;
        }
        let p = mesh.positions[v];
        let Some((tri, b)) = spots.get(v).copied().flatten() else {
            continue;
        };
        let (s, n) = skin.at(tri, b);
        let h0 = (p - s).dot(n);
        let floor = skin.floor(&worn.floors, tri, b);
        if h0 > floor + skin.reach(tri, b).1 {
            continue;
        }
        let height = h0.max(floor + LAYER_GAP);
        mesh.positions[v] = p + n * (height - h0);
        let (j, w) = skin.weights(tri, b);
        mesh.joints[v] = j;
        mesh.weights[v] = w;
    }
}

/// Where a garment hangs free of the body: per point, how loose (0 lying on
/// the layers under it, 1 hanging free; see [`SkinSurface::reach`]) and
/// `beyond` (how far it keeps out). Heights are over the layers under it
/// (`floors`), along the smoothed skin normal, so a padded coat over a shirt
/// lies on the shirt. With `ride`, a point lying on swinging cloth is as
/// loose as that cloth: a jerkin's skirt over a tunic's skirt swings with it
/// rather than standing stiff on the thigh.
pub(crate) fn give_way(
    skin: &SkinSurface,
    worn: &Worn,
    spots: &[Option<Spot>],
    beyond: f32,
    points: &[Vec3],
    ride: bool,
) -> Vec<[f32; 2]> {
    points
        .iter()
        .zip(spots)
        .map(|(&p, spot)| {
            let t = match *spot {
                Some((tri, b)) => {
                    let (s, n) = skin.at(tri, b);
                    let d = (p - s).dot(n) - skin.floor(&worn.floors, tri, b);
                    let (held, loose) = skin.reach(tri, b);
                    let own = ((d - held) / (loose - held)).clamp(0.0, 1.0);
                    let t = own * own * (3.0 - 2.0 * own);
                    if ride {
                        t.max(skin.floor(&worn.swing, tri, b))
                    } else {
                        t
                    }
                }
                None => 1.0,
            };
            [t, beyond]
        })
        .collect()
}

/// Where a garment point lies on the body: a skin triangle and the place in it.
pub(crate) type Spot = (u32, [f32; 3]);

/// Where each of `points` lies on the body (see [`Worn::spot`]), within
/// [`LOOSE_SEARCH`] of the skin; on the background threads.
pub(crate) fn spots(skin: &SkinSurface, worn: &Worn, points: &[Vec3]) -> Vec<Option<Spot>> {
    par_map(points.len(), |v| worn.spot(skin, points[v], LOOSE_SEARCH))
}

/// `f` of `0..n`, shared out over the engine's background threads (dressing
/// is background work).
fn par_map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    use rayon::prelude::*;
    crate::parallel::background_pool().install(|| (0..n).into_par_iter().map(f).collect())
}

/// What is worn so far: how high the layers stand over each skin point, and
/// where their points are pinned on the skin. A point of the next layer takes
/// its spot round the spot of the point of the layers under it nearest to it
/// (not simply the skin nearest to it), so layers over a crease (an armpit, a
/// shoulder) are carried by the same part of the body and keep their order.
pub(crate) struct Worn {
    floors: Vec<f32>,
    /// How freely the layers under each skin point swing (0 held, 1 free):
    /// a garment worn over swinging cloth may swing with it.
    swing: Vec<f32>,
    pins: HashMap<(i32, i32, i32), Vec<(Vec3, Spot)>>,
}

impl Worn {
    pub(crate) fn new(skin: &SkinSurface) -> Self {
        Worn {
            floors: vec![0.0; skin.points()],
            swing: vec![0.0; skin.points()],
            pins: HashMap::new(),
        }
    }

    /// The skin spot under `p`: the skin nearest it round the spot of the
    /// nearest pinned point of the layers worn within [`PIN_REACH`], else
    /// the nearest skin within `max`.
    fn spot(&self, skin: &SkinSurface, p: Vec3, max: f32) -> Option<Spot> {
        let c = key(p, PIN_CELL);
        let mut best: Option<(f32, u32, [f32; 3])> = None;
        let rings = (PIN_REACH / PIN_CELL).ceil() as i32;
        for ring in 0..=rings {
            for x in -ring..=ring {
                for y in -ring..=ring {
                    let edge = x.abs() == ring || y.abs() == ring;
                    let zs: &[i32] = if edge { &[] } else { &[-ring, ring] };
                    let all: Vec<i32> = if edge {
                        (-ring..=ring).collect()
                    } else {
                        vec![]
                    };
                    for &z in zs.iter().chain(&all) {
                        for &(q, (tri, b)) in self
                            .pins
                            .get(&(c.0 + x, c.1 + y, c.2 + z))
                            .into_iter()
                            .flatten()
                        {
                            let d = q.distance_squared(p);
                            if d <= PIN_REACH * PIN_REACH && best.is_none_or(|e| d < e.0) {
                                best = Some((d, tri, b));
                            }
                        }
                    }
                }
            }
            if best.is_some_and(|e| e.0.sqrt() < ring as f32 * PIN_CELL) {
                break;
            }
        }
        match best {
            Some((_, tri, b)) => {
                let (s, _) = skin.at(tri, b);
                Some(skin.closest_around(p, s, SPOT_AROUND).unwrap_or((tri, b)))
            }
            None => skin.closest(p, max).map(|(tri, b, _)| (tri, b)),
        }
    }
}

/// How far (metres) a garment point looks for a pinned point of the layers
/// under it.
const PIN_REACH: f32 = 0.06;
/// How far (metres) round the spot of the layers under it a point's own
/// spot may be.
const SPOT_AROUND: f32 = 0.04;
/// Grid cell (metres) of pinned points.
const PIN_CELL: f32 = 0.03;

/// Up to this height (metres) over the layers under it a garment lies on
/// them on the legs.
const HELD_TO: f32 = 0.02;
/// From this height (metres) over the layers under it a garment hangs free
/// of the legs.
const LOOSE_FROM: f32 = 0.035;
/// [`HELD_TO`] on the body and arms.
const BODY_HELD_TO: f32 = 0.09;
/// [`LOOSE_FROM`] on the body and arms.
const BODY_LOOSE_FROM: f32 = 0.12;

/// How far (metres) from the skin a garment point is still measured against it.
const LOOSE_SEARCH: f32 = 0.3;

/// How far (metres) loose cloth at a spot keeps out beyond the body's
/// capsules (`caps`, at rest) to stay over the layers under it (`floors`):
/// the height of those layers over the skin there, plus how far that
/// skin is outside the nearest capsule. `None` off the body (no `spot`).
pub(crate) fn floor_beyond(
    skin: &SkinSurface,
    worn: &Worn,
    caps: &[crate::anim::PosedCollider],
    spot: Option<Spot>,
) -> Option<f32> {
    let (tri, b) = spot?;
    let (s, n) = skin.at(tri, b);
    let skin_out = caps
        .iter()
        .map(|c| crate::cloth::tapered_capsule_sd_and_normal(s, *c, n).0)
        .min_by(f32::total_cmp)
        .unwrap_or(0.0)
        .max(0.0);
    Some(skin_out + skin.floor(&worn.floors, tri, b))
}

/// Raises the floors of `worn` (per skin point) to the heights of a
/// garment's points over them and pins those points there: those that lie
/// on the layers under it (what was worn before it), wrapped or loose, up to [`FLOOR_REACH`] over them. A skirt's
/// hem far out does not raise the floor of the leg it hangs round.
pub(crate) fn raise_floors(skin: &SkinSurface, worn: &mut Worn, garment: &[&SkinMesh]) {
    // The points (pinned), and the faces between them too, so a coarse
    // garment over fine skin leaves no low gaps in the floor.
    // Each with how freely it swings (its loose cloth's push).
    let mut samples: Vec<(Vec3, bool, f32)> = vec![];
    for mesh in garment {
        let swing = |v: usize| mesh.push.get(v).map_or(0.0, |x| x[0]);
        samples.extend(
            mesh.positions
                .iter()
                .enumerate()
                .map(|(v, &p)| (p, true, swing(v))),
        );
        for t in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
            let [sa, sb, sc] = [0, 1, 2].map(|k| swing(t[k] as usize));
            let longest = a.distance(b).max(b.distance(c)).max(c.distance(a));
            let n = (longest / FLOOR_SAMPLE).ceil() as usize;
            for i in 1..n {
                for j in 1..(n - i) {
                    let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                    let w = 1.0 - u - v;
                    samples.push((
                        a + (b - a) * u + (c - a) * v,
                        false,
                        sa * w + sb * u + sc * v,
                    ));
                }
            }
        }
    }
    let under: &Worn = worn;
    // (point, pinned, spot, height) of each sample that lies on the layers.
    type Raise = (Vec3, bool, Spot, f32, f32);
    let raised: Vec<Option<Raise>> = par_map(samples.len(), |k| {
        let (p, pin, swing) = samples[k];
        let (tri, b) = under.spot(skin, p, LOOSE_SEARCH)?;
        let (s, n) = skin.at(tri, b);
        let h = (p - s).dot(n);
        (h - skin.floor(&under.floors, tri, b) <= FLOOR_REACH).then_some((
            p,
            pin,
            (tri, b),
            h,
            swing,
        ))
    });
    for (p, pin, (tri, b), h, swing) in raised.into_iter().flatten() {
        for &v in &skin.tris[tri as usize] {
            let f = &mut worn.floors[v as usize];
            *f = f.max(h);
            let s = &mut worn.swing[v as usize];
            *s = s.max(swing);
        }
        if pin {
            worn.pins
                .entry(key(p, PIN_CELL))
                .or_default()
                .push((p, (tri, b)));
        }
    }
}

/// Spacing (metres) at which a garment's faces raise the floor.
const FLOOR_SAMPLE: f32 = 0.012;

/// How far (metres) over the layers under it a garment still counts as a
/// layer that the next ones lie over.
const FLOOR_REACH: f32 = 0.06;

/// The joints of the legs: the chains that reach the feet from the joint
/// where they branch (the pelvis: thighs down, spine up). A skeleton without
/// such a branch is all limb.
fn leg_joints(sk: &Skeleton) -> Vec<bool> {
    let n = sk.joint_names.len();
    let at: Vec<Vec3> = (0..n)
        .map(|j| sk.inverse_bind[j].inverse().w_axis.truncate())
        .collect();
    let mut children: Vec<Vec<usize>> = vec![vec![]; n];
    for (j, p) in sk.parents.iter().enumerate() {
        if let Some(p) = p {
            children[*p].push(j);
        }
    }
    // Lowest point a joint's chain reaches.
    let mut low = at.iter().map(|p| p.y).collect::<Vec<_>>();
    for j in (0..n).rev() {
        if let Some(p) = sk.parents[j] {
            low[p] = low[p].min(low[j]);
        }
    }
    let mut legs = vec![false; n];
    // The feet are the lowest the skeleton reaches.
    let Some(ground) = low.iter().copied().min_by(f32::total_cmp) else {
        return vec![true; n];
    };
    let down = |j: usize, c: usize| low[c] < ground + 0.15 && at[c].y < at[j].y + 0.05;
    let hips = (0..n)
        .filter(|&j| children[j].iter().filter(|&&c| down(j, c)).count() >= 2)
        .max_by(|a, b| at[*a].y.total_cmp(&at[*b].y));
    let Some(hips) = hips else {
        // No legs to tell apart: every limb is treated as one.
        return vec![true; n];
    };
    let mut stack: Vec<usize> = children[hips]
        .iter()
        .copied()
        .filter(|&c| down(hips, c))
        .collect();
    while let Some(j) = stack.pop() {
        legs[j] = true;
        stack.extend(children[j].iter().copied());
    }
    legs
}

/// Skin normals averaged over [`SMOOTH`] (weighted by nearness), so offsets
/// along them do not converge in creases.
fn smoothed_normals(p: &[Vec3], n: &[Vec3]) -> Vec<Vec3> {
    let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    for (i, &q) in p.iter().enumerate() {
        cells.entry(key(q, SMOOTH)).or_default().push(i as u32);
    }
    p.iter()
        .enumerate()
        .map(|(i, &q)| {
            let c = key(q, SMOOTH);
            let mut sum = Vec3::ZERO;
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        for &j in cells
                            .get(&(c.0 + x, c.1 + y, c.2 + z))
                            .into_iter()
                            .flatten()
                        {
                            let d = q.distance(p[j as usize]);
                            if d < SMOOTH {
                                let w = 1.0 - d / SMOOTH;
                                sum += n[j as usize] * w * w;
                            }
                        }
                    }
                }
            }
            sum.normalize_or(n[i])
        })
        .collect()
}

/// The closest point of triangle `a b c` to `p`, and its barycentric weights.
fn closest_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    // Ericson, Real-Time Collision Detection 5.1.5.
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closest_point_on_a_triangle_is_inside_or_on_its_edge() {
        let (a, b, c) = (Vec3::ZERO, Vec3::X, Vec3::Y);
        let (q, w) = closest_on_triangle(Vec3::new(0.25, 0.25, 1.0), a, b, c);
        assert!(q.distance(Vec3::new(0.25, 0.25, 0.0)) < 1e-6);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let (q, _) = closest_on_triangle(Vec3::new(2.0, -1.0, 0.0), a, b, c);
        assert!(q.distance(Vec3::X) < 1e-6);
    }
}
