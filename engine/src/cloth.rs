//! Loose cloth that hangs, swings and gives way to the limbs: the parts of
//! a dressed character's garments that do not lie on the skin (a tunic's
//! skirt, a robe, a hem) move as cloth, pinned where they meet the cloth
//! that follows the skin, kept out of the limbs' capsules
//! ([`crate::anim::Collider`]).
//!
//! [`ClothRig::of`] finds the loose cloth of a dressed model (what dressing
//! marked with [`SkinMesh::push`]); a [`Cloth`] is one character's cloth in
//! motion: [`Cloth::step`] it once per frame with the pose, and read where
//! each loose vertex is now, as an offset from where skinning puts it.

use crate::anim::{posed_colliders, AnimatedModel, SkinMesh};
use crate::dress::skin_vertex;
use crate::dress::Layered;
use glam::{Mat4, Vec3};
use std::collections::HashMap;

/// How the cloth behaves.
#[derive(Clone, Copy, Debug)]
pub struct ClothStyle {
    /// Constraint passes per step (more: stiffer, slower).
    pub iterations: usize,
    /// Velocity kept per step (1 never slows, 0 stops at once).
    pub damping: f32,
    /// Gravity (metres per second squared, model space, -Y down).
    pub gravity: f32,
    /// How far (metres) loose cloth may stray from where skinning puts it.
    pub reach: f32,
    /// How much of a bend between second neighbours is kept (0 drapes like
    /// silk, 1 stands like card).
    pub bend: f32,
    /// The longest step simulated at once (seconds); longer frames take
    /// several.
    pub max_step: f32,
    /// How strongly loose cloth is drawn back to the shape it was made in
    /// (its skinned place) each pass: keeps a skirt's cut, not a bell.
    pub shape: f32,
}

impl Default for ClothStyle {
    fn default() -> Self {
        ClothStyle {
            iterations: 8,
            damping: 0.94,
            gravity: 9.81,
            reach: 0.3,
            bend: 0.1,
            max_step: 1.0 / 120.0,
            shape: 0.05,
        }
    }
}

/// How far (metres) cloth stays out from the surfaces under it besides its
/// layer's own gap: a triangle between two particles must clear them too.
const KEEP_OUT: f32 = 0.006;

/// How loose a particle is when it swings as cloth (and the body has the
/// last word on where it is).
const SWINGS: f32 = 0.5;

/// How strongly a partly pinned point is drawn to its skinned place each
/// pass (times how pinned it is).
const PIN: f32 = 0.1;

/// How far (metres) beyond a limb's capsule cloth counts as near it for a
/// step.
const NEAR_LIMB: f32 = 0.1;

/// How far (metres) cloth may be from loose cloth under it to rest on it.
const FOLLOW_REACH: f32 = 0.04;

/// How close (metres) cloth lies on what is under it to be held by it:
/// fully within this, free from twice this out.
pub(crate) const ON_LAYER: f32 = 0.015;

/// How far (metres) cloth carried by the cloth under it stays over it
/// besides the gap it was made with.
const FOLLOW_GAP: f32 = 0.002;

/// Steps that ease the cloth from the rest pose into the first pose.
const WARM_UP: usize = 30;

/// One mesh's loose cloth.
#[derive(Clone, Debug)]
struct ClothMesh {
    mesh: usize,
    /// Per particle: the particles of outer cloth (earlier in the rig) that
    /// cover it, with weights; empty where none does. A covered particle
    /// moves with that cloth, at the offset it was made at, so cloth under
    /// cloth never comes through it.
    follow: Vec<Vec<(u32, u32, f32, f32)>>,
    /// Triangles between particles (as drawn), for the cloth's normals.
    tris: Vec<[u32; 3]>,
    /// Whether the triangles wind against the mesh's normals.
    flip: bool,
    /// Each particle's mesh vertex (one per place: seam twins share one).
    vertex: Vec<u32>,
    /// How loose each particle is (0 pinned to its skinned place, 1 free).
    free: Vec<f32>,
    /// How far beyond the limbs' capsules each particle is kept (metres).
    beyond: Vec<f32>,
    /// Each mesh vertex's particle, for the vertices that have one.
    of_vertex: HashMap<u32, u32>,
    /// Edges between particles with their rest length.
    edges: Vec<(u32, u32, f32)>,
    /// Second neighbours (across a triangle pair) with their rest length.
    bends: Vec<(u32, u32, f32)>,
    /// Edges of doubled cloth and its stitches: held unstretched even after
    /// a limb pushed (an overlap at a seam stays shut between the legs).
    held: Vec<(u32, u32, f32)>,
    /// Per particle: skin points under it at rest (index into the rig's
    /// skin list), which it stays outside of.
    under: Vec<Vec<u32>>,
    /// Per particle, per entry of `under`: how far over that point it was
    /// made (it is never pushed further out than that by it).
    under_h: Vec<Vec<f32>>,
    /// Every skin point under any of this mesh's particles at rest (index
    /// into the rig's skin list): what the cloth looks for under it as it
    /// moves (a skirt swung onto the thigh rests on the thigh's front).
    below: Vec<u32>,
    /// Per particle and collider: how far (metres) from the collider's axis
    /// it was made. A limb never pushes cloth further out than that, so the
    /// cloth's own shape is at rest where it was made (a capsule is rounder
    /// than a thigh: it would push the cloth out where it lies close).
    clear: Vec<f32>,
    /// The same per edge and collider, from the edge's nearest point.
    edge_clear: Vec<f32>,
}

/// The loose cloth of one dressed model: what to simulate, shared by every
/// character wearing it.
#[derive(Clone, Debug, Default)]
pub struct ClothRig {
    meshes: Vec<ClothMesh>,
    /// Skin points the cloth stays outside of: (mesh, vertex).
    skin: Vec<(usize, u32)>,
    /// For each of `skin` that is itself simulated cloth (an inner layer):
    /// its cloth mesh and particle.
    skin_cloth: Vec<Option<(u32, u32)>>,
}

/// How far (metres) round a particle at rest skin points count as under it.
const UNDER_REACH: f32 = 0.1;

/// How far (metres) to the side of a skin point a particle may be and still
/// be held out by it, plus half of how far out it is.
const UNDER_SIDE: f32 = 0.02;

/// How far (metres) round a particle at rest skin points are looked for
/// under it as it moves: a wide skirt swung onto a thigh.
const BELOW_REACH: f32 = 0.25;

/// How often (steps) a moving particle looks again for the skin under it:
/// [`UNDER_NOW`] is far more than cloth moves in that time.
const UNDER_EVERY: u32 = 3;

/// How far apart (metres) the skin points a moving particle looks for under
/// it are, at least.
const BELOW_SPACING: f32 = 0.012;

/// How far (metres) round a moving particle skin points count as under it.
const UNDER_NOW: f32 = 0.05;

/// Points binned in a box of cells (rebuilt each frame: cheaper than a hash
/// map).
struct PointGrid {
    min: Vec3,
    cell: f32,
    dims: [i32; 3],
    start: Vec<u32>,
    items: Vec<u32>,
}

impl PointGrid {
    fn new(ids: &[u32], at: impl Fn(u32) -> Vec3, cell: f32) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &k in ids {
            lo = lo.min(at(k));
            hi = hi.max(at(k));
        }
        if ids.is_empty() {
            (lo, hi) = (Vec3::ZERO, Vec3::ZERO);
        }
        let d = ((hi - lo) / cell).floor();
        let dims = [d.x as i32 + 1, d.y as i32 + 1, d.z as i32 + 1];
        let n = (dims[0] * dims[1] * dims[2]) as usize;
        let mut g = PointGrid {
            min: lo,
            cell,
            dims,
            start: vec![0; n + 1],
            items: vec![0; ids.len()],
        };
        let cells: Vec<usize> = ids.iter().map(|&k| g.index(at(k))).collect();
        for &c in &cells {
            g.start[c + 1] += 1;
        }
        for c in 0..n {
            g.start[c + 1] += g.start[c];
        }
        let mut fill = g.start.clone();
        for (&k, &c) in ids.iter().zip(&cells) {
            g.items[fill[c] as usize] = k;
            fill[c] += 1;
        }
        g
    }

    fn coords(&self, p: Vec3) -> [i32; 3] {
        let c = ((p - self.min) / self.cell).floor();
        [c.x as i32, c.y as i32, c.z as i32]
    }

    fn index(&self, p: Vec3) -> usize {
        let c = self.coords(p);
        let c = [0, 1, 2].map(|a| c[a].clamp(0, self.dims[a] - 1));
        ((c[2] * self.dims[1] + c[1]) * self.dims[0] + c[0]) as usize
    }

    /// Every point in the cells round `p` (within one cell of it).
    fn near(&self, p: Vec3, mut f: impl FnMut(u32)) {
        let c = self.coords(p);
        for z in (c[2] - 1).max(0)..=(c[2] + 1).min(self.dims[2] - 1) {
            for y in (c[1] - 1).max(0)..=(c[1] + 1).min(self.dims[1] - 1) {
                let row = (z * self.dims[1] + y) * self.dims[0];
                let (x0, x1) = ((c[0] - 1).max(0), (c[0] + 1).min(self.dims[0] - 1));
                if x0 > x1 {
                    continue;
                }
                let (a, b) = ((row + x0) as usize, (row + x1) as usize + 1);
                for &k in &self.items[self.start[a] as usize..self.start[b] as usize] {
                    f(k);
                }
            }
        }
    }
}

/// The skin points under each particle where it is now (besides those under
/// it at rest), with how far over them it may be pushed (no further than it
/// was made over the skin under it at rest).
fn under_now(
    cm: &ClothMesh,
    skin: &[(Vec3, Vec3)],
    of: &[(usize, u32)],
    now: &[Vec3],
    free: &[f32],
    rides: &[bool],
) -> Vec<Vec<(u32, f32)>> {
    let grid = PointGrid::new(&cm.below, |k| skin[k as usize].0, UNDER_NOW);
    let mut out = vec![vec![]; now.len()];
    let mut near: Vec<(f32, u32)> = vec![];
    for (i, &p) in now.iter().enumerate() {
        if free[i] <= 0.0 && !rides[i] {
            continue;
        }
        near.clear();
        grid.near(p, |k| {
            let (q, n) = skin[k as usize];
            let d = p - q;
            if d.length() < UNDER_NOW && side_ok(d, n) {
                near.push((d.length(), k));
            }
        });
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let made = cm.under_h[i].iter().copied().fold(f32::MAX, f32::min);
        // The nearest two of each layer: the skin of one does not hide another
        // under it (a glove's cuff over a sleeve's).
        let mut taken: Vec<(usize, u8)> = vec![];
        for &(_, k) in near.iter() {
            let mesh = of[k as usize].0;
            match taken.iter_mut().find(|t| t.0 == mesh) {
                Some(t) if t.1 >= 2 => continue,
                Some(t) => t.1 += 1,
                None => taken.push((mesh, 1)),
            }
            out[i].push((k, made));
            if out[i].len() >= 8 {
                break;
            }
        }
    }
    out
}

/// Whether an offset `d` from a skin point with normal `n` is over that
/// point (not far off to its side).
fn side_ok(d: Vec3, n: Vec3) -> bool {
    let h = d.dot(n);
    (d - n * h).length() < UNDER_SIDE + 0.5 * h.abs()
}

impl ClothRig {
    /// The loose cloth of `model`: vertices dressing marked as giving way
    /// ([`SkinMesh::push`] above 0), with the ring of vertices round them
    /// that hold them (pinned).
    /// `layers` are the model's skin and garment meshes with their layers
    /// (as dressing returns them): cloth stays outside the skin and every
    /// garment under it.
    pub fn of(model: &AnimatedModel, layers: &[Layered]) -> Self {
        Self::of_tucked(model, layers, &HashMap::new())
    }

    /// [`Self::of`], with each mesh's doubled cloth (faces lying on cloth of
    /// their own garment, from dressing): held where it lies, so the cloth
    /// never unfolds an overlap at a seam.
    pub(crate) fn of_tucked(
        model: &AnimatedModel,
        layers: &[Layered],
        tucked: &HashMap<usize, Vec<u32>>,
    ) -> Self {
        // The skin's drawn points, binned for a near search.
        let mut points: Vec<(usize, u32)> = vec![];
        let mut point_layer: Vec<f32> = vec![];
        let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
        let cell = UNDER_REACH;
        let key = |p: Vec3| {
            (
                (p.x / cell).floor() as i32,
                (p.y / cell).floor() as i32,
                (p.z / cell).floor() as i32,
            )
        };
        // Every point of every layer, drawn or not (dressing leaves covered
        // skin and cloth out).
        let layer_of: HashMap<usize, f32> = layers.iter().map(|l| (l.mesh, l.layer)).collect();
        for l in layers {
            let m = &model.meshes[l.mesh];
            for (v, p) in m.positions.iter().enumerate() {
                cells.entry(key(*p)).or_default().push(points.len() as u32);
                points.push((l.mesh, v as u32));
                point_layer.push(l.layer);
            }
        }
        let mut meshes = vec![];
        let mut used: HashMap<u32, u32> = HashMap::new();
        let mut skin_list = vec![];
        for (mi, m) in model.meshes.iter().enumerate() {
            if m.push.iter().all(|p| p[0] <= 0.0) {
                continue;
            }
            let none = vec![];
            let Some(mut c) = cloth_mesh(mi, m, tucked.get(&mi).unwrap_or(&none)) else {
                continue;
            };
            let mine = layer_of.get(&mi).copied().unwrap_or(f32::MAX);
            let mut below: std::collections::HashSet<u32> = Default::default();
            for (i, &v) in c.vertex.iter().enumerate() {
                let p = m.positions[v as usize];
                let (cx, cy, cz) = key(p);
                let mut near: Vec<(f32, u32, f32)> = vec![];
                let span = (BELOW_REACH / cell).ceil() as i32;
                for x in cx - span..=cx + span {
                    for y in cy - span..=cy + span {
                        for z in cz - span..=cz + span {
                            for &k in cells.get(&(x, y, z)).map_or(&[][..], |l| l.as_slice()) {
                                if point_layer[k as usize] >= mine {
                                    continue;
                                }
                                let (si, sv) = points[k as usize];
                                let sm = &model.meshes[si];
                                let (q, n) = (sm.positions[sv as usize], sm.normals[sv as usize]);
                                let d = p - q;
                                let h = d.dot(n);
                                if d.length() < BELOW_REACH && h > 0.0 {
                                    let at = *used.entry(k).or_insert_with(|| {
                                        skin_list.push(points[k as usize]);
                                        (skin_list.len() - 1) as u32
                                    });
                                    below.insert(at);
                                }
                                if d.length() < UNDER_REACH {
                                    let over = h > 0.0;
                                    near.push((d.length(), k | if over { 0 } else { 1 << 31 }, h));
                                }
                            }
                        }
                    }
                }
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                for col in &model.colliders {
                    c.clear.push(closest_on(col.a, col.b, p).distance(p));
                }
                near.retain(|n| n.1 & (1 << 31) == 0);
                near.truncate(6);
                c.under_h[i] = near.iter().map(|n| n.2).collect();
                c.under[i] = near
                    .iter()
                    .map(|&(_, k, _)| {
                        *used.entry(k).or_insert_with(|| {
                            skin_list.push(points[k as usize]);
                            (skin_list.len() - 1) as u32
                        })
                    })
                    .collect();
            }
            for &(a, b, _) in &c.edges {
                let (pa, pb) = (
                    m.positions[c.vertex[a as usize] as usize],
                    m.positions[c.vertex[b as usize] as usize],
                );
                for col in &model.colliders {
                    let (_, e, x) = closest_between(pa, pb, col.a, col.b);
                    c.edge_clear.push(e.distance(x));
                }
            }
            // One point per centimetre or so is enough to rest on.
            let mut below: Vec<u32> = below.into_iter().collect();
            below.sort_unstable();
            let mut seen: std::collections::HashSet<(i32, i32, i32)> = Default::default();
            c.below = below
                .into_iter()
                .filter(|&k| {
                    let (si, sv) = skin_list[k as usize];
                    let p = model.meshes[si].positions[sv as usize] / BELOW_SPACING;
                    seen.insert((p.x.floor() as i32, p.y.floor() as i32, p.z.floor() as i32))
                })
                .collect();
            meshes.push((mine, c));
        }
        // Inner layers first: each rests on what is under it. Where it lies
        // on skin or on cloth that follows the skin it is held to its
        // skinned place; where it lies on loose cloth it is carried by that
        // cloth; only where it hangs off everything is it free.
        meshes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let layers_of: Vec<f32> = meshes.iter().map(|m| m.0).collect();
        let mut meshes: Vec<ClothMesh> = meshes.into_iter().map(|(_, c)| c).collect();
        let index_of: HashMap<usize, usize> = meshes
            .iter()
            .enumerate()
            .map(|(k, c)| (c.mesh, k))
            .collect();
        // Each cloth's normals at rest as the simulation reckons them, so a
        // layer resting on it is carried on the side it lies on.
        let rest_normals: Vec<Vec<Vec3>> = meshes
            .iter()
            .map(|c| {
                let m = &model.meshes[c.mesh];
                let at: Vec<Vec3> = c.vertex.iter().map(|&v| m.positions[v as usize]).collect();
                particle_normals(&at, &c.tris, c.flip)
            })
            .collect();
        #[allow(clippy::needless_range_loop)] // split_at_mut by k
        for k in 0..meshes.len() {
            let (lower, rest) = meshes.split_at_mut(k);
            let c = &mut rest[0];
            let m = &model.meshes[c.mesh];
            for (i, &v) in c.vertex.iter().enumerate() {
                if c.free[i] <= 0.0 {
                    continue;
                }
                let p = m.positions[v as usize];
                let (cx, cy, cz) = key(p);
                let mut gap = f32::MAX;
                let mut on_cloth: Vec<(f32, u32, u32, f32)> = vec![];
                for x in cx - 1..=cx + 1 {
                    for y in cy - 1..=cy + 1 {
                        for z in cz - 1..=cz + 1 {
                            for &e in cells.get(&(x, y, z)).map_or(&[][..], |l| l.as_slice()) {
                                if point_layer[e as usize] >= layers_of[k] {
                                    continue;
                                }
                                let (si, sv) = points[e as usize];
                                let sm = &model.meshes[si];
                                let (q, n) = (sm.positions[sv as usize], sm.normals[sv as usize]);
                                let d = p.distance(q);
                                // A loose garment under it: where that one is
                                // held (not a particle, or pinned) this rests
                                // on it like cloth on the skin. (Skin and fitted
                                // garments: dressing's own give-way.)
                                let Some(&k2) = index_of.get(&si).filter(|k2| **k2 < k) else {
                                    continue;
                                };
                                let Some(&p2) = lower[k2].of_vertex.get(&sv) else {
                                    gap = gap.min(d);
                                    continue;
                                };
                                if lower[k2].free[p2 as usize] <= 0.0 {
                                    gap = gap.min(d);
                                }
                                // Only cloth it lies outside of, whose
                                // simulated normal faces the way its own does
                                // (not the inside of a cuff or a hem).
                                let rn = rest_normals[k2][p2 as usize];
                                let depth = (p - q).dot(rn);
                                if lower[k2].free[p2 as usize] > 0.0
                                    && d < FOLLOW_REACH
                                    && rn.dot(n) > 0.0
                                    && depth > -0.002
                                {
                                    on_cloth.push((d, k2 as u32, p2, depth.max(0.0)));
                                }
                            }
                        }
                    }
                }
                let lies = ((gap - ON_LAYER) / ON_LAYER).clamp(0.0, 1.0);
                on_cloth.sort_by(|a, b| a.0.total_cmp(&b.0));
                if on_cloth
                    .first()
                    .is_some_and(|n| n.0 <= gap && n.0 < 2.0 * ON_LAYER)
                {
                    on_cloth.truncate(3);
                    let sum: f32 = on_cloth.iter().map(|n| 1.0 / (n.0 + 0.005)).sum();
                    c.follow[i] = on_cloth
                        .iter()
                        .map(|n| (n.1, n.2, 1.0 / (n.0 + 0.005) / sum, n.3))
                        .collect();
                } else {
                    c.free[i] = c.free[i].min(lies);
                }
            }
        }
        // Only the skin points still looked at (thinning left some out).
        let mut keep: Vec<Option<u32>> = vec![None; skin_list.len()];
        let mut kept = vec![];
        for c in &meshes {
            for &k in c.under.iter().flatten().chain(&c.below) {
                if keep[k as usize].is_none() {
                    keep[k as usize] = Some(kept.len() as u32);
                    kept.push(skin_list[k as usize]);
                }
            }
        }
        for c in &mut meshes {
            for k in c.under.iter_mut().flatten().chain(&mut c.below) {
                *k = keep[*k as usize].expect("kept");
            }
        }
        let skin_list = kept;
        let skin_cloth = skin_list
            .iter()
            .map(|&(si, v)| {
                meshes.iter().enumerate().find_map(|(k, c)| {
                    (c.mesh == si)
                        .then(|| c.of_vertex.get(&v).map(|&p| (k as u32, p)))
                        .flatten()
                })
            })
            .collect();
        ClothRig {
            meshes,
            skin: skin_list,
            skin_cloth,
        }
    }

    /// Whether the model has any loose cloth.
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    /// How many particles it simulates.
    pub fn particles(&self) -> usize {
        self.meshes.iter().map(|m| m.vertex.len()).sum()
    }

    /// Mesh `mesh`'s vertices that the cloth moves, each with its slot in
    /// [`Cloth::write_positions`] (empty for a mesh without cloth).
    pub fn slots(&self, mesh: usize) -> HashMap<u32, u32> {
        let mut base = 0;
        for cm in &self.meshes {
            if cm.mesh == mesh {
                return cm.of_vertex.iter().map(|(&v, &p)| (v, base + p)).collect();
            }
            base += cm.vertex.len() as u32;
        }
        HashMap::new()
    }
}

fn cloth_mesh(mi: usize, m: &SkinMesh, tucked: &[u32]) -> Option<ClothMesh> {
    // One particle per place (seam twins share it).
    let mut place: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut vertex = vec![];
    let mut free = vec![];
    let mut beyond = vec![];
    let mut of_vertex = HashMap::new();
    let mut drawn = vec![false; m.positions.len()];
    for &i in &m.indices {
        drawn[i as usize] = true;
    }
    // Loose vertices and their neighbours (the pins that hold them).
    let mut wanted = vec![false; m.positions.len()];
    for t in m.indices.chunks_exact(3) {
        if t.iter()
            .any(|&v| m.push.get(v as usize).is_some_and(|p| p[0] > 0.0))
        {
            for &v in t {
                wanted[v as usize] = true;
            }
        }
    }
    let place_of = |v: usize| {
        let p = m.positions[v];
        (
            (p.x * 1e4).round() as i64,
            (p.y * 1e4).round() as i64,
            (p.z * 1e4).round() as i64,
        )
    };
    // Seam twins go together: one of them cloth and the other on the skin
    // would open the seam as the cloth swings.
    let wanted_at: std::collections::HashSet<(i64, i64, i64)> = (0..m.positions.len())
        .filter(|&v| wanted[v] && drawn[v])
        .map(place_of)
        .collect();
    for (v, &shown) in drawn.iter().enumerate() {
        let k = place_of(v);
        if !shown || !wanted_at.contains(&k) {
            continue;
        }
        let push = m.push.get(v).copied().unwrap_or([0.0, 0.0]);
        let id = *place.entry(k).or_insert_with(|| {
            vertex.push(v as u32);
            free.push(push[0]);
            beyond.push(push[1]);
            (vertex.len() - 1) as u32
        });
        // Twins: the loosest decides.
        free[id as usize] = free[id as usize].max(push[0]);
        of_vertex.insert(v as u32, id);
    }
    if vertex.is_empty() {
        return None;
    }
    let mut edge_set: HashMap<(u32, u32), ()> = HashMap::new();
    let mut tri_of_edge: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        let ids: Vec<Option<u32>> = t.iter().map(|v| of_vertex.get(v).copied()).collect();
        for k in 0..3 {
            let (a, b, c) = (ids[k], ids[(k + 1) % 3], ids[(k + 2) % 3]);
            if let (Some(a), Some(b)) = (a, b) {
                if a != b {
                    let key = (a.min(b), a.max(b));
                    edge_set.insert(key, ());
                    if let Some(c) = c {
                        tri_of_edge.entry(key).or_default().push(c);
                    }
                }
            }
        }
    }
    let rest = |a: u32, b: u32| {
        m.positions[vertex[a as usize] as usize].distance(m.positions[vertex[b as usize] as usize])
    };
    let mut edges: Vec<(u32, u32, f32)> = edge_set
        .keys()
        .map(|&(a, b)| (a, b, rest(a, b)))
        .filter(|e| e.2 > 1e-5)
        .collect();
    let mut held = stitches(m, &vertex, &of_vertex, &edge_set, tucked);
    for &f in tucked {
        let t = 3 * f as usize;
        let Some(tri) = m.indices.get(t..t + 3) else {
            continue;
        };
        for k in 0..3 {
            if let (Some(&a), Some(&b)) = (of_vertex.get(&tri[k]), of_vertex.get(&tri[(k + 1) % 3]))
            {
                if a != b {
                    held.push((a.min(b), a.max(b), rest(a, b)));
                }
            }
        }
    }
    held.sort_by_key(|e| (e.0, e.1));
    held.dedup_by(|x, y| x.0 == y.0 && x.1 == y.1);
    edges.extend(held.iter().copied());
    edges.sort_by_key(|e| (e.0, e.1));
    edges.dedup_by(|x, y| x.0 == y.0 && x.1 == y.1);
    let mut bends: Vec<(u32, u32, f32)> = tri_of_edge
        .values()
        .filter(|o| o.len() == 2 && o[0] != o[1])
        .map(|o| (o[0].min(o[1]), o[0].max(o[1])))
        .map(|(a, b)| (a, b, rest(a, b)))
        .filter(|e| e.2 > 1e-5)
        .collect();
    bends.sort_by_key(|e| (e.0, e.1));
    bends.dedup_by(|x, y| x.0 == y.0 && x.1 == y.1);
    let mut tris = vec![];
    for t in m.indices.chunks_exact(3) {
        if let (Some(&a), Some(&b), Some(&c)) = (
            of_vertex.get(&t[0]),
            of_vertex.get(&t[1]),
            of_vertex.get(&t[2]),
        ) {
            if a != b && b != c && a != c {
                tris.push([a, b, c]);
            }
        }
    }
    // Which way the triangles wind against the mesh's own normals.
    let rest: Vec<Vec3> = vertex.iter().map(|&v| m.positions[v as usize]).collect();
    let made = particle_normals(&rest, &tris, false);
    let agree: f32 = made
        .iter()
        .zip(&vertex)
        .map(|(n, &v)| n.dot(m.normals[v as usize]))
        .sum();
    let flip = agree < 0.0;
    let under = vec![vec![]; vertex.len()];
    let follow = vec![vec![]; vertex.len()];
    let under_h = vec![vec![]; vertex.len()];
    let clear = vec![];
    Some(ClothMesh {
        below: vec![],
        mesh: mi,
        under,
        under_h,
        follow,
        tris,
        flip,
        clear,
        edge_clear: vec![],
        vertex,
        free,
        beyond,
        of_vertex,
        edges,
        bends,
        held,
    })
}

/// How near (metres) two particles of doubled cloth lie for a stitch.
const STITCH: f32 = 0.006;

/// Stitches (edges) that hold doubled cloth (`tucked` faces, which lie on
/// cloth of the same mesh) to the cloth it lies on: each particle of such a
/// face to the nearest particle within [`STITCH`] that shares no face with
/// it, at the distance they were made at. Without them a swing unfolds the
/// overlap (two panels at a seam), and the cloth turned in shows.
fn stitches(
    m: &SkinMesh,
    vertex: &[u32],
    of_vertex: &HashMap<u32, u32>,
    edge_set: &HashMap<(u32, u32), ()>,
    tucked: &[u32],
) -> Vec<(u32, u32, f32)> {
    if tucked.is_empty() {
        return vec![];
    }
    let at = |p: u32| m.positions[vertex[p as usize] as usize];
    let cell = |p: Vec3| {
        (
            (p.x / STITCH).floor() as i32,
            (p.y / STITCH).floor() as i32,
            (p.z / STITCH).floor() as i32,
        )
    };
    let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    for p in 0..vertex.len() as u32 {
        cells.entry(cell(at(p))).or_default().push(p);
    }
    // Particles that share a face.
    let mut faces_of: HashMap<u32, Vec<[u32; 3]>> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        if let (Some(&a), Some(&b), Some(&c)) = (
            of_vertex.get(&t[0]),
            of_vertex.get(&t[1]),
            of_vertex.get(&t[2]),
        ) {
            for p in [a, b, c] {
                faces_of.entry(p).or_default().push([a, b, c]);
            }
        }
    }
    let mut out = vec![];
    let mut seen = std::collections::HashSet::new();
    for &f in tucked {
        let t = 3 * f as usize;
        let Some(tri) = m.indices.get(t..t + 3) else {
            continue;
        };
        for v in tri {
            let Some(&a) = of_vertex.get(v) else {
                continue;
            };
            if !seen.insert(a) {
                continue;
            }
            let shares = |b: u32| {
                faces_of
                    .get(&a)
                    .is_some_and(|fs| fs.iter().any(|f| f.contains(&b)))
            };
            let c = cell(at(a));
            let mut best: Option<(f32, u32)> = None;
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        for &b in cells
                            .get(&(c.0 + x, c.1 + y, c.2 + z))
                            .into_iter()
                            .flatten()
                        {
                            let d = at(a).distance(at(b));
                            if b != a
                                && d < STITCH
                                && !shares(b)
                                && !edge_set.contains_key(&(a.min(b), a.max(b)))
                                && best.is_none_or(|(e, _)| d < e)
                            {
                                best = Some((d, b));
                            }
                        }
                    }
                }
            }
            if let Some((d, b)) = best {
                out.push((a.min(b), a.max(b), d));
            }
        }
    }
    out
}

/// One character's cloth in motion.
#[derive(Clone, Debug)]
pub struct Cloth {
    rig: std::sync::Arc<ClothRig>,
    style: ClothStyle,
    /// Per mesh, per particle: where it is and where it was a step ago
    /// (model space).
    now: Vec<Vec<Vec3>>,
    was: Vec<Vec<Vec3>>,
    started: bool,
    /// The limbs' capsules at the last step (model space), to keep cloth on
    /// the side of a limb it was on when the limb moves through it.
    last_caps: Vec<(Vec3, Vec3, f32)>,
    /// Each particle's skinned place at the last step, per mesh.
    last_target: Vec<Vec<Vec3>>,
    /// Each particle's outward normal after the last step, per mesh.
    normals: Vec<Vec<Vec3>>,
    /// The skin points under each particle (see `under_now`), per mesh,
    /// looked for every few steps.
    under: Vec<Vec<Vec<(u32, f32)>>>,
    /// Steps taken.
    steps: u32,
}

impl Cloth {
    pub fn new(rig: std::sync::Arc<ClothRig>, style: ClothStyle) -> Self {
        let now: Vec<Vec<Vec3>> = rig
            .meshes
            .iter()
            .map(|m| vec![Vec3::ZERO; m.vertex.len()])
            .collect();
        Cloth {
            was: now.clone(),
            now,
            rig,
            style,
            started: false,
            last_caps: vec![],
            last_target: vec![],
            normals: vec![],
            under: vec![],
            steps: 0,
        }
    }

    /// Moves the cloth on by `dt` seconds with the body in pose `mats`
    /// ([`crate::anim::sample_joint_matrices`]) of `model` (whose colliders
    /// push it).
    pub fn step(&mut self, model: &AnimatedModel, mats: &[Mat4], dt: f32) {
        if !self.started {
            // Start from the rest pose (where the cloth was made, outside the
            // body) and ease into this pose, so it never starts in a limb.
            self.started = true;
            for (k, cm) in self.rig.meshes.iter().enumerate() {
                let m = &model.meshes[cm.mesh];
                for (i, &v) in cm.vertex.iter().enumerate() {
                    self.now[k][i] = m.positions[v as usize];
                    self.was[k][i] = m.positions[v as usize];
                }
            }
            for j in 1..=WARM_UP {
                let t = j as f32 / WARM_UP as f32;
                let eased: Vec<Mat4> = mats
                    .iter()
                    .map(|m| Mat4::IDENTITY * (1.0 - t) + *m * t)
                    .collect();
                self.advance(model, &eased, self.style.max_step);
            }
            return;
        }
        self.advance(model, mats, dt);
    }

    /// Puts the cloth where its skin weights carry it in pose `mats`, at
    /// rest, without simulating: for a character too far away for the
    /// swing to show (about a tenth of a step's cost). A later
    /// [`Cloth::step`] goes on from there.
    pub fn follow(&mut self, model: &AnimatedModel, mats: &[Mat4]) {
        for (k, cm) in self.rig.meshes.iter().enumerate() {
            let m = &model.meshes[cm.mesh];
            for (i, &v) in cm.vertex.iter().enumerate() {
                let p = skin_vertex(m, v as usize, mats).0;
                self.now[k][i] = p;
                self.was[k][i] = p;
            }
        }
        self.started = true;
        self.last_caps = posed_colliders(&model.colliders, mats);
        self.last_target.clear();
        self.normals = (self.rig.meshes.iter().zip(&self.now))
            .map(|(cm, now)| particle_normals(now, &cm.tris, cm.flip))
            .collect();
        self.under.clear();
        self.steps = 0;
    }

    fn advance(&mut self, model: &AnimatedModel, mats: &[Mat4], dt: f32) {
        let caps = posed_colliders(&model.colliders, mats);
        // The skin points under the cloth, posed: place and outward normal.
        let mut skin: Vec<(Vec3, Vec3)> = self
            .rig
            .skin
            .iter()
            .map(|&(si, v)| skin_vertex(&model.meshes[si], v as usize, mats))
            .collect();
        let s = self.style;
        let last_caps = std::mem::take(&mut self.last_caps);
        for (k, cm) in self.rig.meshes.iter().enumerate() {
            // Inner cloth simulated before this one: where it is now.
            for (q, sc) in skin.iter_mut().zip(&self.rig.skin_cloth) {
                if let Some((k2, p)) = *sc {
                    if k2 as usize != k {
                        q.0 = self.now[k2 as usize][p as usize];
                    }
                }
            }
            let m = &model.meshes[cm.mesh];
            let target: Vec<Vec3> = cm
                .vertex
                .iter()
                .map(|&v| skin_vertex(m, v as usize, mats).0)
                .collect();
            // Cloth under outer cloth: where that cloth carries it.
            let mut free = cm.free.clone();
            let mut carried: Vec<(usize, Vec3)> = vec![];
            for (i, f) in cm.follow.iter().enumerate() {
                if f.is_empty() {
                    continue;
                }
                // Over the cloth it rests on by as much as it was made, along
                // that cloth's normal now.
                let mut at = Vec3::ZERO;
                for &(ko, po, w, depth) in f {
                    let (ko, po) = (ko as usize, po as usize);
                    let on = self
                        .normals
                        .get(ko)
                        .and_then(|n| n.get(po))
                        .copied()
                        .unwrap_or(Vec3::ZERO);
                    at += (self.now[ko][po] + on * (depth + FOLLOW_GAP)) * w;
                }
                carried.push((i, at));
                free[i] = 0.0;
            }
            let mut target = target;
            let mut rides = vec![false; target.len()];
            for &(i, at) in &carried {
                target[i] = at;
                rides[i] = true;
            }
            let (now, was) = (&mut self.now[k], &mut self.was[k]);
            if self.under.len() <= k {
                self.under.resize(k + 1, vec![]);
            }
            if self.steps.is_multiple_of(UNDER_EVERY) || self.under[k].len() != now.len() {
                self.under[k] = under_now(cm, &skin, &self.rig.skin, now, &free, &rides);
            }
            let moved_under = &self.under[k];
            let from_target = self
                .last_target
                .get(k)
                .filter(|t| t.len() == target.len())
                .cloned()
                .unwrap_or_else(|| target.clone());
            let from_caps = if last_caps.len() == caps.len() {
                last_caps.clone()
            } else {
                caps.clone()
            };
            // Several steps when the frame is long or the limbs move fast,
            // with the body moved on a part of the way each step: a limb
            // never jumps through the cloth.
            let steps = ((dt / s.max_step).ceil() as usize).clamp(1, 8);
            let h = dt / steps as f32;
            let damping = s.damping.powf(h * 60.0);
            let mut caps_was = from_caps.clone();
            let nc = caps.len();
            let mut sides: Vec<Vec3> = vec![Vec3::ZERO; now.len() * nc];
            // Per particle: the limbs near enough to matter this step.
            let mut near: Vec<u32> = vec![0; now.len()];
            let mut edge_sides: Vec<Vec3> = vec![Vec3::ZERO; cm.edges.len() * nc];
            let mut tgt = from_target.clone();
            let mut caps_now = from_caps.clone();
            for j in 0..steps {
                let along = (j + 1) as f32 / steps as f32;
                for (c, (f, t)) in caps_now.iter_mut().zip(from_caps.iter().zip(&caps)) {
                    *c = (f.0.lerp(t.0, along), f.1.lerp(t.1, along), t.2);
                }
                for (q, (f, t)) in tgt.iter_mut().zip(from_target.iter().zip(&target)) {
                    *q = f.lerp(*t, along);
                }
                // Which side of each limb each particle is on before the
                // limbs move: one that moves further than the cloth's
                // thickness would otherwise push cloth out on its far side
                // (and tear it between neighbours pushed out both ways).
                for (i, &q) in now.iter().enumerate() {
                    near[i] = 0;
                    for (c, (&(a, b, r), &(a2, b2, _))) in
                        caps_was.iter().zip(&caps_now).enumerate()
                    {
                        let off = q - closest_on(a, b, q);
                        sides[i * nc + c] = off;
                        let reach = r + NEAR_LIMB;
                        if off.length() < reach || q.distance(closest_on(a2, b2, q)) < reach {
                            near[i] |= 1 << c;
                        }
                    }
                }
                // The same for each edge (its middle), for the edges a limb
                // could pass between the points of.
                for (e, &(a, b, _)) in cm.edges.iter().enumerate() {
                    let mask = near[a as usize] | near[b as usize];
                    if mask == 0 {
                        continue;
                    }
                    let q = (now[a as usize] + now[b as usize]) * 0.5;
                    for (c, &(ca, cb, _)) in caps_was.iter().enumerate() {
                        if mask & (1 << c) != 0 {
                            edge_sides[e * nc + c] = q - closest_on(ca, cb, q);
                        }
                    }
                }
                caps_was.clone_from(&caps_now);
                for i in 0..now.len() {
                    let f = free[i];
                    if f <= 0.0 {
                        now[i] = tgt[i];
                        was[i] = tgt[i];
                        continue;
                    }
                    let v = (now[i] - was[i]) * damping;
                    was[i] = now[i];
                    now[i] += v + Vec3::NEG_Y * s.gravity * h * h;
                    // Drawn towards its skinned place (its cut) once a step,
                    // before the passes: the passes then keep the cloth whole.
                    now[i] = now[i].lerp(tgt[i], f * s.shape);
                }
                // The passes, then one more where only the limbs and the
                // layers under it move cloth that swings: whatever the cut
                // and the seams ask, a body never shows through it.
                for it in 0..=s.iterations {
                    let last = it == s.iterations;
                    for i in 0..now.len() {
                        let f = free[i];
                        if last && f < SWINGS {
                            continue;
                        }
                        if f <= 0.0 {
                            now[i] = tgt[i];
                            if !rides[i] {
                                continue;
                            }
                        }
                        // Held to its skinned place where partly pinned.
                        now[i] = now[i].lerp(tgt[i], (1.0 - f) * PIN);
                        // Never strays further than `reach` from it.
                        let d = now[i] - tgt[i];
                        let max = s.reach * f;
                        if d.length() > max && !rides[i] {
                            now[i] = tgt[i] + d.normalize_or_zero() * max;
                        }
                        // Outside the skin under it.
                        for (&k, &made) in cm.under[i]
                            .iter()
                            .zip(&cm.under_h[i])
                            .chain(moved_under[i].iter().map(|(k, h)| (k, h)))
                        {
                            let (q, n) = skin[k as usize];
                            let d = now[i] - q;
                            let h = d.dot(n);
                            let keep = (cm.beyond[i] + KEEP_OUT).min(made);
                            if h < keep && side_ok(d, n) {
                                now[i] += n * (keep - h);
                            }
                        }
                        // Out of the limbs, on the side it was on.
                        let mut bits = near[i];
                        while bits != 0 {
                            let c = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let (a, b, r) = caps_now[c];
                            let r = (r + cm.beyond[i])
                                .min(cm.clear.get(i * nc + c).copied().unwrap_or(f32::MAX));
                            let on = closest_on(a, b, now[i]);
                            let off = now[i] - on;
                            let len = off.length();
                            if len >= r {
                                continue;
                            }
                            let side = Some(sides[i * nc + c]).filter(|d| d.length() > 0.5 * r);
                            match side {
                                Some(d) if off.dot(d) < 0.0 || len <= 1e-6 => {
                                    now[i] = on + d.normalize() * r;
                                }
                                _ if len > 1e-6 => now[i] += off / len * (r - len),
                                _ => {}
                            }
                        }
                    }
                    // No limb passes between two points of the cloth: each edge
                    // near a limb stays out of it, on the side it was on.
                    for (e, &(a, b, _)) in cm.edges.iter().enumerate() {
                        let (ai, bi) = (a as usize, b as usize);
                        let mask = near[ai] | near[bi];
                        if mask == 0
                            || free[ai] + free[bi] <= 0.0
                            || (last && free[ai].min(free[bi]) < SWINGS)
                        {
                            continue;
                        }
                        let mut bits = mask;
                        while bits != 0 {
                            let c = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let (ca, cb, r) = caps_now[c];
                            let r = (r + cm.beyond[ai].min(cm.beyond[bi]))
                                .min(cm.edge_clear.get(e * nc + c).copied().unwrap_or(f32::MAX));
                            let (t, on_edge, on_axis) = closest_between(now[ai], now[bi], ca, cb);
                            let off = on_edge - on_axis;
                            let len = off.length();
                            if len >= r {
                                continue;
                            }
                            let side = edge_sides[e * nc + c];
                            // Crossed to the far side: back to its own side;
                            // else straight out.
                            // (Only an edge that was clear of the limb has a side.)
                            let dir = if side.length() > 0.5 * r
                                && (off.dot(side) < 0.0 || len <= 1e-6)
                            {
                                side.normalize()
                            } else if len > 1e-6 {
                                off / len
                            } else {
                                continue;
                            };
                            let corr = on_axis + dir * r - on_edge;
                            // Move the edge's nearest point by `corr`, shared
                            // by how free each end is and how near it.
                            let (wa, wb) = (free[ai], free[bi]);
                            let sum = wa * (1.0 - t) * (1.0 - t) + wb * t * t;
                            if sum <= 1e-9 {
                                continue;
                            }
                            // (Never further than the point itself moves: an
                            // edge held at one end is pushed at its free end.)
                            now[ai] += corr * (wa * (1.0 - t) / sum).min(1.0);
                            now[bi] += corr * (wb * t / sum).min(1.0);
                        }
                    }
                    // Cloth does not stretch (it may bunch up): last, so what is
                    // drawn is whole even where a limb pushed hard.
                    if !last {
                        for &(a, b, rest) in &cm.edges {
                            relax(now, &free, a, b, rest, 1.0, true);
                        }
                        for &(a, b, rest) in &cm.bends {
                            relax(now, &free, a, b, rest, s.bend, false);
                        }
                    } else {
                        for &(a, b, rest) in &cm.held {
                            relax(now, &free, a, b, rest, 1.0, true);
                        }
                    }
                }
            }
            if self.last_target.len() <= k {
                self.last_target.resize(k + 1, vec![]);
            }
            self.last_target[k] = target;
            if self.normals.len() <= k {
                self.normals.resize(k + 1, vec![]);
            }
            self.normals[k] = particle_normals(&self.now[k], &cm.tris, cm.flip);
        }
        self.last_caps = caps;
        self.steps = self.steps.wrapping_add(1);
    }

    /// Where the cloth is: per mesh of the model, (vertex, offset from its
    /// skinned place) for every vertex the cloth moves.
    pub fn offsets(&self, model: &AnimatedModel, mats: &[Mat4]) -> Vec<(usize, Vec<(u32, Vec3)>)> {
        self.rig
            .meshes
            .iter()
            .enumerate()
            .map(|(k, cm)| {
                let m = &model.meshes[cm.mesh];
                let list = cm
                    .of_vertex
                    .iter()
                    .map(|(&v, &p)| {
                        let skinned = skin_vertex(m, v as usize, mats).0;
                        (v, self.now[k][p as usize] - skinned)
                    })
                    .collect();
                (cm.mesh, list)
            })
            .collect()
    }

    /// Every particle's place (model space, w 1) and then its normal (w 0;
    /// zero before the first step) in slot order ([`ClothRig::slots`]): two
    /// entries per particle, for the GPU. Swinging cloth is lit by the shape
    /// it has now, not by the one it was made in.
    pub fn write_positions(&self, out: &mut Vec<[f32; 4]>) {
        out.clear();
        for (k, now) in self.now.iter().enumerate() {
            let normals = self.normals.get(k).filter(|n| n.len() == now.len());
            for (i, p) in now.iter().enumerate() {
                let n = normals.map_or(Vec3::ZERO, |n| n[i]);
                out.push([p.x, p.y, p.z, 1.0]);
                out.push([n.x, n.y, n.z, 0.0]);
            }
        }
    }

    /// The rig this cloth simulates.
    pub fn rig(&self) -> &std::sync::Arc<ClothRig> {
        &self.rig
    }

    /// Where each vertex the cloth moves is (model space), per mesh.
    pub fn positions(&self) -> Vec<(usize, Vec<(u32, Vec3)>)> {
        self.rig
            .meshes
            .iter()
            .enumerate()
            .map(|(k, cm)| {
                (
                    cm.mesh,
                    cm.of_vertex
                        .iter()
                        .map(|(&v, &p)| (v, self.now[k][p as usize]))
                        .collect(),
                )
            })
            .collect()
    }
}

/// The nearest points of segments `p`..`q` and `a`..`b`: where along
/// `p`..`q` (0..1), that point, and the point on `a`..`b`.
fn closest_between(p: Vec3, q: Vec3, a: Vec3, b: Vec3) -> (f32, Vec3, Vec3) {
    let (d1, d2, r) = (q - p, b - a, p - a);
    let (aa, ee, f) = (d1.length_squared(), d2.length_squared(), d2.dot(r));
    let (s, t) = if aa <= 1e-12 {
        (0.0, (f / ee.max(1e-12)).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if ee <= 1e-12 {
            ((-c / aa).clamp(0.0, 1.0), 0.0)
        } else {
            let bb = d1.dot(d2);
            let den = aa * ee - bb * bb;
            let mut s = if den > 1e-12 {
                ((bb * f - c * ee) / den).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (bb * s + f) / ee;
            if t < 0.0 {
                t = 0.0;
                s = (-c / aa).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((bb - c) / aa).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (s, p + d1 * s, a + d2 * t)
}

/// Each particle's unit normal from the triangles round it.
fn particle_normals(p: &[Vec3], tris: &[[u32; 3]], flip: bool) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; p.len()];
    for t in tris {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let f = (p[b] - p[a]).cross(p[c] - p[a]);
        n[a] += f;
        n[b] += f;
        n[c] += f;
    }
    let s = if flip { -1.0 } else { 1.0 };
    n.into_iter().map(|v| v.normalize_or_zero() * s).collect()
}

/// The point of segment `a`..`b` nearest `p`.
fn closest_on(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
    a + ab * t
}

/// Moves two particles towards `rest` apart, by `stiff` of the way, each
/// by how free it is; `only_longer` leaves a shorter pair alone.
fn relax(p: &mut [Vec3], free: &[f32], a: u32, b: u32, rest: f32, stiff: f32, only_longer: bool) {
    let (a, b) = (a as usize, b as usize);
    let (fa, fb) = (free[a], free[b]);
    let w = fa + fb;
    if w <= 0.0 {
        return;
    }
    let d = p[b] - p[a];
    let len = d.length();
    if len < 1e-9 || (only_longer && len <= rest) {
        return;
    }
    let corr = d * ((len - rest) / len) * stiff;
    p[a] += corr * (fa / w);
    p[b] -= corr * (fb / w);
}
