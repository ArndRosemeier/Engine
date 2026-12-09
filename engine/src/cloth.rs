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
            reach: 0.12,
            bend: 0.1,
            max_step: 1.0 / 60.0,
            shape: 0.03,
        }
    }
}

/// How far (metres) cloth stays out from the surfaces under it besides its
/// layer's own gap: a triangle between two particles must clear them too.
const KEEP_OUT: f32 = 0.006;

/// Steps that ease the cloth from the rest pose into the first pose.
const WARM_UP: usize = 30;

/// One mesh's loose cloth.
#[derive(Clone, Debug)]
struct ClothMesh {
    mesh: usize,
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
    /// Per particle: skin points under it at rest (index into the rig's
    /// skin list), which it stays outside of.
    under: Vec<Vec<u32>>,
    /// Per particle: how far (metres) it may stray from its skinned place
    /// (cloth near the skin little, a hem far out more).
    reach: Vec<f32>,
}

/// The loose cloth of one dressed model: what to simulate, shared by every
/// character wearing it.
#[derive(Clone, Debug, Default)]
pub struct ClothRig {
    meshes: Vec<ClothMesh>,
    /// Skin points the cloth stays outside of: (mesh, vertex).
    skin: Vec<(usize, u32)>,
}

/// How far (metres) round a particle at rest skin points count as under it.
const UNDER_REACH: f32 = 0.1;

/// How far (metres) to the side of a skin point a particle may be and still
/// be held out by it, plus half of how far out it is.
const UNDER_SIDE: f32 = 0.02;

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
            let Some(mut c) = cloth_mesh(mi, m) else {
                continue;
            };
            let mine = layer_of.get(&mi).copied().unwrap_or(f32::MAX);
            for (i, &v) in c.vertex.iter().enumerate() {
                let p = m.positions[v as usize];
                let (cx, cy, cz) = key(p);
                let mut near: Vec<(f32, u32)> = vec![];
                for x in cx - 1..=cx + 1 {
                    for y in cy - 1..=cy + 1 {
                        for z in cz - 1..=cz + 1 {
                            for &k in cells.get(&(x, y, z)).map_or(&[][..], |l| l.as_slice()) {
                                if point_layer[k as usize] >= mine {
                                    continue;
                                }
                                let (si, sv) = points[k as usize];
                                let sm = &model.meshes[si];
                                let (q, n) = (sm.positions[sv as usize], sm.normals[sv as usize]);
                                let d = p - q;
                                let h = d.dot(n);
                                if d.length() < UNDER_REACH {
                                    let over = h > 0.0;
                                    near.push((d.length(), k | if over { 0 } else { 1 << 31 }));
                                }
                            }
                        }
                    }
                }
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                // Strays from its skinned place about as far as it hangs off
                // the skin.
                let gap = near.first().map_or(UNDER_REACH, |n| n.0);
                c.reach[i] = (gap * 1.5).clamp(0.01, 0.15);
                near.retain(|n| n.1 & (1 << 31) == 0);
                near.truncate(6);
                c.under[i] = near
                    .iter()
                    .map(|&(_, k)| {
                        *used.entry(k).or_insert_with(|| {
                            skin_list.push(points[k as usize]);
                            (skin_list.len() - 1) as u32
                        })
                    })
                    .collect();
            }
            if std::env::var_os("CLOTH_DEBUG").is_some() {
                let with = c.under.iter().filter(|u| !u.is_empty()).count();
                let free = c.free.iter().filter(|f| **f > 0.0).count();
                eprintln!(
                    "cloth {}: {} particles, {} free, {} over skin",
                    m.material,
                    c.vertex.len(),
                    free,
                    with
                );
            }
            meshes.push(c);
        }
        ClothRig {
            meshes,
            skin: skin_list,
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
}

fn cloth_mesh(mi: usize, m: &SkinMesh) -> Option<ClothMesh> {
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
    for v in 0..m.positions.len() {
        if !wanted[v] || !drawn[v] {
            continue;
        }
        let p = m.positions[v];
        let k = (
            (p.x * 1e4).round() as i64,
            (p.y * 1e4).round() as i64,
            (p.z * 1e4).round() as i64,
        );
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
    edges.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
    let mut bends: Vec<(u32, u32, f32)> = tri_of_edge
        .values()
        .filter(|o| o.len() == 2 && o[0] != o[1])
        .map(|o| (o[0].min(o[1]), o[0].max(o[1])))
        .map(|(a, b)| (a, b, rest(a, b)))
        .filter(|e| e.2 > 1e-5)
        .collect();
    bends.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
    bends.dedup_by(|x, y| x.0 == y.0 && x.1 == y.1);
    let under = vec![vec![]; vertex.len()];
    let reach = vec![0.0; vertex.len()];
    Some(ClothMesh {
        mesh: mi,
        under,
        reach,
        vertex,
        free,
        beyond,
        of_vertex,
        edges,
        bends,
    })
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

    fn advance(&mut self, model: &AnimatedModel, mats: &[Mat4], dt: f32) {
        let caps = posed_colliders(&model.colliders, mats);
        // The skin points under the cloth, posed: place and outward normal.
        let skin: Vec<(Vec3, Vec3)> = self
            .rig
            .skin
            .iter()
            .map(|&(si, v)| skin_vertex(&model.meshes[si], v as usize, mats))
            .collect();
        let s = self.style;
        for (k, cm) in self.rig.meshes.iter().enumerate() {
            let m = &model.meshes[cm.mesh];
            let target: Vec<Vec3> = cm
                .vertex
                .iter()
                .map(|&v| skin_vertex(m, v as usize, mats).0)
                .collect();
            let (now, was) = (&mut self.now[k], &mut self.was[k]);
            let steps = ((dt / s.max_step).ceil() as usize).clamp(1, 4);
            let h = dt / steps as f32;
            for _ in 0..steps {
                for i in 0..now.len() {
                    let f = cm.free[i];
                    if f <= 0.0 {
                        now[i] = target[i];
                        was[i] = target[i];
                        continue;
                    }
                    let v = (now[i] - was[i]) * s.damping;
                    was[i] = now[i];
                    now[i] += v + Vec3::NEG_Y * s.gravity * h * h;
                }
                for _ in 0..s.iterations {
                    // Cloth does not stretch (it may bunch up).
                    for &(a, b, rest) in &cm.edges {
                        relax(now, &cm.free, a, b, rest, 1.0, true);
                    }
                    for &(a, b, rest) in &cm.bends {
                        relax(now, &cm.free, a, b, rest, s.bend, false);
                    }
                    for i in 0..now.len() {
                        let f = cm.free[i];
                        if f <= 0.0 {
                            now[i] = target[i];
                            continue;
                        }
                        // Drawn towards its skinned place: firmly where partly
                        // pinned, gently (its cut) where free.
                        now[i] = now[i].lerp(target[i], (1.0 - f) * 0.5 + f * s.shape);
                        // Never strays further than `reach` from it.
                        let d = now[i] - target[i];
                        let max = cm.reach[i].min(s.reach) * f;
                        if d.length() > max {
                            now[i] = target[i] + d.normalize_or_zero() * max;
                        }
                        // Outside the skin under it.
                        for &k in &cm.under[i] {
                            let (q, n) = skin[k as usize];
                            let d = now[i] - q;
                            let h = d.dot(n);
                            let keep = cm.beyond[i] + KEEP_OUT;
                            if h < keep && side_ok(d, n) {
                                now[i] += n * (keep - h);
                            }
                        }
                        // Out of the limbs.
                        for &(a, b, r) in &caps {
                            let r = r + cm.beyond[i];
                            let ab = b - a;
                            let t = ((now[i] - a).dot(ab) / ab.length_squared().max(1e-12))
                                .clamp(0.0, 1.0);
                            let off = now[i] - (a + ab * t);
                            let len = off.length();
                            if len < r && len > 1e-6 {
                                now[i] += off / len * (r - len);
                            }
                        }
                    }
                }
            }
        }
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
